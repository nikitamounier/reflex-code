import hashlib
import io
import multiprocessing as mp
import os
import threading
from concurrent.futures import CancelledError, ThreadPoolExecutor

import pytest

from reflex.data.cache import CacheFull, FileCache, RemoteFile, download


def remote(value: bytes):
    return RemoteFile(
        f"https://example.com/{value.hex()}", len(value), hashlib.sha256(value).hexdigest()
    )


@pytest.fixture
def transfers(monkeypatch):
    calls = []

    def fetch(file, path, **kwargs):
        calls.append(file.key)
        path.write_bytes(bytes.fromhex(file.url.rsplit("/", 1)[1]))

    monkeypatch.setattr("reflex.data.cache.download", fetch)
    return calls


def test_cache_protects_readers_evicts_and_reuses(tmp_path, transfers):
    cache = FileCache(tmp_path / "cache", 8)
    a, b, c = map(remote, (b"aaaa", b"bbbb", b"cccc"))
    with cache.acquire(a) as path:
        assert path.read_bytes() == b"aaaa"
        cache.warm([b, c], workers=1)
        assert path.exists() and cache.path(c).exists()
        assert not cache.path(b).exists()
        with cache.acquire(c), pytest.raises(CacheFull):
            with cache.acquire(b):
                pass
        assert cache.reserved_bytes == 8
    reopened = FileCache(cache.root, 8)
    with reopened.acquire(c):
        pass
    assert transfers.count(c.key) == 1
    with pytest.raises(ValueError, match="budget"):
        FileCache(cache.root, 9)


def test_concurrent_download_is_deduplicated_and_reservation_visible(tmp_path, monkeypatch):
    cache, file = FileCache(tmp_path / "cache", 4), remote(b"data")
    entered, release = threading.Event(), threading.Event()
    calls = []

    def fetch(file, path, **kwargs):
        calls.append(file.key)
        entered.set()
        assert release.wait(5)
        path.write_bytes(b"data")

    monkeypatch.setattr("reflex.data.cache.download", fetch)

    def consume():
        with cache.acquire(file) as path:
            return path.read_bytes()

    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(consume)
        assert entered.wait(5)
        assert cache.reserved_bytes == 4
        assert not cache.path(file).exists()
        b = pool.submit(consume)
        release.set()
        assert a.result() == b.result() == b"data"
    assert len(calls) == 1


def test_failed_transfer_and_crashed_reservation_are_recoverable(tmp_path, monkeypatch):
    cache, file = FileCache(tmp_path / "cache", 4), remote(b"data")

    def fail(file, path, **kwargs):
        path.write_bytes(b"da")
        raise OSError("interrupted")

    monkeypatch.setattr("reflex.data.cache.download", fail)
    with pytest.raises(OSError, match="interrupted"), cache.acquire(file):
        pass
    assert cache.reserved_bytes == 0
    assert not list(cache.root.glob("*.part"))
    # Simulate a killed downloader: full reservation, partial payload, no live OS lock.
    (cache.root / f"{file.key}.entry").write_text("4")
    (cache.root / f"{file.key}.part").write_bytes(b"da")
    other = remote(b"next")
    monkeypatch.setattr("reflex.data.cache.download", lambda f, p, **kw: p.write_bytes(b"next"))
    with cache.acquire(other):
        assert cache.reserved_bytes == 4
        assert not (cache.root / f"{file.key}.part").exists()


def _hold_then_exit(root, file, ready, release):
    cache = FileCache(root, 4)
    with cache.acquire(file):
        ready.set()
        release.wait(10)
        os._exit(0)  # Deliberately skip context cleanup to exercise crash-safe leases.


def test_process_exit_releases_lease(tmp_path, transfers):
    cache, a, b = FileCache(tmp_path / "cache", 4), remote(b"aaaa"), remote(b"bbbb")
    with cache.acquire(a):
        pass
    context = mp.get_context("spawn")
    ready, release = context.Event(), context.Event()
    process = context.Process(target=_hold_then_exit, args=(cache.root, a, ready, release))
    process.start()
    try:
        assert ready.wait(10)
        with pytest.raises(CacheFull), cache.acquire(b):
            pass
        release.set()
        process.join(10)
        assert process.exitcode == 0
        with cache.acquire(b):
            assert not cache.path(a).exists()
    finally:
        if process.is_alive():
            process.terminate()
        process.join(10)


@pytest.mark.parametrize("payload", [b"bad!", b"too long", b"x"])
def test_http_checks_size_and_checksum_before_publish(tmp_path, monkeypatch, payload):
    monkeypatch.setattr("reflex.data.cache.urlopen", lambda *a, **kw: io.BytesIO(payload))
    monkeypatch.setattr("reflex.data.cache.time.sleep", lambda _: None)
    with pytest.raises(ValueError):
        download(remote(b"good"), tmp_path / "partial")


def test_cancellation_discards_the_partial_file_and_reservation(tmp_path, monkeypatch):
    cache, file, cancel = FileCache(tmp_path / "cache", 4), remote(b"data"), threading.Event()

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size):
            cancel.set()
            return b"data"

    monkeypatch.setattr("reflex.data.cache.urlopen", lambda *args, **kwargs: Response())
    with pytest.raises(CancelledError), cache.acquire(file, cancel=cancel):
        pass
    assert cache.reserved_bytes == 0
    assert not cache.path(file).exists()
    assert not list(cache.root.glob("*.part"))


def test_cache_rejects_unowned_directory_and_oversized_file(tmp_path, transfers):
    (tmp_path / "user.txt").write_text("preserve")
    with pytest.raises(ValueError, match="dedicated"):
        FileCache(tmp_path, 4)
    cache = FileCache(tmp_path / "cache", 4)
    with pytest.raises(CacheFull, match="single file"), cache.acquire(remote(b"oversized")):
        pass
    assert (tmp_path / "user.txt").read_text() == "preserve"
