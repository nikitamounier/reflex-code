"""A byte-bounded, process-shared cache of immutable compressed files.

Advisory locks protect readers and release automatically on process exit. Downloads
reserve their full size before writing; only verified files become visible. This
module owns its cache directory, never the source dataset or model-weight cache.
"""

import hashlib
import json
import os
import re
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event
from urllib.request import Request, urlopen

from filelock import FileLock


@dataclass(frozen=True)
class RemoteFile:
    url: str
    size: int
    sha256: str

    def __post_init__(self):
        if not self.url.startswith("https://") or type(self.size) is not int or self.size < 1:
            raise ValueError("remote files require HTTPS and a positive byte size")
        if not re.fullmatch(r"[a-f0-9]{64}", self.sha256):
            raise ValueError("remote files require a SHA-256 checksum")

    @property
    def key(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


class CacheFull(RuntimeError):
    """The requested file cannot fit without evicting a protected reader/download."""


@contextmanager
def _lock(path: Path, *, shared: bool = False, blocking: bool = True, cancel: Event | None = None):
    # flock is supported on the Linux training hosts and macOS development host.
    import fcntl

    with path.open("a+b") as handle:
        flags = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        if not blocking or cancel is not None:
            flags |= fcntl.LOCK_NB
        while True:
            _check_cancelled(cancel)
            try:
                fcntl.flock(handle, flags)
                break
            except BlockingIOError:
                if not blocking:
                    raise
                cancel.wait(0.05)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _check_cancelled(cancel: Event | None):
    if cancel is not None and cancel.is_set():
        raise CancelledError("file staging stopped")


def download(file: RemoteFile, destination: Path, *, cancel: Event | None = None) -> None:
    """Bounded HTTPS transfer, without an additional Hub/Xet disk cache.

    Interrupted transfers are retried from the beginning. Keeping the implementation
    small avoids assuming that a CDN honors byte ranges across redirected URLs.
    """
    for attempt in range(3):
        _check_cancelled(cancel)
        try:
            checksum, received = hashlib.sha256(), 0
            request = Request(file.url, headers={"User-Agent": "reflex/0.1"})
            with urlopen(request, timeout=30) as response, destination.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    _check_cancelled(cancel)
                    received += len(chunk)
                    if received > file.size:
                        raise ValueError("download exceeds the declared byte size")
                    checksum.update(chunk)
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            if received != file.size or checksum.hexdigest() != file.sha256:
                raise ValueError("download size/SHA-256 mismatch")
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            if cancel is not None:
                cancel.wait(2**attempt)
            else:
                time.sleep(2**attempt)


class FileCache:
    def __init__(self, root: Path, max_bytes: int):
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("cache budget must be a positive integer")
        self.root, self.max_bytes = Path(root).resolve(), max_bytes
        self.root.mkdir(parents=True, exist_ok=True)
        with FileLock(str(self.root / ".inventory.lock")):
            marker = self.root / "cache.json"
            identity = {"version": 1, "max_bytes": max_bytes}
            if marker.exists():
                if json.loads(marker.read_text()) != identity:
                    raise ValueError("cache budget/version differs; use a separate cache directory")
            elif any(p.name != ".inventory.lock" for p in self.root.iterdir()):
                raise ValueError("cache requires an empty, dedicated directory")
            else:
                marker.write_text(json.dumps(identity))

    def path(self, file: RemoteFile) -> Path:
        return self.root / f"{file.key}.data"

    def _ready(self, file: RemoteFile) -> bool:
        path = self.path(file)
        return path.is_file() and path.stat().st_size == file.size

    def _reserve(self, file: RemoteFile) -> None:
        if file.size > self.max_bytes:
            raise CacheFull("a single file exceeds the cache budget")
        with FileLock(str(self.root / ".inventory.lock")):
            entries = sorted(self.root.glob("*.entry"), key=lambda p: p.stat().st_mtime)
            used = sum(int(p.read_text()) for p in entries if p.stem != file.key)
            for entry in entries:
                if used + file.size <= self.max_bytes:
                    break
                if entry.stem == file.key:
                    continue
                try:
                    with _lock(entry.with_suffix(".lock"), blocking=False):
                        size = int(entry.read_text())
                        entry.with_suffix(".data").unlink(missing_ok=True)
                        entry.with_suffix(".part").unlink(missing_ok=True)
                        entry.unlink()
                        used -= size
                except BlockingIOError:
                    continue
            if used + file.size > self.max_bytes:
                raise CacheFull("cache budget is occupied by protected files")
            entry = self.root / f"{file.key}.entry"
            # An interrupted reservation is conservative: it may waste space, never exceed it.
            temporary = entry.with_suffix(".entry.tmp")
            with temporary.open("w") as handle:
                handle.write(str(file.size))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, entry)

    @contextmanager
    def acquire(self, file: RemoteFile, *, wait_seconds: float = 0, cancel: Event | None = None):
        """Keep a verified local file protected until this context exits."""
        lock_path = self.root / f"{file.key}.lock"
        deadline = time.monotonic() + wait_seconds
        while True:
            with _lock(lock_path, shared=True, cancel=cancel):
                if self._ready(file):
                    os.utime(self.root / f"{file.key}.entry", None)
                    yield self.path(file)
                    return
            with _lock(lock_path, cancel=cancel):
                if not self._ready(file):
                    self.path(file).unlink(missing_ok=True)
                    try:
                        self._reserve(file)
                    except CacheFull:
                        if file.size > self.max_bytes or time.monotonic() >= deadline:
                            raise
                        time.sleep(0.05)
                        continue
                    partial = self.root / f"{file.key}.part"
                    try:
                        download(file, partial, cancel=cancel)
                        os.replace(partial, self.path(file))
                    except BaseException:
                        partial.unlink(missing_ok=True)
                        # The exclusive object lock prevents another reader from racing cleanup.
                        with FileLock(str(self.root / ".inventory.lock")):
                            (self.root / f"{file.key}.entry").unlink(missing_ok=True)
                        raise

    def warm(
        self, files: list[RemoteFile], workers: int = 4, *, cancel: Event | None = None
    ) -> None:
        """Speculative staging: never pin lookahead or displace active readers."""

        def fetch(file):
            try:
                with self.acquire(file, cancel=cancel):
                    pass
            except CacheFull:
                pass  # Demand loading retries; network/integrity errors still propagate.

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="file-download") as pool:
            list(pool.map(fetch, files))

    @property
    def reserved_bytes(self) -> int:
        with FileLock(str(self.root / ".inventory.lock")):
            return sum(int(p.read_text()) for p in self.root.glob("*.entry"))
