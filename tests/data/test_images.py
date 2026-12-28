from contextlib import contextmanager
from dataclasses import replace

import av
import numpy as np
import torch

from reflex.data.features import ImageCollator
from reflex.data.geometry import Normalizer
from reflex.data.images import ImageSequence
from reflex.data.video import CachedVideoReader, VideoReader
from reflex.data.windows import build_window


def test_lazy_collation_bounds_rgb_reads_and_preserves_cross_camera_order(
    episode, data_config, window_config, encoder
):
    window = build_window(episode, 0.2, window_config, data_config.model, Normalizer())
    eager = list(window.images)
    expected = ImageCollator(encoder.image_processor, 3)([replace(window, images=eager)])
    calls = []

    class BoundedReader:
        def __init__(self, reader):
            self.reader = reader

        def __call__(self, indices):
            assert len(indices) <= 3  # reject materializing either wrist's whole RGB history
            calls.append(len(indices))
            return self.reader(indices)

    sequence = ImageSequence(
        tuple(
            (replace(camera, read=BoundedReader(camera.read)), indices)
            for camera, indices in window.images.selections
        )
    )
    actual = ImageCollator(encoder.image_processor, 3)([replace(window, images=sequence)])
    torch.testing.assert_close(actual.pixels[0], expected.pixels[0], atol=0, rtol=0)
    assert sum(calls) == len(sequence)
    for left, right in zip(window.images[::-1], eager[::-1], strict=True):
        np.testing.assert_array_equal(left, right)


def video(path):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for index in range(15):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), index * 10, np.uint8), "rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_streamed_video_matches_arbitrary_reads_with_one_decoder(tmp_path, monkeypatch):
    path = tmp_path / "video.mp4"
    video(path)
    reader = VideoReader(path, offset=4 / 25, frames=8, fps=25)
    indices = np.array([0, 1, 3, 7])
    expected = reader(indices)
    opens, original = [], av.open

    def tracked(*args, **kwargs):
        opens.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(av, "open", tracked)
    chunks = list(reader.iter_batches(indices, 3))
    assert len(opens) == 1 and [len(c) for c in chunks] == [3, 1]
    np.testing.assert_array_equal(np.concatenate(chunks), expected)
    np.testing.assert_array_equal(reader(indices[::-1]), expected[::-1])


def test_streamed_video_releases_lease_when_consumer_stops_early(tmp_path):
    path = tmp_path / "video.mp4"
    video(path)

    class Lease:
        active = 0

        @contextmanager
        def acquire(self, file, *, wait_seconds):
            self.active += 1
            try:
                yield path
            finally:
                self.active -= 1

    lease = Lease()
    reader = CachedVideoReader(lease, None, offset=0, frames=15, fps=25)
    batches = reader.iter_batches(np.arange(15), 2)
    assert lease.active == 0
    assert len(next(batches)) == 2 and lease.active == 1
    batches.close()
    assert lease.active == 0
