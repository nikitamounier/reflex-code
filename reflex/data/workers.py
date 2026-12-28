"""Reuse ordinary PyTorch decoding workers across drained request streams."""

from threading import Lock

import torch
from torch.utils.data import DataLoader


class _Requests:
    def __init__(self):
        self.source = None
        self.stopped = True

    def begin(self, batches):
        self.source = iter(batches)
        self.stopped = False

    def __iter__(self):
        while not self.stopped:
            try:
                batch = next(self.source)
            except StopIteration:
                return
            yield batch

    def clear(self):
        source, self.source = self.source, None
        if hasattr(source, "close"):
            source.close()


class BatchWorkers:
    """One lazy worker pool; stream closure drains lookahead before reuse.

    Requests and collation must be deterministic: surviving workers keep their
    process-local state when ranks or membership change. Only one stream may
    own the pool. Close that stream before closing the pool at application exit.
    """

    def __init__(self, dataset, collate, *, workers: int, pin_memory: bool):
        self.dataset, self.collate = dataset, collate
        self.workers, self.pin_memory = workers, pin_memory
        self.requests = _Requests()
        self.generator = torch.Generator()
        self.lock = Lock()
        self.loader = None
        self.closed = False

    def batches(self, requests, *, seed: int):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("close the active decoding stream before replacing it")
        iterator = None
        try:
            if self.closed:
                raise RuntimeError("decoding workers are closed")
            self.requests.begin(requests)
            # Never consume the model/flow RNG to seed DataLoader workers.
            self.generator.manual_seed(seed)
            if self.loader is None:
                options = (
                    {
                        "multiprocessing_context": "spawn",
                        "prefetch_factor": 1,
                        "persistent_workers": True,
                    }
                    if self.workers
                    else {}
                )
                self.loader = DataLoader(
                    self.dataset,
                    batch_sampler=self.requests,
                    num_workers=self.workers,
                    collate_fn=self.collate,
                    pin_memory=self.pin_memory,
                    generator=self.generator,
                    **options,
                )
            iterator = iter(self.loader)
            yield from iterator
        finally:
            self.requests.stopped = True
            try:
                if iterator is not None:
                    # Finish only already scheduled CPU batches. No private
                    # shutdown API or termination during a video decode.
                    for _ in iterator:
                        pass
            except BaseException:
                self.loader = None  # discard an iterator that could not drain
                raise
            finally:
                try:
                    self.requests.clear()
                finally:
                    self.lock.release()

    def close(self):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("close the active decoding stream before closing its workers")
        try:
            self.closed = True
            # Normal DataLoader destruction joins its persistent workers.
            self.loader = None
        finally:
            self.lock.release()
