"""A bounded feature producer; supervision arrives before the associated GPU work.

One thread owns the source and frozen encoder. It publishes each group's small
supervision tensors first, then fills a shared feature queue. Queue capacity
includes the batch being encoded, but excludes the batch the trainer is using.
"""

from collections.abc import Callable, Iterable, Iterator
from contextlib import nullcontext
from dataclasses import replace
from itertools import islice
from queue import Empty, Full, Queue
from threading import Condition, Event, Semaphore, Thread

import torch

from ..batch import BatchGroup, PolicyBatch
from .features import PreparedBatch


class FeaturePrefetch:
    def __init__(
        self,
        source: Iterable[PreparedBatch] | Iterable[BatchGroup],
        encode: Callable[[PreparedBatch], PolicyBatch],
        group_size: int | None,
        depth: int,
        device: str,
        *,
        max_bytes: int | None = None,
        estimate_bytes: Callable[[PreparedBatch], int] | None = None,
    ):
        if (group_size is not None and group_size < 1) or depth < 1:
            raise ValueError("prefetch depth and group size must be positive")
        self.source, self.encode, self.group_size = source, encode, group_size
        self.device = torch.device(device)
        if max_bytes is not None and (max_bytes < 1 or estimate_bytes is None):
            raise ValueError("byte admission requires a positive budget and an estimator")
        self.max_bytes, self.estimate_bytes = max_bytes, estimate_bytes
        self.reserved_bytes = 0
        self.bytes_changed = Condition()
        self.groups: Queue = Queue(maxsize=1)
        self.features: Queue = Queue(maxsize=depth)
        self.slots = Semaphore(depth)
        self.stopping, self.finished = Event(), Event()
        self.error: BaseException | None = None
        self.stream = None
        if self.device.type == "cuda":
            self.stream = torch.cuda.Stream(device=self.device)
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
        self.thread = Thread(target=self._produce, name="frozen-features", daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.stopping.set()
        with self.bytes_changed:
            self.bytes_changed.notify_all()
        self.thread.join()
        if self.stream is not None:
            self.stream.synchronize()
        # Drop any unused prefetched batches. The saved cursor belongs to the consumer.
        for queue in (self.features, self.groups):
            while not queue.empty():
                queue.get_nowait()

    def _put(self, queue, value):
        while not self.stopping.is_set():
            try:
                queue.put(value, timeout=0.1)
                return True
            except Full:
                pass
        return False

    def _get(self, queue):
        while True:
            try:
                return queue.get(timeout=0.1)
            except Empty:
                if self.finished.is_set():
                    if self.error is not None:
                        raise self.error from None
                    raise StopIteration from None

    def _produce(self):
        iterator, batches = None, None
        try:
            if self.stream is not None:
                torch.cuda.set_device(self.device)
            iterator = iter(self.source)
            while not self.stopping.is_set():
                if self.group_size is None:
                    group = next(iterator, None)
                    if group is None:
                        return
                else:
                    prepared = list(islice(iterator, self.group_size))
                    if not prepared:
                        return
                    group = BatchGroup(
                        [p.supervision for p in prepared],
                        iter(prepared),
                        [p.keys for p in prepared],
                        [p.occurrences for p in prepared],
                    )
                batches = iter(group.batches)
                if not self._put(self.groups, replace(group, batches=iter(()))):
                    return
                for _ in group.supervision:
                    while not self.slots.acquire(timeout=0.1):
                        if self.stopping.is_set():
                            return
                    if self.stopping.is_set():
                        return
                    prepared_batch = next(batches)
                    size = self.estimate_bytes(prepared_batch) if self.max_bytes else 0
                    if self.max_bytes and size > self.max_bytes:
                        raise ValueError(
                            f"one feature batch needs {size} bytes, "
                            f"exceeding prefetch_bytes={self.max_bytes}"
                        )
                    with self.bytes_changed:
                        while self.max_bytes and self.reserved_bytes + size > self.max_bytes:
                            if self.stopping.is_set():
                                return
                            self.bytes_changed.wait(timeout=0.1)
                        self.reserved_bytes += size
                    with torch.cuda.stream(self.stream) if self.stream else nullcontext():
                        batch = self.encode(prepared_batch)
                        ready = torch.cuda.Event() if self.stream else None
                        if ready is not None:
                            ready.record(self.stream)
                    del prepared_batch
                    if not self._put(self.features, (batch, ready, size)):
                        return
                    del batch
                if next(batches, None) is not None:
                    raise ValueError("prepared stream contains more batches than supervision")
                batches = None
        except BaseException as exc:
            self.error = exc
        finally:
            try:
                if batches is not None and hasattr(batches, "close"):
                    batches.close()
                if iterator is not None and hasattr(iterator, "close"):
                    iterator.close()
            except BaseException as exc:
                self.error = self.error or exc
            finally:
                self.finished.set()

    def _batches(self, count: int) -> Iterator[PolicyBatch]:
        for _ in range(count):
            try:
                batch, ready, size = self._get(self.features)
            except StopIteration as exc:
                raise RuntimeError("feature producer ended before its supervision") from exc
            if ready is not None:
                consumer = torch.cuda.current_stream(self.device)
                consumer.wait_event(ready)
                batch.record_stream(consumer)
            self.slots.release()
            with self.bytes_changed:
                self.reserved_bytes -= size
                self.bytes_changed.notify_all()
            yield batch
            del batch

    def __iter__(self):
        while True:
            try:
                group = self._get(self.groups)
            except StopIteration:
                return
            yield replace(group, batches=self._batches(len(group.supervision)))
