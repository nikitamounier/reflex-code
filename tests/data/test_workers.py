"""Verify worker ownership, speculative drain, exact reset and process release."""

import multiprocessing
import os

import pytest
import torch
from torch.utils.data import default_collate

from reflex.data.workers import BatchWorkers


class TaggedDataset:
    def __getitem__(self, request):
        epoch, index = request
        return {"epoch": epoch, "index": index, "pixels": torch.tensor([index]), "pid": os.getpid()}


@pytest.mark.parametrize("workers", [0, 2])
def test_reset_drains_old_requests_reuses_pids_preserves_rng_and_releases_workers(workers):
    pool = BatchWorkers(TaggedDataset(), default_collate, workers=workers, pin_memory=False)
    baseline = {p.pid for p in multiprocessing.active_children()}
    rng = torch.get_rng_state()
    observed = []
    stream = None
    try:
        for epoch in range(3):
            stream = pool.batches([[(epoch, i)] for i in range(8)], seed=19 + epoch)
            rows = [next(stream), next(stream)]
            if epoch == 1:
                rows.extend(stream)  # full exhaustion also permits replacement
            stream.close()
            stream = None
            assert [r["index"].item() for r in rows] == list(range(len(rows)))
            assert all(r["epoch"].item() == epoch for r in rows)
            assert all(torch.equal(r["pixels"], torch.tensor([[r["index"].item()]])) for r in rows)
            observed.append({r["pid"].item() for r in rows})
        assert observed[0] == observed[1] == observed[2]
        assert len(observed[0]) == (workers or 1)
        assert torch.equal(rng, torch.get_rng_state())
        children = [p for p in multiprocessing.active_children() if p.pid not in baseline]
    finally:
        if stream is not None:
            stream.close()
        pool.close()
    for child in children:
        child.join(timeout=5)
        assert not child.is_alive()
    pool.close()  # idempotent application cleanup
    with pytest.raises(RuntimeError, match="workers are closed"):
        next(pool.batches([[(3, 0)]], seed=0))


def test_active_stream_cannot_be_replaced_or_closed_and_drain_stops_scheduling():
    pool = BatchWorkers(TaggedDataset(), default_collate, workers=0, pin_memory=False)
    requested, closed = [], []

    def requests():
        try:
            for i in range(10):
                requested.append(i)
                yield [(0, i)]
        finally:
            closed.append(True)

    stream = pool.batches(requests(), seed=0)
    try:
        assert next(stream)["index"].item() == 0
        with pytest.raises(RuntimeError, match="active decoding stream"):
            next(pool.batches([[(1, 0)]], seed=0))
        with pytest.raises(RuntimeError, match="active decoding stream"):
            pool.close()
    finally:
        stream.close()
        pool.close()
    assert requested == [0] and closed == [True]


def test_request_failure_releases_stream_ownership():
    pool = BatchWorkers(TaggedDataset(), default_collate, workers=0, pin_memory=False)

    def broken():
        yield [(0, 0)]
        raise ValueError("request generation failed")

    stream = pool.batches(broken(), seed=0)
    try:
        next(stream)
        with pytest.raises(ValueError, match="request generation failed"):
            next(stream)
        rows = list(pool.batches([[(1, 7)]], seed=1))
        assert rows[0]["epoch"].item() == 1 and rows[0]["index"].item() == 7
    finally:
        stream.close()
        pool.close()
