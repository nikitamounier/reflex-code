"""Process groups and synchronous reductions for torchrun."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def initialize_process_group(backend, *, timeout=None):
    """Keep collective rendezvous keys separate across torchrun worker retries."""
    options = {} if timeout is None else {"timeout": timeout}
    store, rank, world_size = next(dist.rendezvous("env://", **options))
    attempt = os.environ.get("TORCHELASTIC_RESTART_COUNT", "0")
    store = dist.PrefixStore(f"reflex/attempt-{attempt}/", store)
    dist.init_process_group(backend, store=store, rank=rank, world_size=world_size, **options)


def initialize_local_process_group(device, *, backend=None, timeout_seconds=None):
    """Choose replica-local communication for DDP."""
    timeout = None if timeout_seconds is None else timedelta(seconds=timeout_seconds)
    initialize_process_group(
        backend or ("nccl" if torch.device(device).type == "cuda" else "gloo"),
        timeout=timeout,
    )


class Coordination:
    def __init__(self):
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1

    def wrap(self, module, device):
        if self.world_size == 1:
            return module
        return DDP(
            module,
            device_ids=[device.index] if device.type == "cuda" else None,
            gradient_as_bucket_view=True,
            broadcast_buffers=False,
        )

    def reduce(self, tensor, op=dist.ReduceOp.SUM):
        if self.world_size > 1:
            dist.all_reduce(tensor, op=op)
        return tensor

    def commit(self, valid: bool):
        if not valid:
            raise FloatingPointError("nonfinite flow loss or gradients on at least one rank")

    def should_stop(self, flag):
        return self.reduce(flag, op=dist.ReduceOp.MAX).item() != 0
