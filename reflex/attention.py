"""One eligibility rule for dense reference, SDPA, FlexAttention, and cached inference."""

from dataclasses import dataclass, fields
from functools import lru_cache
from inspect import signature

import torch
from torch import Tensor
from torch.nn import functional as F

from .config import AttentionConfig


@dataclass(frozen=True)
class TokenMeta:
    time: Tensor  # [B, N], physical RoPE coordinate
    available: Tensor  # history availability or query snapshot cutoff
    packet: Tensor  # completed history packet ID
    group: Tensor  # -2 static, -1 history, >=0 independent query block
    valid: Tensor

    @classmethod
    def cat(cls, *parts: "TokenMeta") -> "TokenMeta":
        return cls(
            **{f.name: torch.cat([getattr(p, f.name) for p in parts], 1) for f in fields(cls)}
        )


def eligibility(query: TokenMeta, key: TokenMeta, window: float):
    """Return a vectorizable mask function. Physical timestamps never grant visibility."""

    # Captured Python floats become unbacked scalars in symbolic FlexAttention.
    # Keep the window on the timestamp device with the same arithmetic precision.
    window_tensor = query.available.new_tensor([window])

    def mask(b, h, qi, ki):
        # Read lengths inside the compiled mask so they remain symbolic when
        # episode geometry changes. Captured Python lengths specialize kernels.
        nq, nk = query.valid.shape[1], key.valid.shape[1]
        # FlexAttention evaluates padded block indices too.
        q, k = qi.clamp(max=nq - 1), ki.clamp(max=nk - 1)
        qg, kg = query.group[b, q], key.group[b, k]
        qa, ka = query.available[b, q], key.available[b, k]
        qp, kp = query.packet[b, q], key.packet[b, k]

        # Simultaneous packets have a deterministic packet-ID order; own packet is bidirectional.
        earlier = (ka < qa) | ((ka == qa) & (kp <= qp))
        history_order = (qg >= 0) | earlier
        history = (qg != -2) & (kg == -1) & (ka <= qa) & (ka >= qa - window_tensor[0])
        own_queries = (qg >= 0) & (kg == qg)
        allowed = (kg == -2) | (history & history_order) | own_queries
        allowed = allowed & query.valid[b, q] & key.valid[b, k]

        # Padded rows get one harmless key; outputs are zeroed. Valid rows cannot read padding.
        padding_row = ~query.valid[b, q] & (ki == 0)
        return (allowed | padding_row) & (qi < nq) & (ki < nk)

    return mask


def dense_mask(query: TokenMeta, key: TokenMeta, window: float) -> Tensor:
    device = query.time.device
    b = torch.arange(query.valid.shape[0], device=device)[:, None, None]
    q = torch.arange(query.valid.shape[1], device=device)[None, :, None]
    k = torch.arange(key.valid.shape[1], device=device)[None, None, :]
    return eligibility(query, key, window)(b, 0, q, k)


@dataclass(frozen=True)
class BlockSummary:
    valid: Tensor
    complete: Tensor
    static: Tensor
    static_only: Tensor
    history: Tensor
    history_only: Tensor
    queries: Tensor
    queries_only: Tensor
    first: Tensor
    last: Tensor
    packet_first: Tensor
    packet_last: Tensor
    group_first: Tensor
    group_last: Tensor


def _summarize(meta: TokenMeta, size: int) -> BlockSummary:
    b, n = meta.valid.shape
    padding = (-n) % size

    def blocks(value):
        return F.pad(value, (0, padding)).reshape(b, -1, size)

    valid, group = blocks(meta.valid), blocks(meta.group)
    static, history, queries = valid & (group == -2), valid & (group == -1), valid & (group >= 0)

    def bounds(value, mask, low, high):
        value = blocks(value)
        return (torch.where(mask, value, high).amin(-1), torch.where(mask, value, low).amax(-1))

    first, last = bounds(meta.available, history | queries, -float("inf"), float("inf"))
    minimum, maximum = torch.iinfo(torch.long).min, torch.iinfo(torch.long).max
    packet_first, packet_last = bounds(meta.packet, history, minimum, maximum)
    group_first, group_last = bounds(meta.group, queries, minimum, maximum)
    return BlockSummary(
        valid.any(-1),
        valid.all(-1),
        static.any(-1),
        static.all(-1),
        history.any(-1),
        history.all(-1),
        queries.any(-1),
        queries.all(-1),
        first,
        last,
        packet_first,
        packet_last,
        group_first,
        group_last,
    )


def sparse_blocks(
    query: TokenMeta, key: TokenMeta, window: float, block_size: tuple[int, int]
) -> tuple[Tensor, Tensor]:
    """Conservative partial blocks and provably full blocks in O(blocks²) space.

    Summaries work for arbitrary storage order, mixed modalities, packet ties and
    ragged padding. Partial blocks still call the single token eligibility rule.
    A full block must satisfy that rule for EVERY query/key pair in the tile.
    """
    q, k = _summarize(query, block_size[0]), _summarize(key, block_size[1])

    def pair(qvalue, kvalue):
        return qvalue[..., None] & kvalue[:, None]

    static = pair(q.valid, k.static)
    history = (
        pair(q.history | q.queries, k.history)
        & (k.first[:, None] <= q.last[..., None])
        & (k.last[:, None] >= q.first[..., None] - window)
    )
    own = (
        pair(q.queries, k.queries)
        & (k.group_first[:, None] <= q.group_last[..., None])
        & (k.group_last[:, None] >= q.group_first[..., None])
    )
    padding = (~q.complete)[..., None] & (
        torch.arange(k.valid.shape[1], device=key.time.device) == 0
    )
    candidate = static | history | own | padding

    full_static = pair(q.complete, k.static_only)
    full_history = (
        pair(q.complete & ~q.static, k.history_only)
        & (k.last[:, None] <= q.first[..., None])
        & (k.first[:, None] >= q.last[..., None] - window)
        & (
            ~q.history[..., None]
            | (k.last[:, None] < q.first[..., None])
            | (k.packet_last[:, None] <= q.packet_first[..., None])
        )
    )
    full_own = (
        pair(q.queries_only, k.queries_only)
        & (q.group_first == q.group_last)[..., None]
        & (k.group_first == k.group_last)[:, None]
        & (q.group_first[..., None] == k.group_first[:, None])
    )
    full = full_static | full_history | full_own
    return candidate & ~full, full


@lru_cache(maxsize=1)
def _block_mask_type():
    from torch.nn.attention.flex_attention import BlockMask

    # seq_lengths was added after the minimum supported PyTorch version.
    return BlockMask, "seq_lengths" in signature(BlockMask.from_kv_blocks).parameters


def block_mask(query: TokenMeta, key: TokenMeta, window: float, block_size: tuple[int, int]):
    """Build compressed FlexAttention metadata without enumerating token pairs."""
    partial, full = sparse_blocks(query, key, window, block_size)

    def ordered(mask):
        indices = mask.to(torch.int8).argsort(dim=-1, descending=True, stable=True).to(torch.int32)
        return (
            mask.sum(-1).to(torch.int32)[:, None],
            indices[:, None],
        )

    count, indices = ordered(partial)
    full_count, full_indices = ordered(full)
    kind, lengths_supported = _block_mask_type()
    options = (
        {"seq_lengths": (query.valid.shape[1], key.valid.shape[1])} if lengths_supported else {}
    )
    return kind.from_kv_blocks(
        count,
        indices,
        full_count,
        full_indices,
        BLOCK_SIZE=block_size,
        mask_mod=eligibility(query, key, window),
        **options,
    )


@lru_cache(maxsize=1)
def _compiled_flex():
    from torch.nn.attention.flex_attention import flex_attention

    # Mixed episode lengths and row counts need symbolic shapes. Fullgraph also
    # rejects compiler exhaustion instead of falling back to dense attention.
    return torch.compile(flex_attention, dynamic=True, fullgraph=True)


class AttentionPlan:
    """Build the mask once per forward, then reuse it at every layer."""

    def __init__(
        self, query: TokenMeta, key: TokenMeta, window: float, options: AttentionConfig | str
    ):
        options = AttentionConfig(backend=options) if isinstance(options, str) else options
        self.backend = options.backend
        if self.backend == "sdpa":
            elements = query.valid.shape[0] * query.valid.shape[1] * key.valid.shape[1]
            if elements > options.max_dense_elements:
                raise ValueError(
                    "dense mask exceeds max_dense_elements; use FlexAttention for long examples"
                )
            self.mask = dense_mask(query, key, window)[:, None]
        elif self.backend == "flex":
            if query.time.device.type != "cuda":
                raise ValueError("FlexAttention requires CUDA; select sdpa for CPU/reference runs")
            self.mask = block_mask(query, key, window, options.block_size)
            self.kernel = _compiled_flex()
            self.kernel_options = options.kernel_options

    def __call__(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        if self.backend == "flex":
            return self.kernel(
                q, k, v, block_mask=self.mask, enable_gqa=True, kernel_options=self.kernel_options
            )
        return F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask, enable_gqa=True)
