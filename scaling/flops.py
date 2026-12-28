"""Declared matrix-multiply FLOP estimates and exact valid-token/edge counts.

Multiply-add is two FLOPs. Excludes elementwise operations, softmax, norms, RoPE,
optimizer, decode, transfers, and kernel tile overhead. Useful work and a dense
padded upper bound are separate; neither is a measurement of executed FLOPs.
"""

from bisect import bisect_left, bisect_right
from itertools import accumulate

import torch


def attention_edges(history, valid, cutoff, *, patches: int, window: float) -> int:
    """Count the actual eligibility rule on compressed events, without an N² mask."""
    total = 0
    for row in range(len(valid)):
        static = int(history.text_valid[row].sum()) + 1
        events = []
        for name, weight in (("image", patches), ("state", 1)):
            metadata = getattr(history, f"{name}_events")
            mask = metadata.valid[row].cpu()
            available = metadata.available[row].cpu()[mask].tolist()
            packets = metadata.packet[row].cpu()[mask].tolist()
            events.extend((a, p, weight) for a, p in zip(available, packets, strict=True))
        events.sort()
        clocks = [(a, p) for a, p, _ in events]
        times = [a for a, _, _ in events]
        prefix = [0, *accumulate(weight for _, _, weight in events)]
        queries = valid[row].cpu().sum((1, 2)).tolist()
        total += static * (static + prefix[-1] + sum(queries))
        for time, packet, weight in events:
            # Match the FP32 subtraction in attention.eligibility at boundary times.
            lower = float(torch.tensor(time, dtype=torch.float32) - window)
            lo, hi = bisect_left(times, lower), bisect_right(clocks, (time, packet))
            total += weight * (prefix[hi] - prefix[lo])
        for count, time in zip(queries, cutoff[row].cpu().tolist(), strict=True):
            lower = float(torch.tensor(time, dtype=torch.float32) - window)
            lo, hi = bisect_left(times, lower), bisect_right(times, time)
            total += count * (prefix[hi] - prefix[lo]) + count**2
    return total


def batch_work(batch, model) -> dict[str, int]:
    cfg, history = model.cfg, batch.history
    patches = (cfg.patch_grid // 2) ** 2
    rows = len(batch.targets)
    text = int(history.text_valid.sum())
    images = int(history.image_events.valid.sum())
    states = int(history.state_events.valid.sum())
    queries = int(batch.valid.sum())
    positions = rows + text + images * patches + states + queries
    edges = attention_edges(
        history, batch.valid, batch.cutoff, patches=patches, window=cfg.history_seconds
    )
    padded_queries = batch.valid.numel()
    padded_text = history.text_valid.numel()
    padded_images = history.image_events.valid.numel()
    padded_states = history.state_events.valid.numel()
    padded_positions = rows + padded_text + padded_images * patches + padded_states + padded_queries
    width, hidden, layers = cfg.width, cfg.ffn_width, cfg.layers
    kv = cfg.kv_heads * cfg.head_dim
    block_weights = 2 * width**2 + 2 * width * kv + 3 * width * hidden

    def cost(n, e, t, f, s, q, checkpoint):
        block_forward = layers * (2 * n * block_weights + 4 * e * width)
        # Fixed inputs need weight gradients but no input gradients. The conditioning
        # hidden map and readout need both. Patch-position work is shared per batch.
        inputs = (
            4
            * width
            * (
                t * cfg.text_dim
                + f * patches * 4 * cfg.image_dim
                + (s + q) * 15
                + patches * 10
                + q * cfg.flow_features
            )
        )
        outside = 6 * q * (width**2 + width * 10)
        recompute = (
            block_forward
            if checkpoint == "full"
            else layers * 6 * n * width * hidden
            if checkpoint == "mlp"
            else 0
        )
        return 3 * block_forward + recompute + inputs + outside

    return {
        "windows": rows,
        "embodiment_tokens": rows,
        "text_tokens": text,
        "image_frames": images,
        "image_tokens": images * patches,
        "state_tokens": states,
        "query_tokens": queries,
        "policy_positions": positions,
        "padded_policy_positions": padded_positions,
        "attention_edges": edges,
        "policy_matmul_flops": cost(positions, edges, text, images, states, queries, "none"),
        "policy_with_recompute_matmul_flops": cost(
            positions, edges, text, images, states, queries, cfg.activation_checkpointing
        ),
        "policy_dense_upper_bound_matmul_flops": cost(
            padded_positions,
            rows * (padded_positions // rows) ** 2,
            padded_text,
            padded_images,
            padded_states,
            padded_queries,
            cfg.activation_checkpointing,
        ),
    }


def frozen_work(counters: dict[str, int]) -> dict[str, int]:
    """Pinned T5-base/DINOv2-base leading-matmul work from actual encoder call counters.

    Includes prefetched/replayed/validation calls when present in the supplied counters.
    The caller records the counter interval; it is not unique training exposure.
    """
    width, hidden, layers = 768, 3072, 12
    image_tokens = 257
    vision = (
        layers
        * (2 * image_tokens * (4 * width**2 + 2 * width * hidden) + 4 * image_tokens**2 * width)
        + 2 * 256 * (3 * 14**2) * width
    )
    text = layers * (
        2 * counters["text_tokens"] * (4 * width**2 + 2 * width * hidden)
        + 4 * counters["text_token_pairs"] * width
    )
    return {
        "vision_matmul_flops": counters["image_frames"] * vision,
        "text_matmul_flops": text,
        "frozen_matmul_flops": counters["image_frames"] * vision + text,
    }
