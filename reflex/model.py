"""Shared sensorimotor transformer: typed inputs, one trunk, one flow readout."""

from dataclasses import dataclass
from itertools import chain

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .attention import AttentionPlan, TokenMeta
from .batch import Events, History, Queries, clean
from .config import ModelConfig
from .position import FlowEmbedding, PhysicalTimeRoPE, patch_coordinates, text_position

IMAGE, STATE, QUERY = range(3)
KV = tuple[Tensor, Tensor]


class PatchMerger(nn.Conv2d):
    """A learned 2x2 merge, initially identical to average pooling plus a linear map."""

    def __init__(self, in_channels: int, width: int):
        super().__init__(in_channels, width, kernel_size=2, stride=2, bias=True)
        seed = nn.Linear(in_channels, width)
        self.initialize_from_linear(seed)

    @torch.no_grad()
    def initialize_from_linear(self, linear: nn.Linear) -> None:
        if linear.weight.shape != self.weight.shape[:2]:
            raise ValueError("projection dimensions do not match patch merger")
        self.weight.copy_(linear.weight[:, :, None, None].expand_as(self.weight) / 4)
        if linear.bias is None:
            self.bias.zero_()
        else:
            self.bias.copy_(linear.bias)


def history_meta(events: Events, repeats: int = 1) -> TokenMeta:
    valid = events.valid.repeat_interleave(repeats, 1)
    return TokenMeta(
        clean(events.time, events.valid).float().repeat_interleave(repeats, 1),
        clean(events.available, events.valid).float().repeat_interleave(repeats, 1),
        clean(events.packet, events.valid).repeat_interleave(repeats, 1),
        torch.full_like(valid, -1, dtype=torch.long),
        valid,
    )


class InputEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embodiment = nn.Embedding(cfg.embodiments, cfg.width)
        self.text_proj = nn.Linear(cfg.text_dim, cfg.width)
        self.patch_merge = PatchMerger(cfg.image_dim, cfg.width)
        self.patch_position_proj = nn.Linear(10, cfg.width, bias=False)
        self.register_buffer("patch_position", patch_coordinates(cfg.patch_grid // 2))
        self.physical = nn.Linear(15, cfg.width)
        self.hand = nn.Embedding(2, cfg.width)
        self.role = nn.Embedding(3, cfg.width)
        self.flow = FlowEmbedding(
            cfg.flow_features, cfg.width, cfg.flow_min_cycles, cfg.flow_max_cycles
        )

    def history(self, batch: History, *, include_static: bool = True) -> tuple[Tensor, TokenMeta]:
        b, f = batch.images.shape[:2]
        p = (self.cfg.patch_grid // 2) ** 2
        image_features = clean(batch.images, batch.image_events.valid)
        if not torch.is_autocast_enabled(image_features.device.type):
            image_features = image_features.to(self.patch_merge.weight.dtype)
        images = self.patch_merge(image_features.flatten(0, 1))
        images = images.flatten(2).transpose(1, 2).reshape(b, f, p, self.cfg.width)
        images = (
            images
            + self.patch_position_proj(self.patch_position)[None, None]
            + self.hand(clean(batch.image_hand, batch.image_events.valid))[:, :, None]
            + self.role.weight[IMAGE]
        ).flatten(1, 2)
        states = (
            self.physical(
                clean(batch.states, batch.state_events.valid).to(self.physical.weight.dtype)
            )
            + self.hand(clean(batch.state_hand, batch.state_events.valid))
            + self.role.weight[STATE]
        )
        x = torch.cat((images, states), 1)
        meta = TokenMeta.cat(history_meta(batch.image_events, p), history_meta(batch.state_events))
        if include_static:
            text = self.text_proj(
                clean(batch.text, batch.text_valid).to(self.text_proj.weight.dtype)
            )
            order = (batch.text_valid.long().cumsum(1) - 1).clamp_min(0)
            text = text + text_position(order, self.cfg.width)
            static = torch.cat((self.embodiment(batch.embodiment)[:, None], text), 1)
            valid = torch.cat(
                (torch.ones(b, 1, dtype=torch.bool, device=x.device), batch.text_valid), 1
            )
            zeros = torch.zeros_like(valid, dtype=torch.float32)
            static_meta = TokenMeta(
                zeros,
                zeros,
                torch.full_like(valid, -1, dtype=torch.long),
                torch.full_like(valid, -2, dtype=torch.long),
                valid,
            )
            x, meta = torch.cat((static, x), 1), TokenMeta.cat(static_meta, meta)
        return clean(x, meta.valid), meta

    def queries(self, query: Queries) -> tuple[Tensor, TokenMeta]:
        b, a, h, hands, _ = query.actions.shape
        actions = clean(query.actions, query.valid)
        physical = F.pad(actions, (0, 5))
        hand = self.hand.weight[None, None, None]
        x = (
            self.physical(physical)
            + hand
            + self.role.weight[QUERY]
            + self.flow(clean(query.flow_time, query.valid))
        ).reshape(b, a * h * hands, self.cfg.width)
        groups = torch.arange(a, device=x.device)[None, :, None, None].expand(b, a, h, hands)
        valid = query.valid.flatten(1)
        meta = TokenMeta(
            clean(query.time, query.valid).float().flatten(1),
            query.cutoff[..., None, None].expand(b, a, h, hands).float().flatten(1),
            torch.full_like(valid, -1, dtype=torch.long),
            groups.flatten(1),
            valid,
        )
        return clean(x, valid), meta


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.q = nn.Linear(cfg.width, cfg.query_heads * cfg.head_dim, bias=False)
        self.k = nn.Linear(cfg.width, cfg.kv_heads * cfg.head_dim, bias=False)
        self.v = nn.Linear(cfg.width, cfg.kv_heads * cfg.head_dim, bias=False)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)
        self.rope = PhysicalTimeRoPE(cfg.head_dim, cfg.rope_min_period, cfg.rope_max_period)

    def forward(self, x: Tensor, time: Tensor, plan: AttentionPlan, past: KV | None):
        b, n, _ = x.shape
        q = self.q(x).reshape(b, n, self.cfg.query_heads, self.cfg.head_dim).transpose(1, 2)
        k = self.k(x).reshape(b, n, self.cfg.kv_heads, self.cfg.head_dim).transpose(1, 2)
        v = self.v(x).reshape(b, n, self.cfg.kv_heads, self.cfg.head_dim).transpose(1, 2)
        q, k = self.rope(q, time), self.rope(k, time)
        current = (k, v)
        if past is not None:
            if any(old.dtype != new.dtype for old, new in zip(past, current, strict=True)):
                raise ValueError("cached attention requires the same inference precision")
            k, v = torch.cat((past[0], k), 2), torch.cat((past[1], v), 2)
        y = plan(q, k, v).transpose(1, 2).reshape(b, n, self.cfg.width)
        return self.out(y), current


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate_up = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, value = self.gate_up(x).chunk(2, -1)
        return self.down(F.silu(gate) * value)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = nn.RMSNorm(cfg.width, eps=cfg.norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = nn.RMSNorm(cfg.width, eps=cfg.norm_eps)
        self.mlp = SwiGLU(cfg.width, cfg.ffn_width)
        self.residual_scale = 1.0
        self.checkpoint_mlp = cfg.activation_checkpointing == "mlp"

    def _feedforward(self, x: Tensor) -> Tensor:
        return self.mlp(self.mlp_norm(x))

    def forward(self, x: Tensor, meta: TokenMeta, plan: AttentionPlan, past: KV | None = None):
        y, kv = self.attn(self.attn_norm(x), meta.time, plan, past)
        x = x + self.residual_scale * y
        y = (
            checkpoint(self._feedforward, x, use_reentrant=False)
            if self.checkpoint_mlp and self.training and torch.is_grad_enabled()
            else self._feedforward(x)
        )
        return clean(x + self.residual_scale * y, meta.valid), kv


@dataclass(frozen=True)
class HistoryCache:
    """Immutable inference state on one continuous clock; queries never enter its KV."""

    meta: TokenMeta
    layers: tuple[KV, ...]
    latest: Tensor  # [B], last completed availability, preserved through pruning
    latest_packet: Tensor  # [B], last packet at that availability
    retained_from: Tensor  # [B], lower availability bound promised to future readers
    context: tuple[Tensor, Tensor, Tensor]  # embodiment, text, text validity
    signature: tuple  # owning model/config and parameter/buffer versions


class Reflex(nn.Module):
    @classmethod
    def from_pretrained(cls, source, **kwargs):
        from .weights import load

        return load(source, **kwargs)

    def save_pretrained(self, directory):
        from .weights import export

        export(self, directory)

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.inputs = InputEncoder(cfg)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.final_norm = nn.RMSNorm(cfg.width, eps=cfg.norm_eps)
        self.action_head = nn.Linear(cfg.width, 10)

    def forward(self, history: History, queries: Queries) -> Tensor:
        """One differentiable packed pass; query groups cannot read one another."""
        hx, hm = self.inputs.history(history)
        qx, qm = self.inputs.queries(queries)
        x, meta = torch.cat((hx, qx), 1), TokenMeta.cat(hm, qm)
        plan = AttentionPlan(meta, meta, self.cfg.history_seconds, self.cfg.attention)
        for block in self.layers:
            if (
                self.cfg.activation_checkpointing == "full"
                and self.training
                and torch.is_grad_enabled()
            ):

                def run(value, layer=block):
                    return layer(value, meta, plan)[0]

                x = checkpoint(run, x, use_reentrant=False)
            else:
                x, _ = block(x, meta, plan)
        return self._readout(x[:, hx.shape[1] :], queries)

    def _readout(self, x: Tensor, queries: Queries) -> Tensor:
        flow = self.action_head(self.final_norm(x)).reshape_as(queries.actions)
        return clean(flow, queries.valid)

    def _require_inference(self):
        if self.training:
            raise RuntimeError(
                "persistent cache operations require model.eval(); train with forward"
            )

    def _cache_signature(self) -> tuple:
        return (
            id(self),
            self.cfg,
            tuple(block.residual_scale for block in self.layers),
            tuple(
                (id(value), value._version, value.device, value.dtype)
                for value in chain(self.parameters(), self.buffers())
            ),
        )

    def _validate_cache(self, cache: HistoryCache) -> None:
        self._require_inference()
        if cache.signature != self._cache_signature():
            raise ValueError("cache belongs to different or changed model weights/configuration")

    @staticmethod
    def _clock(meta: TokenMeta) -> tuple[Tensor, Tensor]:
        dynamic = meta.valid & (meta.group == -1)
        latest = torch.where(dynamic, meta.available, -torch.inf).amax(1)
        packet = torch.where(dynamic & (meta.available == latest[:, None]), meta.packet, -1)
        return latest, packet.amax(1)

    @staticmethod
    def _same_context(cache: HistoryCache, history: History) -> bool:
        embodiment, text, valid = cache.context
        if not torch.equal(embodiment, history.embodiment):
            return False
        return all(
            torch.equal(old[mask], new[new_mask])
            for old, mask, new, new_mask in zip(
                text, valid, history.text, history.text_valid, strict=True
            )
        )

    def _require_support(self, cache: HistoryCache, cutoff: Tensor, active: Tensor) -> None:
        lower = (cutoff.float() - self.cfg.history_seconds).clamp_min(0)
        if ((lower < cache.retained_from[:, None]) & active).any():
            raise ValueError("requested history predates the retained cache; keep its snapshot")

    @torch.no_grad()
    def prefill(self, history: History) -> HistoryCache:
        self._require_inference()
        history.validate(self.cfg)
        x, meta = self.inputs.history(history)
        plan = AttentionPlan(meta, meta, self.cfg.history_seconds, self.cfg.attention)
        caches = []
        for block in self.layers:
            x, kv = block(x, meta, plan)
            caches.append(kv)
        latest, packet = self._clock(meta)
        context = tuple(
            value.clone() for value in (history.embodiment, history.text, history.text_valid)
        )
        return HistoryCache(
            meta,
            tuple(caches),
            latest,
            packet,
            torch.zeros_like(latest),
            context,
            self._cache_signature(),
        )

    @torch.no_grad()
    def prune(self, cache: HistoryCache, cutoff: float | Tensor) -> HistoryCache:
        """Retain static KV and the direct window needed by the earliest live cutoff.

        A scalar, [B] clock, or [B, A] set of protected cutoffs is accepted. Include
        the next append's earliest availability if it precedes the live solves.
        Older cache objects remain usable by in-flight readers. This operation
        evicts KV; it neither rebases positions nor recomputes history.
        """
        self._validate_cache(cache)
        clock = torch.as_tensor(cutoff, dtype=torch.float32, device=cache.latest.device)
        b = len(cache.latest)
        if clock.ndim == 0:
            clock = clock.expand(b)
        elif clock.ndim == 2 and clock.shape[0] == b and clock.shape[1]:
            clock = clock.amin(1)
        if clock.shape != (b,) or not torch.isfinite(clock).all() or (clock < 0).any():
            raise ValueError("pruning requires finite nonnegative cutoffs per cache row")
        self._require_support(
            cache, clock[:, None], torch.ones(b, 1, dtype=torch.bool, device=clock.device)
        )
        lower = (clock - self.cfg.history_seconds).clamp_min(0)
        keep = cache.meta.valid & (
            (cache.meta.group == -2) | (cache.meta.available >= lower[:, None])
        )
        n = cache.meta.valid.shape[1]
        order = torch.where(keep, torch.arange(n, device=clock.device), n).sort(1).values
        order = order[:, : int(keep.sum(1).max())]
        valid = order < n
        order = order.clamp(max=n - 1)

        def gather(value):
            return clean(value.gather(1, order), valid)

        meta = TokenMeta(
            gather(cache.meta.time),
            gather(cache.meta.available),
            gather(cache.meta.packet),
            gather(cache.meta.group),
            valid,
        )
        layers = tuple(
            tuple(
                value.gather(
                    2, order[:, None, :, None].expand(-1, value.shape[1], -1, value.shape[3])
                ).masked_fill(~valid[:, None, :, None], 0)
                for value in layer
            )
            for layer in cache.layers
        )
        return HistoryCache(
            meta,
            layers,
            cache.latest,
            cache.latest_packet,
            lower,
            cache.context,
            cache.signature,
        )

    @torch.no_grad()
    def append(self, cache: HistoryCache, history: History) -> HistoryCache:
        """Append new complete packets at their unchanged episode-clock coordinates."""
        self._validate_cache(cache)
        history.validate(self.cfg)
        if history.batch_size != cache.meta.valid.shape[0]:
            raise ValueError("appended history must match the cache batch size")
        if not self._same_context(cache, history):
            raise ValueError("instruction or embodiment changed; start a new cache")
        x, meta = self.inputs.history(history, include_static=False)
        if x.shape[1] == 0 or not meta.valid.any():
            return cache
        self._require_support(cache, meta.available, meta.valid)
        # Appended packets must follow the retained prefix in availability/packet order.
        for b in range(meta.valid.shape[0]):
            new = meta.valid[b]
            if new.any():
                last, last_packet = cache.latest[b], cache.latest_packet[b]
                invalid = (meta.available[b] < last) | (
                    (meta.available[b] == last) & (meta.packet[b] <= last_packet)
                )
                if (invalid & new).any():
                    raise ValueError(
                        "append must contain only new complete packets after the cache"
                    )
        all_meta = TokenMeta.cat(cache.meta, meta)
        plan = AttentionPlan(meta, all_meta, self.cfg.history_seconds, self.cfg.attention)
        caches = []
        for block, past in zip(self.layers, cache.layers, strict=True):
            x, current = block(x, meta, plan, past)
            caches.append(
                tuple(torch.cat((old, new), 2) for old, new in zip(past, current, strict=True))
            )
        latest, packet = self._clock(meta)
        newer = latest > cache.latest
        return HistoryCache(
            all_meta,
            tuple(caches),
            torch.maximum(cache.latest, latest),
            torch.where(newer, packet, torch.maximum(cache.latest_packet, packet)),
            cache.retained_from,
            cache.context,
            cache.signature,
        )

    @torch.no_grad()
    def predict_cached(self, cache: HistoryCache, queries: Queries) -> Tensor:
        self._validate_cache(cache)
        queries.validate(self.cfg, cache.meta.valid.shape[0])
        self._require_support(cache, queries.cutoff, queries.valid.any(dim=(-1, -2)))
        x, meta = self.inputs.queries(queries)
        plan = AttentionPlan(
            meta, TokenMeta.cat(cache.meta, meta), self.cfg.history_seconds, self.cfg.attention
        )
        for block, past in zip(self.layers, cache.layers, strict=True):
            x, _ = block(x, meta, plan, past)
        return self._readout(x, queries)
