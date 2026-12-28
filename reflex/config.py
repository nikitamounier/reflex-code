"""Small, explicit configurations. Unknown YAML keys are errors."""

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class AttentionConfig:
    """Backend and compatible sparse-mask/kernel tiles, serialized with the model."""

    backend: str = "sdpa"
    block_size: tuple[int, int] = (128, 128)
    query_tile: int = 64
    key_tile: int = 64
    extra_kernel_options: tuple[tuple[str, int | bool], ...] = ()
    max_dense_elements: int = 64 * 1024**2

    def __post_init__(self):
        object.__setattr__(self, "block_size", tuple(self.block_size))
        if len(self.block_size) != 2:
            raise ValueError("attention block_size needs query and key dimensions")
        if self.backend not in {"sdpa", "flex"}:
            raise ValueError("unknown attention backend")
        for value in (*self.block_size, self.query_tile, self.key_tile):
            if type(value) is not int or value < 16 or value & (value - 1):
                raise ValueError("attention tiles must be powers of two, at least 16")
        tiles = zip(self.block_size, (self.query_tile, self.key_tile), strict=True)
        if any(b % t for b, t in tiles):
            raise ValueError("mask blocks must be divisible by their kernel tiles")
        if type(self.max_dense_elements) is not int or self.max_dense_elements < 1:
            raise ValueError("max_dense_elements must be a positive integer")
        options = self.extra_kernel_options
        options = tuple(
            tuple(item) for item in (options.items() if isinstance(options, dict) else options)
        )
        for name, value in options:
            if not isinstance(name, str) or not name or type(value) not in (int, bool):
                raise ValueError("extra kernel options must map names to integer/bool values")
            if name in {"BLOCK_M", "BLOCK_N"}:
                raise ValueError("use query_tile/key_tile for forward kernel tiles")
            if name.startswith(("BLOCK_M", "BLOCK_N")):
                block = self.block_size[0 if name.startswith("BLOCK_M") else 1]
                if type(value) is not int or value < 16 or value & (value - 1) or block % value:
                    raise ValueError("extra kernel tiles must divide their mask blocks")
        if len(dict(options)) != len(options):
            raise ValueError("duplicate extra kernel option")
        object.__setattr__(self, "extra_kernel_options", tuple(sorted(options)))

    @property
    def kernel_options(self) -> dict[str, int | bool]:
        return {
            "BLOCK_M": self.query_tile,
            "BLOCK_N": self.key_tile,
            **dict(self.extra_kernel_options),
        }


@dataclass(frozen=True)
class ModelConfig:
    width: int = 768
    layers: int = 16
    query_heads: int = 12
    kv_heads: int = 4
    ffn_width: int = 2048
    image_dim: int = 768
    text_dim: int = 768
    patch_grid: int = 16
    max_text_tokens: int = 64
    embodiments: int = 1
    horizon: int = 20
    norm_eps: float = 1e-6
    rope_min_period: float = 0.1
    rope_max_period: float = 32.0
    flow_features: int = 256
    flow_min_cycles: float = 0.25
    flow_max_cycles: float = 64.0
    history_seconds: float = 4.0
    attention: AttentionConfig | str = field(default_factory=AttentionConfig)
    activation_checkpointing: str = "none"  # none, mlp, or full; legacy bools are decoded below

    def __post_init__(self):
        attention = self.attention
        if isinstance(attention, str):
            attention = AttentionConfig(backend=attention)
        elif isinstance(attention, dict):
            attention = AttentionConfig(**attention)
        if not isinstance(attention, AttentionConfig):
            raise ValueError("attention must be a backend name or AttentionConfig")
        object.__setattr__(self, "attention", attention)
        if type(self.activation_checkpointing) is bool:
            object.__setattr__(
                self,
                "activation_checkpointing",
                "full" if self.activation_checkpointing else "none",
            )
        if self.activation_checkpointing not in {"none", "mlp", "full"}:
            raise ValueError("activation_checkpointing must be none, mlp, or full")
        for name in (
            "norm_eps",
            "rope_min_period",
            "rope_max_period",
            "flow_min_cycles",
            "flow_max_cycles",
            "history_seconds",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        for name in (
            "width",
            "layers",
            "query_heads",
            "kv_heads",
            "ffn_width",
            "image_dim",
            "text_dim",
            "patch_grid",
            "max_text_tokens",
            "embodiments",
            "horizon",
            "flow_features",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.width % self.query_heads or self.query_heads % self.kv_heads:
            raise ValueError("width must divide into query heads; query heads into KV groups")
        if self.head_dim % 2 or self.patch_grid % 2 or self.flow_features % 2:
            raise ValueError("head dimension, patch grid, and flow feature width must be even")
        if not 0 < self.rope_min_period < self.rope_max_period:
            raise ValueError("RoPE periods must satisfy 0 < min < max")
        if not 0 < self.flow_min_cycles < self.flow_max_cycles:
            raise ValueError("flow frequencies must satisfy 0 < min < max")
        if self.history_seconds <= 0:
            raise ValueError("history window must be positive")
        if self.norm_eps <= 0:
            raise ValueError("norm epsilon must be positive")

    @property
    def head_dim(self) -> int:
        return self.width // self.query_heads

    @property
    def context_seconds(self) -> float:
        """Maximum preceding raw history needed to reconstruct selected outputs exactly."""
        return self.layers * self.history_seconds


@dataclass(frozen=True)
class FlowConfig:
    max_prefix: int = 6
    prefix_decay: float = 2.0

    def __post_init__(self):
        if (
            type(self.max_prefix) is not int
            or self.max_prefix < 0
            or not math.isfinite(self.prefix_decay)
            or self.prefix_decay <= 0
        ):
            raise ValueError("prefix maximum must be nonnegative and decay positive")


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 3e-4
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.05
    grad_clip: float | None = 1.0
    updates: int | None = 10000
    warmup: int = 500
    final_lr_fraction: float = 0.1
    accumulation: int = 32
    precision: str = "bf16"
    seed: int = 0
    compile_blocks: bool = False
    fused_adamw: bool = False

    def __post_init__(self):
        object.__setattr__(self, "betas", tuple(self.betas))
        for name in ("compile_blocks", "fused_adamw"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a bool")
        for name in ("learning_rate", "weight_decay", "final_lr_fraction"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        for name in ("warmup", "accumulation", "seed"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.updates is None:
            if self.final_lr_fraction != 1:
                raise ValueError("open-ended training requires a flat learning rate after warmup")
        elif type(self.updates) is not int or self.updates <= self.warmup:
            raise ValueError("updates must exceed warmup, or be null for open-ended training")
        if self.grad_clip is not None and (
            not math.isfinite(self.grad_clip) or self.grad_clip <= 0
        ):
            raise ValueError("grad_clip must be positive and finite, or null to disable clipping")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("invalid optimizer settings")
        if len(self.betas) != 2 or not all(0 <= b < 1 for b in self.betas):
            raise ValueError("AdamW requires two betas in [0, 1)")
        if self.accumulation <= 0:
            raise ValueError("invalid update, warmup, or accumulation count")
        if not 0 <= self.final_lr_fraction <= 1 or self.precision not in {"fp32", "bf16"}:
            raise ValueError("invalid learning-rate fraction or precision")


@dataclass(frozen=True)
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    training: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self):
        if self.flow.max_prefix >= self.model.horizon:
            raise ValueError("RTC maximum prefix must leave at least one horizon slot")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "Config":
        if not isinstance(values, dict) or set(values) - {"model", "flow", "training"}:
            raise ValueError("expected only model, flow, and training configuration sections")
        parts = {}
        for name, kind in (("model", ModelConfig), ("flow", FlowConfig), ("training", TrainConfig)):
            section = values.get(name, {})
            if name == "model" and isinstance(section, dict) and "epoch_seconds" in section:
                # Archived weights retain the same architecture. The former clock
                # limit is not a model parameter or an inference position bound.
                section = dict(section)
                epoch = section.pop("epoch_seconds")
                if type(epoch) not in (int, float) or not math.isfinite(epoch) or epoch <= 0:
                    raise ValueError("legacy epoch_seconds must be positive and finite")
            if not isinstance(section, dict) or set(section) - {f.name for f in fields(kind)}:
                raise ValueError(f"unknown keys or invalid mapping in {name}")
            parts[name] = kind(**section)
        return cls(**parts)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        with Path(path).open() as handle:
            values = json.load(handle) if Path(path).suffix == ".json" else yaml.safe_load(handle)
            return cls.from_dict(values)
