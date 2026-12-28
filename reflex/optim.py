"""CompleteP initialization and optimizer groups."""

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import yaml
from torch import nn

from .config import Config, TrainConfig
from .model import PatchMerger, Reflex


@dataclass(frozen=True)
class Recipe:
    name: str = "completedp"
    reference_width: int = 512
    reference_depth: int = 8
    reference_batch: int = 8
    reference_windows: int = 2048
    batch: int = 8
    windows: int | None = 2048
    alpha: float = 1.0
    epsilon: float = 1e-8
    optimizer_betas: tuple[float, float] | None = None
    optimizer_epsilon: float | None = None
    optimizer_weight_decay: float | None = None

    def __post_init__(self):
        if self.name not in {
            "standard",
            "completep",
            "completedp_no_duration",
            "completedp",
        }:
            raise ValueError("unknown parameterization recipe")
        for name in (
            "reference_width",
            "reference_depth",
            "reference_batch",
            "reference_windows",
            "batch",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.windows is None:
            if self.name not in {"standard", "completep"}:
                raise ValueError("open-ended recipes cannot apply a duration transformation")
        elif type(self.windows) is not int or self.windows < 1 or self.windows % self.batch:
            raise ValueError("duration must contain positive whole global batches")
        if self.reference_windows % self.reference_batch:
            raise ValueError("durations must contain whole global batches")
        if not math.isfinite(self.alpha) or not 0.5 <= self.alpha <= 1:
            raise ValueError("depth alpha must be finite and in [0.5, 1]")
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("Adam epsilon must be positive and finite")
        if self.optimizer_betas is not None and (
            len(self.optimizer_betas) != 2
            or not all(math.isfinite(beta) and 0 <= beta < 1 for beta in self.optimizer_betas)
        ):
            raise ValueError("optimizer beta overrides must contain two finite values in [0, 1)")
        if self.optimizer_epsilon is not None and (
            not math.isfinite(self.optimizer_epsilon) or self.optimizer_epsilon <= 0
        ):
            raise ValueError("optimizer epsilon override must be positive and finite")
        if self.optimizer_weight_decay is not None and (
            not math.isfinite(self.optimizer_weight_decay) or self.optimizer_weight_decay < 0
        ):
            raise ValueError("optimizer weight-decay override must be finite and nonnegative")

    @property
    def ratio(self) -> float:
        if self.name in {"standard", "completep"}:
            return 1.0
        batch = self.batch / self.reference_batch
        if self.name == "completedp_no_duration":
            return batch
        return batch / (self.windows / self.reference_windows)


def parameter_role(name: str) -> str:
    if re.fullmatch(r"layers\.\d+\.(attn\.(q|k|v|out)|mlp\.(gate_up|down))\.weight", name):
        return "block_matrix"
    if re.fullmatch(r"layers\.\d+\.(attn_norm|mlp_norm)\.weight", name):
        return "block_norm"
    if name in {"inputs.embodiment.weight", "inputs.hand.weight", "inputs.role.weight"}:
        return "embedding"
    if name == "inputs.flow.mlp.2.weight":
        return "conditioning_hidden"
    if name == "action_head.weight":
        return "readout"
    if name in {"final_norm.weight", "action_head.bias"}:
        return "output_scalar"
    if re.fullmatch(
        r"inputs\.(text_proj|physical|patch_merge|patch_position_proj|flow.mlp.0)\.weight", name
    ):
        return "input_matrix"
    if re.fullmatch(r"inputs\.(text_proj|physical|patch_merge|flow.mlp.[02])\.bias", name):
        return "input_bias"
    raise ValueError(f"unclassified trainable parameter: {name}")


def role_map(model: Reflex) -> dict[str, str]:
    # remove_duplicate=False catches unexpected aliasing instead of silently optimizing twice.
    parameters = [
        (n, p) for n, p in model.named_parameters(remove_duplicate=False) if p.requires_grad
    ]
    if len({id(p) for _, p in parameters}) != len(parameters):
        raise ValueError("aliased parameters need an explicit sharing contract")
    return {name: parameter_role(name) for name, _ in parameters}


def residual_scale(model: Reflex, recipe: Recipe) -> float:
    return (
        1.0
        if recipe.name == "standard"
        else (model.cfg.layers / recipe.reference_depth) ** -recipe.alpha
    )


@torch.no_grad()
def initialize(model: Reflex, recipe: Recipe) -> dict:
    """Controlled SP and CP initialization; only called for an explicit suite recipe.

    Fixed-fan-in inputs retain their usual variance; hidden matrices use fan-in
    scaling. The readout adds w^-1/2 to obtain total w^-1 standard deviation.
    Both controls use zero biases, unit norm gains, and nonzero readout weights.
    """
    roles = role_map(model)
    for module in model.modules():
        if isinstance(module, PatchMerger):
            seed = nn.Linear(module.in_channels, module.out_channels, device=module.weight.device)
            seed.bias.zero_()
            module.initialize_from_linear(seed)
        elif isinstance(module, nn.Linear):
            nn.init.uniform_(module.weight, -(module.in_features**-0.5), module.in_features**-0.5)
            if module.bias is not None:
                module.bias.zero_()
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight)
        elif isinstance(module, nn.RMSNorm):
            module.weight.fill_(1)
    width = model.cfg.width / recipe.reference_width
    if recipe.name != "standard":
        model.action_head.weight.mul_(width**-0.5)
    scale = residual_scale(model, recipe)
    for block in model.layers:
        block.residual_scale = scale
    return {"version": 1, "recipe": asdict(recipe), "roles": roles, "residual_scale": scale}


def multipliers(role: str, model: Reflex, recipe: Recipe) -> tuple[float, float, float]:
    """Learning rate, Adam epsilon, and decoupled weight decay multipliers."""
    decay = role not in {"block_norm", "input_bias", "output_scalar"}
    if recipe.name == "standard":
        return 1.0, 1.0, float(decay)
    w = model.cfg.width / recipe.reference_width
    depth = model.cfg.layers / recipe.reference_depth
    root = math.sqrt(recipe.ratio)
    if role == "block_matrix":
        return root * depth ** (recipe.alpha - 1) / w, depth**-recipe.alpha / w / root, w * root
    if role == "block_norm":
        return root * depth ** (recipe.alpha - 1), depth**-recipe.alpha / w / root, 0.0
    if role == "conditioning_hidden":
        return root / w, 1 / w / root, w * root
    if role == "readout":
        return root / w, 1 / root, w * root
    if role == "output_scalar":
        return root, 1 / root, 0.0
    if role in {"input_matrix", "embedding", "input_bias"}:
        return root, 1 / w / root, root if decay else 0.0
    raise ValueError(f"unknown parameter role: {role}")


def adamw(model: Reflex, training: TrainConfig, recipe: Recipe) -> torch.optim.AdamW:
    windows = None if training.updates is None else training.updates * recipe.batch
    if windows != recipe.windows:
        raise ValueError("training updates disagree with the recipe's batch/window budget")
    expected = residual_scale(model, recipe)
    if any(block.residual_scale != expected for block in model.layers):
        raise ValueError("model must be initialized with the declared recipe before optimization")
    betas = (
        recipe.optimizer_betas
        if recipe.optimizer_betas is not None
        else tuple(1 - (1 - beta) * recipe.ratio for beta in training.betas)
    )
    if not all(0 <= beta < 1 for beta in betas):
        raise ValueError("Complete(d)P maps Adam betas outside [0, 1); change the experiment")
    roles = role_map(model)
    by_role = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            by_role.setdefault(roles[name], []).append(parameter)
    groups = []
    for role, parameters in sorted(by_role.items()):
        lr, eps, decay = multipliers(role, model, recipe)
        epsilon = recipe.epsilon if recipe.optimizer_epsilon is None else recipe.optimizer_epsilon
        weight_decay = (
            training.weight_decay
            if recipe.optimizer_weight_decay is None
            else recipe.optimizer_weight_decay
        )
        groups.append(
            {
                "params": parameters,
                "role": role,
                "lr": training.learning_rate * lr,
                "eps": epsilon * eps,
                "weight_decay": weight_decay * decay,
            }
        )
    return torch.optim.AdamW(
        groups,
        betas=betas,
        fused=training.fused_adamw and next(model.parameters()).is_cuda,
    )


@dataclass(frozen=True)
class Experiment:
    config: Config
    recipe: Recipe

    def __post_init__(self):
        windows = (
            None
            if self.config.training.updates is None
            else self.config.training.updates * self.recipe.batch
        )
        if windows != self.recipe.windows:
            raise ValueError("experiment's updates, batch and duration disagree")

    @property
    def seed(self) -> int:
        return self.config.training.seed

    @classmethod
    def load(cls, path: str | Path):
        path = Path(path)
        values = (
            json.loads(path.read_text())
            if path.suffix == ".json"
            else yaml.safe_load(path.read_text())
        )
        if not isinstance(values, dict) or set(values) != {"config", "recipe"}:
            raise ValueError("experiment requires exactly config and recipe")
        return cls(Config.from_dict(values["config"]), Recipe(**values["recipe"]))


def initialize_model(experiment: Experiment):
    """The same seeded policy and parameterization for fixed and elastic execution."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(experiment.seed)
        model = Reflex(experiment.config.model)
        parameterization = initialize(model, experiment.recipe)
    return model, parameterization
