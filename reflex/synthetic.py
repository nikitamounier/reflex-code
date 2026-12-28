"""Small deterministic tensor fixtures. No dataset loading or physical simulation."""

import torch

from .batch import Events, History, PolicyBatch
from .config import ModelConfig


def synthetic_batch(cfg: ModelConfig, *, seed: int = 0, batch_size: int = 1) -> PolicyBatch:
    """Two query snapshots, two wrists, and measured states, with reproducible random features.

    This deliberately tiny sequence exercises the interfaces, not H100 memory at
    full sensor rates, geometric correctness, or learnability of real trajectories.
    """
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    rng = torch.Generator().manual_seed(seed)
    b = batch_size

    def randn(*shape):
        return torch.randn(*shape, generator=rng)

    def events(steps):
        packet = torch.tensor(steps).repeat_interleave(2)[None].expand(b, -1)
        time = packet.float() / 20
        return Events(time, time.clone(), packet, torch.ones_like(packet, dtype=torch.bool))

    image_events, state_events = events([0, 2, 4]), events([0, 1, 2, 3, 4, 5])
    f, s = image_events.time.shape[1], state_events.time.shape[1]
    states = randn(b, s, 15)
    states[..., 10:] = 0  # UMI has no measured robot joint coordinates.
    text_length = min(4, cfg.max_text_tokens)
    history = History(
        text=randn(b, text_length, cfg.text_dim),
        text_valid=torch.ones(b, text_length, dtype=torch.bool),
        embodiment=torch.zeros(b, dtype=torch.long),
        images=randn(b, f, cfg.image_dim, cfg.patch_grid, cfg.patch_grid),
        image_hand=torch.arange(2).repeat(f // 2)[None].expand(b, -1),
        image_events=image_events,
        states=states,
        state_hand=torch.arange(2).repeat(s // 2)[None].expand(b, -1),
        state_events=state_events,
    )
    cutoff = torch.tensor([0.1, 0.2])[None].expand(b, -1)
    target_time = cutoff[..., None, None] + (
        torch.arange(1, cfg.horizon + 1).float()[None, None, :, None] / 20
    )
    target_time = target_time.expand(b, 2, cfg.horizon, 2)
    return PolicyBatch(
        history,
        randn(b, 2, cfg.horizon, 2, 10),
        target_time,
        cutoff,
        torch.ones_like(target_time, dtype=torch.bool),
    )
