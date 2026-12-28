"""Separate physical seconds, text order, patch coordinates, and flow time."""

import math

import torch
from torch import Tensor, nn


def text_position(order: Tensor, width: int) -> Tensor:
    frequencies = torch.exp(
        -math.log(10000.0) * torch.arange(0, width, 2, device=order.device).float() / width
    )
    phase = order.float()[..., None] * frequencies
    return torch.stack((phase.sin(), phase.cos()), -1).flatten(-2)


def patch_coordinates(grid: int) -> Tensor:
    """Row-major merged-cell centers: xy plus sin/cos at 1 and 2 cycles across the grid."""
    centers = (torch.arange(grid).float() + 0.5) / grid
    y, x = torch.meshgrid(centers, centers, indexing="ij")
    xy = torch.stack((x, y), -1).reshape(-1, 2)
    phase = 2 * math.pi * xy[..., None] * torch.tensor([1.0, 2.0])
    return torch.cat((2 * xy - 1, phase.sin().flatten(1), phase.cos().flatten(1)), -1)


class FlowEmbedding(nn.Module):
    def __init__(self, features: int, width: int, min_cycles: float, max_cycles: float):
        super().__init__()
        cycles = torch.logspace(math.log10(min_cycles), math.log10(max_cycles), features // 2)
        self.register_buffer("omega", 2 * math.pi * cycles)
        self.mlp = nn.Sequential(nn.Linear(features, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, time: Tensor) -> Tensor:
        phase = time.float()[..., None] * self.omega.float()
        return self.mlp(torch.cat((phase.sin(), phase.cos()), -1))


class PhysicalTimeRoPE(nn.Module):
    """Full-head Q/K rotations with log-spaced physical periods, no value rotation."""

    def __init__(self, head_dim: int, min_period: float, max_period: float):
        super().__init__()
        periods = torch.logspace(math.log10(min_period), math.log10(max_period), head_dim // 2)
        self.register_buffer("omega", 2 * math.pi / periods)

    def forward(self, x: Tensor, time: Tensor) -> Tensor:
        # x [B, heads, N, head_dim], time [B, N]. Compute phases/rotation in FP32.
        phase = time.float()[:, None, :, None] * self.omega.float()
        # Slice before casting: together these allocate one FP32 head, not two.
        even, odd = x[..., 0::2].float(), x[..., 1::2].float()
        sin, cos = phase.sin(), phase.cos()
        rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1)
        return rotated.flatten(-2).to(x.dtype)
