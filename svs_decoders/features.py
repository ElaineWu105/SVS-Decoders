"""Spatial cache transformation adapted from SurgMotion. See NOTICE.md."""

import math

import torch
from torch.nn import functional as F


def spatial_pool(tokens: torch.Tensor, grid: int = 4) -> torch.Tensor:
    """[B, T, S*S, D] to [B, T, grid*grid, D]. Pool each time step separately."""
    if tokens.ndim != 4 or not tokens.is_floating_point():
        raise ValueError("expected floating point [batch, steps, patches, channels]")
    batch, steps, count, channels = tokens.shape
    side = math.isqrt(count)
    if side**2 != count or not 1 <= grid <= side:
        raise ValueError("expected a square patch grid and 1 <= grid <= input side")
    x = tokens.reshape(batch * steps, side, side, channels).permute(0, 3, 1, 2)
    x = F.adaptive_avg_pool2d(x.float(), (grid, grid))
    return x.permute(0, 2, 3, 1).reshape(batch, steps, grid**2, channels).to(tokens.dtype)
