"""Shared spatial gate, temporal convolutions and the anchor-free pyramid."""

import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 128


class ConvBlock(nn.Module):
    """Pre-norm residual block with symmetric padding in time."""

    def __init__(self, dilation: int):
        super().__init__()
        self.ln = nn.LayerNorm(WIDTH)
        self.conv = nn.Conv1d(WIDTH, WIDTH, 3, padding=dilation, dilation=dilation)
        self.out = nn.Sequential(nn.GELU(), nn.Dropout(0.15), nn.Linear(WIDTH, WIDTH))
        self.center_only = False

    def forward(self, x):
        z = self.ln(x).transpose(1, 2)
        if self.center_only:
            # Restrict the convolution to the central tap, including after loading weights.
            z = F.conv1d(z, self.conv.weight[:, :, 1:2], self.conv.bias)
        else:
            z = self.conv(z)
        return x + self.out(z.transpose(1, 2))


class NeighborhoodBlock(nn.Module):
    """One AF level. The mask restricts attention to +/- 5 steps at this level."""

    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(WIDTH)
        self.block = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.post = ConvBlock(1)
        step = torch.arange(32)
        self.register_buffer("mask", (step[:, None] - step[None, :]).abs() > 5)
        self.diagonal_only = False

    def forward(self, x):
        n = x.shape[1]
        mask = self.mask[:n, :n]
        if self.diagonal_only:
            mask = ~torch.eye(n, device=x.device, dtype=torch.bool)
        z = self.ln(x)
        attended, _ = self.block(z, z, z, attn_mask=mask, need_weights=False)
        return self.post(x + attended)


class GatedDetector(nn.Module):
    """Emit one or three (binary logits, optional boundary distances) pairs."""

    def __init__(self, head: str, steps: int):
        super().__init__()
        self.head = head
        self.steps = steps
        self.equal_weights = False
        self.pre = nn.Sequential(
            nn.LayerNorm(1024, elementwise_affine=False),
            nn.Linear(1024, WIDTH),
            nn.GELU(),
        )
        self.gate = nn.Linear(WIDTH, 1)
        self.dropout = nn.Dropout(0.2)
        if head == "af":
            self.blocks = nn.ModuleList(NeighborhoodBlock() for _ in range(3))
            self.out = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 6))
        elif head in ("gate", "tcn"):
            dilations = (1, 2, 4, 8) if head == "tcn" else ()
            self.body = nn.Sequential(*(ConvBlock(d) for d in dilations))
            self.out = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2))
        else:
            raise ValueError(f"unknown gated head {head!r}")

    def spatial_readout(self, x):
        """Return [B,T,128] features and [B,T,R,1] region weights before dropout."""
        z = self.pre(x)
        logits = self.gate(z)
        if self.equal_weights:
            logits = logits * 0.0
        weights = logits.softmax(dim=2)
        return (z * weights).sum(dim=2), weights

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.steps or x.shape[-1] != 1024:
            raise ValueError(f"expected [batch, {self.steps}, regions, 1024]")
        pooled, _ = self.spatial_readout(x)
        x = self.dropout(pooled)
        if self.head != "af":
            # The two outputs are consecutive seconds with independent sigmoid scores.
            logits = self.out(self.body(x)).flatten(1).float() - 2
            return [(logits, None)]

        levels = []
        for level, block in enumerate(self.blocks):
            if level:
                x = F.avg_pool1d(x.transpose(1, 2), 2).transpose(1, 2)
            x = block(x)
            # Two triples per step, each containing a logit and two distances in seconds.
            pred = self.out(x).reshape(len(x), -1, 3).float()
            distances = F.softplus(pred[..., 1:]) * (4 << level)
            levels.append((pred[..., 0] - 2, distances))
        return levels
