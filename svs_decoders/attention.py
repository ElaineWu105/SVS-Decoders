"""Attention pooling and the Local and RoPE classifiers.

Adapted from SurgMotion probing modules. Changes include a standalone interface,
paired rotary channels, shape checks and per-model ablation flags. See NOTICE.md.
The MLP and rotation are adapted from Meta code under the MIT license.
Copyright (c) Meta Platforms, Inc. and affiliates. See licenses/MIT-Meta.txt.
"""

from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def rotate_queries_or_keys(x, pos):
    """Rotate adjacent channel pairs by one shared angle per pair."""
    width = x.shape[-1]
    if width % 2:
        raise ValueError("The RoPE head dimension must be even")
    omega = torch.arange(width // 2, dtype=x.dtype, device=x.device)
    omega /= width / 2.0
    omega = 1.0 / 10000**omega
    angles = torch.einsum("..., f -> ... f", pos, omega)
    sine = angles.sin().repeat_interleave(2, dim=-1)
    cosine = angles.cos().repeat_interleave(2, dim=-1)
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    perpendicular = torch.stack((-x2, x1), dim=-1).flatten(-2)
    return x * cosine + perpendicular * sine


class RoPECrossAttention(nn.Module):
    """Cross-attention with temporal RoPE on queries and keys.

    Queries sit at tubelet positions [0..T); each key token carries the position
    of its tubelet. The decoder rotates adjacent channels in pairs.
    A block-causal mask keeps query t from seeing tubelets > t.
    """

    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.use_rotation = True
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(
        self,
        queries: torch.Tensor,  # [B, T, D] at positions 0..T-1
        tokens: torch.Tensor,  # [B, T, R, D]
    ) -> torch.Tensor:
        batch, tubelets, regions, dim = tokens.shape
        head_dim = dim // self.num_heads

        q = self.q(queries).view(batch, tubelets, self.num_heads, head_dim)
        q = q.permute(0, 2, 1, 3)  # [B, H, T, d]
        kv = self.kv(tokens.reshape(batch, tubelets * regions, dim))
        kv = kv.view(batch, tubelets * regions, 2, self.num_heads, head_dim)
        k, v = kv.permute(2, 0, 3, 1, 4)  # each [B, H, T*R, d]

        q_pos = torch.arange(tubelets, device=tokens.device, dtype=q.dtype)
        k_pos = q_pos.repeat_interleave(regions)
        if self.use_rotation:
            q = rotate_queries_or_keys(q, q_pos.view(1, 1, -1))
            k = rotate_queries_or_keys(k, k_pos.view(1, 1, -1))

        causal = k_pos.view(1, -1) <= q_pos.view(-1, 1)  # [T, T*R], True = attend
        out = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=causal)
        out = out.transpose(1, 2).reshape(batch, tubelets, dim)
        return self.proj(out)


class LocalAttentivePooler(nn.Module):
    """Per-tubelet isolated attentive pooling (no cross-time information):
    a shared learnable query attends over each tubelet's own region tokens.
    With predictor_depth=0 this yields a pure clip-probe baseline."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.query_tokens = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.query_tokens, std=init_std)
        self.token_norm = nn.LayerNorm(embed_dim)
        self.equal_weights = False
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.mlp_norm = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, hidden_features=int(embed_dim * mlp_ratio))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, tubelets, regions, dim = tokens.shape
        kv = self.token_norm(tokens.reshape(batch * tubelets, regions, dim))
        queries = self.query_tokens.expand(batch * tubelets, 1, dim)
        # Equal keys force a uniform softmax while preserving the value projection.
        keys = torch.zeros_like(kv) if self.equal_weights else kv
        attended, _ = self.attn(queries, keys, kv, need_weights=False)
        out = queries + attended
        out = out + self.mlp(self.mlp_norm(out))
        return out.reshape(batch, tubelets, dim)


class TemporalAttentivePooler(nn.Module):
    """Attentive-classifier style readout: one shared learnable query broadcast
    to every tubelet position, RoPE-aligned cross-attention over the window's
    region tokens (block-causal), followed by an MLP residual block."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.query_tokens = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.query_tokens, std=init_std)
        self.token_norm = nn.LayerNorm(embed_dim)
        self.xattn = RoPECrossAttention(embed_dim, num_heads=num_heads)
        self.mlp_norm = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, hidden_features=int(embed_dim * mlp_ratio))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, tubelets, _, dim = tokens.shape
        queries = self.query_tokens.expand(batch, tubelets, dim)
        queries = queries + self.xattn(queries, self.token_norm(tokens))
        queries = queries + self.mlp(self.mlp_norm(queries))
        return queries


class FullTokenTemporalPredictorClassifier(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        tubelet_count: int,
        predictor_dim: int,
        predictor_depth: int,
        predictor_heads: int,
        predictor_mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        if predictor_dim % predictor_heads != 0:
            raise ValueError("predictor_dim must be divisible by predictor_heads")
        self.current_only = False
        self.tubelet_count = tubelet_count
        self.num_classes = num_classes
        self.input_norm = nn.LayerNorm(embed_dim)
        self.predictor_embed = nn.Linear(embed_dim, predictor_dim)
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, tubelet_count, predictor_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=predictor_dim,
            nhead=predictor_heads,
            dim_feedforward=int(predictor_dim * predictor_mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=predictor_depth,
            enable_nested_tensor=False,
        )
        # Kept for state_dict compatibility. The classification run uses predict_next=False.
        self.predictor_norm = nn.LayerNorm(predictor_dim)
        self.predictor_proj = nn.Linear(predictor_dim, embed_dim)
        self.classifier_norm = nn.LayerNorm(predictor_dim)
        self.classifier = nn.Linear(predictor_dim, num_classes)
        self._attn_mask_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

    def _pool_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size, num_tokens, embed_dim = tokens.shape
        if num_tokens == self.tubelet_count:
            return tokens
        if num_tokens % self.tubelet_count != 0:
            raise ValueError(
                f"cannot split {num_tokens} encoder tokens into {self.tubelet_count} tubelets"
            )
        spatial_tokens = num_tokens // self.tubelet_count
        token_grid = tokens.view(batch_size, self.tubelet_count, spatial_tokens, embed_dim)
        return token_grid.mean(dim=2)

    def _causal_attention_mask(self, tubelet_count: int, device: torch.device) -> torch.Tensor:
        # TransformerEncoder masks True entries, opposite to SDPA in the pooler.
        if self.current_only:
            return ~torch.eye(tubelet_count, dtype=torch.bool, device=device)
        cache_key = (tubelet_count, device)
        if cache_key not in self._attn_mask_cache:
            t = torch.arange(tubelet_count, device=device)
            self._attn_mask_cache[cache_key] = t.unsqueeze(0) > t.unsqueeze(1)
        return self._attn_mask_cache[cache_key]

    def forward(self, tokens: torch.Tensor, predict_next: bool = False):
        pooled = self._pool_tokens(tokens)
        _, tubelet_count, _ = pooled.shape
        hidden = self.predictor_embed(self.input_norm(pooled))
        hidden = hidden + self.temporal_pos_embed[:, :tubelet_count, :]
        attn_mask = self._causal_attention_mask(tubelet_count, device=hidden.device)
        hidden = self.transformer(hidden, mask=attn_mask)

        logits = self.classifier(self.classifier_norm(hidden))
        if not predict_next:
            return logits

        next_predictions = self.predictor_proj(self.predictor_norm(hidden[:, :-1]))
        next_targets = pooled[:, 1:].detach()
        return logits, next_predictions, next_targets


class PoolerTemporalClassifier(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        tubelet_count: int,
        pooling: str,
        pooler_heads: int,
        predictor_dim: int,
        predictor_depth: int,
        predictor_heads: int,
        predictor_mlp_ratio: float,
        dropout: float,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.tubelet_count = tubelet_count
        self.pooling = pooling
        if pooling == "attentive":
            self.pooler = TemporalAttentivePooler(embed_dim, num_heads=pooler_heads)
        elif pooling == "attentive_local":
            self.pooler = LocalAttentivePooler(embed_dim, num_heads=pooler_heads)
        elif pooling == "mean":
            self.pooler = None
        else:
            raise ValueError(f"unknown pooling mode {pooling!r}")
        if predictor_depth > 0:
            self.trunk = FullTokenTemporalPredictorClassifier(
                embed_dim=embed_dim,
                tubelet_count=tubelet_count,
                predictor_dim=predictor_dim,
                predictor_depth=predictor_depth,
                predictor_heads=predictor_heads,
                predictor_mlp_ratio=predictor_mlp_ratio,
                dropout=dropout,
                num_classes=num_classes,
            )
        else:  # pure probe: per-tubelet linear head, no temporal trunk
            self.trunk = None
            self.probe_norm = nn.LayerNorm(embed_dim)
            self.probe_head = nn.Linear(embed_dim, num_classes)
        self.num_classes = num_classes

    def forward(self, region_tokens: torch.Tensor, predict_next: bool = False):
        if region_tokens.ndim != 4 or region_tokens.shape[1] != self.tubelet_count:
            raise ValueError(f"expected [batch, {self.tubelet_count}, regions, channels]")
        if self.pooler is not None:
            pooled = self.pooler(region_tokens)
        else:
            pooled = region_tokens.mean(dim=2)
        if self.trunk is None:
            logits = self.probe_head(self.probe_norm(pooled))
            if not predict_next:
                return logits
            zero = torch.zeros(1, device=logits.device)
            return logits, zero, zero
        if not predict_next:
            return self.trunk(pooled)
        logits, next_predictions, _ = self.trunk(pooled, predict_next=True)
        # Predict the frozen region-mean embedding, not the pooler's moving output.
        next_targets = region_tokens.mean(dim=2)[:, 1:].detach().float()
        return logits, next_predictions, next_targets
