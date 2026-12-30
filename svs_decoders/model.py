"""Decoder factory, ablations and conversion of native outputs to 1 Hz scores."""

import torch

from .attention import PoolerTemporalClassifier
from .gated import GatedDetector

HEADS = ("local", "gate", "rope", "tcn", "af")
CONTROLS = ("mean0", "flats", "uniform", "point6", "local6", "rotary0", "plain6", "center", "diag")


def build_decoder(name: str, seconds: int = 64):
    """Construct a fresh head. Use the same name and window length when reloading."""
    name = name.lower()
    if name not in HEADS + CONTROLS:
        raise ValueError(f"unknown decoder {name!r}")
    if seconds not in (32, 64):
        raise ValueError("expected a 32 or 64 second window")
    steps = seconds // 2
    gated = {"uniform": "gate", "center": "tcn", "diag": "af"}.get(name, name)
    if gated in ("gate", "tcn", "af"):
        model = GatedDetector(gated, steps)
        model.equal_weights = name == "uniform"
        if name == "center":
            for block in model.body:
                block.center_only = True
        if name == "diag":
            for block in model.blocks:
                block.diagonal_only = True
        return model

    pool = "attentive_local"
    if name == "mean0":
        pool = "mean"
    elif name in ("rope", "rotary0", "plain6"):
        pool = "attentive"
    temporal = name in ("rope", "point6", "local6", "plain6")
    model = PoolerTemporalClassifier(
        embed_dim=1024, tubelet_count=steps, pooling=pool, pooler_heads=16,
        predictor_dim=384, predictor_depth=6 if temporal else 0,
        predictor_heads=8, predictor_mlp_ratio=4.0, dropout=0.1, num_classes=2,
    )
    if name == "point6":
        model.trunk.current_only = True
    elif name == "plain6":
        model.pooler.xattn.use_rotation = False
    elif name == "flats":
        model.pooler.equal_weights = True
    return model


def per_second_scores(output, *, archive_rounding=True):
    """Convert native forward outputs to [batch, seconds] probabilities for evaluation.

    Pass archive_rounding=False if differentiating through softmax probabilities.
    For training, call decoder_loss on the native outputs.
    """
    if isinstance(output, torch.Tensor):
        # Local / RoPE have two classes per step. Match the original logit export.
        logits = output.double().round(decimals=5) if archive_rounding else output
        return logits.softmax(dim=-1)[..., 1].repeat_interleave(2, dim=1)

    # Gate / TCN / AF already emit one binary logit per position at each scale.
    levels = [
        logits.sigmoid().repeat_interleave(1 << level, dim=1)
        for level, (logits, _) in enumerate(output)
    ]
    return torch.stack(levels).amax(dim=0)
