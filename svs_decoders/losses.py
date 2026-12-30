"""Focal objectives for the attention and gated decoders.

Training windows have binary, fully scorable 1 Hz labels. AF uses distances to
the original event boundaries, even when an event extends beyond the window.
"""

import torch
from torch.nn import functional as F


def _paired_labels(labels):
    if labels.shape[-1] % 2 or not ((labels == 0) | (labels == 1)).all():
        raise ValueError("expected binary labels and an even number of seconds")
    return labels.long().unflatten(-1, (-1, 2)).amax(-1)


def attention_weights(plan_labels):
    """Compute once over all sampled training windows, including repeated examples."""
    y = _paired_labels(plan_labels)
    counts = torch.bincount(y.flatten(), minlength=2).float()
    if (counts == 0).any():
        raise ValueError("the sampled training plan must contain both classes")
    return (counts.max() / counts).sqrt()


def _attention_loss(logits, labels, weights):
    targets = _paired_labels(labels).flatten()
    logits = logits.flatten(0, 1)
    logp = logits.log_softmax(1).gather(1, targets[:, None]).squeeze(1)
    loss = -((1 - logp.exp()) ** 2) * logp
    if weights is not None:
        loss = loss * weights.to(logits)[targets]
    return loss.mean()


def _level_targets(labels, distances, level):
    stride = 1 << level
    labels = labels[:, ::stride]
    distances = distances[:, ::stride]
    length = distances.sum(-1)
    low, high = ((0, 8), (8, 20), (20, float("inf")))[level]
    positive = (labels > 0) & (length >= low) & (length < high)
    # A positive belonging to a different level must not become a negative.
    return positive, (labels == 0) | positive, distances


def decoder_loss(output, labels, *, weights=None, distances=None):
    """Dispatch on the native model output. Labels have shape [B, seconds].

    Local/RoPE use attention_weights(plan_labels). Omitting weights gives the
    unweighted control. AF requires [B, seconds, 2] distances, zero on background.
    """
    if isinstance(output, torch.Tensor):
        return _attention_loss(output, labels, weights)

    total = 0.0
    for level, (logits, bounds) in enumerate(output):
        if bounds is not None:
            if distances is None or distances.shape != (*labels.shape, 2):
                raise ValueError("AF requires left and right distances per second")
            positive, valid, target = _level_targets(labels, distances, level)
        else:
            positive, valid = labels > 0, labels >= 0
        bce = F.binary_cross_entropy_with_logits(logits, positive.float(), reduction="none")
        focal = (1 - torch.exp(-bce)) ** 2
        total = total + (bce * focal * (1.0 + 4.0 * positive) * valid).sum() / valid.sum().clamp(min=1)
        if bounds is not None:
            intersection = torch.minimum(bounds, target).sum(-1)
            union = torch.maximum(bounds, target).sum(-1)
            error = 1 - intersection / union.clamp(min=1e-5)
            total = total + 0.05 * (error * positive).sum() / positive.sum().clamp(min=1)
    return total / len(output)
