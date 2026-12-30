"""Offline SVS event decoding from one complete 1 Hz video score sequence."""

import math

import numpy as np


def _decode_span(scores, smooth):
    """Smooth and rank proposals within one uninterrupted scorable span."""
    # Match the original input precision and replicated endpoint convention.
    x = scores.astype(np.float32).astype(np.float64)
    curve = x
    if smooth:
        curve = np.convolve(np.pad(x, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    padded = np.pad(curve, 1, constant_values=-1)
    peaks = np.flatnonzero((curve > padded[:-2]) & (curve >= padded[2:]))
    heights = curve[peaks]
    cutoff = 0.70 * heights[:, None]
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(curve, 64, constant_values=-1), 129
    )[peaks]

    def extent(flank):
        below = flank < cutoff
        return np.where(below.any(axis=1), below.argmax(axis=1), 64)

    start = peaks - extent(windows[:, 63::-1])
    end = peaks + 1 + extent(windows[:, 65:])
    # Store the peak heights at the same precision as the original proposals.
    confidence = heights.astype(np.float32).astype(np.float64)

    # Greedy Gaussian Soft-NMS. Ties favor the earlier peak. Only scores change.
    limit = min(len(peaks), math.ceil(len(scores) / 20))
    selected = np.empty((limit, 3), dtype=np.float64)
    for row in selected:
        i = confidence.argmax()
        row[:] = start[i], end[i], confidence[i]
        confidence[i] = -1
        overlap = (start < end[i]) & (end > start[i]) & (confidence > 0)
        for j in np.flatnonzero(overlap):
            shared = min(end[i], end[j]) - max(start[i], start[j])
            union = max(end[i], end[j]) - min(start[i], start[j])
            iou = shared / union
            confidence[j] *= math.exp(-iou * iou / 0.5)
    return selected


def decode_events(scores, scorable=None, *, smooth=True):
    """Return ranked [start, end, confidence] rows for one video.

    Concatenate 1 Hz probabilities across windows before calling. Times are
    seconds with exclusive ends. A false entry in the optional boolean mask
    splits spans and excludes that second. Apply any validation-calibrated
    alarm threshold separately to column 2. The 70% rule defines boundaries.
    Set smooth=False to ablate smoothing while retaining peak detection,
    the same relative boundary rule and Soft-NMS.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1:
        raise ValueError("scores must be a one-dimensional probability sequence")
    valid = np.ones(len(scores), dtype=bool) if scorable is None else np.asarray(scorable)
    if valid.shape != scores.shape or valid.dtype != np.bool_:
        raise ValueError("scorable must be a boolean mask with the same shape as scores")
    if not np.all((scores[valid] >= 0) & (scores[valid] <= 1)):
        raise ValueError("scorable probabilities must be finite and in [0, 1]")

    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    proposals = []
    for start, end in edges.reshape(-1, 2):
        span = _decode_span(scores[start:end], smooth)
        span[:, :2] += start
        proposals.append(span)
    if not proposals:
        return np.empty((0, 3), dtype=np.float64)
    events = np.concatenate(proposals)
    return events[np.argsort(-events[:, 2], kind="stable")]
