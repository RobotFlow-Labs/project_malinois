"""Motion-token extraction utilities.

Token format (8D):
[x, y, vx, vy, ax, ay, s, sigma]
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MotionSpec:
    window: int = 12
    smoothness_window: int = 5


def _centers_and_scale(boxes_xywh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = boxes_xywh[:, 0]
    y = boxes_xywh[:, 1]
    w = boxes_xywh[:, 2]
    h = boxes_xywh[:, 3]
    cx = x + 0.5 * w
    cy = y + 0.5 * h
    s = np.sqrt(np.clip(w * h, a_min=1e-8, a_max=None))
    return np.stack([cx, cy], axis=1), s


def motion_tokens(boxes_xywh: np.ndarray, spec: MotionSpec | None = None) -> np.ndarray:
    """Convert T x 4 boxes into T x 8 motion tokens."""
    if spec is None:
        spec = MotionSpec()

    if boxes_xywh.ndim != 2 or boxes_xywh.shape[1] != 4:
        raise ValueError("Expected boxes shape (T, 4) in xywh format.")

    centers, scale = _centers_and_scale(boxes_xywh.astype(np.float32))
    disp = np.diff(centers, axis=0, prepend=centers[:1])
    acc = np.diff(disp, axis=0, prepend=disp[:1])

    sigma = np.zeros((centers.shape[0],), dtype=np.float32)
    norms = np.linalg.norm(disp, axis=1)
    for i in range(centers.shape[0]):
        start = max(0, i - spec.smoothness_window + 1)
        sigma[i] = float(np.std(norms[start : i + 1]))

    return np.column_stack(
        [
            centers[:, 0],
            centers[:, 1],
            disp[:, 0],
            disp[:, 1],
            acc[:, 0],
            acc[:, 1],
            scale,
            sigma,
        ]
    ).astype(np.float32)


def last_window(tokens: np.ndarray, window: int = 12) -> np.ndarray:
    """Take last window tokens with left-padding by first token if needed."""
    if tokens.ndim != 2 or tokens.shape[1] != 8:
        raise ValueError("Expected tokens shape (T, 8).")

    t = tokens.shape[0]
    if t >= window:
        return tokens[-window:]

    pad = np.repeat(tokens[:1], window - t, axis=0)
    return np.concatenate([pad, tokens], axis=0)
