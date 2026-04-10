"""Pursuit feasibility metrics."""
from __future__ import annotations

import numpy as np


def min_reach_time(distance_m: float, vmax_mps: float, amax_mps2: float) -> float:
    """Bang-bang minimum time to reach scalar distance."""
    if distance_m <= 0:
        return 0.0

    dc = (vmax_mps**2) / (2.0 * amax_mps2)
    if distance_m <= dc:
        return np.sqrt((2.0 * distance_m) / amax_mps2)

    return (vmax_mps / amax_mps2) + ((distance_m - dc) / vmax_mps)


def intercept_success_rate(
    predicted_xy_pixels: np.ndarray,
    *,
    interceptor_xy_pixels: tuple[float, float] = (0.0, 0.0),
    dt_s: float = 1.0,
    vmax_mps: float = 15.0,
    amax_mps2: float = 5.0,
    pixel_to_meter: float = 0.1,
) -> float:
    """Compute ISR over a horizon trajectory (H x 2)."""
    if predicted_xy_pixels.ndim != 2 or predicted_xy_pixels.shape[1] != 2:
        raise ValueError("Expected predicted trajectory shape (H, 2).")

    origin = np.asarray(interceptor_xy_pixels, dtype=np.float32)
    deltas = predicted_xy_pixels.astype(np.float32) - origin[None, :]
    dists_m = np.linalg.norm(deltas, axis=1) * pixel_to_meter

    feasible = []
    for idx, d in enumerate(dists_m, start=1):
        t_budget = idx * dt_s
        feasible.append(min_reach_time(float(d), vmax_mps, amax_mps2) <= t_budget)

    return float(np.mean(feasible)) if feasible else 0.0


def ade_fde(pred_xy: np.ndarray, gt_xy: np.ndarray) -> tuple[float, float]:
    """Average and final displacement error in pixel units."""
    if pred_xy.shape != gt_xy.shape:
        raise ValueError("Prediction and GT must have the same shape.")

    err = np.linalg.norm(pred_xy - gt_xy, axis=1)
    return float(err.mean()), float(err[-1])
