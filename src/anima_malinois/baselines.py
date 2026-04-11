"""Baseline predictors from paper Section 4.1.

Three baselines for comparison:
  1. Frame-based: uses only current position, assumes stationary
  2. Tracking Only: instantaneous velocity from last 2 frames
  3. Naive Velocity: 5-frame average velocity, linear extrapolation
"""
from __future__ import annotations

import numpy as np

from .model import P2POutputs


class FrameBasedBaseline:
    """Uses only current position, assumes stationary (paper baseline 1)."""

    def __init__(self, horizon: int = 20):
        self.horizon = horizon

    def predict(self, window_tokens: np.ndarray) -> P2POutputs:
        last = window_tokens[-1]
        x, y = float(last[0]), float(last[1])

        # Predict target stays at current position
        traj = np.tile(np.array([[x, y]], dtype=np.float32), (self.horizon, 1))

        return P2POutputs(
            drone_prob=np.array([[0.0]], dtype=np.float32),
            behavior_logits=np.zeros((1, 5), dtype=np.float32),
            intent_score=np.array([[0.0]], dtype=np.float32),
            trajectory_xy=traj[None, :, :],
        )


class TrackingOnlyBaseline:
    """Instantaneous velocity from last 2 frames (paper baseline 2)."""

    def __init__(self, horizon: int = 20):
        self.horizon = horizon

    def predict(self, window_tokens: np.ndarray) -> P2POutputs:
        last = window_tokens[-1]
        x, y = float(last[0]), float(last[1])
        vx, vy = float(last[2]), float(last[3])

        t = np.arange(1, self.horizon + 1, dtype=np.float32)
        pred_x = x + vx * t
        pred_y = y + vy * t
        traj = np.stack([pred_x, pred_y], axis=1)

        return P2POutputs(
            drone_prob=np.array([[0.0]], dtype=np.float32),
            behavior_logits=np.zeros((1, 5), dtype=np.float32),
            intent_score=np.array([[0.0]], dtype=np.float32),
            trajectory_xy=traj[None, :, :],
        )


class NaiveVelocityBaseline:
    """5-frame average velocity with linear extrapolation (paper baseline 3)."""

    def __init__(self, horizon: int = 20, avg_window: int = 5):
        self.horizon = horizon
        self.avg_window = avg_window

    def predict(self, window_tokens: np.ndarray) -> P2POutputs:
        last = window_tokens[-1]
        x, y = float(last[0]), float(last[1])

        # Average velocity over last avg_window frames
        n = min(self.avg_window, len(window_tokens))
        recent = window_tokens[-n:]
        avg_vx = float(np.mean(recent[:, 2]))
        avg_vy = float(np.mean(recent[:, 3]))

        t = np.arange(1, self.horizon + 1, dtype=np.float32)
        pred_x = x + avg_vx * t
        pred_y = y + avg_vy * t
        traj = np.stack([pred_x, pred_y], axis=1)

        return P2POutputs(
            drone_prob=np.array([[0.0]], dtype=np.float32),
            behavior_logits=np.zeros((1, 5), dtype=np.float32),
            intent_score=np.array([[0.0]], dtype=np.float32),
            trajectory_xy=traj[None, :, :],
        )


BASELINES = {
    "frame_based": FrameBasedBaseline,
    "tracking_only": TrackingOnlyBaseline,
    "naive_velocity": NaiveVelocityBaseline,
}
