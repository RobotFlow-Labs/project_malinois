"""Tests for baseline predictors."""
from __future__ import annotations

import numpy as np

from anima_malinois.baselines import (
    FrameBasedBaseline,
    NaiveVelocityBaseline,
    TrackingOnlyBaseline,
)


def test_frame_based_stationary():
    """Frame-based baseline predicts same position for all steps."""
    model = FrameBasedBaseline(horizon=20)
    tokens = np.zeros((12, 8), dtype=np.float32)
    tokens[-1, 0] = 100.0  # x
    tokens[-1, 1] = 200.0  # y

    out = model.predict(tokens)
    assert out.trajectory_xy.shape == (1, 20, 2)
    np.testing.assert_allclose(out.trajectory_xy[0, :, 0], 100.0)
    np.testing.assert_allclose(out.trajectory_xy[0, :, 1], 200.0)


def test_tracking_only_linear():
    """Tracking-only baseline extrapolates linearly from velocity."""
    model = TrackingOnlyBaseline(horizon=5)
    tokens = np.zeros((12, 8), dtype=np.float32)
    tokens[-1, 0] = 10.0   # x
    tokens[-1, 1] = 20.0   # y
    tokens[-1, 2] = 2.0    # vx
    tokens[-1, 3] = 1.0    # vy

    out = model.predict(tokens)
    # At step 1: x=12, y=21
    np.testing.assert_allclose(out.trajectory_xy[0, 0], [12.0, 21.0])
    # At step 5: x=20, y=25
    np.testing.assert_allclose(out.trajectory_xy[0, 4], [20.0, 25.0])


def test_naive_velocity_uses_average():
    """Naive velocity averages over window."""
    model = NaiveVelocityBaseline(horizon=5, avg_window=3)
    tokens = np.zeros((12, 8), dtype=np.float32)
    tokens[-3, 2] = 3.0  # vx at t-2
    tokens[-2, 2] = 6.0  # vx at t-1
    tokens[-1, 2] = 9.0  # vx at t
    tokens[-1, 0] = 0.0  # x = 0

    out = model.predict(tokens)
    avg_vx = (3.0 + 6.0 + 9.0) / 3.0  # = 6.0
    # At step 1: x = 0 + 6*1 = 6
    np.testing.assert_allclose(out.trajectory_xy[0, 0, 0], avg_vx, atol=1e-5)
