from __future__ import annotations

import numpy as np

from anima_malinois.pursuit import ade_fde, intercept_success_rate, min_reach_time


def test_min_reach_time_monotonic():
    t1 = min_reach_time(distance_m=5.0, vmax_mps=10.0, amax_mps2=5.0)
    t2 = min_reach_time(distance_m=20.0, vmax_mps=10.0, amax_mps2=5.0)
    assert t2 > t1 > 0.0


def test_isr_bounds():
    pred = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], dtype=np.float32)
    isr = intercept_success_rate(
        pred,
        interceptor_xy_pixels=(0.0, 0.0),
        dt_s=1.0,
        vmax_mps=5.0,
        amax_mps2=3.0,
        pixel_to_meter=0.1,
    )
    assert 0.0 <= isr <= 1.0


def test_ade_fde_zero_for_exact_match():
    gt = np.array([[1.0, 2.0], [2.0, 3.0]], dtype=np.float32)
    ade, fde = ade_fde(gt, gt.copy())
    assert ade == 0.0
    assert fde == 0.0
