"""Tests for dataset loading and sliding window."""
from __future__ import annotations

import numpy as np

from anima_malinois.dataset import (
    P2PDataset,
    generate_synthetic_samples,
    sliding_windows,
)


def test_sliding_windows_basic():
    """Test sliding window extraction produces correct sample structure."""
    boxes = np.random.rand(60, 4).astype(np.float32) * 100
    boxes[:, 2:] = np.abs(boxes[:, 2:]) + 5  # ensure positive w,h

    samples = sliding_windows(boxes, window=12, horizon=20, step=5)
    assert len(samples) > 0

    s = samples[0]
    assert s["tokens"].shape == (12, 8)
    assert s["future_xy"].shape == (20, 2)
    assert s["drone_label"] == 1.0
    assert isinstance(s["behavior_label"], int)
    assert isinstance(s["intent_label"], float)


def test_sliding_windows_too_short():
    """Sequence shorter than window+horizon produces no samples."""
    boxes = np.random.rand(20, 4).astype(np.float32) * 100
    boxes[:, 2:] = np.abs(boxes[:, 2:]) + 5
    samples = sliding_windows(boxes, window=12, horizon=20, step=5)
    assert len(samples) == 0


def test_sliding_windows_count():
    """Verify expected number of windows."""
    seq_len = 60
    win, hor, stp = 12, 20, 5
    boxes = np.random.rand(seq_len, 4).astype(np.float32) * 100
    boxes[:, 2:] = np.abs(boxes[:, 2:]) + 5
    samples = sliding_windows(boxes, window=win, horizon=hor, step=stp)
    expected = (seq_len - win - hor) // stp + 1
    assert len(samples) == expected


def test_synthetic_samples():
    """Test synthetic data generation."""
    samples = generate_synthetic_samples(n_sequences=10, seed=42)
    assert len(samples) > 0

    s = samples[0]
    assert s["tokens"].shape == (12, 8)
    assert s["future_xy"].shape == (20, 2)


def test_synthetic_reproducible():
    """Same seed produces same data."""
    s1 = generate_synthetic_samples(n_sequences=5, seed=42)
    s2 = generate_synthetic_samples(n_sequences=5, seed=42)
    assert len(s1) == len(s2)
    np.testing.assert_array_equal(s1[0]["tokens"], s2[0]["tokens"])


def test_p2p_dataset_getitem():
    """Test PyTorch dataset wrapper."""
    samples = generate_synthetic_samples(n_sequences=5, seed=42)
    ds = P2PDataset(samples)
    assert len(ds) == len(samples)

    item = ds[0]
    assert item["tokens"].shape == (12, 8)
    assert item["future_xy"].shape == (20, 2)
    assert item["drone_label"].dtype == np.float32
    assert item["behavior_label"].dtype == np.int64
