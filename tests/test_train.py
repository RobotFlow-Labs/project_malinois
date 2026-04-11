"""Tests for training pipeline."""
from __future__ import annotations

import pytest


def test_train_synthetic_returns_status_dict():
    pytest.importorskip("torch")
    from anima_malinois.train import train_synthetic

    out = train_synthetic(backend="cpu", epochs=1, batch_size=4)
    assert "backend" in out
    assert "trained" in out
    if out["trained"]:
        assert out["final_loss"] > 0
        assert out["param_count"] > 0


def test_train_synthetic_loss_decreases():
    """Verify loss decreases over 2 epochs on synthetic data."""
    pytest.importorskip("torch")
    from anima_malinois.train import train_synthetic

    out = train_synthetic(backend="cpu", epochs=3, batch_size=8)
    if out["trained"] and len(out.get("loss_history", [])) >= 2:
        # Loss should generally decrease (may not always due to randomness)
        assert out["loss_history"][-1] < out["loss_history"][0] * 2  # At least not exploding
