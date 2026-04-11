"""Tests for end-to-end pipeline."""
from __future__ import annotations

from anima_malinois.config import load_config
from anima_malinois.pipeline import PerceptionToPursuitPipeline, synthetic_track


def test_pipeline_heuristic():
    cfg = load_config("configs/default.toml")
    cfg.training.model_impl = "heuristic"
    pipe = PerceptionToPursuitPipeline(cfg, backend="cpu")
    track = synthetic_track(length=24)

    result = pipe.run(track)
    assert result.outputs.trajectory_xy.shape == (1, cfg.training.horizon, 2)
    assert result.outputs.drone_prob.shape == (1, 1)
    assert 0.0 <= result.isr <= 1.0


def test_pipeline_torch():
    """Test pipeline with torch model."""
    import pytest
    pytest.importorskip("torch")

    cfg = load_config("configs/default.toml")
    cfg.training.model_impl = "torch"
    pipe = PerceptionToPursuitPipeline(cfg, backend="cpu")
    track = synthetic_track(length=24)

    result = pipe.run(track)
    assert result.outputs.trajectory_xy.shape == (1, cfg.training.horizon, 2)
    assert result.outputs.drone_prob.shape == (1, 1)
