from __future__ import annotations

from anima_malinois.config import load_config
from anima_malinois.pipeline import PerceptionToPursuitPipeline, synthetic_track


def test_pipeline_runs_and_returns_shapes():
    cfg = load_config("configs/default.toml")
    pipe = PerceptionToPursuitPipeline(cfg, backend="cpu")
    track = synthetic_track(length=24)

    result = pipe.run(track)
    assert result.outputs.trajectory_xy.shape == (1, cfg.training.horizon, 2)
    assert result.outputs.drone_prob.shape == (1, 1)
    assert 0.0 <= result.isr <= 1.0
