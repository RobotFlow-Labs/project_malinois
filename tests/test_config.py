"""Tests for config loading."""
from __future__ import annotations

from anima_malinois.config import load_config


def test_default_config_loads():
    cfg = load_config("configs/default.toml")
    assert cfg.project.codename == "MALINOIS"
    assert cfg.training.window == 12
    assert cfg.training.horizon == 20
    assert cfg.training.d_model == 128
    assert cfg.training.nhead == 4
    assert cfg.training.num_layers == 4
    assert cfg.yolo26.model.startswith("yolo26")


def test_paper_hyperparams():
    """Verify config matches paper Section 4.1."""
    cfg = load_config("configs/default.toml")
    assert cfg.training.lr == 1e-3
    assert cfg.training.weight_decay == 1e-4
    assert cfg.training.epochs == 50
    assert cfg.training.grad_clip == 1.0
    assert cfg.training.w_drone == 1.0
    assert cfg.training.w_behavior == 1.0
    assert cfg.training.w_intent == 0.5
    assert cfg.training.w_traj == 0.5
    assert cfg.training.num_behaviors == 5


def test_pursuit_params():
    """Verify pursuit params match paper."""
    cfg = load_config("configs/default.toml")
    assert cfg.pursuit.vmax_mps == 15.0
    assert cfg.pursuit.amax_mps2 == 5.0


def test_artifact_paths():
    cfg = load_config("configs/default.toml")
    assert "project_malinois" in str(cfg.checkpoint_dir)
    assert "project_malinois" in str(cfg.log_dir)
    assert "project_malinois" in str(cfg.tensorboard_dir)
