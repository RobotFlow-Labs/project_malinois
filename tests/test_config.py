from __future__ import annotations

from anima_malinois.config import load_config


def test_default_config_loads():
    cfg = load_config("configs/default.toml")
    assert cfg.project.codename == "MALINOIS"
    assert cfg.training.window > 0
    assert cfg.yolo26.model.startswith("yolo26")
