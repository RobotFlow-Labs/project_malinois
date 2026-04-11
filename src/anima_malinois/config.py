"""Configuration loading for MALINOIS."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import pydantic

try:
    import tomllib  # py311+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore


class ProjectCfg(pydantic.BaseModel):
    name: str
    codename: str
    wave: int
    theme: str


class PaperCfg(pydantic.BaseModel):
    title: str
    arxiv_id: str
    github: str


class ComputeCfg(pydantic.BaseModel):
    backend: Literal["auto", "mlx", "cuda", "cpu"] = "auto"
    batch_size_mlx: int = 4
    batch_size_cuda: int = 128


class YoloCfg(pydantic.BaseModel):
    model: str = "yolo26m.pt"
    finetuned: str = "yolo26m-uav.pt"
    imgsz: int = 640


class TrainingCfg(pydantic.BaseModel):
    epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    model_impl: Literal["heuristic", "torch"] = "torch"
    window: int = 12
    horizon: int = 20
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 4
    num_behaviors: int = 5
    grad_clip: float = 1.0
    # Loss weights (paper Eq. 13)
    w_drone: float = 1.0
    w_behavior: float = 1.0
    w_intent: float = 0.5
    w_traj: float = 0.5
    # LR schedule
    warmup_fraction: float = 0.05
    min_lr: float = 1e-6
    # Early stopping
    patience: int = 10
    min_delta: float = 1e-4
    # Data sliding window
    slide_step: int = 5


class PursuitCfg(pydantic.BaseModel):
    vmax_mps: float = 15.0
    amax_mps2: float = 5.0
    pixel_to_meter: float = 0.10


class PathsCfg(pydantic.BaseModel):
    dataset_root: str = "/mnt/forge-data/datasets"
    model_root: str = "/mnt/forge-data/models"
    artifact_root: str = "/mnt/artifacts-datai"


class AppConfig(pydantic.BaseModel):
    project: ProjectCfg
    paper: PaperCfg
    compute: ComputeCfg = ComputeCfg()
    yolo26: YoloCfg = YoloCfg()
    training: TrainingCfg = TrainingCfg()
    pursuit: PursuitCfg = PursuitCfg()
    paths: PathsCfg = PathsCfg()

    @property
    def checkpoint_dir(self) -> Path:
        return Path(self.paths.artifact_root) / "checkpoints" / "project_malinois"

    @property
    def log_dir(self) -> Path:
        return Path(self.paths.artifact_root) / "logs" / "project_malinois"

    @property
    def tensorboard_dir(self) -> Path:
        return Path(self.paths.artifact_root) / "tensorboard" / "project_malinois"

    @property
    def export_dir(self) -> Path:
        return Path(self.paths.artifact_root) / "exports" / "project_malinois"


def load_config(path: str | Path | None = None) -> AppConfig:
    if path is None:
        path = Path("configs/default.toml")
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("rb") as f:
        data = tomllib.load(f)

    # Allow env overrides for paths
    if "paths" not in data:
        data["paths"] = {}
    for key in ("dataset_root", "model_root", "artifact_root"):
        env_key = f"MALINOIS_{key.upper()}"
        env_val = os.environ.get(env_key)
        if env_val:
            data["paths"][key] = env_val

    return AppConfig.model_validate(data)
