"""Configuration loading for MALINOIS."""
from __future__ import annotations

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
    batch_size_cuda: int = 16


class YoloCfg(pydantic.BaseModel):
    model: str
    finetuned: str
    imgsz: int = 640


class TrainingCfg(pydantic.BaseModel):
    epochs: int = 50
    lr: float = 1e-3
    optimizer: str = "adamw"
    model_impl: Literal["heuristic", "torch"] = "heuristic"
    window: int = 12
    horizon: int = 20
    d_model: int = 128
    nhead: int = 4
    layers: int = 4


class PursuitCfg(pydantic.BaseModel):
    vmax_mps: float = 15.0
    amax_mps2: float = 5.0
    pixel_to_meter: float = 0.10


class PathsCfg(pydantic.BaseModel):
    dataset_volume: str
    papers: str


class AppConfig(pydantic.BaseModel):
    project: ProjectCfg
    paper: PaperCfg
    compute: ComputeCfg
    yolo26: YoloCfg
    training: TrainingCfg
    pursuit: PursuitCfg = PursuitCfg()
    paths: PathsCfg


def load_config(path: str | Path | None = None) -> AppConfig:
    if path is None:
        path = Path("configs/default.toml")
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("rb") as f:
        data = tomllib.load(f)

    return AppConfig.model_validate(data)
