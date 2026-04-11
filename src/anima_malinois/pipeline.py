"""End-to-end P2P pipeline orchestration."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import AppConfig
from .device import Backend, detect_backend, get_torch_device
from .model import P2POutputs, build_model
from .motion import MotionSpec, last_window, motion_tokens
from .pursuit import intercept_success_rate


@dataclass
class PipelineResult:
    backend: Backend
    outputs: P2POutputs
    isr: float


class PerceptionToPursuitPipeline:
    def __init__(self, cfg: AppConfig, backend: str = "auto"):
        self.cfg = cfg
        self.backend = detect_backend(backend)

        self.model = build_model(
            self.backend,
            implementation=cfg.training.model_impl,
            d_model=cfg.training.d_model,
            nhead=cfg.training.nhead,
            num_layers=cfg.training.num_layers,
            window=cfg.training.window,
            horizon=cfg.training.horizon,
            num_behaviors=cfg.training.num_behaviors,
        )

        self.device = None
        if self.backend in {Backend.CPU, Backend.CUDA} and hasattr(self.model, "to"):
            self.device = get_torch_device(self.backend)
            self.model.to(self.device)

    def run(self, boxes_xywh: np.ndarray) -> PipelineResult:
        tokens = motion_tokens(boxes_xywh, MotionSpec(window=self.cfg.training.window))
        window = last_window(tokens, window=self.cfg.training.window)

        if self.device is None:
            outputs = self.model.predict(window)
        else:
            outputs = self.model.predict(window, self.device)

        isr = intercept_success_rate(
            outputs.trajectory_xy[0],
            vmax_mps=self.cfg.pursuit.vmax_mps,
            amax_mps2=self.cfg.pursuit.amax_mps2,
            pixel_to_meter=self.cfg.pursuit.pixel_to_meter,
        )
        return PipelineResult(backend=self.backend, outputs=outputs, isr=isr)


def synthetic_track(length: int = 24) -> np.ndarray:
    """Generate a simple accelerating synthetic xywh track."""
    t = np.arange(length, dtype=np.float32)
    x = 100 + 3.5 * t + 0.08 * (t**2)
    y = 60 + 1.7 * t + 0.04 * (t**2)
    w = np.full_like(t, 24.0)
    h = np.full_like(t, 18.0)
    return np.stack([x, y, w, h], axis=1)
