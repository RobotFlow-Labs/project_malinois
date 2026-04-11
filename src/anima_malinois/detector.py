"""Detection interfaces for MALINOIS.

YOLO contract for Wave-10:
- detector backend is anchored to YOLO26 checkpoints from config.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    conf: float
    cls: int


class Yolo26Detector:
    """Thin wrapper around Ultralytics YOLO for YOLO26 checkpoints."""

    def __init__(self, model_path: str | Path, imgsz: int = 640):
        self.model_path = str(model_path)
        self.imgsz = int(imgsz)
        self._model = None

    def _lazy_model(self):
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)
        return self._model

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        conf: float = 0.25,
    ) -> list[Detection]:
        model = self._lazy_model()
        results = model.predict(source=frame_bgr, imgsz=self.imgsz, conf=conf, verbose=False)
        if not results:
            return []

        dets: list[Detection] = []
        boxes = results[0].boxes
        if boxes is None:
            return dets

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy()
        for b, c, k in zip(xyxy, confs, classes, strict=False):
            dets.append(
                Detection(
                    xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    conf=float(c),
                    cls=int(k),
                )
            )
        return dets
