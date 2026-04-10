"""Simple tracking primitives for MALINOIS bring-up."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .detector import Detection


@dataclass
class Track:
    track_id: int
    last_xyxy: np.ndarray
    age: int = 0
    hits: int = 1
    history_xywh: list[np.ndarray] = field(default_factory=list)


def xyxy_to_xywh(xyxy: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    return np.array([x1, y1, max(1e-6, x2 - x1), max(1e-6, y2 - y1)], dtype=np.float32)


def center(xyxy: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    return np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)


class SimpleCentroidTracker:
    """Greedy centroid tracker suitable for early-stage integration tests."""

    def __init__(self, max_age: int = 20, max_center_dist: float = 80.0):
        self.max_age = int(max_age)
        self.max_center_dist = float(max_center_dist)
        self._next_id = 1
        self._tracks: list[Track] = []

    def update(self, detections: list[Detection]) -> list[Track]:
        det_xyxy = [np.asarray(d.xyxy, dtype=np.float32) for d in detections]
        det_centers = [center(b) for b in det_xyxy]

        unmatched_dets = set(range(len(det_xyxy)))
        matched_tracks: set[int] = set()

        # Greedy association track -> closest detection.
        for ti, trk in enumerate(self._tracks):
            best_j = -1
            best_dist = float("inf")
            trk_center = center(trk.last_xyxy)
            for j in unmatched_dets:
                d = float(np.linalg.norm(trk_center - det_centers[j]))
                if d < best_dist:
                    best_dist = d
                    best_j = j
            if best_j >= 0 and best_dist <= self.max_center_dist:
                trk.last_xyxy = det_xyxy[best_j]
                trk.age = 0
                trk.hits += 1
                trk.history_xywh.append(xyxy_to_xywh(det_xyxy[best_j]))
                unmatched_dets.remove(best_j)
                matched_tracks.add(ti)

        for ti, trk in enumerate(self._tracks):
            if ti not in matched_tracks:
                trk.age += 1

        # New tracks for unmatched detections.
        for j in sorted(unmatched_dets):
            new_track = Track(
                track_id=self._next_id,
                last_xyxy=det_xyxy[j],
                history_xywh=[xyxy_to_xywh(det_xyxy[j])],
            )
            self._next_id += 1
            self._tracks.append(new_track)

        # Drop stale tracks.
        self._tracks = [t for t in self._tracks if t.age <= self.max_age]
        return list(self._tracks)
