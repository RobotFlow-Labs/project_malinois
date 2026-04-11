#!/usr/bin/env python3
"""Run MALINOIS inference on CSV track input or synthetic data."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from anima_malinois.config import load_config
from anima_malinois.pipeline import PerceptionToPursuitPipeline, synthetic_track


def load_track(path: Path) -> np.ndarray:
    arr = np.loadtxt(path, delimiter=",", dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != 4:
        raise ValueError("Track CSV must have exactly 4 columns: x,y,w,h")
    return arr


def main() -> int:
    parser = argparse.ArgumentParser(description="Infer MALINOIS P2P outputs.")
    parser.add_argument("--backend", default="auto", choices=["auto", "mlx", "cuda", "cpu"])
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument("--track-csv", default=None, help="Optional CSV with columns x,y,w,h")
    parser.add_argument("--track-len", type=int, default=24,
                        help="Used when --track-csv is omitted")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pipe = PerceptionToPursuitPipeline(cfg, backend=args.backend)

    if args.track_csv:
        track = load_track(Path(args.track_csv))
    else:
        track = synthetic_track(length=args.track_len)

    result = pipe.run(track)
    payload = {
        "backend": result.backend.value,
        "isr": float(result.isr),
        "drone_prob": float(result.outputs.drone_prob[0, 0]),
        "intent_score": float(result.outputs.intent_score[0, 0]),
        "behavior_logits": result.outputs.behavior_logits[0].tolist(),
        "trajectory_xy": result.outputs.trajectory_xy[0].tolist(),
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
