"""CLI entrypoint for MALINOIS."""
from __future__ import annotations

import argparse
import json

from .config import load_config
from .pipeline import PerceptionToPursuitPipeline, synthetic_track


def main() -> int:
    parser = argparse.ArgumentParser(description="MALINOIS P2P pipeline demo")
    parser.add_argument("--backend", default="auto", choices=["auto", "mlx", "cuda", "cpu"])
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument("--track-len", type=int, default=24)
    args = parser.parse_args()

    cfg = load_config(args.config)
    pipe = PerceptionToPursuitPipeline(cfg, backend=args.backend)
    track = synthetic_track(length=args.track_len)
    result = pipe.run(track)

    payload = {
        "backend": result.backend.value,
        "drone_prob": float(result.outputs.drone_prob[0, 0]),
        "intent": float(result.outputs.intent_score[0, 0]),
        "isr": float(result.isr),
        "trajectory_shape": list(result.outputs.trajectory_xy.shape),
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
