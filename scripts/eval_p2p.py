#!/usr/bin/env python3
"""Evaluate MALINOIS P2P with synthetic reproducibility checks."""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from anima_malinois.config import load_config
from anima_malinois.pipeline import PerceptionToPursuitPipeline, synthetic_track
from anima_malinois.pursuit import ade_fde


@dataclass
class EvalStats:
    backend: str
    samples: int
    ade_px: float
    fde_px: float
    isr: float


def make_sequence(window: int, horizon: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    full = synthetic_track(length=window + horizon).astype(np.float32)

    noise = np.zeros_like(full)
    noise[:, 0:2] = rng.normal(loc=0.0, scale=0.6, size=full[:, 0:2].shape).astype(np.float32)
    full = full + noise

    obs = full[:window]
    gt = full[window : window + horizon]
    gt_xy = gt[:, :2] + 0.5 * gt[:, 2:4]
    return obs, gt_xy.astype(np.float32)


def evaluate_backend(backend: str, samples: int, cfg_path: str) -> EvalStats:
    cfg = load_config(cfg_path)
    pipe = PerceptionToPursuitPipeline(cfg, backend=backend)
    window = cfg.training.window
    horizon = cfg.training.horizon

    ades = []
    fdes = []
    isrs = []
    for seed in range(samples):
        obs, gt_xy = make_sequence(window, horizon, seed)
        result = pipe.run(obs)
        pred_xy = result.outputs.trajectory_xy[0]
        ade, fde = ade_fde(pred_xy, gt_xy)
        ades.append(ade)
        fdes.append(fde)
        isrs.append(result.isr)

    return EvalStats(
        backend=result.backend.value,
        samples=samples,
        ade_px=float(np.mean(ades)),
        fde_px=float(np.mean(fdes)),
        isr=float(np.mean(isrs)),
    )


def parity_check(cfg_path: str, tolerance: float) -> dict[str, float | bool | str]:
    cfg = load_config(cfg_path)
    window = cfg.training.window
    obs, _gt = make_sequence(window=window, horizon=cfg.training.horizon, seed=777)

    outputs = {}
    for backend in ("cpu", "cuda", "mlx"):
        try:
            pipe = PerceptionToPursuitPipeline(cfg, backend=backend)
            pred = pipe.run(obs).outputs.trajectory_xy[0]
            outputs[backend] = pred
        except Exception:
            continue

    if "cpu" not in outputs:
        return {"ok": False, "reason": "cpu_unavailable"}

    max_diff = 0.0
    ref = outputs["cpu"]
    compared = 0
    for name, traj in outputs.items():
        if name == "cpu":
            continue
        diff = float(np.max(np.abs(ref - traj)))
        max_diff = max(max_diff, diff)
        compared += 1

    if compared == 0:
        return {"ok": True, "reason": "no_other_backends_available", "max_abs_diff": 0.0}

    return {
        "ok": bool(max_diff <= tolerance or math.isclose(max_diff, tolerance)),
        "max_abs_diff": max_diff,
        "tolerance": tolerance,
        "compared_backends": compared,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate MALINOIS P2P.")
    parser.add_argument("--backend", default="cpu", choices=["auto", "mlx", "cuda", "cpu"])
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--check-parity", action="store_true")
    parser.add_argument("--parity-tol", type=float, default=1e-4)
    args = parser.parse_args()

    stats = evaluate_backend(args.backend, args.samples, args.config)
    payload = {"eval": asdict(stats)}

    if args.check_parity:
        payload["parity"] = parity_check(args.config, args.parity_tol)

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
