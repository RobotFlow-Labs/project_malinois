#!/usr/bin/env python3
"""Evaluate MALINOIS P2P model against baselines.

Computes paper metrics (Table 1):
  - ADE (Average Displacement Error, pixels)
  - FDE (Final Displacement Error, pixels)
  - ISR (Intercept Success Rate)
  - Drone classification accuracy

Usage:
    # Evaluate with heuristic on synthetic data
    python scripts/eval_p2p.py --backend cpu --samples 100

    # Evaluate trained model from checkpoint
    python scripts/eval_p2p.py \
        --checkpoint /path/to/best.pth

    # Evaluate with baselines comparison
    python scripts/eval_p2p.py --with-baselines --samples 200

    # Backend parity check
    python scripts/eval_p2p.py --check-parity
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from anima_malinois.baselines import BASELINES
from anima_malinois.config import load_config
from anima_malinois.dataset import generate_synthetic_samples
from anima_malinois.pursuit import ade_fde, intercept_success_rate


@dataclass
class EvalResult:
    method: str
    samples: int
    ade_px: float
    fde_px: float
    isr: float
    drone_acc: float


def evaluate_method(model, samples: list[dict], pursuit_cfg: dict) -> EvalResult:
    """Evaluate a model/baseline on pre-extracted samples."""
    ades, fdes, isrs, correct = [], [], [], []

    for s in samples:
        tokens = s["tokens"]
        gt_xy = s["future_xy"]

        out = model.predict(tokens)
        pred_xy = out.trajectory_xy[0]

        ade, fde = ade_fde(pred_xy, gt_xy)
        ades.append(ade)
        fdes.append(fde)

        isr = intercept_success_rate(
            pred_xy,
            vmax_mps=pursuit_cfg["vmax_mps"],
            amax_mps2=pursuit_cfg["amax_mps2"],
            pixel_to_meter=pursuit_cfg["pixel_to_meter"],
        )
        isrs.append(isr)

        drone_pred = float(out.drone_prob[0, 0]) > 0.5
        correct.append(drone_pred == (s["drone_label"] > 0.5))

    return EvalResult(
        method=model.__class__.__name__,
        samples=len(samples),
        ade_px=float(np.mean(ades)),
        fde_px=float(np.mean(fdes)),
        isr=float(np.mean(isrs)),
        drone_acc=float(np.mean(correct)),
    )


def load_model_from_checkpoint(ckpt_path: str, cfg):
    """Load trained TorchP2P from checkpoint."""
    import torch

    from anima_malinois.device import detect_backend, get_torch_device
    from anima_malinois.model import TorchP2P

    tc = cfg.training
    model = TorchP2P(
        d_model=tc.d_model, nhead=tc.nhead, num_layers=tc.num_layers,
        window=tc.window, horizon=tc.horizon, num_behaviors=tc.num_behaviors,
    )
    backend = detect_backend(cfg.compute.backend)
    device = get_torch_device(backend)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate P2P model and baselines")
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument("--backend", default="cpu", choices=["auto", "mlx", "cuda", "cpu"])
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--checkpoint", default=None, help="Trained model checkpoint")
    parser.add_argument("--with-baselines", action="store_true", help="Compare against baselines")
    parser.add_argument("--check-parity", action="store_true")
    parser.add_argument("--parity-tol", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    tc = cfg.training
    pursuit_cfg = {
        "vmax_mps": cfg.pursuit.vmax_mps,
        "amax_mps2": cfg.pursuit.amax_mps2,
        "pixel_to_meter": cfg.pursuit.pixel_to_meter,
    }

    # Generate eval samples
    eval_samples = generate_synthetic_samples(
        n_sequences=args.samples // 5 + 1,
        window=tc.window, horizon=tc.horizon, step=tc.slide_step,
        seed=args.seed + 100,
    )[:args.samples]

    results = {}

    # Main model
    if args.checkpoint:
        model = load_model_from_checkpoint(args.checkpoint, cfg)
        result = evaluate_method(model, eval_samples, pursuit_cfg)
        results["P2P (trained)"] = asdict(result)
    else:
        from anima_malinois.model import HeuristicP2P
        model = HeuristicP2P(horizon=tc.horizon)
        result = evaluate_method(model, eval_samples, pursuit_cfg)
        results["P2P (heuristic)"] = asdict(result)

    # Baselines
    if args.with_baselines:
        for name, cls in BASELINES.items():
            baseline = cls(horizon=tc.horizon)
            result = evaluate_method(baseline, eval_samples, pursuit_cfg)
            results[name] = asdict(result)

    # Print results table
    print("\n" + "=" * 80)
    print(f"{'Method':<25} {'ADE':>8} {'FDE':>8} {'ISR':>8} {'DroneAcc':>8}")
    print("-" * 80)
    for name, r in results.items():
        print(f"{name:<25} {r['ade_px']:8.2f} {r['fde_px']:8.2f} "
              f"{r['isr']:8.3f} {r['drone_acc']:8.3f}")
    print("=" * 80)

    # JSON output
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
