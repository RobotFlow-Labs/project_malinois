#!/usr/bin/env python3
"""Train MALINOIS P2P model.

Usage:
    # Synthetic smoke test
    python scripts/train_p2p.py --dataset synthetic --epochs 5

    # Full training on Anti-UAV-RGBT
    CUDA_VISIBLE_DEVICES=0 python scripts/train_p2p.py \
        --dataset anti_uav \
        --dataset-root /mnt/forge-data/datasets/anti_uav_rgbt \
        --config configs/default.toml

    # Resume from checkpoint
    python scripts/train_p2p.py --resume /mnt/artifacts-datai/checkpoints/project_malinois/best.pth
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train MALINOIS P2P model")
    parser.add_argument("--config", default="configs/default.toml", help="Config TOML path")
    parser.add_argument("--dataset", default="synthetic",
                        choices=["synthetic", "anti_uav", "visdrone", "uavdt"])
    parser.add_argument("--dataset-root", default="", help="Dataset root directory")
    parser.add_argument("--resume", default=None, help="Checkpoint to resume from")
    parser.add_argument("--gpu", type=int, default=None, help="GPU ID")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", default="auto", choices=["auto", "cuda", "cpu"])
    # Quick synthetic mode (backward compat)
    parser.add_argument("--synthetic-only", action="store_true",
                        help="Run quick synthetic smoke test")
    args = parser.parse_args()

    if args.synthetic_only:
        from anima_malinois.train import train_synthetic
        result = train_synthetic(backend=args.backend, epochs=args.epochs or 2,
                                 batch_size=args.batch_size or 8)
        print(json.dumps(result, indent=2))
        return 0

    from anima_malinois.config import load_config
    from anima_malinois.train import train

    cfg = load_config(args.config)

    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.batch_size is not None:
        cfg.compute.batch_size_cuda = args.batch_size
    if args.backend != "auto":
        cfg.compute.backend = args.backend

    result = train(
        cfg=cfg,
        dataset_name=args.dataset,
        dataset_root=args.dataset_root,
        resume_from=args.resume,
        gpu_id=args.gpu,
        seed=args.seed,
    )

    print(json.dumps({k: str(v) for k, v in result.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
