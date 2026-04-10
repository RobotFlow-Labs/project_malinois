#!/usr/bin/env python3
"""Train MALINOIS P2P model (initial synthetic stage)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from anima_malinois.train import train_synthetic


def main() -> int:
    parser = argparse.ArgumentParser(description="Train MALINOIS P2P on synthetic data.")
    parser.add_argument("--backend", default="cpu", choices=["auto", "mlx", "cuda", "cpu"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    result = train_synthetic(
        backend=args.backend,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
