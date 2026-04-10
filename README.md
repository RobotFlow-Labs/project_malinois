# ANIMA MALINOIS — Wave 10 WARDOG

Paper: Perception-to-Pursuit: Track-Centric Temporal Reasoning (P2P)
ArXiv: https://arxiv.org/abs/2601.19318
Status: Initial implementation scaffold with verified risks

## What this module does
MALINOIS implements a track-centric perception-to-pursuit pipeline:
1. Consume tracked drone bounding boxes.
2. Convert them into compact motion tokens.
3. Predict behavior, intent, and future trajectory.
4. Compute pursuit feasibility via ISR.

Detection-facing integration is pinned to YOLO26 contracts for Wave-10.

## Quick Start
```bash
uv pip install -e ".[dev]"

# Demo run (auto backend selection)
python -m anima_malinois

# Force a backend
python -m anima_malinois --backend cpu
python -m anima_malinois --backend cuda
python -m anima_malinois --backend mlx
```

## Training/Eval/Inference Scripts
```bash
python scripts/train_p2p.py --backend cpu --epochs 2
python scripts/eval_p2p.py --backend cpu
python scripts/infer_p2p.py --backend cpu
```

## Dataset Handling
The download script is safe-by-default and does not auto-download.
```bash
bash scripts/download_data.sh --dry-run
ANIMA_DOWNLOAD_GATE=OPEN bash scripts/download_data.sh --execute --dataset visdrone_det_train
```

## Key Files
- `PRD.md`: full product requirements and delivery plan.
- `papers/VERIFICATION.md`: reproducibility and risk audit.
- `NEXT_STEPS.md`: execution ledger and live backlog.
- `src/anima_malinois/`: implementation modules.
  - `detector.py`: YOLO26 detector wrapper.
  - `tracker.py`: early-stage centroid tracker.
- `tests/`: core unit tests.
