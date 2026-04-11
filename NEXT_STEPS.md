# MALINOIS — Execution Ledger

Resume rule: Read this file COMPLETELY before writing any code.
This project covers exactly ONE paper: Perception-to-Pursuit: Track-Centric Temporal Reasoning (P2P).

## 1. Working Rules
- Work only inside `project_malinois/`
- This wave has 33 parallel projects, 33 papers, 33 agents
- Prefix every commit with `[MALINOIS]`
- Stage only `project_malinois/` files
- Do NOT start dataset downloads until download gate is opened
- VERIFY THE PAPER BEFORE BUILDING ANYTHING

## 2. The Paper
- Title: Perception-to-Pursuit: Track-Centric Temporal Reasoning (P2P)
- ArXiv: https://arxiv.org/abs/2601.19318
- Repo: None public
- Compute: GPU-NEED
- Defense Score: 41/50
- Verification status: VERIFIED-WITH-RED-FLAGS

## 3. Verification Summary
- Paper read completely: DONE
- Public code found: NO
- Dataset links found: PARTIAL (Anti-UAV and VisDrone available, UAVDT endpoint unresolved)
- Independent reproductions: NONE FOUND
- Citations: 0 (OpenAlex, 2026-04-10)
- CTO review needed: YES (see `papers/VERIFICATION.md`)

## 4. Current Build Status
> Last updated: 2026-04-11
> MVP Readiness: 75%

## Done
- [x] Paper verification and PRD
- [x] Full paper-exact temporal transformer (d=128, L=4, 4 heads, pre-norm, sinusoidal PE)
- [x] 8D motion token extraction (x, y, vx, vy, ax, ay, s, sigma)
- [x] Multi-task loss (Eq. 13-17: BCE + CE + MSE + SmoothL1)
- [x] Dataset loaders: Anti-UAV-RGBT, VisDrone, UAVDT, Synthetic
- [x] Sliding window extraction (W=12, H=20, step=5)
- [x] Production training pipeline (AdamW, cosine LR, warmup, checkpointing, early stop, TensorBoard)
- [x] Paper baselines (frame-based, tracking-only, naive velocity)
- [x] Evaluation script with ADE/FDE/ISR metrics
- [x] Export pipeline (pth → safetensors → ONNX → TensorRT FP16/FP32)
- [x] Inference server (FastAPI: /health, /predict, /predict/boxes, /info)
- [x] Docker setup (Dockerfile.cuda, Dockerfile.mlx, docker-compose.yaml)
- [x] anima_module.yaml manifest
- [x] 32 tests passing (config, model, dataset, loss, baselines, pipeline, tracker, training)
- [x] YOLO26 detector wrapper
- [x] Simple centroid tracker
- [x] Heuristic fallback model
- [x] Dual backend support (CUDA/CPU/MLX)

## TODO (Training Phase — deferred, GPUs busy with NIGHTHAWK)
- [ ] Acquire Anti-UAV-RGBT dataset to /mnt/forge-data/datasets/
- [ ] Run full training on Anti-UAV-RGBT (50 epochs, batch_size=128)
- [ ] Evaluate trained model against baselines (target: ADE < 30, ISR > 0.5)
- [ ] Export trained model to all formats (pth, safetensors, ONNX, TRT fp16, TRT fp32)
- [ ] Push checkpoint to HF: ilessio-aiflowlab/project_malinois-checkpoint
- [ ] Generate TRAINING_REPORT.md with curves and metrics
- [ ] Run eval on VisDrone and UAVDT for cross-dataset validation

## TODO (Integration Phase)
- [ ] ROS2 bridge node for /p2p/trajectory, /p2p/feasibility, /p2p/state topics
- [ ] Docker health check with real model loading
- [ ] Integration test with YOLO26 detector + tracker + P2P pipeline

## Blocking
- GPUs 0-7 busy with NIGHTHAWK mega dataset generation (ETA: mid next week)
- Anti-UAV-RGBT dataset not yet staged on server

## Architecture Summary
```
Model: P2PNet (800K params)
  Input: B x 12 x 8 motion tokens
  Embed: Linear(8, 128) + sinusoidal PE
  Encoder: 4x PreNorm TransformerLayer (d=128, 4 heads, FFN=512, GELU)
  Heads: drone_prob (sigmoid), behavior (5-class), intent (sigmoid), trajectory (20x2)
  Loss: L = 1.0*BCE + 1.0*CE + 0.5*MSE + 0.5*SmoothL1
  Optimizer: AdamW(lr=1e-3, wd=1e-4), cosine LR, grad_clip=1.0
```

## Training Command (when GPUs free)
```bash
CUDA_VISIBLE_DEVICES=0 nohup .venv/bin/python scripts/train_p2p.py \
  --dataset anti_uav \
  --dataset-root /mnt/forge-data/datasets/anti_uav_rgbt \
  --config configs/default.toml \
  --gpu 0 \
  > /mnt/artifacts-datai/logs/project_malinois/train_$(date +%Y%m%d_%H%M).log 2>&1 &
disown
```

## Session Log
| Date | Agent | What happened | Next |
|------|-------|---------------|------|
| 2026-04-10 | ANIMA Research Agent | Project scaffolded, mandatory docs created | Read paper, verify, clone repo |
| 2026-04-10 | MALINOIS Autopilot | Paper verified with red flags, PRD upgraded, initial code scaffold + tests created | Run Phase-2 benchmarking once datasets are staged |
| 2026-04-10 | MALINOIS Autopilot | Added detector/tracker, gated data script, train/eval/infer wrappers, and passing tests | Resolve git remote + run Phase-2 on real datasets |
| 2026-04-11 | MALINOIS Autopilot | Full production build: paper-exact model, datasets, training pipeline, loss, baselines, export, Docker, serve, 32 tests | Train when GPUs free |
