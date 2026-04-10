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
- Dataset links found: PARTIAL (Anti-UAV and VisDrone available, UAVDT endpoint unresolved in this environment)
- Independent reproductions: NONE FOUND
- Citations: 0 (OpenAlex, 2026-04-10)
- CTO review needed: YES (see `papers/VERIFICATION.md`)

## 4. Dataset Status (shared volume first)
Checked path: `/Volumes/AIFlowDev/RobotFlowLabs/datasets/`

Found:
- `/Volumes/AIFlowDev/RobotFlowLabs/datasets/repos/DepthPrior/datasets/visdrone` (tiny placeholder)
- `/Volumes/AIFlowDev/RobotFlowLabs/datasets/wave10_staging/visdrone` (empty)
- No confirmed local mirrors for UAVDT / Anti-UAV-RGBT / DroneVehicle / SeaDronesSee in current registry snapshot

Action:
- Keep download script in dry-run-safe mode.
- Acquire datasets only after explicit gate open.

## 5. Active Execution Backlog
- [x] Read paper completely
- [x] Check reference repo (none public)
- [x] Verify reported metrics plausibility (flagged)
- [x] Check for independent reproductions
- [x] Identify required datasets
- [x] Check shared dataset volume for existing data
- [x] Update `scripts/download_data.sh` for gated acquisition flow
- [x] Upgrade PRD to full implementation spec
- [x] Implement Phase 1 code scaffold + synthetic tests
- [x] Add YOLO26 detector wrapper + simple tracking interface
- [x] Add script wrappers (`train_p2p.py`, `eval_p2p.py`, `infer_p2p.py`)
- [x] Add backend parity check harness (initial deterministic path)
- [ ] Implement Phase 2 benchmark reproduction on public datasets
- [ ] Implement Phase 3 adaptation for internal 1.8M + hardware targets
- [ ] Implement Phase 4 integration (ROS2 + Simulator + Docker)

## 6. Current Build Status
Completed in this session:
1. Full PRD and verification docs.
2. Initial executable P2P scaffold (motion tokens, temporal heads, pursuit metrics, CLI).
3. Backend-aware runtime (`mlx|cuda|cpu`) with deterministic parity by default (`model_impl=heuristic`).
4. Script wrappers for train/eval/infer and gated dataset acquisition.
5. YOLO26 detector wrapper + simple centroid tracker interfaces.
6. Unit tests for config/motion/pursuit/pipeline/tracker/train status.
7. Validation run complete: `9 passed`.

Open blockers:
1. Missing public repo from paper.
2. Dataset availability gaps (UAVDT resolution and full mirrors).
3. Torch training path unavailable on current Python 3.14 runtime (`torch_unsupported_python` guard active).
4. Git worktree/remote not guaranteed in this folder.

## 7. Session Log
| Date | Agent | What happened | Next |
|------|-------|---------------|------|
| 2026-04-10 | ANIMA Research Agent | Project scaffolded, mandatory docs created | Read paper, verify, clone repo |
| 2026-04-10 | MALINOIS Autopilot | Paper verified with red flags, PRD upgraded, initial code scaffold + tests created | Run Phase-2 benchmarking once datasets are staged |
| 2026-04-10 | MALINOIS Autopilot | Added detector/tracker, gated data script, train/eval/infer wrappers, and passing tests | Resolve git remote + run Phase-2 on real datasets |
