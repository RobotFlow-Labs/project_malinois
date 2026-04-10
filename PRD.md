# MALINOIS PRD — Perception-to-Pursuit (P2P) for UAV Defense
## ANIMA Wave-10 WARDOG Module #3

Status: Active Development (Initial Build)
Version: 1.0
Date: 2026-04-10
Codename: MALINOIS
Paper: Perception-to-Pursuit: Track-Centric Temporal Reasoning for Open-World Drone Detection and Autonomous Chasing
ArXiv: https://arxiv.org/abs/2601.19318
Reference repo: None public
Primary detector baseline: YOLO26 (mandatory for all detection-facing interfaces)

## 1. Product Goal
Build a deployable perception-to-pursuit module for autonomous anti-UAV response that:
1. Detects drone targets (YOLO26 path).
2. Tracks drone kinematics over time.
3. Predicts short-horizon target trajectory with temporal reasoning.
4. Scores whether predicted trajectories are physically interceptable.
5. Outputs pursuit-ready target waypoints for ROS2/Gazebo integration.

This module must remain dual-compute compatible (MLX + CUDA) and be extensible to the internal 1.8M UAV dataset pipeline.

## 2. Scope
In scope:
1. Initial implementation of the P2P-style track-centric temporal model and pursuit feasibility metrics.
2. Unified backend selection and CLI entrypoints (`--backend mlx|cuda|cpu`).
3. Reproducibility-first documentation, constraints, and risk tracking.
4. Initial synthetic training/evaluation loop and unit tests.

Out of scope for this initial pass:
1. Full-scale training on 1.8M dataset.
2. Production ROS2 runtime node and real hardware integration.
3. End-to-end detector training (delegated to shared YOLO26 effort).

## 3. Paper Verification (Hard Gate Outcome)
### 3.1 Source authenticity
1. ArXiv paper exists and is accessible: `2601.19318` (v1 Jan 27, 2026; v2 Feb 19, 2026).
2. DOI exists via arXiv DataCite: `10.48550/arXiv.2601.19318`.
3. Local PDF matches arXiv title/author/version metadata.

### 3.2 Reproducibility signal
1. Public reference code: not provided.
2. OpenAlex citation count: 0 as of 2026-04-10.
3. Independent reproduction evidence: none found.
4. Dataset references are mostly accessible (Anti-UAV via Google Drive/Baidu links in dataset repo), but some URLs in project docs are stale or not resolvable from this environment.

### 3.3 Red flags (documented, not a kill)
1. Claims are strong relative to weak baselines (tracking-only linear extrapolation), with no code release.
2. ISR gain (597x) is driven by near-zero baseline ISR, which requires independent verification.
3. Evaluation appears single-dataset/single-setup with limited cross-benchmark evidence.

Decision: Proceed as ADAPTIVE IMPLEMENTATION, not strict reproduction. Use paper architecture/methodology while enforcing our own evaluation protocol and guardrails.

## 4. Functional Requirements
### FR-1 Input contract
1. Accept tracked bounding-box sequence `(x, y, w, h)` at frame rate `fps`.
2. Support variable sequence lengths; model consumes fixed window `W=12` with deterministic padding.

### FR-2 Motion tokenization
1. Convert track windows into 8D motion tokens: `[x, y, vx, vy, ax, ay, s, sigma]`.
2. Ensure deterministic extraction independent of backend.

### FR-3 Temporal reasoning model
1. Implement causal temporal model with multi-head attention and horizon prediction.
2. Output heads:
   1. Drone probability.
   2. Behavior class logits (5 classes).
   3. Intent score.
   4. Horizon trajectory (`H x 2`, default `H=20`).

### FR-4 Pursuit feasibility
1. Implement ISR-compatible feasibility computation using constrained interceptor dynamics (`vmax`, `amax`).
2. Report per-step feasibility and aggregate ISR.

### FR-5 Dual-compute runtime
1. All entrypoints expose `--backend mlx|cuda|cpu`.
2. Auto mode resolves in order: MLX -> CUDA -> CPU.
3. Backend parity checks supported through deterministic math paths and tests.

### FR-6 CLI and script entrypoints
1. `python -m anima_malinois` runs pipeline demo.
2. Training, eval, inference scripts available under `scripts/` with backend flags.

### FR-7 Dataset handling
1. `scripts/download_data.sh` must check shared volume first.
2. Download execution must be explicit (no automatic downloads).
3. Missing datasets produce actionable instructions.

## 5. Non-Functional Requirements
1. Reproducibility: deterministic seed path for synthetic runs.
2. Safety: no writes to shared dataset roots except project-local staging.
3. Performance target (initial): model inference sub-10ms on GPU for single track window.
4. Logging: concise structured logs for backend, config, and metrics.

## 6. System Architecture
1. Detector interface (YOLO26 contract): provides per-frame detections/tracks.
2. Motion tokenizer: creates 8D tokens from track history.
3. Temporal model: predicts behavior/intent/trajectory.
4. Pursuit metrics: computes reachability + ISR.
5. Pipeline orchestrator: merges outputs into pursuit-ready packet.

Implementation modules:
1. `device.py`: backend detection and validation.
2. `config.py`: TOML + Pydantic config model.
3. `motion.py`: motion token extraction.
4. `model.py`: temporal model (torch path + backend-safe fallback).
5. `detector.py`: YOLO26 detector wrapper.
6. `tracker.py`: simple centroid tracking interface for early-stage integration.
7. `pursuit.py`: reachability/ISR metrics.
8. `pipeline.py`: end-to-end orchestration.
9. `train.py`: initial synthetic training/eval utilities.

## 7. Data Plan
Primary training/eval trajectory:
1. Internal 1.8M UAV dataset (phase-gated).
2. VisDrone DET/VID/MOT/SOT subsets.
3. UAVDT tracking benchmark.
4. Anti-UAV-RGBT for alignment with paper claims.
5. Optional adapters: DroneVehicle, SeaDronesSee.

## 8. Evaluation Plan
Core metrics:
1. ADE/FDE for trajectory.
2. ISR for pursuit feasibility.
3. Drone classification accuracy.
4. Runtime latency/FPS per backend.

Acceptance criteria for initial milestone:
1. End-to-end pipeline executes with synthetic data on CPU/CUDA/MLX paths (where backend available).
2. Unit tests pass for device, motion tokens, and pursuit math.
3. PRD and reproducibility documents capture unresolved risks.

## 9. Dependencies
1. YOLO26 baseline output contract (external dependency).
2. Dataset access and legal/licensing validation.
3. CUDA runtime for full training on Vast.ai.
4. MLX runtime for Apple Silicon parity.

## 10. Risks and Mitigations
1. No public code from paper.
   Mitigation: modular re-implementation + ablation-ready test harness.
2. Metric inflation due weak baselines.
   Mitigation: add stronger baselines in Phase 2.
3. Dataset URL churn/unavailability.
   Mitigation: shared-volume-first registry + explicit mirrors.
4. Backend divergence.
   Mitigation: deterministic token/pursuit computations and parity tests.
5. Python runtime incompatibility with torch wheels on bleeding-edge versions.
   Mitigation: explicit guard (`torch_unsupported_python`) and fallback deterministic path.

## 11. Milestones
1. M1 (current): verified paper status, full PRD, initial code scaffold, tests.
2. M2: ingest public datasets and run first realistic benchmark pass.
3. M3: integrate YOLO26 detections and evaluate end-to-end ISR.
4. M4: ROS2/Gazebo integration and demo packaging.

## 12. Deliverables
1. Full PRD and verification report.
2. Initial executable P2P codebase with backend-aware pipeline.
3. Dataset acquisition script with dry-run-safe behavior.
4. Unit tests and run instructions.
