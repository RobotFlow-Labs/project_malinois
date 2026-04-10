# MALINOIS — Design & Implementation TODO

Paper: Perception-to-Pursuit: Track-Centric Temporal Reasoning (P2P)
ArXiv: https://arxiv.org/abs/2601.19318
Defense Score: 41/50 | Tier: T1

## Paper Verification
- [x] Read paper fully
- [x] Clone reference repo (if exists): None public
- [x] Run reference repo demo/tests (N/A)
- [x] Identify gaps vs our hardware
- [x] Document: take / skip / adapt
- [x] Verdict: VERIFIED-WITH-RED-FLAGS

## Architecture Design
- [x] Define input/output interfaces
- [x] Map dependencies to other wave modules
- [x] Choose backbone models
- [x] Design config schema (Pydantic)
- [x] Write architecture in PRD

## Phase 1 — Scaffold
- [x] pyproject.toml with dependencies
- [x] src/anima_malinois package structure
- [x] Config loading (TOML + Pydantic)
- [x] Motion token extraction module
- [x] Pursuit feasibility metric module (ISR)
- [x] Temporal model interface + initial implementation
- [x] Synthetic training/eval scaffolding
- [x] Unit test skeleton and core tests
- [x] Docker setup kept compatible

## Phase 2 — Paper Reproduction
- [ ] Stage Anti-UAV-RGBT and public datasets
- [ ] Implement stronger baseline comparisons (beyond naive velocity)
- [ ] Run benchmark reproduction protocol
- [ ] Evaluate ADE/FDE/ISR against paper claims
- [ ] Document gaps and calibration steps

## Phase 3 — Hardware Adaptation
- [x] Integrate YOLO26 detector outputs into P2P input contract (initial wrapper + tracker interface)
- [ ] Validate MLX path on Mac Studio
- [ ] Validate CUDA path on Vast.ai GPU
- [x] Add backend parity checks with tolerance thresholds (initial deterministic parity harness)
- [ ] Publish latency + throughput benchmark report

## Phase 4 — Integration
- [ ] ROS2 node (topic pub/sub)
- [ ] Simulator bridge (Gazebo)
- [ ] Docker runtime validation for GPU mode
- [ ] API endpoints for stack composition
- [ ] Integration tests
- [ ] Shenzhen demo checklist
