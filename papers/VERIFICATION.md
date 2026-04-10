# MALINOIS Paper Verification Report

Paper: Perception-to-Pursuit: Track-Centric Temporal Reasoning for Open-World Drone Detection and Autonomous Chasing
ArXiv: https://arxiv.org/abs/2601.19318
Date checked: 2026-04-10

## Verification Checklist Outcome
1. Read paper completely: PASS
2. Reference repo exists and runs: FAIL (no public repo found)
3. Reported datasets accessible: PARTIAL
4. Claimed metrics plausible: PARTIAL (method plausible, but baseline design is weak and unverified)
5. Independent reproductions/citations: FAIL (none found)

## Evidence
1. ArXiv metadata confirms paper exists (`v1` 2026-01-27, `v2` 2026-02-19).
2. DOI present: https://doi.org/10.48550/arXiv.2601.19318
3. OpenAlex record exists with `cited_by_count = 0`.
4. Anti-UAV dataset repo exists (`ucas-vg/Anti-UAV`) and provides Google Drive/Baidu links.
5. VisDrone dataset repo exists with direct download links.
6. No public code artifact was discovered tied to this paper.

## Red Flags for CTO Review
1. No source code for reproduction despite strong claims.
2. Improvement claims are mostly against very weak tracking-only baselines.
3. ISR headline gain (597x) comes from near-zero baseline ISR and needs independent benchmarking.
4. Evaluation appears narrow (single benchmark setup), so generalization risk is high.

## Decision
Proceed with adaptive implementation.
- Use paper architecture as reference.
- Do not claim strict reproduction yet.
- Require Phase-2 benchmarking against stronger baselines before promotion.

KILLED decision: NO (paper still useful as an architecture seed).
