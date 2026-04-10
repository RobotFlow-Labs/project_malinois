# PRD-01 — Reproducibility and Evaluation Protocol

## Goal
Define a reproducible protocol to validate MALINOIS claims against paper and internal baselines.

## Inputs
1. Anti-UAV-RGBT (primary alignment set).
2. VisDrone/UAVDT trajectory subsets.
3. YOLO26 track outputs in normalized format.

## Outputs
1. ADE/FDE/ISR summary tables.
2. Runtime table per backend.
3. Reproducibility verdict (`pass`, `partial`, `fail`) per metric cluster.

## Requirements
1. Fixed seeds and deterministic tokenization.
2. Logged environment metadata.
3. Explicit baseline definitions:
   1. Naive velocity extrapolation.
   2. Constant acceleration extrapolation.
   3. Kalman-based trajectory baseline.
4. Separate reporting for public and internal datasets.
