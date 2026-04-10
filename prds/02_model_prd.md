# PRD-02 — P2P Model Implementation

## Goal
Implement the core track-centric temporal predictor and pursuit-feasibility heads.

## Model Contract
1. Input: `B x W x 8` motion token tensor.
2. Output:
   1. `drone_prob`: `B x 1`
   2. `behavior_logits`: `B x 5`
   3. `intent_score`: `B x 1`
   4. `trajectory`: `B x H x 2`

## Architecture
1. Token embedding layer.
2. Causal temporal encoder.
3. Multi-head prediction branches.
4. Backward-compatible heuristic fallback for backend bring-up.

## Constraints
1. Backend flag on all execution paths.
2. Deterministic preprocessing shared by all backends.
3. ISR computation included in eval outputs.
