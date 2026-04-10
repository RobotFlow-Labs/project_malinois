# PRD-03 — Integration with YOLO26 and ROS2

## Goal
Integrate MALINOIS prediction outputs into Wave-10 detection/tracking/runtime stack.

## Upstream Dependencies
1. YOLO26 tracker output schema.
2. ROS2 bridge topic contracts.

## Integration Outputs
1. `p2p/trajectory` topic: future target points.
2. `p2p/feasibility` topic: ISR and per-step reachability.
3. `p2p/state` topic: behavior + intent.

## Runtime Requirements
1. End-to-end latency budget under target deployment constraints.
2. Robust fallback behavior on missing tracks.
3. Clean container startup in simulator environment.
