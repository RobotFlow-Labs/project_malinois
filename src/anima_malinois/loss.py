"""Multi-task loss for P2P training (paper Section 3.4, Eq. 13-17)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as functional


class P2PMultiTaskLoss(nn.Module):
    """Combined loss matching paper Eq. 13:

    L = w_d * L_drone + w_b * L_behavior + w_i * L_intent + w_t * L_traj

    Where:
      L_drone    = Binary cross-entropy (Eq. 14)
      L_behavior = Categorical cross-entropy (Eq. 15)
      L_intent   = Mean squared error (Eq. 16)
      L_traj     = Smooth L1 over horizon H (Eq. 17)
    """

    def __init__(
        self,
        w_drone: float = 1.0,
        w_behavior: float = 1.0,
        w_intent: float = 0.5,
        w_traj: float = 0.5,
    ):
        super().__init__()
        self.w_drone = w_drone
        self.w_behavior = w_behavior
        self.w_intent = w_intent
        self.w_traj = w_traj

    def forward(
        self,
        pred: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Eq. 14: Binary cross-entropy for drone classification
        l_drone = functional.binary_cross_entropy(
            pred["drone_prob"],
            targets["drone_label"].unsqueeze(-1),
        )

        # Eq. 15: Cross-entropy for behavior classification
        l_behavior = functional.cross_entropy(
            pred["behavior_logits"],
            targets["behavior_label"],
        )

        # Eq. 16: MSE for intent regression
        l_intent = functional.mse_loss(
            pred["intent_score"],
            targets["intent_label"].unsqueeze(-1),
        )

        # Eq. 17: Smooth L1 for trajectory prediction
        l_traj = functional.smooth_l1_loss(pred["trajectory_xy"], targets["future_xy"])

        # Eq. 13: Weighted combination
        total = (
            self.w_drone * l_drone
            + self.w_behavior * l_behavior
            + self.w_intent * l_intent
            + self.w_traj * l_traj
        )

        components = {
            "loss_drone": l_drone.item(),
            "loss_behavior": l_behavior.item(),
            "loss_intent": l_intent.item(),
            "loss_traj": l_traj.item(),
            "loss_total": total.item(),
        }

        return total, components
