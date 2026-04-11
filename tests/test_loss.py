"""Tests for multi-task loss."""
from __future__ import annotations

import pytest


def test_loss_forward():
    """Test loss computes and returns components."""
    torch = pytest.importorskip("torch")
    from anima_malinois.loss import P2PMultiTaskLoss

    criterion = P2PMultiTaskLoss(w_drone=1.0, w_behavior=1.0, w_intent=0.5, w_traj=0.5)

    pred = {
        "drone_prob": torch.sigmoid(torch.randn(4, 1, requires_grad=True)),
        "behavior_logits": torch.randn(4, 5, requires_grad=True),
        "intent_score": torch.sigmoid(torch.randn(4, 1, requires_grad=True)),
        "trajectory_xy": torch.randn(4, 20, 2, requires_grad=True),
    }
    targets = {
        "drone_label": torch.ones(4),
        "behavior_label": torch.randint(0, 5, (4,)),
        "intent_label": torch.rand(4),
        "future_xy": torch.randn(4, 20, 2),
    }

    loss, components = criterion(pred, targets)
    assert loss.requires_grad
    assert loss.item() > 0
    assert "loss_total" in components
    assert "loss_drone" in components
    assert "loss_traj" in components


def test_loss_weights():
    """Verify loss weights affect total."""
    torch = pytest.importorskip("torch")
    from anima_malinois.loss import P2PMultiTaskLoss

    pred = {
        "drone_prob": torch.tensor([[0.5]]),
        "behavior_logits": torch.randn(1, 5),
        "intent_score": torch.tensor([[0.5]]),
        "trajectory_xy": torch.randn(1, 20, 2),
    }
    targets = {
        "drone_label": torch.ones(1),
        "behavior_label": torch.zeros(1, dtype=torch.long),
        "intent_label": torch.ones(1),
        "future_xy": torch.randn(1, 20, 2),
    }

    loss_equal = P2PMultiTaskLoss(1.0, 1.0, 1.0, 1.0)
    loss_traj_heavy = P2PMultiTaskLoss(0.1, 0.1, 0.1, 10.0)

    _, c1 = loss_equal(pred, targets)
    _, c2 = loss_traj_heavy(pred, targets)

    # With higher traj weight, total should be different
    assert c1["loss_total"] != c2["loss_total"]
