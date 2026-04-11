"""Tests for P2P model architecture."""
from __future__ import annotations

import numpy as np
import pytest


def test_heuristic_output_shapes():
    from anima_malinois.model import HeuristicP2P

    model = HeuristicP2P(horizon=20)
    tokens = np.random.randn(12, 8).astype(np.float32)
    out = model.predict(tokens)

    assert out.drone_prob.shape == (1, 1)
    assert out.behavior_logits.shape == (1, 5)
    assert out.intent_score.shape == (1, 1)
    assert out.trajectory_xy.shape == (1, 20, 2)


def test_torch_model_output_shapes():
    """Test TorchP2P produces correct output shapes."""
    pytest.importorskip("torch")
    from anima_malinois.model import TorchP2P

    model = TorchP2P(d_model=64, nhead=4, num_layers=2, window=12, horizon=20)
    tokens = np.random.randn(12, 8).astype(np.float32)
    out = model.predict(tokens)

    assert out.drone_prob.shape == (1, 1)
    assert out.behavior_logits.shape == (1, 5)
    assert out.intent_score.shape == (1, 1)
    assert out.trajectory_xy.shape == (1, 20, 2)


def test_torch_model_batch():
    """Test TorchP2P handles batch input."""
    pytest.importorskip("torch")
    from anima_malinois.model import TorchP2P

    model = TorchP2P(d_model=64, nhead=4, num_layers=2, window=12, horizon=20)
    tokens = np.random.randn(4, 12, 8).astype(np.float32)
    out = model.predict(tokens)

    assert out.drone_prob.shape == (4, 1)
    assert out.trajectory_xy.shape == (4, 20, 2)


def test_torch_model_forward_differentiable():
    """Test forward pass produces gradients."""
    torch = pytest.importorskip("torch")
    from anima_malinois.model import TorchP2P

    model = TorchP2P(d_model=64, nhead=4, num_layers=2, window=12, horizon=20)
    model.train()
    x = torch.randn(2, 12, 8, requires_grad=True)
    out = model.net(x)
    loss = out["trajectory_xy"].sum()
    loss.backward()
    assert x.grad is not None


def test_torch_model_param_count():
    """Verify model has reasonable parameter count."""
    pytest.importorskip("torch")
    from anima_malinois.model import TorchP2P

    model = TorchP2P(d_model=128, nhead=4, num_layers=4, window=12, horizon=20)
    count = model.param_count()
    assert count > 100_000  # Should be ~270K
    assert count < 1_000_000  # Not too large


def test_build_model_factory():
    from anima_malinois.device import Backend
    from anima_malinois.model import HeuristicP2P, build_model

    model = build_model(Backend.CPU, implementation="heuristic", horizon=20)
    assert isinstance(model, HeuristicP2P)


def test_drone_prob_bounded():
    from anima_malinois.model import HeuristicP2P

    model = HeuristicP2P(horizon=20)
    tokens = np.random.randn(12, 8).astype(np.float32)
    out = model.predict(tokens)
    assert 0.0 <= out.drone_prob[0, 0] <= 1.0
    assert 0.0 <= out.intent_score[0, 0] <= 1.0
