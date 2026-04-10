"""P2P model definitions.

Torch path implements the paper-inspired temporal architecture.
Heuristic path provides backend-safe bring-up behavior.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .device import Backend


@dataclass
class P2POutputs:
    drone_prob: np.ndarray
    behavior_logits: np.ndarray
    intent_score: np.ndarray
    trajectory_xy: np.ndarray


class HeuristicP2P:
    """Deterministic fallback predictor for backend bring-up and testing."""

    def __init__(self, horizon: int = 20):
        self.horizon = horizon

    def predict(self, window_tokens: np.ndarray) -> P2POutputs:
        """Predict outputs from W x 8 motion tokens."""
        last = window_tokens[-1]
        x, y, vx, vy, ax, ay = [float(v) for v in last[:6]]

        t = np.arange(1, self.horizon + 1, dtype=np.float32)
        pred_x = x + vx * t + 0.5 * ax * (t**2)
        pred_y = y + vy * t + 0.5 * ay * (t**2)
        traj = np.stack([pred_x, pred_y], axis=1)

        speed = float(np.linalg.norm([vx, vy]))
        acc = float(np.linalg.norm([ax, ay]))

        drone_prob = np.array([[min(0.99, 0.5 + 0.03 * speed)]], dtype=np.float32)

        # behavior logits order: hover, loiter, approach, evade, pass-by
        logits = np.array(
            [[-0.2 * speed, 0.1 * speed, 0.05 * (vx + vy), 0.2 * acc, 0.1 * abs(vx - vy)]],
            dtype=np.float32,
        )
        intent = np.array([[acc]], dtype=np.float32)

        return P2POutputs(
            drone_prob=drone_prob,
            behavior_logits=logits,
            intent_score=intent,
            trajectory_xy=traj[None, :, :],
        )


class TorchP2P:
    """Paper-inspired causal temporal model using torch."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        nhead: int = 4,
        layers: int = 4,
        window: int = 12,
        horizon: int = 20,
        num_behaviors: int = 5,
    ):
        import torch
        import torch.nn as nn

        self.torch = torch
        self.window = window
        self.horizon = horizon

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Linear(8, d_model)
                self.pos = nn.Parameter(torch.zeros(1, window, d_model))
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=4 * d_model,
                    batch_first=True,
                    activation="gelu",
                )
                self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
                self.drone = nn.Linear(d_model, 1)
                self.behavior = nn.Linear(d_model, num_behaviors)
                self.intent = nn.Linear(d_model, 1)
                self.traj = nn.Linear(d_model, horizon * 2)

            def forward(self, x):
                bsz, seq, _ = x.shape
                if seq != window:
                    raise ValueError(f"Expected sequence length {window}, got {seq}")

                h = self.embed(x) + self.pos[:, :seq, :]
                mask = torch.triu(torch.ones(seq, seq, device=x.device), diagonal=1).bool()
                h = self.encoder(h, mask=mask)
                z = h[:, -1, :]
                out = {
                    "drone_prob": torch.sigmoid(self.drone(z)),
                    "behavior_logits": self.behavior(z),
                    "intent_score": self.intent(z),
                    "trajectory_xy": self.traj(z).view(bsz, horizon, 2),
                }
                return out

        self.net = _Net()

    def to(self, device):
        self.net.to(device)
        return self

    def parameters(self):
        return self.net.parameters()

    def train(self):
        self.net.train()

    def eval(self):
        self.net.eval()

    def predict(self, window_tokens: np.ndarray, device) -> P2POutputs:
        self.net.eval()
        with self.torch.no_grad():
            x = self.torch.from_numpy(window_tokens.astype(np.float32)).unsqueeze(0).to(device)
            y = self.net(x)
            return P2POutputs(
                drone_prob=y["drone_prob"].cpu().numpy(),
                behavior_logits=y["behavior_logits"].cpu().numpy(),
                intent_score=y["intent_score"].cpu().numpy(),
                trajectory_xy=y["trajectory_xy"].cpu().numpy(),
            )


def build_model(
    backend: Backend,
    *,
    implementation: str = "heuristic",
    **kwargs,
):
    """Factory with safe fallback on unsupported runtime stacks."""
    if implementation == "heuristic":
        return HeuristicP2P(horizon=kwargs.get("horizon", 20))

    if implementation == "torch":
        if backend in {Backend.CUDA, Backend.CPU}:
            try:
                return TorchP2P(**kwargs)
            except Exception:
                return HeuristicP2P(horizon=kwargs.get("horizon", 20))
        return HeuristicP2P(horizon=kwargs.get("horizon", 20))

    raise ValueError(f"Unsupported model implementation: {implementation}")
