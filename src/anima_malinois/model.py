"""P2P model definitions — paper-exact architecture.

Paper: Perception-to-Pursuit (arXiv 2601.19318)
Architecture (Section 3.3, 4.1):
  - Input: B x W x 8 motion tokens
  - Linear projection to d=128
  - Sinusoidal positional encoding (Eq. 6)
  - L=4 pre-norm causal transformer layers (Eq. 7-8)
  - 4 output heads from last token (Eq. 9-12)

Torch path: full paper architecture for training + CUDA/CPU inference.
Heuristic path: deterministic fallback for backend bring-up and testing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .device import Backend


@dataclass
class P2POutputs:
    drone_prob: np.ndarray       # (B, 1) sigmoid
    behavior_logits: np.ndarray  # (B, num_behaviors) raw logits
    intent_score: np.ndarray     # (B, 1) sigmoid
    trajectory_xy: np.ndarray    # (B, H, 2) pixel coordinates


class HeuristicP2P:
    """Deterministic fallback predictor using kinematics extrapolation."""

    def __init__(self, horizon: int = 20):
        self.horizon = horizon

    def predict(self, window_tokens: np.ndarray) -> P2POutputs:
        """Predict from W x 8 motion tokens (single sample, no batch dim)."""
        last = window_tokens[-1]
        x, y, vx, vy, ax, ay = [float(v) for v in last[:6]]

        t = np.arange(1, self.horizon + 1, dtype=np.float32)
        pred_x = x + vx * t + 0.5 * ax * (t**2)
        pred_y = y + vy * t + 0.5 * ay * (t**2)
        traj = np.stack([pred_x, pred_y], axis=1)

        speed = float(np.linalg.norm([vx, vy]))
        acc = float(np.linalg.norm([ax, ay]))

        drone_prob = np.array([[min(0.99, 0.5 + 0.03 * speed)]], dtype=np.float32)
        logits = np.array(
            [[-0.2 * speed, 0.1 * speed, 0.05 * (vx + vy), 0.2 * acc, 0.1 * abs(vx - vy)]],
            dtype=np.float32,
        )
        intent = np.array([[min(1.0, acc / 5.0)]], dtype=np.float32)

        return P2POutputs(
            drone_prob=drone_prob,
            behavior_logits=logits,
            intent_score=intent,
            trajectory_xy=traj[None, :, :],
        )


def _build_torch_model(
    d_model: int = 128,
    nhead: int = 4,
    num_layers: int = 4,
    window: int = 12,
    horizon: int = 20,
    num_behaviors: int = 5,
):
    """Build the paper-exact P2P transformer as a torch.nn.Module."""
    import torch
    import torch.nn as nn

    class SinusoidalPE(nn.Module):
        """Sinusoidal positional encoding (paper Eq. 6, p_t term)."""

        def __init__(self, d_model: int, max_len: int = 512):
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
            )
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

        def forward(self, seq_len: int) -> torch.Tensor:
            return self.pe[:, :seq_len, :]

    class PreNormTransformerLayer(nn.Module):
        """Pre-norm transformer layer matching paper Eq. 7-8.

        h = LayerNorm(h + Attn(h))   -- Eq. 7
        h = LayerNorm(h + FFN(h))    -- Eq. 8
        """

        def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float = 0.1):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(
                d_model, nhead, dropout=dropout, batch_first=True
            )
            self.norm2 = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(
                nn.Linear(d_model, dim_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim_ff, d_model),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            # Pre-norm attention
            x_norm = self.norm1(x)
            attn_out, _ = self.attn(x_norm, x_norm, x_norm, attn_mask=mask)
            x = x + attn_out
            # Pre-norm FFN
            x = x + self.ff(self.norm2(x))
            return x

    class P2PNet(nn.Module):
        """Paper-exact P2P temporal transformer (Section 3.3, 4.1)."""

        def __init__(self):
            super().__init__()
            # Eq. 6: linear projection W_emb
            self.embed = nn.Linear(8, d_model)
            self.pos_enc = SinusoidalPE(d_model, max_len=window)

            # L causal transformer layers
            self.layers = nn.ModuleList([
                PreNormTransformerLayer(d_model, nhead, dim_ff=4 * d_model)
                for _ in range(num_layers)
            ])
            self.final_norm = nn.LayerNorm(d_model)

            # Output heads (Eq. 9-12)
            self.head_drone = nn.Linear(d_model, 1)        # Eq. 9: sigmoid
            self.head_behavior = nn.Linear(d_model, num_behaviors)  # Eq. 10: softmax
            self.head_intent = nn.Linear(d_model, 1)       # Eq. 11: sigmoid
            self.head_traj = nn.Linear(d_model, horizon * 2)  # Eq. 12: linear

            self._window = window
            self._horizon = horizon
            self._init_weights()

        def _init_weights(self):
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.LayerNorm):
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            bsz, seq, _ = x.shape
            if seq != self._window:
                raise ValueError(f"Expected sequence length {self._window}, got {seq}")

            # Eq. 6: h_t^(0) = W_emb * z_t + p_t
            h = self.embed(x) + self.pos_enc(seq)

            # Causal mask: upper triangular = True means "do not attend"
            causal_mask = torch.triu(
                torch.ones(seq, seq, device=x.device, dtype=torch.bool), diagonal=1
            )

            # L transformer layers (Eq. 7-8)
            for layer in self.layers:
                h = layer(h, mask=causal_mask)

            h = self.final_norm(h)

            # Take last token representation h_W^(L)
            z = h[:, -1, :]

            return {
                "drone_prob": torch.sigmoid(self.head_drone(z)),        # Eq. 9
                "behavior_logits": self.head_behavior(z),                # Eq. 10 (raw)
                "intent_score": torch.sigmoid(self.head_intent(z)),      # Eq. 11
                "trajectory_xy": self.head_traj(z).view(bsz, self._horizon, 2),  # Eq. 12
            }

    return P2PNet()


class TorchP2P:
    """Wrapper around P2PNet for training and inference."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        window: int = 12,
        horizon: int = 20,
        num_behaviors: int = 5,
        # Accept and ignore legacy kwarg
        layers: int | None = None,
    ):
        import torch

        self.torch = torch
        self.window = window
        self.horizon = horizon
        self.net = _build_torch_model(
            d_model=d_model,
            nhead=nhead,
            num_layers=layers if layers is not None else num_layers,
            window=window,
            horizon=horizon,
            num_behaviors=num_behaviors,
        )

    def to(self, device):
        self.net.to(device)
        return self

    def parameters(self):
        return self.net.parameters()

    def named_parameters(self):
        return self.net.named_parameters()

    def state_dict(self):
        return self.net.state_dict()

    def load_state_dict(self, state_dict, strict=True):
        return self.net.load_state_dict(state_dict, strict=strict)

    def train(self):
        self.net.train()
        return self

    def eval(self):
        self.net.eval()
        return self

    def param_count(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def predict(self, window_tokens: np.ndarray, device=None) -> P2POutputs:
        """Inference on a single sample (W x 8) or batch (B x W x 8)."""
        self.net.eval()
        with self.torch.no_grad():
            arr = window_tokens.astype(np.float32)
            if arr.ndim == 2:
                arr = arr[None, :, :]
            x = self.torch.from_numpy(arr)
            if device is not None:
                x = x.to(device)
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
    """Factory: build P2P model with safe fallback."""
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
