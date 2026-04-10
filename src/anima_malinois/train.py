"""Initial synthetic training/eval utilities."""
from __future__ import annotations

import sys

import numpy as np

from .device import Backend, detect_backend, get_torch_device
from .model import TorchP2P
from .motion import motion_tokens
from .pipeline import synthetic_track


def synthetic_batch(batch_size: int, window: int, horizon: int):
    x_list = []
    y_traj = []
    y_drone = []
    y_behavior = []
    y_intent = []

    for _ in range(batch_size):
        track = synthetic_track(length=window + horizon)
        tok = motion_tokens(track[:window])
        fut = track[window : window + horizon, :2] + 0.5 * track[window : window + horizon, 2:4]

        x_list.append(tok)
        y_traj.append(fut.astype(np.float32))
        y_drone.append([1.0])
        y_behavior.append(np.random.randint(0, 5))
        y_intent.append([np.linalg.norm(tok[-1, 4:6])])

    return {
        "x": np.stack(x_list, axis=0).astype(np.float32),
        "traj": np.stack(y_traj, axis=0).astype(np.float32),
        "drone": np.asarray(y_drone, dtype=np.float32),
        "behavior": np.asarray(y_behavior, dtype=np.int64),
        "intent": np.asarray(y_intent, dtype=np.float32),
    }


def train_synthetic(backend: str = "cpu", epochs: int = 2, batch_size: int = 8):
    resolved = detect_backend(backend)
    if resolved not in {Backend.CPU, Backend.CUDA}:
        return {
            "backend": resolved.value,
            "trained": False,
            "reason": "Synthetic trainer currently uses torch path only.",
        }

    # Torch wheels are not generally available/stable on Python 3.13+ yet.
    if sys.version_info >= (3, 13):
        return {
            "backend": resolved.value,
            "trained": False,
            "reason": "torch_unsupported_python",
        }

    try:
        import torch
        import torch.nn.functional as F
    except Exception:
        return {
            "backend": resolved.value,
            "trained": False,
            "reason": "torch_not_available",
        }

    model = TorchP2P()
    device = get_torch_device(resolved)
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    history = []
    for _epoch in range(epochs):
        batch = synthetic_batch(batch_size, window=12, horizon=20)
        x = torch.from_numpy(batch["x"]).to(device)
        y_traj = torch.from_numpy(batch["traj"]).to(device)
        y_drone = torch.from_numpy(batch["drone"]).to(device)
        y_behavior = torch.from_numpy(batch["behavior"]).to(device)
        y_intent = torch.from_numpy(batch["intent"]).to(device)

        pred = model.net(x)
        l_drone = F.binary_cross_entropy(pred["drone_prob"], y_drone)
        l_behavior = F.cross_entropy(pred["behavior_logits"], y_behavior)
        l_intent = F.mse_loss(pred["intent_score"], y_intent)
        l_traj = F.smooth_l1_loss(pred["trajectory_xy"], y_traj)
        loss = l_drone + l_behavior + 0.5 * l_intent + 0.5 * l_traj

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

        history.append(float(loss.item()))

    return {
        "backend": resolved.value,
        "trained": True,
        "epochs": epochs,
        "loss_history": history,
        "final_loss": history[-1],
    }
