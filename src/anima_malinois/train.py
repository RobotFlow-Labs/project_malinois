"""Production training pipeline for P2P.

Paper (Section 4.1):
  - AdamW optimizer, lr=1e-3, weight_decay=1e-4
  - Batch size 128, 50 epochs
  - Gradient clipping max_norm=1.0
  - Loss weights: w_d=1.0, w_b=1.0, w_i=0.5, w_t=0.5

Features:
  - Cosine annealing LR with linear warmup
  - Early stopping with patience
  - Checkpoint save/resume
  - TensorBoard logging
  - bf16 mixed precision on CUDA
  - nohup-safe (no interactive prompts)
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import AppConfig, load_config
from .dataset import build_dataloaders
from .device import Backend, detect_backend, get_torch_device
from .loss import P2PMultiTaskLoss
from .model import TorchP2P

logger = logging.getLogger(__name__)


def _set_seed(seed: int = 42):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _cosine_lr(optimizer, epoch: int, total_epochs: int, warmup_epochs: int,
               base_lr: float, min_lr: float):
    """Cosine annealing with linear warmup."""
    if epoch < warmup_epochs:
        lr = base_lr * (epoch + 1) / warmup_epochs
    else:
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))

    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0

    def step(self, val_loss: float) -> bool:
        """Returns True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


class CheckpointManager:
    """Keep only the N best checkpoints by val_loss."""

    def __init__(self, save_dir: Path, keep: int = 2, project: str = "project_malinois"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.keep = keep
        self.project = project
        self.saved: list[tuple[float, Path]] = []

    def save(
        self,
        model: TorchP2P,
        optimizer,
        epoch: int,
        val_loss: float,
        config: dict,
        version: str = "v1",
    ) -> Path:
        fname = f"{self.project}_cuda_{version}_epoch{epoch:03d}_val{val_loss:.4f}.pth"
        path = self.save_dir / fname

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "config": config,
        }, path)

        self.saved.append((val_loss, path))
        self.saved.sort(key=lambda x: x[0])

        # Remove old checkpoints beyond keep limit
        while len(self.saved) > self.keep:
            _, old_path = self.saved.pop()
            if old_path.exists():
                old_path.unlink()
                logger.info("Removed old checkpoint: %s", old_path.name)

        return path

    @property
    def best_path(self) -> Path | None:
        if self.saved:
            return self.saved[0][1]
        return None


def train(
    cfg: AppConfig | None = None,
    config_path: str | None = None,
    dataset_name: str = "synthetic",
    dataset_root: str = "",
    resume_from: str | None = None,
    gpu_id: int | None = None,
    seed: int = 42,
):
    """Full training loop.

    Args:
        cfg: pre-loaded config (or load from config_path)
        config_path: path to TOML config
        dataset_name: 'synthetic', 'anti_uav', 'visdrone', 'uavdt'
        dataset_root: root path for dataset
        resume_from: checkpoint path to resume from
        gpu_id: specific GPU ID (sets CUDA_VISIBLE_DEVICES)
        seed: random seed
    """
    if cfg is None:
        cfg = load_config(config_path)

    _set_seed(seed)
    tc = cfg.training

    # Device setup
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    backend = detect_backend(cfg.compute.backend)
    device = get_torch_device(backend)
    use_amp = backend == Backend.CUDA and torch.cuda.is_bf16_supported()
    logger.info("Device: %s, AMP (bf16): %s", device, use_amp)

    # Batch size
    if backend == Backend.CUDA:
        batch_size = cfg.compute.batch_size_cuda
    else:
        batch_size = cfg.compute.batch_size_mlx

    # Build data
    train_loader, val_loader, data_info = build_dataloaders(
        dataset_name=dataset_name,
        dataset_root=dataset_root,
        window=tc.window,
        horizon=tc.horizon,
        step=tc.slide_step,
        batch_size=batch_size,
        seed=seed,
    )
    logger.info("Data: %s", data_info)

    if len(train_loader) == 0:
        raise RuntimeError("No training data available. Check dataset paths.")

    # Build model
    model = TorchP2P(
        d_model=tc.d_model,
        nhead=tc.nhead,
        num_layers=tc.num_layers,
        window=tc.window,
        horizon=tc.horizon,
        num_behaviors=tc.num_behaviors,
    ).to(device)
    logger.info("Model params: %d", model.param_count())

    # Loss
    criterion = P2PMultiTaskLoss(
        w_drone=tc.w_drone,
        w_behavior=tc.w_behavior,
        w_intent=tc.w_intent,
        w_traj=tc.w_traj,
    )

    # Optimizer (paper: AdamW, lr=1e-3, weight_decay=1e-4)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay,
    )

    # Scaler for mixed precision
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Resume
    start_epoch = 0
    if resume_from:
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        logger.info("Resumed from %s (epoch %d)", resume_from, start_epoch)

    # Checkpoint + early stopping
    ckpt_mgr = CheckpointManager(cfg.checkpoint_dir, keep=2)
    early_stop = EarlyStopping(patience=tc.patience, min_delta=tc.min_delta)

    # TensorBoard
    tb_writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        cfg.tensorboard_dir.mkdir(parents=True, exist_ok=True)
        tb_writer = SummaryWriter(str(cfg.tensorboard_dir))
    except ImportError:
        logger.warning("TensorBoard not available, skipping TB logging")

    # Logging
    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    history_path = cfg.log_dir / "training_history.json"
    history: list[dict] = []

    warmup_epochs = max(1, int(tc.epochs * tc.warmup_fraction))
    total_epochs = tc.epochs

    logger.info("Starting training: %d epochs, batch_size=%d, lr=%s",
                total_epochs, batch_size, tc.lr)

    for epoch in range(start_epoch, total_epochs):
        t0 = time.time()

        # LR schedule
        lr = _cosine_lr(optimizer, epoch, total_epochs, warmup_epochs, tc.lr, tc.min_lr)

        # --- Train ---
        model.train()
        train_losses = []

        for batch in train_loader:
            x = batch["tokens"].to(device)
            targets = {
                "future_xy": batch["future_xy"].to(device),
                "drone_label": batch["drone_label"].to(device),
                "behavior_label": batch["behavior_label"].to(device),
                "intent_label": batch["intent_label"].to(device),
            }

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pred = model.net(x)
                loss, components = criterion(pred, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=tc.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            train_losses.append(components)

        # Aggregate train metrics
        avg_train = {k: np.mean([d[k] for d in train_losses]) for k in train_losses[0]}

        # --- Validate ---
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch["tokens"].to(device)
                targets = {
                    "future_xy": batch["future_xy"].to(device),
                    "drone_label": batch["drone_label"].to(device),
                    "behavior_label": batch["behavior_label"].to(device),
                    "intent_label": batch["intent_label"].to(device),
                }
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    pred = model.net(x)
                    _, components = criterion(pred, targets)
                val_losses.append(components)

        if val_losses:
            avg_val = {k: np.mean([d[k] for d in val_losses]) for k in val_losses[0]}
        else:
            avg_val = avg_train

        elapsed = time.time() - t0

        # Log
        log_msg = (
            f"[Epoch {epoch + 1}/{total_epochs}] "
            f"train_loss={avg_train['loss_total']:.4f} "
            f"val_loss={avg_val['loss_total']:.4f} "
            f"lr={lr:.2e} "
            f"time={elapsed:.1f}s"
        )
        logger.info(log_msg)
        print(log_msg, flush=True)

        # TensorBoard
        if tb_writer:
            tb_writer.add_scalar("loss/train_total", avg_train["loss_total"], epoch)
            tb_writer.add_scalar("loss/val_total", avg_val["loss_total"], epoch)
            for k in ("loss_drone", "loss_behavior", "loss_intent", "loss_traj"):
                tb_writer.add_scalar(f"loss/train_{k}", avg_train[k], epoch)
                tb_writer.add_scalar(f"loss/val_{k}", avg_val[k], epoch)
            tb_writer.add_scalar("lr", lr, epoch)

        # History
        entry = {
            "epoch": epoch + 1,
            "lr": lr,
            "elapsed_s": elapsed,
            **{f"train_{k}": float(v) for k, v in avg_train.items()},
            **{f"val_{k}": float(v) for k, v in avg_val.items()},
        }
        history.append(entry)

        # Save history incrementally
        with open(history_path, "w") as f:
            json.dump(history, f, indent=2)

        # Checkpoint (save if best)
        val_total = avg_val["loss_total"]
        ckpt_mgr.save(model, optimizer, epoch, val_total, cfg.model_dump())

        # Early stopping
        if early_stop.step(val_total):
            logger.info("Early stopping at epoch %d (patience=%d)", epoch + 1, tc.patience)
            print(f"Early stopping at epoch {epoch + 1}", flush=True)
            break

    # Cleanup
    if tb_writer:
        tb_writer.close()

    best = ckpt_mgr.best_path
    logger.info("Training complete. Best checkpoint: %s", best)

    return {
        "best_checkpoint": str(best) if best else None,
        "epochs_trained": len(history),
        "final_train_loss": history[-1]["train_loss_total"] if history else None,
        "final_val_loss": history[-1]["val_loss_total"] if history else None,
        "history_path": str(history_path),
    }


# ---------------------------------------------------------------------------
# Backward compat: synthetic quick-train for tests
# ---------------------------------------------------------------------------


def train_synthetic(backend: str = "cpu", epochs: int = 2, batch_size: int = 8):
    """Quick synthetic training for smoke tests."""
    import sys

    from .device import Backend

    resolved = detect_backend(backend)
    if resolved not in {Backend.CPU, Backend.CUDA}:
        return {"backend": resolved.value, "trained": False, "reason": "torch_only"}

    if sys.version_info >= (3, 13):
        return {"backend": resolved.value, "trained": False, "reason": "torch_unsupported_python"}

    try:
        from .dataset import generate_synthetic_samples
        from .loss import P2PMultiTaskLoss

        device = get_torch_device(resolved)
        model = TorchP2P().to(device)
        criterion = P2PMultiTaskLoss()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

        samples = generate_synthetic_samples(n_sequences=10, seed=42)
        if not samples:
            return {"backend": resolved.value, "trained": False, "reason": "no_samples"}

        history = []
        for _ep in range(epochs):
            # Mini-batch from samples
            idxs = np.random.choice(len(samples), min(batch_size, len(samples)), replace=False)
            batch_tokens = torch.from_numpy(
                np.stack([samples[i]["tokens"] for i in idxs])
            ).to(device)
            targets = {
                "future_xy": torch.from_numpy(
                    np.stack([samples[i]["future_xy"] for i in idxs])
                ).to(device),
                "drone_label": torch.tensor(
                    [samples[i]["drone_label"] for i in idxs], dtype=torch.float32
                ).to(device),
                "behavior_label": torch.tensor(
                    [samples[i]["behavior_label"] for i in idxs], dtype=torch.int64
                ).to(device),
                "intent_label": torch.tensor(
                    [samples[i]["intent_label"] for i in idxs], dtype=torch.float32
                ).to(device),
            }

            pred = model.net(batch_tokens)
            loss, _ = criterion(pred, targets)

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
            "param_count": model.param_count(),
        }
    except Exception as e:
        return {"backend": resolved.value, "trained": False, "reason": str(e)}
