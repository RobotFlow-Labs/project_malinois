"""Dataset loading for P2P training and evaluation.

Paper (Section 4.1):
  - Anti-UAV-RGBT: 226 sequences (160 train, 67 val)
  - 40,458 training examples via sliding window (step=5 frames)
  - Window W=12, Horizon H=20 → each sample needs W+H=32 consecutive frames

Supported datasets:
  1. Anti-UAV-RGBT (primary — paper benchmark)
  2. VisDrone (DET/VID/MOT)
  3. UAVDT
  4. Synthetic (for smoke tests)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from .motion import MotionSpec, motion_tokens

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sliding window extraction (paper Section 4.1)
# ---------------------------------------------------------------------------


def sliding_windows(
    boxes_xywh: np.ndarray,
    window: int = 12,
    horizon: int = 20,
    step: int = 5,
    labels: dict | None = None,
) -> list[dict]:
    """Extract sliding window samples from a sequence of bounding boxes.

    Each sample contains:
      - tokens: (W, 8) motion tokens from frames [i : i+W]
      - future_xy: (H, 2) ground truth future center positions
      - drone_label: 1.0 (all sequences are drone tracks)
      - behavior_label: int 0-4 if available, else 0
      - intent_label: float acceleration magnitude

    Args:
        boxes_xywh: (T, 4) bounding boxes in xywh format
        window: motion token window size W
        horizon: prediction horizon H
        step: sliding window step size
        labels: optional dict with 'behavior' (int) per sequence
    """
    total_needed = window + horizon
    if len(boxes_xywh) < total_needed:
        return []

    # Pre-compute all motion tokens for the full sequence
    all_tokens = motion_tokens(boxes_xywh, MotionSpec(window=window))

    # Pre-compute centers for future positions
    w = boxes_xywh[:, 2]
    h = boxes_xywh[:, 3]
    cx = boxes_xywh[:, 0] + 0.5 * w
    cy = boxes_xywh[:, 1] + 0.5 * h
    centers = np.stack([cx, cy], axis=1).astype(np.float32)

    behavior = labels.get("behavior", 0) if labels else 0
    samples = []

    for start in range(0, len(boxes_xywh) - total_needed + 1, step):
        tok = all_tokens[start : start + window]
        fut = centers[start + window : start + total_needed]

        # Intent = acceleration magnitude of last observed token
        intent = float(np.linalg.norm(tok[-1, 4:6]))

        samples.append({
            "tokens": tok,
            "future_xy": fut,
            "drone_label": 1.0,
            "behavior_label": behavior,
            "intent_label": intent,
        })

    return samples


# ---------------------------------------------------------------------------
# Anti-UAV-RGBT loader
# ---------------------------------------------------------------------------


def load_anti_uav_sequence(seq_dir: Path) -> np.ndarray | None:
    """Load bounding box annotations from an Anti-UAV-RGBT sequence.

    Expected structure:
        seq_dir/
            IR_label.json  OR  groundtruth.txt  OR  anno.txt
    """
    # Try JSON format (common in Anti-UAV)
    json_path = seq_dir / "IR_label.json"
    if json_path.exists():
        with open(json_path) as f:
            data = json.load(f)
        boxes = []
        gt_rect = data.get("gt_rect", [])
        for rect in gt_rect:
            if len(rect) == 4 and all(r > 0 for r in rect):
                boxes.append(rect)
        if boxes:
            return np.array(boxes, dtype=np.float32)

    # Try groundtruth.txt format (comma or space separated)
    for fname in ("groundtruth.txt", "anno.txt", "groundtruth_rect.txt"):
        txt_path = seq_dir / fname
        if txt_path.exists():
            boxes = []
            with open(txt_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.replace(",", " ").split()
                    if len(parts) >= 4:
                        vals = [float(p) for p in parts[:4]]
                        if vals[2] > 0 and vals[3] > 0:
                            boxes.append(vals)
            if boxes:
                return np.array(boxes, dtype=np.float32)

    return None


def load_anti_uav_dataset(
    root: str | Path,
    window: int = 12,
    horizon: int = 20,
    step: int = 5,
    split: str = "train",
) -> list[dict]:
    """Load all sequences from Anti-UAV-RGBT dataset.

    Args:
        root: path to Anti-UAV-RGBT root directory
        split: 'train' or 'val' (paper: 160 train / 67 val from 226 total)
    """
    root = Path(root)
    if not root.exists():
        logger.warning("Anti-UAV-RGBT root not found: %s", root)
        return []

    # Find sequence directories
    seq_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if not seq_dirs:
        # Try nested structure: root/train/ or root/test/
        for sub in ("train", "test", "training", "testing", "sequences"):
            sub_dir = root / sub
            if sub_dir.exists():
                seq_dirs.extend(sorted(d for d in sub_dir.iterdir() if d.is_dir()))

    if not seq_dirs:
        logger.warning("No sequence directories found in %s", root)
        return []

    # Paper split: 160 train / 67 val from 226 sequences (80/20)
    n_train = int(len(seq_dirs) * 0.8)
    if split == "train":
        seq_dirs = seq_dirs[:n_train]
    elif split == "val":
        seq_dirs = seq_dirs[n_train:]

    logger.info("Loading %d %s sequences from Anti-UAV-RGBT", len(seq_dirs), split)

    all_samples = []
    for seq_dir in seq_dirs:
        boxes = load_anti_uav_sequence(seq_dir)
        if boxes is None or len(boxes) < window + horizon:
            continue
        samples = sliding_windows(boxes, window=window, horizon=horizon, step=step)
        all_samples.extend(samples)

    logger.info("Extracted %d samples from Anti-UAV-RGBT %s", len(all_samples), split)
    return all_samples


# ---------------------------------------------------------------------------
# VisDrone loader
# ---------------------------------------------------------------------------


def load_visdrone_sequence(anno_file: Path) -> np.ndarray | None:
    """Load a single VisDrone annotation file.

    Format: <frame_id>,<target_id>,<x>,<y>,<w>,<h>,<score>,<class>,<truncation>,<occlusion>
    We extract all drone-class (class=10 in VisDrone) or all objects.
    """
    if not anno_file.exists():
        return None

    boxes_by_frame: dict[int, list] = {}
    with open(anno_file) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 8:
                continue
            frame_id = int(parts[0])
            x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            if w > 0 and h > 0:
                boxes_by_frame.setdefault(frame_id, []).append([x, y, w, h])

    if not boxes_by_frame:
        return None

    # Take the largest object track per frame as primary target
    frames = sorted(boxes_by_frame.keys())
    boxes = []
    for fid in frames:
        frame_boxes = boxes_by_frame[fid]
        # Pick largest by area
        best = max(frame_boxes, key=lambda b: b[2] * b[3])
        boxes.append(best)

    return np.array(boxes, dtype=np.float32)


def load_visdrone_dataset(
    root: str | Path,
    window: int = 12,
    horizon: int = 20,
    step: int = 5,
    split: str = "train",
) -> list[dict]:
    """Load VisDrone MOT/SOT annotations."""
    root = Path(root)
    anno_dir = root / "annotations"
    if not anno_dir.exists():
        # Try alternate structures
        for sub in ("VisDrone2019-MOT-train/annotations",
                     "VisDrone2019-SOT-train/annotations",
                     "annotations"):
            alt = root / sub
            if alt.exists():
                anno_dir = alt
                break

    if not anno_dir.exists():
        logger.warning("VisDrone annotations not found: %s", anno_dir)
        return []

    anno_files = sorted(anno_dir.glob("*.txt"))
    n_train = int(len(anno_files) * 0.8)
    if split == "train":
        anno_files = anno_files[:n_train]
    elif split == "val":
        anno_files = anno_files[n_train:]

    all_samples = []
    for af in anno_files:
        boxes = load_visdrone_sequence(af)
        if boxes is None or len(boxes) < window + horizon:
            continue
        samples = sliding_windows(boxes, window=window, horizon=horizon, step=step)
        all_samples.extend(samples)

    logger.info("Extracted %d samples from VisDrone %s", len(all_samples), split)
    return all_samples


# ---------------------------------------------------------------------------
# UAVDT loader
# ---------------------------------------------------------------------------


def load_uavdt_dataset(
    root: str | Path,
    window: int = 12,
    horizon: int = 20,
    step: int = 5,
    split: str = "train",
) -> list[dict]:
    """Load UAVDT tracking annotations.

    Expected: root/UAV-benchmark-M/{sequence}/gt/gt.txt
    Format: <frame>,<id>,<x>,<y>,<w>,<h>,<conf>,<class>,<vis>
    """
    root = Path(root)
    gt_dirs = []
    for pattern in ("UAV-benchmark-M/*/gt", "anno", "annotations", "*/gt"):
        gt_dirs.extend(root.glob(pattern))

    if not gt_dirs:
        logger.warning("UAVDT annotations not found in %s", root)
        return []

    gt_files = []
    for gd in gt_dirs:
        gt_files.extend(gd.glob("*.txt"))
    gt_files = sorted(set(gt_files))

    n_train = int(len(gt_files) * 0.8)
    if split == "train":
        gt_files = gt_files[:n_train]
    elif split == "val":
        gt_files = gt_files[n_train:]

    all_samples = []
    for gf in gt_files:
        boxes_by_id: dict[int, list[tuple[int, list[float]]]] = {}
        with open(gf) as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 6:
                    continue
                fid, tid = int(parts[0]), int(parts[1])
                x, y, w, h = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                if w > 0 and h > 0:
                    boxes_by_id.setdefault(tid, []).append((fid, [x, y, w, h]))

        # Extract samples from each track
        for _tid, track_data in boxes_by_id.items():
            track_data.sort(key=lambda t: t[0])
            boxes = np.array([t[1] for t in track_data], dtype=np.float32)
            if len(boxes) < window + horizon:
                continue
            samples = sliding_windows(boxes, window=window, horizon=horizon, step=step)
            all_samples.extend(samples)

    logger.info("Extracted %d samples from UAVDT %s", len(all_samples), split)
    return all_samples


# ---------------------------------------------------------------------------
# Synthetic dataset (for smoke tests and validation)
# ---------------------------------------------------------------------------


def generate_synthetic_samples(
    n_sequences: int = 50,
    seq_length: int = 60,
    window: int = 12,
    horizon: int = 20,
    step: int = 5,
    seed: int = 42,
) -> list[dict]:
    """Generate synthetic drone trajectory samples for testing."""
    rng = np.random.RandomState(seed)
    all_samples = []

    behaviors = ["hover", "loiter", "approach", "evade", "pass-by"]

    for _ in range(n_sequences):
        behavior_id = rng.randint(0, len(behaviors))
        t = np.arange(seq_length, dtype=np.float32)

        if behavior_id == 0:  # hover
            x = 320 + rng.randn(seq_length).cumsum() * 0.5
            y = 240 + rng.randn(seq_length).cumsum() * 0.5
        elif behavior_id == 1:  # loiter (circular)
            angle = t * 0.1 + rng.randn() * 0.5
            r = 50 + rng.randn() * 10
            x = 320 + r * np.cos(angle) + rng.randn(seq_length) * 2
            y = 240 + r * np.sin(angle) + rng.randn(seq_length) * 2
        elif behavior_id == 2:  # approach (linear toward center)
            start_x = rng.uniform(50, 590)
            start_y = rng.uniform(50, 430)
            x = start_x + (320 - start_x) * t / seq_length + rng.randn(seq_length) * 1
            y = start_y + (240 - start_y) * t / seq_length + rng.randn(seq_length) * 1
        elif behavior_id == 3:  # evade (accelerating away)
            vx = rng.uniform(2, 6) * (1 if rng.rand() > 0.5 else -1)
            vy = rng.uniform(1, 4) * (1 if rng.rand() > 0.5 else -1)
            ax = rng.uniform(0.02, 0.08) * np.sign(vx)
            ay = rng.uniform(0.01, 0.05) * np.sign(vy)
            x = 320 + vx * t + 0.5 * ax * t**2 + rng.randn(seq_length) * 1.5
            y = 240 + vy * t + 0.5 * ay * t**2 + rng.randn(seq_length) * 1.5
        else:  # pass-by (constant velocity)
            vx = rng.uniform(3, 8) * (1 if rng.rand() > 0.5 else -1)
            vy = rng.uniform(1, 3) * (1 if rng.rand() > 0.5 else -1)
            x = rng.uniform(50, 590) + vx * t + rng.randn(seq_length) * 1
            y = rng.uniform(50, 430) + vy * t + rng.randn(seq_length) * 1

        w = np.full(seq_length, rng.uniform(15, 40), dtype=np.float32)
        h = np.full(seq_length, rng.uniform(12, 30), dtype=np.float32)
        # xywh format: top-left x, top-left y, width, height
        boxes = np.stack([x - 0.5 * w, y - 0.5 * h, w, h], axis=1).astype(np.float32)

        samples = sliding_windows(
            boxes, window=window, horizon=horizon, step=step,
            labels={"behavior": behavior_id},
        )
        all_samples.extend(samples)

    return all_samples


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------


class P2PDataset:
    """PyTorch-compatible dataset wrapping pre-extracted samples."""

    def __init__(self, samples: list[dict]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        return {
            "tokens": s["tokens"].copy(),
            "future_xy": s["future_xy"].copy(),
            "drone_label": np.float32(s["drone_label"]),
            "behavior_label": np.int64(s["behavior_label"]),
            "intent_label": np.float32(s["intent_label"]),
        }


def build_dataloaders(
    dataset_name: str = "synthetic",
    dataset_root: str | Path = "",
    window: int = 12,
    horizon: int = 20,
    step: int = 5,
    batch_size: int = 128,
    num_workers: int = 4,
    seed: int = 42,
) -> tuple:
    """Build train and val dataloaders.

    Returns:
        (train_loader, val_loader, dataset_info)
    """
    import torch
    from torch.utils.data import DataLoader

    if dataset_name == "synthetic":
        train_samples = generate_synthetic_samples(
            n_sequences=200, window=window, horizon=horizon, step=step, seed=seed,
        )
        val_samples = generate_synthetic_samples(
            n_sequences=50, window=window, horizon=horizon, step=step, seed=seed + 1,
        )
    elif dataset_name == "anti_uav":
        train_samples = load_anti_uav_dataset(
            dataset_root, window=window, horizon=horizon, step=step, split="train",
        )
        val_samples = load_anti_uav_dataset(
            dataset_root, window=window, horizon=horizon, step=step, split="val",
        )
    elif dataset_name == "visdrone":
        train_samples = load_visdrone_dataset(
            dataset_root, window=window, horizon=horizon, step=step, split="train",
        )
        val_samples = load_visdrone_dataset(
            dataset_root, window=window, horizon=horizon, step=step, split="val",
        )
    elif dataset_name == "uavdt":
        train_samples = load_uavdt_dataset(
            dataset_root, window=window, horizon=horizon, step=step, split="train",
        )
        val_samples = load_uavdt_dataset(
            dataset_root, window=window, horizon=horizon, step=step, split="val",
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    train_ds = P2PDataset(train_samples)
    val_ds = P2PDataset(val_samples)

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    info = {
        "dataset": dataset_name,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "window": window,
        "horizon": horizon,
        "step": step,
    }

    return train_loader, val_loader, info
