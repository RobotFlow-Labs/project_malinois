"""Backend selection and runtime helpers for MLX/CUDA/CPU."""
from __future__ import annotations

import os
import sys
from enum import Enum


class Backend(str, Enum):
    AUTO = "auto"
    MLX = "mlx"
    CUDA = "cuda"
    CPU = "cpu"


def _has_mlx() -> bool:
    try:
        import mlx.core as _mx  # noqa: F401

        return True
    except Exception:
        return False


def _has_torch() -> bool:
    # Torch wheels are not generally available/stable on Python 3.13+ yet.
    if sys.version_info >= (3, 13):
        return False
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def _has_cuda() -> bool:
    if not _has_torch():
        return False
    import torch

    return bool(torch.cuda.is_available())


def detect_backend(preferred: str | Backend = Backend.AUTO) -> Backend:
    """Resolve runtime backend with explicit preference support."""
    if isinstance(preferred, str):
        preferred = Backend(preferred.lower())

    if preferred == Backend.AUTO:
        env_choice = os.environ.get("ANIMA_BACKEND", "auto").lower()
        if env_choice != Backend.AUTO.value:
            return detect_backend(env_choice)
        if _has_mlx():
            return Backend.MLX
        if _has_cuda():
            return Backend.CUDA
        return Backend.CPU

    if preferred == Backend.MLX:
        if not _has_mlx():
            raise RuntimeError("MLX backend requested but mlx is not available.")
        return Backend.MLX

    if preferred == Backend.CUDA:
        if not _has_cuda():
            raise RuntimeError("CUDA backend requested but torch.cuda is unavailable.")
        return Backend.CUDA

    if preferred == Backend.CPU:
        return Backend.CPU

    raise ValueError(f"Unsupported backend: {preferred}")


def get_torch_device(backend: Backend):
    """Return a torch device for torch-based execution paths."""
    if not _has_torch():
        raise RuntimeError("Torch is required for torch device resolution.")

    import torch

    if backend == Backend.CUDA:
        return torch.device("cuda")
    return torch.device("cpu")


def backend_capabilities(backend: Backend) -> dict[str, bool]:
    return {
        "mlx": backend == Backend.MLX and _has_mlx(),
        "torch": _has_torch(),
        "cuda": backend == Backend.CUDA and _has_cuda(),
    }
