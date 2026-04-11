"""Export pipeline: pth -> safetensors -> ONNX -> TensorRT.

All formats are MANDATORY per ANIMA convention.
Export order: pth → safetensors → ONNX → TensorRT FP16 → TensorRT FP32
"""
from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def export_safetensors(checkpoint_path: str | Path, output_dir: str | Path) -> Path:
    """Convert PyTorch checkpoint to SafeTensors format."""
    import torch
    from safetensors.torch import save_file

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"]

    out_path = output_dir / "model.safetensors"
    save_file(state_dict, str(out_path))
    logger.info("Exported SafeTensors: %s (%.1f MB)", out_path, out_path.stat().st_size / 1e6)
    return out_path


def export_onnx(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    window: int = 12,
    d_model: int = 128,
    nhead: int = 4,
    num_layers: int = 4,
    horizon: int = 20,
    num_behaviors: int = 5,
    opset_version: int = 17,
) -> Path:
    """Export model to ONNX format."""
    import torch

    from .model import TorchP2P

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = TorchP2P(
        d_model=d_model, nhead=nhead, num_layers=num_layers,
        window=window, horizon=horizon, num_behaviors=num_behaviors,
    )

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dummy_input = torch.randn(1, window, 8)
    out_path = output_dir / "model.onnx"

    torch.onnx.export(
        model.net,
        dummy_input,
        str(out_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["motion_tokens"],
        output_names=["drone_prob", "behavior_logits", "intent_score", "trajectory_xy"],
        dynamic_axes={
            "motion_tokens": {0: "batch_size"},
            "drone_prob": {0: "batch_size"},
            "behavior_logits": {0: "batch_size"},
            "intent_score": {0: "batch_size"},
            "trajectory_xy": {0: "batch_size"},
        },
    )

    # Validate
    import onnx
    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    logger.info("Exported ONNX: %s (%.1f MB)", out_path, out_path.stat().st_size / 1e6)
    return out_path


def export_tensorrt(
    onnx_path: str | Path,
    output_dir: str | Path,
    precision: str = "fp16",
    max_batch_size: int = 32,
) -> Path | None:
    """Export ONNX model to TensorRT engine.

    Args:
        precision: 'fp16' or 'fp32'
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import tensorrt as trt
    except ImportError:
        logger.warning("TensorRT not installed. Skipping TRT export.")
        logger.warning("Install: pip install tensorrt")
        return None

    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, trt_logger)

    with open(str(onnx_path), "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                logger.error("TRT parse error: %s", parser.get_error(i))
            return None

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB

    if precision == "fp16" and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    # Set dynamic batch size
    profile = builder.create_optimization_profile()
    profile.set_shape("motion_tokens", (1, 12, 8), (8, 12, 8), (max_batch_size, 12, 8))
    config.add_optimization_profile(profile)

    engine_bytes = builder.build_serialized_network(network, config)
    if engine_bytes is None:
        logger.error("TensorRT engine build failed")
        return None

    out_path = output_dir / f"model_{precision}.engine"
    with open(str(out_path), "wb") as f:
        f.write(engine_bytes)

    logger.info("Exported TensorRT %s: %s (%.1f MB)",
                precision, out_path, out_path.stat().st_size / 1e6)
    return out_path


def export_all(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    window: int = 12,
    d_model: int = 128,
    nhead: int = 4,
    num_layers: int = 4,
    horizon: int = 20,
    num_behaviors: int = 5,
) -> dict[str, str | None]:
    """Run full export pipeline: pth → safetensors → ONNX → TRT fp16 → TRT fp32."""
    import shutil

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    # 1. Copy original checkpoint
    pth_dst = output_dir / "model.pth"
    shutil.copy2(str(checkpoint_path), str(pth_dst))
    results["pth"] = str(pth_dst)
    logger.info("Copied checkpoint: %s", pth_dst)

    # 2. SafeTensors
    st_path = export_safetensors(checkpoint_path, output_dir)
    results["safetensors"] = str(st_path)

    # 3. ONNX
    onnx_path = export_onnx(
        checkpoint_path, output_dir,
        window=window, d_model=d_model, nhead=nhead,
        num_layers=num_layers, horizon=horizon, num_behaviors=num_behaviors,
    )
    results["onnx"] = str(onnx_path)

    # 4. TensorRT FP16
    trt_fp16 = export_tensorrt(onnx_path, output_dir, precision="fp16")
    results["trt_fp16"] = str(trt_fp16) if trt_fp16 else None

    # 5. TensorRT FP32
    trt_fp32 = export_tensorrt(onnx_path, output_dir, precision="fp32")
    results["trt_fp32"] = str(trt_fp32) if trt_fp32 else None

    return results
