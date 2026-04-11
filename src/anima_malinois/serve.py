"""FastAPI inference server for P2P model.

Endpoints:
  GET  /health            — liveness check
  POST /predict           — predict from motion tokens (W x 8)
  POST /predict/boxes     — predict from bounding boxes (T x 4)
  GET  /info              — model info and config
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Lazy imports for optional dependency
_app = None


def create_app(
    config_path: str = "configs/default.toml",
    checkpoint_path: str | None = None,
    backend: str = "auto",
):
    """Create FastAPI app with P2P model loaded."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    from .config import load_config
    from .device import detect_backend, get_torch_device
    from .model import TorchP2P, build_model
    from .motion import MotionSpec, last_window, motion_tokens
    from .pursuit import intercept_success_rate

    cfg = load_config(config_path)
    resolved_backend = detect_backend(backend)
    tc = cfg.training

    # Load model
    if checkpoint_path and Path(checkpoint_path).exists():
        import torch

        model = TorchP2P(
            d_model=tc.d_model, nhead=tc.nhead, num_layers=tc.num_layers,
            window=tc.window, horizon=tc.horizon, num_behaviors=tc.num_behaviors,
        )
        device = get_torch_device(resolved_backend)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()
        model_type = "torch"
    else:
        model = build_model(
            resolved_backend, implementation=tc.model_impl,
            d_model=tc.d_model, nhead=tc.nhead, num_layers=tc.num_layers,
            window=tc.window, horizon=tc.horizon, num_behaviors=tc.num_behaviors,
        )
        device = None
        model_type = tc.model_impl

    app = FastAPI(title="MALINOIS P2P Server", version="0.3.0")

    class TokensRequest(BaseModel):
        tokens: list[list[float]]  # W x 8

    class BoxesRequest(BaseModel):
        boxes_xywh: list[list[float]]  # T x 4

    class PredictResponse(BaseModel):
        drone_prob: float
        behavior_logits: list[float]
        intent_score: float
        trajectory_xy: list[list[float]]
        isr: float
        latency_ms: float

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_type, "backend": resolved_backend.value}

    @app.get("/info")
    def info():
        return {
            "project": "MALINOIS",
            "paper": cfg.paper.title,
            "arxiv": cfg.paper.arxiv_id,
            "model_type": model_type,
            "backend": resolved_backend.value,
            "window": tc.window,
            "horizon": tc.horizon,
            "d_model": tc.d_model,
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: TokensRequest):
        t0 = time.perf_counter()
        tokens = np.array(req.tokens, dtype=np.float32)
        if tokens.shape != (tc.window, 8):
            raise HTTPException(400, f"Expected ({tc.window}, 8) tokens, got {tokens.shape}")

        if device is not None:
            out = model.predict(tokens, device)
        else:
            out = model.predict(tokens)

        isr = intercept_success_rate(
            out.trajectory_xy[0],
            vmax_mps=cfg.pursuit.vmax_mps,
            amax_mps2=cfg.pursuit.amax_mps2,
            pixel_to_meter=cfg.pursuit.pixel_to_meter,
        )

        return PredictResponse(
            drone_prob=float(out.drone_prob[0, 0]),
            behavior_logits=out.behavior_logits[0].tolist(),
            intent_score=float(out.intent_score[0, 0]),
            trajectory_xy=out.trajectory_xy[0].tolist(),
            isr=isr,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    @app.post("/predict/boxes", response_model=PredictResponse)
    def predict_from_boxes(req: BoxesRequest):
        t0 = time.perf_counter()
        boxes = np.array(req.boxes_xywh, dtype=np.float32)
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise HTTPException(400, f"Expected (T, 4) boxes, got {boxes.shape}")

        tokens = motion_tokens(boxes, MotionSpec(window=tc.window))
        window_tok = last_window(tokens, window=tc.window)

        if device is not None:
            out = model.predict(window_tok, device)
        else:
            out = model.predict(window_tok)

        isr = intercept_success_rate(
            out.trajectory_xy[0],
            vmax_mps=cfg.pursuit.vmax_mps,
            amax_mps2=cfg.pursuit.amax_mps2,
            pixel_to_meter=cfg.pursuit.pixel_to_meter,
        )

        return PredictResponse(
            drone_prob=float(out.drone_prob[0, 0]),
            behavior_logits=out.behavior_logits[0].tolist(),
            intent_score=float(out.intent_score[0, 0]),
            trajectory_xy=out.trajectory_xy[0].tolist(),
            isr=isr,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    return app


def main():
    """CLI entry point for serving."""
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="MALINOIS P2P Server")
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    app = create_app(args.config, args.checkpoint, args.backend)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
