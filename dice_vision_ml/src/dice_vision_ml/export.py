"""Export trained checkpoints to ONNX for Raspberry Pi 5."""

from __future__ import annotations

from pathlib import Path

import torch

from dice_vision_ml.models import build_face_angle_model, build_face_model, build_rank_model


def export_checkpoint(checkpoint: Path, onnx_path: Path, task: str, size: int = 128) -> Path:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if task == "rank":
        model = build_rank_model()
    else:
        die_rank = payload.get("die_rank")
        model = build_face_model(die_rank)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    dummy = torch.randn(1, 3, size, size)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18,
    )
    try:
        import onnxscript  # noqa: F401
    except ModuleNotFoundError:
        # PyTorch 2.9+ defaults to an exporter that needs onnxscript.
        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    else:
        torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)
    return onnx_path


def export_face_angle_checkpoint(checkpoint: Path, onnx_path: Path, size: int = 128) -> Path:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_face_angle_model(payload["die_rank"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    dummy = torch.randn(1, 3, size, size)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        input_names=["image"],
        output_names=["logits", "angle"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}, "angle": {0: "batch"}},
        opset_version=18,
    )
    try:
        import onnxscript  # noqa: F401
    except ModuleNotFoundError:
        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    else:
        torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)
    return onnx_path
