"""Export trained checkpoints to ONNX for Raspberry Pi 5."""

from __future__ import annotations

from pathlib import Path

import torch

from dice_vision_ml.models import build_face_model, build_rank_model


def export_checkpoint(checkpoint: Path, onnx_path: Path, task: str, size: int = 128) -> Path:
    payload = torch.load(checkpoint, map_location="cpu")
    model = build_rank_model() if task == "rank" else build_face_model()
    model.load_state_dict(payload["state_dict"])
    model.eval()
    dummy = torch.randn(1, 3, size, size)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    return onnx_path
