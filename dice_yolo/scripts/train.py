#!/usr/bin/env python3
"""Train one YOLO detector and export it to ONNX."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys_path_root = ROOT / "dice_yolo"
DEFAULT_RESULTS = ROOT / "dice_yolo" / "results"
DEFAULT_RUNS = ROOT / "dice_yolo" / "runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--task", choices=("any_die", "rank"), required=True)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--project", type=Path, default=DEFAULT_RUNS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        raise SystemExit("Install ultralytics first: pip install -r dice_yolo/requirements.txt") from exc

    sys.path.insert(0, str(sys_path_root))
    from cuda_nms import enable_cuda_nms_fallback

    if str(args.device).startswith("cuda") or str(args.device) == "0":
        enable_cuda_nms_fallback()

    model = YOLO(args.model)
    train_result = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(args.project),
        name=args.task,
        exist_ok=True,
        pretrained=True,
        patience=15,
        plots=True,
    )
    best = Path(train_result.save_dir) / "weights" / "best.pt"
    export_model = YOLO(str(best))
    onnx_path = Path(export_model.export(format="onnx", imgsz=args.imgsz, dynamic=False))
    artifact_dir = DEFAULT_RESULTS / args.task
    artifact_dir.mkdir(parents=True, exist_ok=True)
    kept = {}
    for name in ("best.onnx", "results.csv", "confusion_matrix.png", "results.png"):
        src = Path(train_result.save_dir) / ("weights/best.onnx" if name == "best.onnx" else name)
        if name == "best.onnx":
            src = onnx_path
        if src.exists():
            dest = artifact_dir / name
            shutil.copy2(src, dest)
            kept[name] = str(dest)
    metrics = {
        "task": args.task,
        "best_weights": str(best),
        "onnx": kept.get("best.onnx"),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "device": args.device,
        "artifacts": kept,
    }
    out = DEFAULT_RESULTS / f"{args.task}_train.json"
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
