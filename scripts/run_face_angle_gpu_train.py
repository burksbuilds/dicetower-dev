#!/usr/bin/env python3
"""Train and export the per-rank face-and-angle models on one GPU command.

The reviewed crops and the committed angle labels must already be present.
Checkpoints stay local. ONNX exports, metrics, and the training summary are
written where git can pick them up.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dice_vision_ml" / "src"))

from dice_vision_ml.config import load_config  # noqa: E402
from dice_vision_ml.export import export_face_angle_checkpoint  # noqa: E402
from dice_vision_ml.labels import DIE_RANKS  # noqa: E402
from dice_vision_ml.train_face_angle import train_face_angle_models  # noqa: E402

DEFAULT_CROPS = ROOT / "outputs" / "reviewed_face_crops"
DEFAULT_ANGLES = ROOT / "dice_vision_ml" / "labels" / "face_angles.csv"
DEFAULT_OUT = ROOT / "dice_vision_ml" / "models_face_angle"
DEFAULT_WARM = ROOT / "dice_vision_ml" / "models_reviewed"
DEFAULT_CONFIG = ROOT / "dice_vision_ml" / "configs" / "default.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, default=DEFAULT_CROPS)
    parser.add_argument("--angles", type=Path, default=DEFAULT_ANGLES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--warm-start", type=Path, default=DEFAULT_WARM)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rank", choices=DIE_RANKS, default=None, help="Train one rank only")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = args.crops / "manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"Reviewed crops are missing: {manifest}")
    if not args.angles.exists():
        raise SystemExit(f"Angle labels are missing: {args.angles}")
    cfg = load_config(args.config)
    ranks = DIE_RANKS if args.rank is None else (args.rank,)
    warm = args.warm_start if args.warm_start.exists() else None
    metrics = train_face_angle_models(
        crops_dir=args.crops,
        angle_labels_path=args.angles,
        out_dir=args.out,
        epochs=args.epochs or cfg["train"]["epochs_face"],
        batch_size=cfg["train"]["batch_size"],
        lr=cfg["train"]["lr"],
        val_fraction=cfg["train"]["val_fraction"],
        glare_prob=cfg["train"]["synthetic_glare_prob"],
        seed=cfg["train"]["seed"],
        device=args.device,
        rotation_jitter_deg=cfg["train"].get("face_rotation_jitter_deg", 180.0),
        rotation_copies=cfg["train"].get("face_rotation_copies", 4),
        warm_start_dir=warm,
        ranks=ranks,
    )
    exported = {}
    for rank in ranks:
        checkpoint = args.out / f"face_{rank}_best.pt"
        onnx_path = export_face_angle_checkpoint(checkpoint, args.out / f"face_{rank}.onnx")
        exported[rank] = str(onnx_path)
        print(f"wrote {onnx_path}")
    summary = {
        "task": "face_angle",
        "device": metrics["device"],
        "crops": str(args.crops),
        "angles": str(args.angles),
        "epochs": args.epochs or cfg["train"]["epochs_face"],
        "best_val_face_acc_rotated": metrics["best_val_face_acc_rotated"],
        "best_val_angle_median_deg": metrics["best_val_angle_median_deg"],
        "onnx": exported,
    }
    summary_path = args.out / "summary.json"
    if args.rank and summary_path.exists():
        previous = json.loads(summary_path.read_text())
        for key in ("best_val_face_acc_rotated", "best_val_angle_median_deg", "onnx"):
            merged = dict(previous.get(key, {}))
            merged.update(summary[key])
            summary[key] = merged
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
