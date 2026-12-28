#!/usr/bin/env python3
"""Train the Stage 2 face-value classifier on labeled cutouts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dice_vision_ml.cache import default_cache_dir, default_raw_dir, ensure_cache  # noqa: E402
from dice_vision_ml.config import load_config  # noqa: E402
from dice_vision_ml.train import train_task  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=default_raw_dir(ROOT))
    parser.add_argument("--cache", type=Path, default=default_cache_dir(ROOT))
    parser.add_argument("--crops", type=Path, default=None, help="Override crops dir; default is <cache>/crops")
    parser.add_argument("--out", type=Path, default=ROOT / "models")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-prepare", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if not args.skip_prepare:
        ensure_cache(args.raw, args.cache, crop_size=cfg["crops"]["size"])
    crops_dir = args.crops or (args.cache / "crops")
    metrics = train_task(
        task="face",
        crops_dir=crops_dir,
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
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
