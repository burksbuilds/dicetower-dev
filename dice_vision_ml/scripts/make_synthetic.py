#!/usr/bin/env python3
"""Write synthetic tray composites with optional bevel glare. Images stay gitignored."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dice_vision_ml.compositor import build_cutout_bank, make_synthetic_tray  # noqa: E402
from dice_vision_ml.dataset import load_calibration_backgrounds  # noqa: E402
from dice_vision_ml.segment import tray_mask_from_backgrounds  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw" / "04 Better Lens")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "cache" / "synthetic")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--dice-per-tray", type=int, default=7)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--glare-prob", type=float, default=0.6)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    backgrounds = load_calibration_backgrounds(args.raw)
    tray = tray_mask_from_backgrounds(backgrounds)
    bank = build_cutout_bank(args.raw, tray)
    if not bank:
        raise SystemExit("No cutouts found. Check --raw.")
    args.out.mkdir(parents=True, exist_ok=True)
    labels = []
    for i in range(args.count):
        chosen = [bank[int(rng.integers(0, len(bank)))] for _ in range(args.dice_per_tray)]
        canvas = make_synthetic_tray(backgrounds[i % len(backgrounds)], [c["rgba"] for c in chosen], rng, args.glare_prob)
        name = f"synth_{i:04d}.jpg"
        cv2.imwrite(str(args.out / name), canvas)
        labels.append(
            {
                "file": name,
                "dice": [{"die_rank": c["die_rank"], "face_value": c["face_value"]} for c in chosen],
            }
        )
    (args.out / "labels.json").write_text(json.dumps(labels, indent=2))
    print(f"wrote {args.count} synthetic trays to {args.out}")


if __name__ == "__main__":
    main()
