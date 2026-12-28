#!/usr/bin/env python3
"""Read one tray image and print the structured JSON schema."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dice_vision_ml.infer import DiceReader  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--rank-model", type=Path, default=ROOT / "models" / "rank.onnx")
    parser.add_argument("--face-model", type=Path, default=ROOT / "models" / "face.onnx")
    parser.add_argument("--calibration", type=Path, default=ROOT / "data" / "raw" / "04 Better Lens" / "Calibration")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    reader = DiceReader(args.rank_model, args.face_model, args.config, args.calibration)
    reading = reader.read_path(args.image)
    payload = json.dumps(reading.to_dict(), indent=2)
    if args.out:
        args.out.write_text(payload)
    print(payload)


if __name__ == "__main__":
    main()
