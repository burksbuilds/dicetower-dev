#!/usr/bin/env python3
"""Evaluate rank counts on Rolls, Rolls/OLD, and Rolls/New."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dice_vision_ml.evaluate import evaluate_rolls  # noqa: E402
from dice_vision_ml.infer import DiceReader  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw" / "04 Better Lens")
    parser.add_argument("--rank-model", type=Path, default=ROOT / "models" / "rank.onnx")
    parser.add_argument("--face-model", type=Path, default=ROOT / "models" / "face.onnx")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "rolls_eval.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    args = parser.parse_args()
    reader = DiceReader(
        args.rank_model,
        args.face_model,
        args.config,
        args.raw / "Calibration",
    )
    payload = evaluate_rolls(reader, args.raw, args.out)
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
