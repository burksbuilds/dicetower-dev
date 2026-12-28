#!/usr/bin/env python3
"""Export Stage 1 and per-rank Stage 2 checkpoints to ONNX."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dice_vision_ml.export import export_checkpoint  # noqa: E402
from dice_vision_ml.labels import DIE_RANKS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    rank = export_checkpoint(args.models / "rank_best.pt", args.models / "rank.onnx", "rank")
    print(f"wrote {rank}")
    for die_rank in DIE_RANKS:
        face = export_checkpoint(
            args.models / f"face_{die_rank}_best.pt",
            args.models / f"face_{die_rank}.onnx",
            "face",
        )
        print(f"wrote {face}")


if __name__ == "__main__":
    main()
