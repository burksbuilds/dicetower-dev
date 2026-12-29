#!/usr/bin/env python3
"""Train both tray detectors on the workstation GPU and write a comparison summary.

Run from the repo root:

    python dice_yolo/scripts/run_gpu_train.py --raw "C:\\path\\to\\04 Better Lens" --device cuda
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
DEFAULT_RAW = ROOT / "dice_vision_ml" / "data" / "raw" / "04 Better Lens"


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--rebuild-labels", action="store_true", help="Rebuild labels from matcher results")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    python = sys.executable
    manifest = ROOT / "dice_yolo" / "labels" / "manifest.json"
    if args.rebuild_labels or not manifest.exists():
        run(
            [
                python,
                str(SCRIPTS / "build_labels.py"),
                "--raw",
                str(args.raw),
            ]
        )
    run(
        [
            python,
            str(SCRIPTS / "prepare_dataset.py"),
            "--raw",
            str(args.raw),
            "--task",
            "both",
        ]
    )
    for task in ("any_die", "rank"):
        run(
            [
                python,
                str(SCRIPTS / "train.py"),
                "--data",
                str(ROOT / "dice_yolo" / "work" / task / "data.yaml"),
                "--task",
                task,
                "--model",
                args.model,
                "--epochs",
                str(args.epochs),
                "--imgsz",
                str(args.imgsz),
                "--batch",
                str(args.batch),
                "--device",
                args.device,
            ]
        )
    run([python, str(SCRIPTS / "evaluate.py")])


if __name__ == "__main__":
    main()
