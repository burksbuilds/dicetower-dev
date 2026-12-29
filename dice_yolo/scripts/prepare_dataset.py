#!/usr/bin/env python3
"""Create a local YOLO dataset from committed labels and the raw image folder."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dice_yolo"))

from labels import DIE_RANKS  # noqa: E402

DEFAULT_RAW = ROOT / "dice_vision_ml" / "data" / "raw" / "04 Better Lens"
DEFAULT_LABELS = ROOT / "dice_yolo" / "labels"
DEFAULT_WORK = ROOT / "dice_yolo" / "work"


def link_or_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    try:
        os.link(src, dest)
    except OSError:
        try:
            dest.symlink_to(src)
        except OSError:
            shutil.copy2(src, dest)


def write_yaml(path: Path, dataset_dir: Path, names: dict[int, str]) -> None:
    lines = [
        f"path: {dataset_dir.as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    for index, name in names.items():
        lines.append(f"  {index}: {name}")
    path.write_text("\n".join(lines) + "\n")


def prepare_one(raw: Path, labels_dir: Path, manifest: list[dict], work_dir: Path, task: str) -> Path:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    for subset in ("train", "val"):
        (work_dir / "images" / subset).mkdir(parents=True, exist_ok=True)
        (work_dir / "labels" / subset).mkdir(parents=True, exist_ok=True)
    for row in manifest:
        src = raw / row["path"]
        if not src.exists():
            raise FileNotFoundError(src)
        image_dest = work_dir / "images" / row["subset"] / f"{row['stem']}.jpg"
        label_src = labels_dir / task / f"{row['stem']}.txt"
        label_dest = work_dir / "labels" / row["subset"] / f"{row['stem']}.txt"
        link_or_copy(src, image_dest)
        shutil.copy2(label_src, label_dest)
    names = {0: "die"} if task == "any_die" else {index: rank for index, rank in enumerate(DIE_RANKS)}
    yaml_path = work_dir / "data.yaml"
    write_yaml(yaml_path, work_dir, names)
    return yaml_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--task", choices=("any_die", "rank", "both"), default="both")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = args.labels / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Label manifest not found: {manifest_path}")
    if not args.raw.exists():
        raise SystemExit(f"Better Lens folder not found: {args.raw}")
    manifest = json.loads(manifest_path.read_text())
    tasks = ("any_die", "rank") if args.task == "both" else (args.task,)
    written = {}
    for task in tasks:
        written[task] = str(prepare_one(args.raw, args.labels, manifest, args.work / task, task))
    print(json.dumps(written, indent=2))


if __name__ == "__main__":
    main()
