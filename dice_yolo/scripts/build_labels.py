#!/usr/bin/env python3
"""Build YOLO label files from the old matcher centers.

Writes one label file per kept image for the any-die detector and the
per-rank detector. Images stay on the local Better Lens folder.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dice_yolo"))

from labels import (  # noqa: E402
    DIE_RANKS,
    JUNK_NEW,
    RANK_TO_INDEX,
    load_matcher_results,
    posix_rel,
    safe_stem,
    yolo_box,
)

DEFAULT_RESULTS = ROOT / "outputs" / "old_vision" / "results.json"
DEFAULT_RAW = ROOT / "dice_vision_ml" / "data" / "raw" / "04 Better Lens"
DEFAULT_OUT = ROOT / "dice_yolo" / "labels"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def split_images(rows: list[dict], val_fraction: float, seed: int) -> dict[str, str]:
    import random

    rng = random.Random(seed)
    by_split: dict[str, list[str]] = {}
    for row in rows:
        by_split.setdefault(row["split"], []).append(row["path"])
    assignment = {}
    for paths in by_split.values():
        items = sorted(paths)
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_fraction))) if len(items) > 1 else 0
        for path in items[:n_val]:
            assignment[path] = "val"
        for path in items[n_val:]:
            assignment[path] = "train"
    return assignment


def main() -> None:
    args = parse_args()
    if not args.results.exists():
        raise SystemExit(f"Matcher results not found: {args.results}")
    if not args.raw.exists():
        raise SystemExit(f"Better Lens folder not found: {args.raw}")

    kept = []
    skipped = Counter()
    for image_row in load_matcher_results(args.results):
        path = posix_rel(image_row["path"])
        image_row["path"] = path
        if image_row.get("error"):
            skipped["matcher_error"] += 1
            continue
        if path in JUNK_NEW:
            skipped["junk_new_frame"] += 1
            continue
        if not image_row.get("dice"):
            skipped["no_dice"] += 1
            continue
        kept.append(image_row)

    assignment = split_images(kept, args.val_fraction, args.seed)
    for folder in ("any_die", "rank"):
        dest = args.out / folder
        if dest.exists():
            for old in dest.glob("*.txt"):
                old.unlink()
        dest.mkdir(parents=True, exist_ok=True)

    manifest = []
    class_counts = {"any_die": Counter(), "rank": Counter()}
    for image_row in kept:
        image_path = args.raw / image_row["path"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            skipped["unreadable"] += 1
            continue
        height, width = image.shape[:2]
        stem = safe_stem(image_row["path"])
        any_lines = []
        rank_lines = []
        for die in image_row["dice"]:
            rank = die["die_rank"]
            if rank not in RANK_TO_INDEX:
                skipped["unknown_rank"] += 1
                continue
            cx, cy, bw, bh = yolo_box(die["center"], rank, width, height)
            any_lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            rank_lines.append(f"{RANK_TO_INDEX[rank]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            class_counts["any_die"]["die"] += 1
            class_counts["rank"][rank] += 1
        (args.out / "any_die" / f"{stem}.txt").write_text("\n".join(any_lines) + "\n")
        (args.out / "rank" / f"{stem}.txt").write_text("\n".join(rank_lines) + "\n")
        manifest.append(
            {
                "path": image_row["path"],
                "stem": stem,
                "split": image_row["split"],
                "subset": assignment[image_row["path"]],
                "dice": len(rank_lines),
                "width": width,
                "height": height,
            }
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    summary = {
        "images": len(manifest),
        "train": sum(1 for row in manifest if row["subset"] == "train"),
        "val": sum(1 for row in manifest if row["subset"] == "val"),
        "dice": sum(row["dice"] for row in manifest),
        "skipped": dict(skipped),
        "classes": {
            "any_die": dict(class_counts["any_die"]),
            "rank": dict(class_counts["rank"]),
        },
        "ranks": list(DIE_RANKS),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
