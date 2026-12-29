#!/usr/bin/env python3
"""Export old-matcher die crops for extra face training.

Gold crops come from Templates and Samples, labeled by filename. Candidate
crops come from Rolls where the old matcher and the ML face model agree at
high confidence. Disagreements go to a review folder and are not labeled for
training.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cv2 as cv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dice_vision_ml" / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from compare_mv_ml_faces import crop_die  # noqa: E402
from run_old_vision_batch import DEFAULT_RAW, build_die_set, build_roi, posix_rel  # noqa: E402

DEFAULT_COMPARE = ROOT / "outputs" / "mv_ml_compare" / "comparison.json"
DEFAULT_OUT = ROOT / "outputs" / "mv_training_crops"
AGREE_CONF = 0.80
JUNK_NEW = {
    "Rolls/New/20240921-104816.jpg",
    "Rolls/New/20240921-110138.jpg",
    "Rolls/New/20240921-110417.jpg",
}


def crop_id(row: dict) -> str:
    stem = Path(posix_rel(row["path"])).stem.replace(" ", "_")
    split = posix_rel(row["split"]).replace("/", "_").lower()
    return f"{split}_{stem}_die{row['die_index']}"


def minority_d100_ids(rows: list[dict]) -> set[tuple[str, int]]:
    excluded: set[tuple[str, int]] = set()
    by_path: dict[str, list[dict]] = {}
    for row in rows:
        if row["split"] == "Samples" and row["mv_rank"] == "d100":
            by_path.setdefault(row["path"], []).append(row)
    for path, dice in by_path.items():
        if len(dice) != 5:
            continue
        bottom = sorted(dice, key=lambda item: item["center_y"], reverse=True)[:2]
        minority = min(bottom, key=lambda item: item["center_x"])
        excluded.add((path, minority["die_index"]))
    return excluded


def write_manifest(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "crop_id",
        "source_split",
        "source_file",
        "die_rank",
        "face_value",
        "label_source",
        "crop_path",
        "mv_face",
        "mv_face_confidence",
        "ml_face",
        "ml_face_confidence",
        "center_x",
        "center_y",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_crop(image, row: dict, radius: float, dest_root: Path) -> str:
    crop = crop_die(image, [row["center_x"], row["center_y"]], radius)
    rank_dir = dest_root / "crop128" / row["mv_rank"]
    rank_dir.mkdir(parents=True, exist_ok=True)
    rel = Path("crop128") / row["mv_rank"] / f"{crop_id(row)}.png"
    dest = dest_root / rel
    if not cv.imwrite(str(dest), crop):
        raise RuntimeError(f"Failed to write crop: {dest}")
    return str(rel).replace("\\", "/")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--agree-conf", type=float, default=AGREE_CONF)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.raw.exists():
        raise SystemExit(f"Better Lens folder not found: {args.raw}")
    if not args.comparison.exists():
        raise SystemExit(f"Comparison file not found: {args.comparison}")
    rows = json.loads(args.comparison.read_text())["dice"]
    for row in rows:
        row["path"] = posix_rel(row["path"])
        row["split"] = posix_rel(row["split"])
    minority = minority_d100_ids(rows)

    print("building die set for crop radii", flush=True)
    roi = build_roi(args.raw)
    dieset = build_die_set(args.raw, roi)
    radii = {
        f"d{name}": float(die.imaging_settings.average_circumscribed_radius)
        for name, die in dieset.dies.items()
    }

    buckets = {"gold": [], "candidates": [], "review": []}
    skipped = Counter()
    image_cache: dict[str, object] = {}

    for row in rows:
        if row["split"] == "Rolls/OLD":
            skipped["old_die_set"] += 1
            continue
        if row["path"] in JUNK_NEW:
            skipped["junk_new_frame"] += 1
            continue
        if (row["path"], row["die_index"]) in minority:
            skipped["minority_d100"] += 1
            continue

        if row["path"] not in image_cache:
            image_cache[row["path"]] = cv.imread(str(args.raw / row["path"]), cv.IMREAD_COLOR)
        image = image_cache[row["path"]]
        if image is None:
            skipped["unreadable"] += 1
            continue

        gold = row["split"] in {"Templates", "Samples"} and row["expected_face"] is not None
        agreed = (
            row["mv_face"] == row["ml_face"]
            and row["mv_face_confidence"] >= args.agree_conf
            and row["ml_face_confidence"] >= args.agree_conf
        )
        if gold:
            bucket = "gold"
            face_value = row["expected_face"]
            label_source = "filename"
        elif row["split"] in {"Rolls", "Rolls/New"} and agreed:
            bucket = "candidates"
            face_value = row["mv_face"]
            label_source = "mv_ml_agree"
        else:
            bucket = "review"
            face_value = ""
            label_source = "unlabeled_review"

        rel = save_crop(image, row, radii[row["mv_rank"]], args.out / bucket)
        buckets[bucket].append(
            {
                "crop_id": crop_id(row),
                "source_split": row["split"],
                "source_file": row["path"],
                "die_rank": row["mv_rank"],
                "face_value": face_value,
                "label_source": label_source,
                "crop_path": rel,
                "mv_face": row["mv_face"],
                "mv_face_confidence": row["mv_face_confidence"],
                "ml_face": row["ml_face"],
                "ml_face_confidence": row["ml_face_confidence"],
                "center_x": row["center_x"],
                "center_y": row["center_y"],
            }
        )

    summary = {"skipped": dict(skipped), "agree_conf": args.agree_conf}
    for name, items in buckets.items():
        dest = args.out / name
        dest.mkdir(parents=True, exist_ok=True)
        write_manifest(dest / "manifest.csv", items)
        summary[name] = {
            "crops": len(items),
            "per_rank": dict(Counter(item["die_rank"] for item in items)),
        }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if summary["gold"]["crops"] == 0:
        raise SystemExit(
            f"No gold crops were written from {args.raw}. "
            "Check --raw and outputs/mv_training_crops/summary.json."
        )


if __name__ == "__main__":
    main()
