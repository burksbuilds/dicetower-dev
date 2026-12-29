#!/usr/bin/env python3
"""Write the face-review CSV for candidate and review crops.

Fill ``true_value`` with the printed face to keep a crop. Leave it blank, or
write ``drop``, to exclude that crop from training.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPORT = ROOT / "outputs" / "mv_training_crops"
DEFAULT_OUT = ROOT / "review" / "face_review.csv"

FIELDNAMES = [
    "crop_id",
    "file_name",
    "crop_path",
    "bucket",
    "source_file",
    "die_rank",
    "mv_face",
    "mv_confidence",
    "ml_face",
    "ml_confidence",
    "proposed_face",
    "true_value",
]


def load_bucket(export_dir: Path, bucket: str) -> list[dict]:
    manifest = export_dir / bucket / "manifest.csv"
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["bucket"] = bucket
    return rows


def review_row(row: dict) -> dict:
    crop_path = Path(row["bucket"]) / row["crop_path"]
    return {
        "crop_id": row["crop_id"],
        "file_name": Path(row["crop_path"]).name,
        "crop_path": str(crop_path).replace("\\", "/"),
        "bucket": row["bucket"],
        "source_file": row["source_file"],
        "die_rank": row["die_rank"],
        "mv_face": row["mv_face"],
        "mv_confidence": row["mv_face_confidence"],
        "ml_face": row["ml_face"],
        "ml_confidence": row["ml_face_confidence"],
        "proposed_face": row["face_value"],
        "true_value": "",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=DEFAULT_EXPORT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_bucket(args.export, "candidates") + load_bucket(args.export, "review")
    rows.sort(key=lambda row: (row["die_rank"], row["bucket"], row["source_file"], row["crop_id"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(review_row(row) for row in rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
