#!/usr/bin/env python3
"""Build the reviewed face-training crop set.

Gold Template and Sample crops keep their filename labels. Reviewed Roll crops
are kept only when ``true_value`` is a printed face. Crops marked ``None`` stay
out of training.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPORT = ROOT / "outputs" / "mv_training_crops"
DEFAULT_REVIEW = ROOT / "review" / "face_review_completed.csv"
DEFAULT_OUT = ROOT / "outputs" / "reviewed_face_crops"

FIELDNAMES = [
    "crop_id",
    "source_split",
    "source_file",
    "die_rank",
    "face_value",
    "label_source",
    "crop_path",
    "notes",
]


def numeric_face(value: str) -> int | None:
    text = (value or "").strip()
    if text.isdigit():
        return int(text)
    return None


def copy_crop(src: Path, dest_root: Path, rank: str, crop_id: str) -> str:
    if not src.exists():
        raise FileNotFoundError(src)
    rel = Path("crop128") / rank / f"{crop_id}.png"
    dest = dest_root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return str(rel).replace("\\", "/")


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=DEFAULT_EXPORT)
    parser.add_argument("--review", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gold_manifest = args.export / "gold" / "manifest.csv"
    if not gold_manifest.exists():
        raise SystemExit(f"Gold crop manifest not found: {gold_manifest}")
    if not args.review.exists():
        raise SystemExit(f"Completed review CSV not found: {args.review}")

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    skipped = Counter()

    for item in load_csv(gold_manifest):
        face = numeric_face(item["face_value"])
        if face is None:
            skipped["gold_unlabeled"] += 1
            continue
        crop_path = copy_crop(
            args.export / "gold" / item["crop_path"],
            args.out,
            item["die_rank"],
            item["crop_id"],
        )
        rows.append(
            {
                "crop_id": item["crop_id"],
                "source_split": item["source_split"],
                "source_file": item["source_file"],
                "die_rank": item["die_rank"],
                "face_value": face,
                "label_source": "filename",
                "crop_path": crop_path,
                "notes": "",
            }
        )

    for item in load_csv(args.review):
        face = numeric_face(item["true_value"])
        if face is None:
            skipped["review_unreadable"] += 1
            continue
        crop_path = copy_crop(
            args.export / item["crop_path"],
            args.out,
            item["die_rank"],
            item["crop_id"],
        )
        rows.append(
            {
                "crop_id": item["crop_id"],
                "source_split": item["bucket"],
                "source_file": item["source_file"],
                "die_rank": item["die_rank"],
                "face_value": face,
                "label_source": "manual_review",
                "crop_path": crop_path,
                "notes": item.get("notes", ""),
            }
        )

    with (args.out / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "crops": len(rows),
        "skipped": dict(skipped),
        "per_rank": dict(Counter(row["die_rank"] for row in rows)),
        "per_source": dict(Counter(row["label_source"] for row in rows)),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
