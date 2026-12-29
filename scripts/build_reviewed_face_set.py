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
BUCKETS = ("gold", "candidates", "review")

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
    rel = Path("crop128") / rank / f"{crop_id}.png"
    dest = dest_root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return str(rel).replace("\\", "/")


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def find_crop(export_dir: Path, crop_id: str, rank: str, recorded: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if recorded is not None:
        candidates.append(recorded)
    file_name = f"{crop_id}.png"
    for bucket in BUCKETS:
        candidates.append(export_dir / bucket / "crop128" / rank / file_name)
        rank_root = export_dir / bucket / "crop128"
        if rank_root.exists():
            candidates.extend(rank_root.glob(f"*/{file_name}"))
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if path.exists():
            return path
    hits = list(export_dir.rglob(file_name))
    if len(hits) == 1:
        return hits[0]
    return None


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
        raise SystemExit(
            f"Gold crop manifest not found: {gold_manifest}\n"
            "Run scripts/export_mv_training_crops.py first."
        )
    if not args.review.exists():
        raise SystemExit(f"Completed review CSV not found: {args.review}")

    gold_items = load_csv(gold_manifest)
    if not gold_items:
        raise SystemExit(
            f"{gold_manifest} has no crops. Re-run export_mv_training_crops.py "
            "with --raw pointing at the Better Lens folder."
        )

    planned: list[tuple[Path, dict]] = []
    skipped = Counter()
    missing: list[str] = []

    for item in gold_items:
        face = numeric_face(item["face_value"])
        if face is None:
            skipped["gold_unlabeled"] += 1
            continue
        src = find_crop(
            args.export,
            item["crop_id"],
            item["die_rank"],
            args.export / "gold" / item["crop_path"],
        )
        if src is None:
            missing.append(str(args.export / "gold" / item["crop_path"]))
            continue
        planned.append(
            (
                src,
                {
                    "crop_id": item["crop_id"],
                    "source_split": item["source_split"],
                    "source_file": item["source_file"],
                    "die_rank": item["die_rank"],
                    "face_value": face,
                    "label_source": "filename",
                    "notes": "",
                },
            )
        )

    for item in load_csv(args.review):
        face = numeric_face(item["true_value"])
        if face is None:
            skipped["review_unreadable"] += 1
            continue
        src = find_crop(
            args.export,
            item["crop_id"],
            item["die_rank"],
            args.export / item["crop_path"],
        )
        if src is None:
            missing.append(str(args.export / item["crop_path"]))
            continue
        planned.append(
            (
                src,
                {
                    "crop_id": item["crop_id"],
                    "source_split": item["bucket"],
                    "source_file": item["source_file"],
                    "die_rank": item["die_rank"],
                    "face_value": face,
                    "label_source": "manual_review",
                    "notes": item.get("notes", ""),
                },
            )
        )

    if missing:
        preview = "\n".join(missing[:8])
        extra = "" if len(missing) <= 8 else f"\n... and {len(missing) - 8} more"
        raise SystemExit(
            f"{len(missing)} reviewed crops were not found under {args.export}.\n"
            "The completed review CSV expects the same crop ids as the original export. "
            "Re-run scripts/export_mv_training_crops.py with --raw pointing at Better Lens, "
            "then check outputs/mv_training_crops/summary.json.\n"
            f"{preview}{extra}"
        )

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for src, item in planned:
        crop_path = copy_crop(src, args.out, item["die_rank"], item["crop_id"])
        rows.append({**item, "crop_path": crop_path})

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
