#!/usr/bin/env python3
"""Apply manual d12 upright-angle review back onto the training labels.

Fill ``review/d12_angle_review.csv`` first:
- ``matcher_ok=yes`` keeps the matcher angle.
- ``matcher_ok=no`` and a ``corrected_upright_deg`` replaces the angle.
- ``matcher_ok=no`` with a blank correction drops that crop from angle training.
- A blank ``matcher_ok`` leaves the current label unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REVIEW = ROOT / "review" / "d12_angle_review.csv"
DEFAULT_LABELS = ROOT / "dice_vision_ml" / "labels" / "face_angles.csv"
DEFAULT_SUMMARY = ROOT / "dice_vision_ml" / "labels" / "face_angles_summary.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def normalize_ok(value: str) -> str:
    text = value.strip().lower()
    if text in {"", "yes", "y", "no", "n"}:
        return {"y": "yes", "n": "no"}.get(text, text)
    raise ValueError(f"matcher_ok must be yes, no, or blank, not {value!r}")


def parse_angle(value: str) -> float:
    angle = float(value)
    if not 0.0 <= angle < 360.0:
        raise ValueError(f"corrected_upright_deg must be in [0, 360), not {value!r}")
    return angle


def apply_review(labels: list[dict], review_rows: list[dict]) -> dict:
    by_id = {row["crop_id"]: row for row in labels}
    kept = 0
    corrected = 0
    dropped = 0
    unchanged = 0
    for review in review_rows:
        crop_id = review["crop_id"]
        if crop_id not in by_id:
            raise KeyError(f"Review crop is not in the angle labels: {crop_id}")
        label = by_id[crop_id]
        if label.get("die_rank") != "d12":
            raise ValueError(f"Review crop is not a d12: {crop_id}")
        decision = normalize_ok(review.get("matcher_ok", ""))
        correction = review.get("corrected_upright_deg", "").strip()
        if decision == "":
            if correction:
                raise ValueError(f"{crop_id}: corrected_upright_deg needs matcher_ok=no")
            unchanged += 1
            continue
        if decision == "yes":
            if correction:
                raise ValueError(f"{crop_id}: matcher_ok=yes cannot also set corrected_upright_deg")
            if label.get("angle_trusted") != "1" or not label.get("upright_rotation_deg"):
                raise ValueError(f"{crop_id}: matcher_ok=yes but this crop has no matcher angle")
            kept += 1
            continue
        if correction:
            angle = parse_angle(correction)
            label["upright_rotation_deg"] = f"{angle:.3f}"
            label["angle_trusted"] = "1"
            label["angle_source"] = "manual_review"
            label["skip_reason"] = ""
            label["rotationally_symmetric"] = "0"
            corrected += 1
        else:
            label["angle_trusted"] = "0"
            label["angle_source"] = "manual_review"
            label["skip_reason"] = "manual_review_rejected"
            dropped += 1
    trusted_d12 = sum(
        1
        for row in labels
        if row.get("die_rank") == "d12" and row.get("angle_trusted") == "1" and row.get("rotationally_symmetric") != "1"
    )
    return {
        "kept": kept,
        "corrected": corrected,
        "dropped": dropped,
        "unchanged": unchanged,
        "trusted_d12_angles": trusted_d12,
    }


def refresh_summary(labels: list[dict], summary_path: Path) -> None:
    if not summary_path.exists():
        return
    summary = json.loads(summary_path.read_text())
    trusted = [
        row
        for row in labels
        if row.get("angle_trusted") == "1" and row.get("rotationally_symmetric") != "1"
    ]
    summary["trusted_angles"] = len(trusted)
    by_rank: dict[str, int] = {}
    for row in trusted:
        by_rank[row["die_rank"]] = by_rank.get(row["die_rank"], 0) + 1
    summary["trusted_by_rank"] = dict(sorted(by_rank.items()))
    summary["manual_review"] = "d12 angles updated from review/d12_angle_review.csv"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    with args.labels.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        labels = list(reader)
    if not fieldnames:
        raise SystemExit(f"Angle labels have no header: {args.labels}")
    with args.review.open(newline="") as handle:
        review_rows = list(csv.DictReader(handle))
    result = apply_review(labels, review_rows)
    print(json.dumps(result, indent=2))
    if args.dry_run:
        return
    with args.labels.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(labels)
    refresh_summary(labels, args.summary)
    print(f"updated {args.labels}")


if __name__ == "__main__":
    main()
