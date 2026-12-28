"""Evaluate rank detection on Rolls, Rolls/OLD, and Rolls/New."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from dice_vision_ml.infer import DiceReader
from dice_vision_ml.labels import parse_roll_expectation


def evaluate_rolls(reader: DiceReader, raw_dir: Path, out_path: Path | None = None) -> dict:
    rolls_root = raw_dir / "Rolls"
    reports = []
    for path in sorted(rolls_root.rglob("*.jpg")):
        rel = path.relative_to(raw_dir)
        if "New" in rel.parts:
            split = "Rolls/New"
        elif "OLD" in rel.parts:
            split = "Rolls/OLD"
        else:
            split = "Rolls"
        expected, tags = parse_roll_expectation(path.name)
        reading = reader.read_path(path)
        predicted = Counter(die.die_rank for die in reading.dice)
        row = {
            "path": str(rel),
            "split": split,
            "tags": list(tags),
            "expected_counts": expected,
            "predicted_counts": dict(predicted),
            "n_detected": len(reading.dice),
            "global_confidence": reading.global_confidence,
            "issues": reading.issues,
            "dice": [die.to_dict() for die in reading.dice],
        }
        if expected is not None:
            row["rank_count_match"] = dict(predicted) == expected
            row["count_match"] = len(reading.dice) == sum(expected.values())
        else:
            row["rank_count_match"] = None
            row["count_match"] = None
        reports.append(row)

    summary = {"splits": {}}
    for split in ("Rolls", "Rolls/OLD", "Rolls/New"):
        subset = [row for row in reports if row["split"] == split]
        labeled = [row for row in subset if row["expected_counts"] is not None]
        summary["splits"][split] = {
            "images": len(subset),
            "labeled_images": len(labeled),
            "rank_count_match": (
                sum(1 for row in labeled if row["rank_count_match"]) / len(labeled) if labeled else None
            ),
            "count_match": (
                sum(1 for row in labeled if row["count_match"]) / len(labeled) if labeled else None
            ),
            "mean_global_confidence": (
                sum(row["global_confidence"] for row in subset) / len(subset) if subset else None
            ),
        }
    payload = {"summary": summary, "images": reports}
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
    return payload
