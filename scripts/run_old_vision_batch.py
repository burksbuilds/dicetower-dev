#!/usr/bin/env python3
"""Run the classic DiceTowerVision reader on the Better Lens image set.

Templates use variant A to build the die set. Every common Template, Sample,
and Roll photo is then scored. When a filename encodes how many dice of each
rank are present, that count is passed as the old ``rolls`` hint.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dice_vision_ml" / "src"))

from DiceTowerVision import (  # noqa: E402
    LOG_LEVEL_FATAL,
    Die,
    DieFaceSample,
    DieGeometry,
    DieSet,
    get_mactching_images_RGB,
    get_roi_mask_from_bg_images,
)
from dice_vision_ml.labels import (  # noqa: E402
    parse_roll_expectation,
    parse_sample_name,
    parse_template_name,
)

COMMON_RANKS = (4, 6, 8, 10, 12, 20, 100)
DEFAULT_RAW = ROOT / "dice_vision_ml" / "data" / "raw" / "04 Better Lens"
DEFAULT_OUT = ROOT / "outputs" / "old_vision"


def posix_rel(path: str | Path) -> str:
    return str(path).replace("\\", "/")


def die_key(rank: str | int) -> str:
    return str(rank).lower().lstrip("d")


def rank_name(rank: str | int) -> str:
    return f"d{die_key(rank)}"


def template_path(raw_dir: Path, rank: int, face_token: int) -> Path:
    return raw_dir / "Templates" / f"D{rank} (A) ({face_token}).jpg"


def template_face_tokens(rank: int) -> list[tuple[int, int]]:
    """Return (filename token, printed face value) pairs for variant A."""
    if rank == 10:
        return [(token, token - 1) for token in range(1, 11)]
    if rank == 100:
        return [(0, 0)] + [(token, token * 10) for token in range(1, 10)]
    faces = Die.get_common_die_face_values(rank)
    return [(int(face), int(face)) for face in faces]


def build_roi(raw_dir: Path) -> np.ndarray:
    backgrounds = get_mactching_images_RGB(str(raw_dir / "Calibration" / "background (*).jpg"))
    if not backgrounds:
        raise FileNotFoundError(f"No calibration backgrounds in {raw_dir / 'Calibration'}")
    return get_roi_mask_from_bg_images(backgrounds, range=(0, 10), filter=25, dilation=5)


def build_die_set(raw_dir: Path, roi_mask: np.ndarray) -> DieSet:
    dieset = DieSet()
    for rank in COMMON_RANKS:
        face_values = [face for _, face in template_face_tokens(rank)]
        geometry = DieGeometry.get_common_die_geometry(len(face_values))
        samples = []
        for token, _face in template_face_tokens(rank):
            path = template_path(raw_dir, rank, token)
            if not path.exists():
                raise FileNotFoundError(path)
            samples.append(
                DieFaceSample.create_from_image(
                    str(path), geometry, True, roi_mask=roi_mask, log_level=LOG_LEVEL_FATAL
                )
            )
        die = Die.create_from_samples(str(rank), samples, face_values, geometry, log_level=LOG_LEVEL_FATAL)
        dieset.add_die(str(rank), die)
        print(
            f"built d{rank}: radius={die.imaging_settings.average_circumscribed_radius:.1f} "
            f"hue=[{die.imaging_settings.hue_start},{die.imaging_settings.hue_end}]",
            flush=True,
        )
    return dieset


def rolls_hint(expected_counts: dict[str, int] | None) -> dict[str, int] | None:
    if not expected_counts:
        return None
    return {die_key(rank): int(count) for rank, count in expected_counts.items()}


def iter_jobs(raw_dir: Path) -> list[dict]:
    jobs: list[dict] = []

    templates_dir = raw_dir / "Templates"
    for path in sorted(templates_dir.glob("*.jpg")):
        parsed = parse_template_name(path.name)
        if parsed is None:
            continue
        rank, face, variant = parsed
        jobs.append(
            {
                "path": path,
                "split": "Templates",
                "expected_rank": rank,
                "expected_face": face,
                "expected_counts": {rank: 1},
                "tags": [f"variant_{variant}"],
            }
        )

    samples_dir = raw_dir / "Samples"
    for path in sorted(samples_dir.rglob("*.jpg")):
        parsed = parse_sample_name(path.name)
        if parsed is None:
            continue
        rank, face, _shot = parsed
        jobs.append(
            {
                "path": path,
                "split": "Samples",
                "expected_rank": rank,
                "expected_face": face,
                "expected_counts": {rank: 5},
                "tags": [],
            }
        )

    rolls_root = raw_dir / "Rolls"
    for path in sorted(rolls_root.rglob("*.jpg")):
        expected_counts, tags = parse_roll_expectation(path.name)
        split = "Rolls"
        if path.parent.name == "OLD":
            split = "Rolls/OLD"
        elif path.parent.name == "New":
            split = "Rolls/New"
        jobs.append(
            {
                "path": path,
                "split": split,
                "expected_rank": None,
                "expected_face": None,
                "expected_counts": expected_counts,
                "tags": list(tags),
            }
        )
    return jobs


def serialize_die(result) -> dict:
    rank = rank_name(result.best_die_match.die.name)
    best_face = max(result.all_face_matches, key=lambda match: match.confidence)
    accepted = result.best_face_match is not None
    face_value = int(best_face.face.value)
    center = result.get_center_point()
    return {
        "die_rank": rank,
        "rank_confidence": float(result.best_die_match.confidence),
        "face_value": face_value if accepted else None,
        "face_guess": face_value,
        "face_confidence": float(best_face.confidence),
        "face_accepted": accepted,
        "center": [int(center[0]), int(center[1])],
    }


def score_image(job: dict, dice: list[dict]) -> dict:
    predicted_counts = dict(Counter(die["die_rank"] for die in dice))
    expected_counts = job["expected_counts"]
    count_match = None if expected_counts is None else predicted_counts == expected_counts
    face_hits = 0
    face_total = 0
    if job["expected_face"] is not None:
        face_total = len(dice)
        face_hits = sum(
            1
            for die in dice
            if die["die_rank"] == job["expected_rank"] and die["face_guess"] == job["expected_face"]
        )
    return {
        "predicted_counts": predicted_counts,
        "count_match": count_match,
        "face_hits": face_hits,
        "face_total": face_total,
        "n_detected": len(dice),
    }


def run_job(dieset: DieSet, roi_mask: np.ndarray, job: dict, raw_dir: Path) -> dict:
    image_bgr = cv.imread(str(job["path"]), cv.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(job["path"])
    if image_bgr.shape[:2] != roi_mask.shape[:2]:
        raise ValueError(
            f"image shape {image_bgr.shape[:2]} does not match tray mask {roi_mask.shape[:2]}"
        )
    image_rgb = cv.cvtColor(image_bgr, cv.COLOR_BGR2RGB)
    hint = rolls_hint(job["expected_counts"])
    t0 = time.time()
    results = dieset.get_die_faces_from_image(
        image_rgb,
        rolls=hint,
        roi_mask=roi_mask,
        rank_confidence=0.75,
        face_confidence=0.75,
        log_level=LOG_LEVEL_FATAL,
    )
    dice = [serialize_die(result) for result in results]
    scored = score_image(job, dice)
    return {
        "path": job["path"].relative_to(raw_dir).as_posix(),
        "split": job["split"],
        "tags": job["tags"],
        "expected_rank": job["expected_rank"],
        "expected_face": job["expected_face"],
        "expected_counts": job["expected_counts"],
        "rolls_hint": hint,
        "elapsed_s": round(time.time() - t0, 3),
        "dice": dice,
        **scored,
    }


def summarize(rows: list[dict]) -> dict:
    summary: dict[str, dict] = {}
    for split in ("Templates", "Samples", "Rolls", "Rolls/OLD", "Rolls/New"):
        subset = [row for row in rows if row["split"] == split]
        if not subset:
            continue
        labeled = [row for row in subset if row["count_match"] is not None]
        face_rows = [row for row in subset if row["expected_face"] is not None]
        face_hits = sum(row["face_hits"] for row in face_rows)
        face_total = sum(row["face_total"] for row in face_rows)
        summary[split] = {
            "images": len(subset),
            "errors": sum(1 for row in subset if row.get("error")),
            "count_match": None
            if not labeled
            else round(sum(1 for row in labeled if row["count_match"]) / len(labeled), 4),
            "face_guess_acc": None if face_total == 0 else round(face_hits / face_total, 4),
            "mean_elapsed_s": round(sum(row.get("elapsed_s", 0.0) for row in subset) / len(subset), 3),
        }
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "path",
        "split",
        "die_index",
        "die_rank",
        "rank_confidence",
        "face_value",
        "face_guess",
        "face_confidence",
        "face_accepted",
        "center_x",
        "center_y",
        "expected_rank",
        "expected_face",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            if row.get("error"):
                continue
            for index, die in enumerate(row["dice"]):
                writer.writerow(
                    {
                        "path": row["path"],
                        "split": row["split"],
                        "die_index": index,
                        "die_rank": die["die_rank"],
                        "rank_confidence": die["rank_confidence"],
                        "face_value": die["face_value"],
                        "face_guess": die["face_guess"],
                        "face_confidence": die["face_confidence"],
                        "face_accepted": die["face_accepted"],
                        "center_x": die["center"][0],
                        "center_y": die["center"][1],
                        "expected_rank": row["expected_rank"],
                        "expected_face": row["expected_face"],
                    }
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=0, help="Score only the first N images")
    parser.add_argument("--split", action="append", default=[], help="Restrict to one or more splits")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = args.raw
    if not raw_dir.exists():
        raise SystemExit(f"Better Lens folder not found: {raw_dir}")

    jobs = iter_jobs(raw_dir)
    if args.split:
        jobs = [job for job in jobs if job["split"] in set(args.split)]
    if args.limit:
        jobs = jobs[: args.limit]

    print(f"building die set from {raw_dir}", flush=True)
    roi_mask = build_roi(raw_dir)
    dieset = build_die_set(raw_dir, roi_mask)

    rows = []
    for index, job in enumerate(jobs, start=1):
        rel = job["path"].relative_to(raw_dir)
        try:
            row = run_job(dieset, roi_mask, job, raw_dir)
        except Exception as exc:  # keep the batch going and record the failure
            row = {
                "path": rel.as_posix(),
                "split": job["split"],
                "tags": job["tags"],
                "expected_rank": job["expected_rank"],
                "expected_face": job["expected_face"],
                "expected_counts": job["expected_counts"],
                "rolls_hint": rolls_hint(job["expected_counts"]),
                "elapsed_s": 0.0,
                "dice": [],
                "predicted_counts": {},
                "count_match": False if job["expected_counts"] is not None else None,
                "face_hits": 0,
                "face_total": 0,
                "n_detected": 0,
                "error": f"{type(exc).__name__}: {exc}",
            }
        rows.append(row)
        status = "ERR" if row.get("error") else ("ok" if row["count_match"] in (True, None) else "MISS")
        print(
            f"[{index}/{len(jobs)}] {status} {rel} n={row['n_detected']} "
            f"faces={row['face_hits']}/{row['face_total']} {row['elapsed_s']}s",
            flush=True,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {"raw": str(raw_dir), "summary": summarize(rows), "images": rows}
    (args.out / "results.json").write_text(json.dumps(payload, indent=2))
    write_csv(args.out / "dice.csv", rows)
    (args.out / "summary.json").write_text(json.dumps(payload["summary"], indent=2))
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
