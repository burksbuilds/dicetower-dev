"""Dataset discovery, cutout extraction, and manifest writing."""

from __future__ import annotations

import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from dice_vision_ml.labels import (
    expected_sample_count,
    parse_roll_expectation,
    parse_sample_name,
    parse_template_name,
)
from dice_vision_ml.pose import pose_from_blob
from dice_vision_ml.segment import crop_die, find_die_blobs, tray_mask_from_backgrounds


IMAGE_SUFFIXES = {".jpg", ".jpeg"}


def is_minority_d100_sample(rank: str, split: str, blobs: list, blob) -> bool:
    """True for the odd d100 in a five-die sample photo.

    Rolls use the majority d100. In each Samples/D100 group shot, the bottom-left
    die has thicker strokes and different neighboring numbers, so it is left out
    of the training cutouts. Templates stay untouched.
    """
    if rank != "d100" or split != "Samples" or len(blobs) != 5:
        return False
    bottom = sorted(blobs, key=lambda item: item.center[1], reverse=True)[:2]
    minority = min(bottom, key=lambda item: item.center[0])
    return blob is minority


def iter_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def load_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def load_calibration_backgrounds(raw_dir: Path) -> list[np.ndarray]:
    cal_dir = raw_dir / "Calibration"
    paths = iter_images(cal_dir)
    if not paths:
        raise FileNotFoundError(f"No calibration images in {cal_dir}")
    return [load_bgr(path) for path in paths]


def build_manifests(raw_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    templates = []
    for path in iter_images(raw_dir / "Templates"):
        if path.parent.name in {"Purple D10", "Tetrahedron D4"}:
            continue
        parsed = parse_template_name(path.name)
        if not parsed:
            continue
        rank, face, variant = parsed
        templates.append(
            {
                "path": str(path.relative_to(raw_dir)),
                "split": "Templates",
                "die_rank": rank,
                "face_value": face,
                "variant": variant,
                "expected_dice": 1,
            }
        )

    samples = []
    for path in iter_images(raw_dir / "Samples"):
        parsed = parse_sample_name(path.name)
        if not parsed:
            continue
        rank, face, shot = parsed
        samples.append(
            {
                "path": str(path.relative_to(raw_dir)),
                "split": "Samples",
                "die_rank": rank,
                "face_value": face,
                "shot": shot,
                "expected_dice": expected_sample_count(rank),
            }
        )

    rolls = []
    rolls_root = raw_dir / "Rolls"
    for path in iter_images(rolls_root):
        rel = path.relative_to(raw_dir)
        parts = rel.parts
        if len(parts) >= 2 and parts[1] == "New":
            subset = "Rolls/New"
        elif len(parts) >= 2 and parts[1] == "OLD":
            subset = "Rolls/OLD"
        else:
            subset = "Rolls"
        expected, tags = parse_roll_expectation(path.name)
        rolls.append(
            {
                "path": str(rel),
                "split": subset,
                "expected_counts": expected,
                "tags": list(tags),
            }
        )

    calibration = [
        {"path": str(path.relative_to(raw_dir)), "split": "Calibration"}
        for path in iter_images(raw_dir / "Calibration")
    ]

    summary = {
        "raw_dir": str(raw_dir),
        "templates": len(templates),
        "samples": len(samples),
        "rolls": dict(Counter(row["split"] for row in rolls)),
        "calibration": len(calibration),
        "faces_templates": dict(Counter(f"{row['die_rank']}:{row['face_value']}" for row in templates)),
    }
    _write_csv(out_dir / "templates.csv", templates)
    _write_csv(out_dir / "samples.csv", samples)
    _write_jsonl(out_dir / "rolls.jsonl", rolls)
    _write_csv(out_dir / "calibration.csv", calibration)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def extract_cutouts(raw_dir: Path, crops_dir: Path, crop_size: int = 128) -> dict:
    backgrounds = load_calibration_backgrounds(raw_dir)
    tray = tray_mask_from_backgrounds(backgrounds)
    crop_root = crops_dir / "crop128"
    if crop_root.exists():
        shutil.rmtree(crop_root)
    crops_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    anomalies = []
    excluded_minority_d100 = 0

    def handle(path: Path, rank: str, face: int, split: str, expected: int) -> None:
        nonlocal excluded_minority_d100
        image = load_bgr(path)
        blobs = find_die_blobs(image, tray_mask=tray)
        if len(blobs) != expected:
            anomalies.append(f"{path.name}: found {len(blobs)} dice, expected {expected}")
        for i, blob in enumerate(blobs):
            if is_minority_d100_sample(rank, split, blobs, blob):
                excluded_minority_d100 += 1
                continue
            crop = crop_die(image, blob, size=crop_size)
            pose = pose_from_blob(blob)
            crop_id = f"{split[:3].lower()}_{path.stem.replace(' ', '_')}_die{i}"
            rank_dir = crops_dir / "crop128" / rank
            rank_dir.mkdir(parents=True, exist_ok=True)
            crop_path = rank_dir / f"{crop_id}.png"
            cv2.imwrite(str(crop_path), crop)
            rows.append(
                {
                    "crop_id": crop_id,
                    "source_split": split,
                    "source_file": str(path.relative_to(raw_dir)),
                    "die_rank": rank,
                    "face_value": face,
                    "crop_path": str(crop_path.relative_to(crops_dir)),
                    "bbox_x": blob.bbox[0],
                    "bbox_y": blob.bbox[1],
                    "bbox_w": blob.bbox[2],
                    "bbox_h": blob.bbox[3],
                    "area": int(blob.area),
                    "rotation_deg": round(pose.rotation_deg, 3),
                    "scale_px": round(pose.scale_px, 3),
                    "aspect_ratio": round(pose.aspect_ratio, 4),
                    "skew": round(pose.skew, 4),
                }
            )

    for path in iter_images(raw_dir / "Templates"):
        if path.parent.name in {"Purple D10", "Tetrahedron D4"}:
            continue
        parsed = parse_template_name(path.name)
        if parsed:
            handle(path, parsed[0], parsed[1], "Templates", 1)

    for path in iter_images(raw_dir / "Samples"):
        parsed = parse_sample_name(path.name)
        if parsed:
            handle(path, parsed[0], parsed[1], "Samples", expected_sample_count(parsed[0]))

    _write_csv(crops_dir / "manifest.csv", rows)
    per_face = defaultdict(Counter)
    for row in rows:
        per_face[row["die_rank"]][str(row["face_value"])] += 1
    summary = {
        "cutouts": len(rows),
        "excluded_minority_d100": excluded_minority_d100,
        "anomalies": anomalies,
        "per_rank": dict(Counter(row["die_rank"] for row in rows)),
        "per_face": {rank: dict(counter) for rank, counter in per_face.items()},
    }
    (crops_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
