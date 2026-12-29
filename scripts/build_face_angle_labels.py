#!/usr/bin/env python3
"""Build upright-angle labels for reviewed face crops.

The old matcher records ``top_match_angle`` when it accepts a face. Rotating
the crop clockwise by that angle makes the printed number upright, because the
variant-A templates are photographed upright. A face-model confidence sweep is
scored on the same crops and compared with the matcher angle. The sweep is not
used as a training label.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cv2 as cv
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dice_vision_ml" / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dice_vision_ml.config import load_config  # noqa: E402
from dice_vision_ml.infer import _preprocess, _softmax  # noqa: E402
from dice_vision_ml.labels import FACE_VALUES  # noqa: E402
from dice_vision_ml.models import prepare_face_crop  # noqa: E402
from dice_vision_ml.pose import rotate_square  # noqa: E402
from run_old_vision_batch import (  # noqa: E402
    DEFAULT_RAW,
    build_die_set,
    build_roi,
    parse_roll_expectation,
    posix_rel,
    rolls_hint,
)

DEFAULT_CROPS = ROOT / "outputs" / "reviewed_face_crops"
DEFAULT_MV_CROPS = ROOT / "outputs" / "mv_training_crops"
DEFAULT_RESULTS = ROOT / "outputs" / "old_vision" / "results.json"
DEFAULT_MODELS = ROOT / "dice_vision_ml" / "models_reviewed"
DEFAULT_LABELS = ROOT / "dice_vision_ml" / "labels" / "face_angles.csv"
DEFAULT_SUMMARY = ROOT / "dice_vision_ml" / "labels" / "face_angles_summary.json"
DEFAULT_RAW_OUT = ROOT / "outputs" / "face_angles"
CENTER_TOLERANCE_PX = 25.0
SWEEP_STEP_DEG = 15
AGREE_DEG = 20.0

FIELDNAMES = [
    "crop_id",
    "source_file",
    "die_rank",
    "face_value",
    "upright_rotation_deg",
    "angle_trusted",
    "angle_source",
    "mv_face",
    "mv_face_accepted",
    "mv_face_confidence",
    "mv_match_angle",
    "mv_match_scale",
    "sweep_rotation_deg",
    "sweep_face",
    "sweep_confidence",
    "sweep_delta_deg",
    "rotationally_symmetric",
    "skip_reason",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--crops", type=Path, default=DEFAULT_CROPS)
    parser.add_argument("--mv-crops", type=Path, default=DEFAULT_MV_CROPS)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--raw-out", type=Path, default=DEFAULT_RAW_OUT)
    parser.add_argument("--skip-sweep", action="store_true")
    return parser.parse_args()


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def circular_delta(a: float, b: float) -> float:
    delta = abs((a - b) % 360.0)
    return min(delta, 360.0 - delta)


def normalize_deg(angle: float) -> float:
    return float(angle) % 360.0


def load_centers(mv_crops: Path) -> dict[str, tuple[float, float]]:
    centers: dict[str, tuple[float, float]] = {}
    for bucket in ("gold", "candidates", "review"):
        manifest = mv_crops / bucket / "manifest.csv"
        if not manifest.exists():
            continue
        for row in load_csv(manifest):
            centers[row["crop_id"]] = (float(row["center_x"]), float(row["center_y"]))
    return centers


def hint_for_image(results_by_path: dict[str, dict], rel_path: str) -> dict[str, int] | None:
    row = results_by_path.get(rel_path)
    if row and row.get("rolls_hint"):
        return {str(key): int(value) for key, value in row["rolls_hint"].items()}
    expected, _tags = parse_roll_expectation(Path(rel_path).name)
    return rolls_hint(expected)


def serialize_match(result) -> dict:
    best = max(result.all_face_matches, key=lambda match: match.confidence)
    accepted = result.best_face_match is not None
    match = result.best_face_match if accepted else best
    warp = match.top_face_match.affine_warp
    angle = None if warp is None else float(match.top_face_match.affine_warp_components.angle)
    scale = None if warp is None else float(match.top_face_match.affine_warp_components.scale_x)
    center = result.get_center_point()
    return {
        "die_rank": f"d{match.face.die.name}",
        "face_value": int(match.face.value),
        "face_accepted": accepted,
        "face_confidence": float(match.confidence),
        "match_angle": angle,
        "match_scale": scale,
        "center": [float(center[0]), float(center[1])],
    }


def score_sources(raw_dir: Path, source_files: list[str], results_by_path: dict[str, dict]) -> dict[str, list[dict]]:
    roi = build_roi(raw_dir)
    dieset = build_die_set(raw_dir, roi)
    scored: dict[str, list[dict]] = {}
    for index, rel_path in enumerate(source_files, start=1):
        image_bgr = cv.imread(str(raw_dir / rel_path), cv.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(raw_dir / rel_path)
        image_rgb = cv.cvtColor(image_bgr, cv.COLOR_BGR2RGB)
        matches = dieset.get_die_faces_from_image(
            image_rgb,
            rolls=hint_for_image(results_by_path, rel_path),
            roi_mask=roi,
            rank_confidence=0.75,
            face_confidence=0.75,
            log_level=0,
        )
        scored[rel_path] = [serialize_match(result) for result in matches]
        if index % 25 == 0 or index == len(source_files):
            print(f"matched {index}/{len(source_files)} images", flush=True)
    return scored


def nearest_die(dice: list[dict], center: tuple[float, float], rank: str) -> dict | None:
    best = None
    best_dist = CENTER_TOLERANCE_PX
    for die in dice:
        if die["die_rank"] != rank:
            continue
        dist = math.hypot(die["center"][0] - center[0], die["center"][1] - center[1])
        if dist <= best_dist:
            best = die
            best_dist = dist
    return best


class FaceSweep:
    def __init__(self, models_dir: Path):
        cfg = load_config()
        providers = cfg["inference"].get("providers", ["CPUExecutionProvider"])
        self.size = cfg["crops"]["size"]
        self.sessions = {}
        missing = []
        for rank in FACE_VALUES:
            path = models_dir / f"face_{rank}.onnx"
            data = path.with_name(path.name + ".data")
            if not path.exists() or (path.stat().st_size < 100_000 and not data.exists()):
                missing.append(path.name)
                continue
            self.sessions[rank] = ort.InferenceSession(str(path), providers=providers)
        if missing:
            raise FileNotFoundError(f"Missing reviewed face models: {', '.join(missing)}")

    def classify(self, crop_bgr: np.ndarray, rank: str) -> tuple[int, float]:
        view = prepare_face_crop(crop_bgr, rank)
        tensor = _preprocess(view, size=self.size)
        logits = self.sessions[rank].run(None, {"image": tensor})[0][0]
        probs = _softmax(logits)
        idx = int(probs.argmax())
        return int(FACE_VALUES[rank][idx]), float(probs[idx])

    def upright_angle(self, crop_bgr: np.ndarray, rank: str) -> tuple[float, int, float]:
        best_conf = -1.0
        chosen = 0.0
        chosen_face = -1
        for angle in range(0, 360, SWEEP_STEP_DEG):
            rotated = rotate_square(crop_bgr, float(angle))
            face, conf = self.classify(rotated, rank)
            if conf > best_conf:
                best_conf = conf
                chosen = float(angle)
                chosen_face = face
        return chosen, chosen_face, best_conf


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def main() -> None:
    args = parse_args()
    reviewed = load_csv(args.crops / "manifest.csv")
    centers = load_centers(args.mv_crops)
    results_by_path = {}
    if args.results.exists():
        payload = json.loads(args.results.read_text())
        results_by_path = {posix_rel(row["path"]): row for row in payload["images"]}

    source_files = sorted({posix_rel(row["source_file"]) for row in reviewed})
    scored = score_sources(args.raw, source_files, results_by_path)
    args.raw_out.mkdir(parents=True, exist_ok=True)
    (args.raw_out / "mv_angles.json").write_text(json.dumps(scored, indent=2))

    sweep = None if args.skip_sweep else FaceSweep(args.models)
    rows = []
    skip_reasons: Counter[str] = Counter()
    trusted_by_rank: Counter[str] = Counter()
    agree_by_rank: dict[str, list[float]] = defaultdict(list)
    template_angles: list[float] = []

    for index, item in enumerate(reviewed, start=1):
        crop_id = item["crop_id"]
        rank = item["die_rank"]
        face_value = int(item["face_value"])
        source = posix_rel(item["source_file"])
        center = centers.get(crop_id)
        die = None if center is None else nearest_die(scored.get(source, []), center, rank)
        skip = ""
        trusted = False
        upright = ""
        if center is None:
            skip = "missing_center"
        elif die is None:
            skip = "no_matcher_die"
        elif not die["face_accepted"]:
            skip = "face_not_accepted"
        elif int(die["face_value"]) != face_value:
            skip = "accepted_face_differs"
        elif die["match_angle"] is None:
            skip = "missing_match_angle"
        else:
            trusted = True
            upright = f"{normalize_deg(die['match_angle']):.3f}"
            trusted_by_rank[rank] += 1
            if item["source_split"] == "Templates":
                template_angles.append(circular_delta(float(upright), 0.0))

        sweep_angle = ""
        sweep_face = ""
        sweep_conf = ""
        sweep_delta = ""
        if sweep is not None:
            crop = cv.imread(str(args.crops / item["crop_path"]), cv.IMREAD_COLOR)
            if crop is None:
                raise FileNotFoundError(args.crops / item["crop_path"])
            angle, predicted, conf = sweep.upright_angle(crop, rank)
            sweep_angle = f"{angle:.3f}"
            sweep_face = str(predicted)
            sweep_conf = f"{conf:.4f}"
            if trusted:
                delta = circular_delta(angle, float(upright))
                sweep_delta = f"{delta:.3f}"
                agree_by_rank[rank].append(delta)

        if skip:
            skip_reasons[skip] += 1
        rows.append(
            {
                "crop_id": crop_id,
                "source_file": source,
                "die_rank": rank,
                "face_value": face_value,
                "upright_rotation_deg": upright,
                "angle_trusted": "1" if trusted else "0",
                "angle_source": "old_mv_top_match_angle" if trusted else "",
                "mv_face": "" if die is None else die["face_value"],
                "mv_face_accepted": "" if die is None else int(bool(die["face_accepted"])),
                "mv_face_confidence": "" if die is None else f"{die['face_confidence']:.4f}",
                "mv_match_angle": "" if die is None or die["match_angle"] is None else f"{die['match_angle']:.3f}",
                "mv_match_scale": "" if die is None or die["match_scale"] is None else f"{die['match_scale']:.4f}",
                "sweep_rotation_deg": sweep_angle,
                "sweep_face": sweep_face,
                "sweep_confidence": sweep_conf,
                "sweep_delta_deg": sweep_delta,
                "rotationally_symmetric": "1" if face_value == 0 else "0",
                "skip_reason": skip,
            }
        )
        if sweep is not None and (index % 50 == 0 or index == len(reviewed)):
            print(f"swept {index}/{len(reviewed)} crops", flush=True)

    args.labels.parent.mkdir(parents=True, exist_ok=True)
    with args.labels.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    sweep_summary = {}
    all_deltas = [delta for deltas in agree_by_rank.values() for delta in deltas]
    if all_deltas:
        sweep_summary = {
            "compared": len(all_deltas),
            "agree_within_20_deg": round(sum(delta <= AGREE_DEG for delta in all_deltas) / len(all_deltas), 4),
            "median_delta_deg": round(median(all_deltas) or 0.0, 3),
            "per_rank": {
                rank: {
                    "compared": len(deltas),
                    "agree_within_20_deg": round(sum(delta <= AGREE_DEG for delta in deltas) / len(deltas), 4),
                    "median_delta_deg": round(median(deltas) or 0.0, 3),
                }
                for rank, deltas in sorted(agree_by_rank.items())
            },
        }

    summary = {
        "crops": len(rows),
        "trusted_angles": sum(1 for row in rows if row["angle_trusted"] == "1"),
        "trusted_by_rank": dict(sorted(trusted_by_rank.items())),
        "skip_reasons": dict(skip_reasons),
        "template_median_abs_angle_deg": None if not template_angles else round(median(template_angles) or 0.0, 3),
        "upright_convention": "clockwise degrees to rotate the 128 crop so the printed number reads upright",
        "angle_source": "old matcher top_match_angle, kept only when the accepted face equals the reviewed face value",
        "sweep_comparison": sweep_summary,
        "sweep_used_as_label": False,
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
