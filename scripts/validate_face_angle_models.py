#!/usr/bin/env python3
"""Score face-and-angle ONNX models on the reviewed crops.

Uses the same held-out split as training. Reports face accuracy, upright-angle
error against the trusted matcher labels, and face accuracy after the predicted
upright rotation. Writes a summary that can be committed, plus local preview
crops that stay out of git.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dice_vision_ml" / "src"))

from dice_vision_ml.config import load_config  # noqa: E402
from dice_vision_ml.infer import _preprocess, _softmax  # noqa: E402
from dice_vision_ml.labels import DIE_RANKS, FACE_VALUES  # noqa: E402
from dice_vision_ml.models import decode_upright_rotation, prepare_face_crop  # noqa: E402
from dice_vision_ml.pose import rotate_square  # noqa: E402
from dice_vision_ml.train import load_crop_rows, split_rows  # noqa: E402
from dice_vision_ml.train_face_angle import circular_delta_deg, load_angle_labels  # noqa: E402

DEFAULT_CROPS = ROOT / "outputs" / "reviewed_face_crops"
DEFAULT_ANGLES = ROOT / "dice_vision_ml" / "labels" / "face_angles.csv"
DEFAULT_MODELS = ROOT / "dice_vision_ml" / "models_face_angle"
DEFAULT_BASELINE = ROOT / "dice_vision_ml" / "models_reviewed"
DEFAULT_OUT = ROOT / "dice_vision_ml" / "models_face_angle"
PREVIEW_ANGLES = (0.0, 40.0, 125.0, 250.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, default=DEFAULT_CROPS)
    parser.add_argument("--angles", type=Path, default=DEFAULT_ANGLES)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--previews", type=int, default=8, help="Upright preview crops per rank")
    return parser.parse_args()


class AngleSessions:
    def __init__(self, models_dir: Path):
        cfg = load_config()
        providers = cfg["inference"].get("providers", ["CPUExecutionProvider"])
        self.size = cfg["crops"]["size"]
        self.sessions = {}
        missing = []
        for rank in DIE_RANKS:
            path = models_dir / f"face_{rank}.onnx"
            data = path.with_name(path.name + ".data")
            if not path.exists() or (path.stat().st_size < 100_000 and not data.exists()):
                missing.append(path.name)
                continue
            self.sessions[rank] = ort.InferenceSession(str(path), providers=providers)
        if missing:
            raise FileNotFoundError(f"Missing face-angle models in {models_dir}: {', '.join(missing)}")

    def predict(self, crop_bgr: np.ndarray, rank: str) -> tuple[int, float, float]:
        view = prepare_face_crop(crop_bgr, rank)
        tensor = _preprocess(view, size=self.size)
        outputs = self.sessions[rank].run(None, {"image": tensor})
        logits = outputs[0][0]
        probs = _softmax(logits)
        idx = int(probs.argmax())
        angle = 0.0
        if len(outputs) > 1:
            angle = decode_upright_rotation(outputs[1][0])
        return int(FACE_VALUES[rank][idx]), float(probs[idx]), angle


def median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def score_rows(models: AngleSessions, rows: list[dict], crops_dir: Path, labels: dict[str, dict], baseline: AngleSessions | None) -> dict:
    face_hits = 0
    face_total = 0
    upright_hits = 0
    baseline_hits = 0
    baseline_total = 0
    errors: list[float] = []
    per_rank: dict[str, dict] = {}
    for row in rows:
        rank = row["die_rank"]
        crop = cv2.imread(str(crops_dir / row["crop_path"]), cv2.IMREAD_COLOR)
        if crop is None:
            raise FileNotFoundError(crops_dir / row["crop_path"])
        truth = int(row["face_value"])
        bucket = per_rank.setdefault(rank, {"face_hits": 0, "face_total": 0, "errors": [], "upright_hits": 0})
        for applied in PREVIEW_ANGLES:
            view = rotate_square(crop, applied) if applied else crop
            face, _conf, angle = models.predict(view, rank)
            face_total += 1
            bucket["face_total"] += 1
            if face == truth:
                face_hits += 1
                bucket["face_hits"] += 1
            label = labels.get(row["crop_id"], {})
            trusted = label.get("angle_trusted") == "1" and label.get("rotationally_symmetric") != "1"
            if trusted:
                expected = (float(label["upright_rotation_deg"]) - applied) % 360.0
                error = circular_delta_deg(angle, expected)
                errors.append(error)
                bucket["errors"].append(error)
            upright = rotate_square(view, angle)
            upright_face, _upright_conf, _upright_angle = models.predict(upright, rank)
            if upright_face == truth:
                upright_hits += 1
                bucket["upright_hits"] += 1
            if baseline is not None and rank in baseline.sessions:
                base_face, _base_conf, _base_angle = baseline.predict(view, rank)
                baseline_total += 1
                if base_face == truth:
                    baseline_hits += 1
    summary = {
        "images_scored": face_total,
        "face_acc": round(face_hits / max(face_total, 1), 4),
        "face_acc_after_predicted_upright": round(upright_hits / max(face_total, 1), 4),
        "angle_count": len(errors),
        "angle_median_deg": None if not errors else round(median(errors) or 0.0, 3),
        "angle_within_15_deg": None if not errors else round(sum(error <= 15.0 for error in errors) / len(errors), 4),
        "angle_within_30_deg": None if not errors else round(sum(error <= 30.0 for error in errors) / len(errors), 4),
        "baseline_face_acc": None if baseline_total == 0 else round(baseline_hits / baseline_total, 4),
        "per_rank": {},
    }
    for rank, bucket in sorted(per_rank.items()):
        rank_errors = bucket["errors"]
        summary["per_rank"][rank] = {
            "face_acc": round(bucket["face_hits"] / max(bucket["face_total"], 1), 4),
            "face_acc_after_predicted_upright": round(bucket["upright_hits"] / max(bucket["face_total"], 1), 4),
            "angle_count": len(rank_errors),
            "angle_median_deg": None if not rank_errors else round(median(rank_errors) or 0.0, 3),
            "angle_within_15_deg": None
            if not rank_errors
            else round(sum(error <= 15.0 for error in rank_errors) / len(rank_errors), 4),
        }
    return summary


def write_previews(models: AngleSessions, rows: list[dict], crops_dir: Path, labels: dict[str, dict], out_dir: Path, per_rank: int) -> None:
    preview_dir = out_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    written = {rank: 0 for rank in DIE_RANKS}
    for row in rows:
        rank = row["die_rank"]
        if written[rank] >= per_rank:
            continue
        label = labels.get(row["crop_id"], {})
        if label.get("angle_trusted") != "1":
            continue
        crop = cv2.imread(str(crops_dir / row["crop_path"]), cv2.IMREAD_COLOR)
        if crop is None:
            continue
        _face, _conf, angle = models.predict(crop, rank)
        upright = rotate_square(crop, angle)
        pair = np.concatenate([crop, upright], axis=1)
        cv2.imwrite(str(preview_dir / f"{row['crop_id']}.png"), pair)
        written[rank] += 1


def main() -> None:
    args = parse_args()
    rows = load_crop_rows(args.crops)
    labels = load_angle_labels(args.angles)
    cfg = load_config()
    _train_rows, val_rows = split_rows(rows, cfg["train"]["val_fraction"], cfg["train"]["seed"])
    models = AngleSessions(args.models)
    baseline = None
    if args.baseline.exists():
        try:
            baseline = AngleSessions(args.baseline)
        except FileNotFoundError:
            baseline = None
    summary = {
        "split": "held-out validation rows",
        "val_crops": len(val_rows),
        "models": str(args.models),
        "held_out": score_rows(models, val_rows, args.crops, labels, baseline),
        "all_reviewed": score_rows(models, rows, args.crops, labels, None),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "validation.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    write_previews(models, val_rows, args.crops, labels, args.out, args.previews)
    detail_path = args.out / "validation_rows.csv"
    with detail_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["crop_id", "die_rank", "face_value", "pred_face", "pred_angle", "truth_angle", "angle_error"],
        )
        writer.writeheader()
        for row in val_rows:
            crop = cv2.imread(str(args.crops / row["crop_path"]), cv2.IMREAD_COLOR)
            face, _conf, angle = models.predict(crop, row["die_rank"])
            label = labels.get(row["crop_id"], {})
            truth_angle = label.get("upright_rotation_deg", "")
            error = ""
            if label.get("angle_trusted") == "1" and truth_angle:
                error = f"{circular_delta_deg(angle, float(truth_angle)):.3f}"
            writer.writerow(
                {
                    "crop_id": row["crop_id"],
                    "die_rank": row["die_rank"],
                    "face_value": row["face_value"],
                    "pred_face": face,
                    "pred_angle": f"{angle:.3f}",
                    "truth_angle": truth_angle,
                    "angle_error": error,
                }
            )
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
