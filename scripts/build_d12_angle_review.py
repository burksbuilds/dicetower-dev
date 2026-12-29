#!/usr/bin/env python3
"""Build d12 crops for manual review of upright-angle labels.

Each card shows the original 128 crop, the crop rotated by the old matcher
angle, and the crop rotated by the face-and-angle model. If the matcher panel
is not upright, open the matching angle-pick sheet and write the clockwise
angle that does make the printed number upright.

Review images stay in ``outputs/d12_angle_review``. The CSV to fill is
``review/d12_angle_review.csv``.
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
from dice_vision_ml.labels import FACE_VALUES  # noqa: E402
from dice_vision_ml.models import decode_upright_rotation, prepare_face_crop  # noqa: E402
from dice_vision_ml.pose import rotate_square  # noqa: E402
from dice_vision_ml.train import load_crop_rows  # noqa: E402
from dice_vision_ml.train_face_angle import circular_delta_deg, load_angle_labels  # noqa: E402

DEFAULT_CROPS = ROOT / "outputs" / "reviewed_face_crops"
DEFAULT_ANGLES = ROOT / "dice_vision_ml" / "labels" / "face_angles.csv"
DEFAULT_MODELS = ROOT / "dice_vision_ml" / "models_face_angle"
DEFAULT_OUT = ROOT / "outputs" / "d12_angle_review"
DEFAULT_CSV = ROOT / "review" / "d12_angle_review.csv"
RANK = "d12"
PANEL = 256
PICK_TILE = 112
PICK_STEP = 15
CSV_FIELDS = [
    "crop_id",
    "face_value",
    "source_split",
    "source_file",
    "angle_trusted",
    "skip_reason",
    "matcher_angle",
    "matcher_confidence",
    "model_face",
    "model_angle",
    "angle_error",
    "review_index",
    "card_path",
    "pick_path",
    "matcher_ok",
    "corrected_upright_deg",
    "notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, default=DEFAULT_CROPS)
    parser.add_argument("--angles", type=Path, default=DEFAULT_ANGLES)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    return parser.parse_args()


class D12AngleModel:
    def __init__(self, models_dir: Path):
        cfg = load_config()
        providers = cfg["inference"].get("providers", ["CPUExecutionProvider"])
        self.size = cfg["crops"]["size"]
        path = models_dir / f"face_{RANK}.onnx"
        data = path.with_name(path.name + ".data")
        if not path.exists() or (path.stat().st_size < 100_000 and not data.exists()):
            raise FileNotFoundError(f"Missing d12 face-angle model: {path}")
        self.session = ort.InferenceSession(str(path), providers=providers)

    def predict(self, crop_bgr: np.ndarray) -> tuple[int, float, float]:
        view = prepare_face_crop(crop_bgr, RANK)
        tensor = _preprocess(view, size=self.size)
        outputs = self.session.run(None, {"image": tensor})
        probs = _softmax(outputs[0][0])
        idx = int(probs.argmax())
        angle = decode_upright_rotation(outputs[1][0])
        return int(FACE_VALUES[RANK][idx]), float(probs[idx]), angle


def upscale(crop: np.ndarray, side: int) -> np.ndarray:
    return cv2.resize(crop, (side, side), interpolation=cv2.INTER_CUBIC)


def banner(width: int, lines: list[str], height: int = 28) -> np.ndarray:
    image = np.full((height * len(lines) + 8, width, 3), 24, dtype=np.uint8)
    for index, line in enumerate(lines):
        cv2.putText(
            image,
            line,
            (8, 22 + index * height),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    return image


def labeled_panel(crop: np.ndarray, title: str) -> np.ndarray:
    panel = upscale(crop, PANEL)
    label = banner(PANEL, [title], height=26)
    return np.concatenate([label, panel], axis=0)


def missing_panel(title: str) -> np.ndarray:
    panel = np.full((PANEL, PANEL, 3), 40, dtype=np.uint8)
    cv2.putText(panel, "no matcher angle", (28, PANEL // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1, cv2.LINE_AA)
    label = banner(PANEL, [title], height=26)
    return np.concatenate([label, panel], axis=0)


def make_card(crop: np.ndarray, row: dict) -> np.ndarray:
    original = labeled_panel(crop, "ORIGINAL")
    if row["matcher_angle"]:
        matcher = labeled_panel(rotate_square(crop, float(row["matcher_angle"])), "MATCHER UPRIGHT")
    else:
        matcher = missing_panel("MATCHER UPRIGHT")
    model = labeled_panel(rotate_square(crop, float(row["model_angle"])), "MODEL UPRIGHT")
    gap = np.full((original.shape[0], 8, 3), 24, dtype=np.uint8)
    body = np.concatenate([original, gap, matcher, gap, model], axis=1)
    error = row["angle_error"] or "n/a"
    header = banner(
        body.shape[1],
        [
            f"d12={row['face_value']}  {row['crop_id']}",
            f"matcher {row['matcher_angle'] or 'none'}   model {row['model_angle']}   error {error}   conf {row['matcher_confidence'] or 'n/a'}",
        ],
    )
    footer = banner(
        body.shape[1],
        ["If MATCHER UPRIGHT is wrong, use the angle-pick sheet and fill corrected_upright_deg."],
    )
    return np.concatenate([header, body, footer], axis=0)


def make_pick_sheet(crop: np.ndarray, crop_id: str, face_value: str) -> np.ndarray:
    tiles = []
    for angle in range(0, 360, PICK_STEP):
        tile = upscale(rotate_square(crop, float(angle)), PICK_TILE)
        label = banner(PICK_TILE, [f"{angle} deg"], height=22)
        tiles.append(np.concatenate([label, tile], axis=0))
    rows = []
    for start in range(0, len(tiles), 6):
        rows.append(np.concatenate(tiles[start : start + 6], axis=1))
    grid = np.concatenate(rows, axis=0)
    header = banner(grid.shape[1], [f"d12={face_value}  {crop_id}", "Write the clockwise angle whose panel reads upright."])
    return np.concatenate([header, grid], axis=0)


def make_face_sheet(cards: list[tuple[dict, np.ndarray]]) -> np.ndarray:
    thumbs = []
    for row, crop in cards:
        if row["matcher_angle"]:
            view = rotate_square(crop, float(row["matcher_angle"]))
            title = f"{row['review_index']}  err {row['angle_error'] or 'n/a'}"
        else:
            view = crop
            title = f"{row['review_index']}  no matcher"
        tile = upscale(view, 160)
        label = banner(160, [title, f"d12={row['face_value']}"], height=24)
        thumbs.append(np.concatenate([label, tile], axis=0))
    columns = 4
    while len(thumbs) % columns:
        thumbs.append(np.full_like(thumbs[0], 24))
    rows = [np.concatenate(thumbs[start : start + columns], axis=1) for start in range(0, len(thumbs), columns)]
    return np.concatenate(rows, axis=0)


def review_sort_key(row: dict) -> tuple:
    trusted = row["angle_trusted"] == "1"
    error = float(row["angle_error"]) if row["angle_error"] else -1.0
    return (0 if not trusted else 1, -error, int(row["face_value"]), row["crop_id"])


def main() -> None:
    args = parse_args()
    labels = load_angle_labels(args.angles)
    model = D12AngleModel(args.models)
    crop_rows = [row for row in load_crop_rows(args.crops) if row["die_rank"] == RANK]
    if not crop_rows:
        raise SystemExit(f"No d12 crops in {args.crops}")

    cards_dir = args.out / "cards"
    picks_dir = args.out / "angle_picks"
    sheets_dir = args.out / "by_face"
    for folder in (cards_dir, picks_dir, sheets_dir):
        folder.mkdir(parents=True, exist_ok=True)

    records = []
    crops_by_id = {}
    for crop_row in crop_rows:
        crop_id = crop_row["crop_id"]
        crop = cv2.imread(str(args.crops / crop_row["crop_path"]), cv2.IMREAD_COLOR)
        if crop is None:
            raise FileNotFoundError(args.crops / crop_row["crop_path"])
        label = labels.get(crop_id, {})
        model_face, _model_conf, model_angle = model.predict(crop)
        trusted = label.get("angle_trusted") == "1" and label.get("upright_rotation_deg")
        matcher_angle = f"{float(label['upright_rotation_deg']):.3f}" if trusted else ""
        error = ""
        if trusted:
            error = f"{circular_delta_deg(model_angle, float(label['upright_rotation_deg'])):.3f}"
        record = {
            "crop_id": crop_id,
            "face_value": crop_row["face_value"],
            "source_split": crop_row.get("source_split", ""),
            "source_file": crop_row.get("source_file", label.get("source_file", "")),
            "angle_trusted": label.get("angle_trusted", "0"),
            "skip_reason": label.get("skip_reason", ""),
            "matcher_angle": matcher_angle,
            "matcher_confidence": label.get("mv_face_confidence", ""),
            "model_face": str(model_face),
            "model_angle": f"{model_angle:.3f}",
            "angle_error": error,
            "card_path": "",
            "pick_path": "",
            "matcher_ok": "",
            "corrected_upright_deg": "",
            "notes": "",
        }
        records.append(record)
        crops_by_id[crop_id] = crop

    records.sort(key=review_sort_key)
    face_groups: dict[str, list[tuple[dict, np.ndarray]]] = {}
    for index, record in enumerate(records, start=1):
        crop = crops_by_id[record["crop_id"]]
        face = int(record["face_value"])
        stem = f"{index:03d}_{record['crop_id']}"
        card_path = cards_dir / f"face_{face:02d}" / f"{stem}.png"
        pick_path = picks_dir / f"face_{face:02d}" / f"{stem}.png"
        card_path.parent.mkdir(parents=True, exist_ok=True)
        pick_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(card_path), make_card(crop, record))
        cv2.imwrite(str(pick_path), make_pick_sheet(crop, record["crop_id"], record["face_value"]))
        record["review_index"] = f"{index:03d}"
        record["card_path"] = card_path.relative_to(ROOT).as_posix()
        record["pick_path"] = pick_path.relative_to(ROOT).as_posix()
        face_groups.setdefault(record["face_value"], []).append((record, crop))

    for face, items in face_groups.items():
        sheet = make_face_sheet(items)
        cv2.imwrite(str(sheets_dir / f"face_{int(face):02d}_matcher_upright.png"), sheet)

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(records)

    trusted = [row for row in records if row["angle_error"]]
    summary = {
        "rank": RANK,
        "crops": len(records),
        "trusted_angles": len(trusted),
        "untrusted": len(records) - len(trusted),
        "model_face_misses": sum(row["model_face"] != row["face_value"] for row in records),
        "trusted_error_over_15": sum(float(row["angle_error"]) > 15.0 for row in trusted),
        "trusted_error_over_30": sum(float(row["angle_error"]) > 30.0 for row in trusted),
        "review_csv": args.csv.relative_to(ROOT).as_posix(),
        "cards": cards_dir.relative_to(ROOT).as_posix(),
        "angle_picks": picks_dir.relative_to(ROOT).as_posix(),
        "by_face": sheets_dir.relative_to(ROOT).as_posix(),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
