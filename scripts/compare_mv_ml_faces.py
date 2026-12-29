#!/usr/bin/env python3
"""Score old DiceTowerVision crops with the ML face models and compare readings.

The old matcher supplies rank and center. Each crop is resized to the 128x128
input the face CNNs expect. The report lists face disagreements and cases where
the two confidence scores are far apart.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "dice_vision_ml" / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dice_vision_ml.infer import DiceReader, _preprocess, _softmax  # noqa: E402
from dice_vision_ml.labels import FACE_VALUES  # noqa: E402
from dice_vision_ml.models import prepare_face_crop  # noqa: E402
from run_old_vision_batch import DEFAULT_RAW, build_die_set, build_roi, posix_rel  # noqa: E402

DEFAULT_MV = ROOT / "outputs" / "old_vision" / "results.json"
DEFAULT_OUT = ROOT / "outputs" / "mv_ml_compare"
DEFAULT_MODELS = ROOT / "dice_vision_ml" / "models"
CONFIDENCE_GAP = 0.25
HIGH_CONF = 0.80
LOW_CONF = 0.55


def die_key(rank: str) -> str:
    return str(rank).lower().lstrip("d")


def crop_die(image_bgr: np.ndarray, center: list[int], radius: float, pad: int = 25, size: int = 128) -> np.ndarray:
    cx, cy = int(center[0]), int(center[1])
    half = int(round(radius + pad))
    x0, y0 = cx - half, cy - half
    x1, y1 = cx + half, cy + half
    canvas = np.zeros((2 * half, 2 * half, 3), np.uint8)
    src_x0, src_y0 = max(0, x0), max(0, y0)
    src_x1, src_y1 = min(image_bgr.shape[1], x1), min(image_bgr.shape[0], y1)
    dst_x0, dst_y0 = src_x0 - x0, src_y0 - y0
    canvas[dst_y0 : dst_y0 + (src_y1 - src_y0), dst_x0 : dst_x0 + (src_x1 - src_x0)] = image_bgr[src_y0:src_y1, src_x0:src_x1]
    mask = np.zeros(canvas.shape[:2], np.uint8)
    cv.circle(mask, (half, half), int(round(radius * 1.05)), 255, thickness=cv.FILLED)
    canvas[mask == 0] = 0
    return cv.resize(canvas, (size, size), interpolation=cv.INTER_AREA)


def ml_face(reader: DiceReader, crop_bgr: np.ndarray, rank: str) -> tuple[int | None, float]:
    if rank not in reader.face_sessions:
        return None, 0.0
    view = prepare_face_crop(crop_bgr, rank)
    tensor = _preprocess(view, size=reader.cfg["crops"]["size"])
    logits = reader.face_sessions[rank].run(None, {"image": tensor})[0][0]
    probs = _softmax(logits)
    idx = int(probs.argmax())
    return int(FACE_VALUES[rank][idx]), float(probs[idx])


def ml_rank(reader: DiceReader, crop_bgr: np.ndarray) -> tuple[str, float]:
    tensor = _preprocess(crop_bgr, size=reader.cfg["crops"]["size"])
    logits = reader.rank_session.run(None, {"image": tensor})[0][0]
    probs = _softmax(logits)
    idx = int(probs.argmax())
    from dice_vision_ml.labels import DIE_RANKS

    return DIE_RANKS[idx], float(probs[idx])


def classify_row(mv_face, ml_face_value, mv_conf: float, ml_conf: float, gap: float) -> dict:
    disagree = mv_face != ml_face_value
    conf_gap = abs(float(mv_conf) - float(ml_conf))
    one_sure = (mv_conf >= HIGH_CONF and ml_conf < LOW_CONF) or (ml_conf >= HIGH_CONF and mv_conf < LOW_CONF)
    dissimilar = conf_gap >= gap or one_sure
    reasons = []
    if disagree:
        reasons.append("face_disagree")
    if dissimilar:
        reasons.append("confidence_gap")
    return {
        "face_disagree": disagree,
        "confidence_gap": round(conf_gap, 4),
        "confidence_dissimilar": dissimilar,
        "flagged": bool(reasons),
        "reasons": reasons,
    }


def summarize(rows: list[dict]) -> dict:
    by_split: dict[str, dict] = {}
    for split in ("Templates", "Samples", "Rolls", "Rolls/OLD", "Rolls/New"):
        subset = [row for row in rows if row["split"] == split]
        if not subset:
            continue
        labeled = [row for row in subset if row["expected_face"] is not None]
        by_split[split] = {
            "dice": len(subset),
            "face_disagree": sum(1 for row in subset if row["face_disagree"]),
            "confidence_dissimilar": sum(1 for row in subset if row["confidence_dissimilar"]),
            "flagged": sum(1 for row in subset if row["flagged"]),
            "mv_face_acc": None
            if not labeled
            else round(sum(1 for row in labeled if row["mv_face"] == row["expected_face"]) / len(labeled), 4),
            "ml_face_acc": None
            if not labeled
            else round(sum(1 for row in labeled if row["ml_face"] == row["expected_face"]) / len(labeled), 4),
            "ml_rank_match": round(
                sum(1 for row in subset if row["ml_rank"] == row["mv_rank"]) / len(subset), 4
            ),
        }
    return {
        "dice": len(rows),
        "face_disagree": sum(1 for row in rows if row["face_disagree"]),
        "confidence_dissimilar": sum(1 for row in rows if row["confidence_dissimilar"]),
        "flagged": sum(1 for row in rows if row["flagged"]),
        "splits": by_split,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "path",
        "split",
        "die_index",
        "mv_rank",
        "ml_rank",
        "ml_rank_confidence",
        "mv_face",
        "mv_face_confidence",
        "mv_face_accepted",
        "ml_face",
        "ml_face_confidence",
        "expected_face",
        "face_disagree",
        "confidence_gap",
        "confidence_dissimilar",
        "reasons",
        "center_x",
        "center_y",
        "crop_path",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames} | {"reasons": ",".join(row["reasons"])})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--mv-results", type=Path, default=DEFAULT_MV)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--gap", type=float, default=CONFIDENCE_GAP)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.raw.exists():
        raise SystemExit(f"Better Lens folder not found: {args.raw}")
    if not args.mv_results.exists():
        raise SystemExit(f"Old vision results not found: {args.mv_results}")
    payload = json.loads(args.mv_results.read_text())
    images = payload["images"]
    if args.limit:
        images = images[: args.limit]

    print("building die set for crop radii", flush=True)
    roi = build_roi(args.raw)
    dieset = build_die_set(args.raw, roi)
    radii = {
        f"d{name}": float(die.imaging_settings.average_circumscribed_radius)
        for name, die in dieset.dies.items()
    }

    reader = DiceReader(args.models / "rank.onnx", args.models / "face_d4.onnx")
    crop_dir = args.out / "flagged_crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for image_row in images:
        if image_row.get("error") or not image_row.get("dice"):
            continue
        rel_path = posix_rel(image_row["path"])
        image_path = args.raw / rel_path
        image = cv.imread(str(image_path), cv.IMREAD_COLOR)
        if image is None:
            continue
        for index, die in enumerate(image_row["dice"]):
            rank = die["die_rank"]
            crop = crop_die(image, die["center"], radii[rank])
            face, face_conf = ml_face(reader, crop, rank)
            rank_guess, rank_conf = ml_rank(reader, crop)
            flags = classify_row(die["face_guess"], face, die["face_confidence"], face_conf, args.gap)
            crop_path = ""
            if flags["flagged"]:
                stem = Path(rel_path).stem.replace(" ", "_")
                crop_name = f"{posix_rel(image_row['split']).replace('/', '_')}_{stem}_die{index}.png"
                crop_path = str((crop_dir / crop_name).relative_to(args.out)).replace("\\", "/")
                cv.imwrite(str(crop_dir / crop_name), crop)
            rows.append(
                {
                    "path": rel_path,
                    "split": posix_rel(image_row["split"]),
                    "die_index": index,
                    "mv_rank": rank,
                    "ml_rank": rank_guess,
                    "ml_rank_confidence": round(rank_conf, 4),
                    "mv_face": die["face_guess"],
                    "mv_face_confidence": round(float(die["face_confidence"]), 4),
                    "mv_face_accepted": die["face_accepted"],
                    "ml_face": face,
                    "ml_face_confidence": round(face_conf, 4),
                    "expected_rank": image_row.get("expected_rank"),
                    "expected_face": image_row.get("expected_face"),
                    "center_x": die["center"][0],
                    "center_y": die["center"][1],
                    "crop_path": crop_path,
                    **flags,
                }
            )
        print(f"{image_row['path']}: {len(image_row['dice'])} dice", flush=True)

    flagged = [row for row in rows if row["flagged"]]
    summary = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(json.dumps({"summary": summary, "dice": rows}, indent=2))
    (args.out / "flagged.json").write_text(json.dumps(flagged, indent=2))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    write_csv(args.out / "comparison.csv", rows)
    write_csv(args.out / "flagged.csv", flagged)

    print(json.dumps(summary, indent=2), flush=True)
    print(f"flagged {len(flagged)} of {len(rows)} dice", flush=True)
    by_reason = Counter(reason for row in flagged for reason in row["reasons"])
    print("reasons", dict(by_reason), flush=True)
    by_rank = defaultdict(int)
    for row in flagged:
        if row["face_disagree"]:
            by_rank[row["mv_rank"]] += 1
    print("face disagreements by rank", dict(by_rank), flush=True)


if __name__ == "__main__":
    main()
