#!/usr/bin/env python3
"""Compare old and new face models on the reviewed crop set.

The fair split is the same held-out validation rows used by face training.
The reviewed roll crops are also scored against the manual true values.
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
from dice_vision_ml.models import prepare_face_crop  # noqa: E402
from dice_vision_ml.train import load_crop_rows, split_rows  # noqa: E402

DEFAULT_CROPS = ROOT / "outputs" / "reviewed_face_crops"
DEFAULT_OLD = ROOT / "dice_vision_ml" / "models"
DEFAULT_NEW = ROOT / "dice_vision_ml" / "models_reviewed"
DEFAULT_OUT = ROOT / "outputs" / "old_new_face_compare"


class FaceSessions:
    def __init__(self, models_dir: Path):
        cfg = load_config()
        providers = cfg["inference"].get("providers", ["CPUExecutionProvider"])
        self.size = cfg["crops"]["size"]
        self.sessions = {}
        missing = []
        for rank in DIE_RANKS:
            path = models_dir / f"face_{rank}.onnx"
            if path.exists():
                self.sessions[rank] = ort.InferenceSession(str(path), providers=providers)
            else:
                missing.append(path.name)
        if missing:
            raise FileNotFoundError(
                f"Missing face models in {models_dir}: {', '.join(missing)}"
            )


def score_face(models: FaceSessions, crop_bgr: np.ndarray, rank: str) -> tuple[int, float]:
    view = prepare_face_crop(crop_bgr, rank)
    tensor = _preprocess(view, size=models.size)
    logits = models.sessions[rank].run(None, {"image": tensor})[0][0]
    probs = _softmax(logits)
    idx = int(probs.argmax())
    return int(FACE_VALUES[rank][idx]), float(probs[idx])


def summarize(rows: list[dict], key: str) -> dict:
    if not rows:
        return {"n": 0, "acc": None}
    correct = sum(1 for row in rows if row[key] == row["true_face"])
    by_rank = {}
    for rank in DIE_RANKS:
        subset = [row for row in rows if row["die_rank"] == rank]
        if not subset:
            continue
        hit = sum(1 for row in subset if row[key] == row["true_face"])
        by_rank[rank] = {"n": len(subset), "correct": hit, "acc": round(hit / len(subset), 4)}
    return {"n": len(rows), "correct": correct, "acc": round(correct / len(rows), 4), "per_rank": by_rank}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, default=DEFAULT_CROPS)
    parser.add_argument("--old-models", type=Path, default=DEFAULT_OLD)
    parser.add_argument("--new-models", type=Path, default=DEFAULT_NEW)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_crop_rows(args.crops)
    _train_rows, val_rows = split_rows(rows, args.val_fraction, args.seed)
    val_ids = {row["crop_id"] for row in val_rows}

    old_models = FaceSessions(args.old_models)
    new_models = FaceSessions(args.new_models)

    scored = []
    for row in rows:
        crop = cv2.imread(str(args.crops / row["crop_path"]), cv2.IMREAD_COLOR)
        if crop is None:
            raise FileNotFoundError(args.crops / row["crop_path"])
        rank = row["die_rank"]
        old_face, old_conf = score_face(old_models, crop, rank)
        new_face, new_conf = score_face(new_models, crop, rank)
        scored.append(
            {
                "crop_id": row["crop_id"],
                "die_rank": rank,
                "true_face": int(row["face_value"]),
                "label_source": row.get("label_source", ""),
                "split": "val" if row["crop_id"] in val_ids else "train",
                "old_face": old_face,
                "old_confidence": round(old_conf, 4),
                "new_face": new_face,
                "new_confidence": round(new_conf, 4),
                "old_correct": old_face == int(row["face_value"]),
                "new_correct": new_face == int(row["face_value"]),
            }
        )

    val = [row for row in scored if row["split"] == "val"]
    rolls = [row for row in scored if row["label_source"] == "manual_review"]
    gold = [row for row in scored if row["label_source"] == "filename"]
    summary = {
        "held_out_val": {
            "old_ml": summarize(val, "old_face"),
            "new_ml": summarize(val, "new_face"),
        },
        "reviewed_rolls": {
            "old_ml": summarize(rolls, "old_face"),
            "new_ml": summarize(rolls, "new_face"),
        },
        "gold": {
            "old_ml": summarize(gold, "old_face"),
            "new_ml": summarize(gold, "new_face"),
        },
        "all": {
            "old_ml": summarize(scored, "old_face"),
            "new_ml": summarize(scored, "new_face"),
        },
    }

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "scores.json").write_text(json.dumps(scored, indent=2))
    with (args.out / "scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scored[0].keys()))
        writer.writeheader()
        writer.writerows(scored)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
