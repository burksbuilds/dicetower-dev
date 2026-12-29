#!/usr/bin/env python3
"""Score the trained detectors on the held-out tray images."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dice_yolo"))

from cuda_nms import enable_cuda_nms_fallback  # noqa: E402
from labels import DIE_RANKS  # noqa: E402

DEFAULT_RESULTS = ROOT / "dice_yolo" / "results"
DEFAULT_WORK = ROOT / "dice_yolo" / "work"


def detections(model, image_path: Path, conf: float) -> list[dict]:
    result = model.predict(str(image_path), conf=conf, verbose=False)[0]
    rows = []
    if result.boxes is None:
        return rows
    names = result.names
    for box in result.boxes:
        cls_id = int(box.cls[0])
        rows.append(
            {
                "name": names[cls_id],
                "confidence": float(box.conf[0]),
                "xyxy": [float(v) for v in box.xyxy[0].tolist()],
            }
        )
    rows.sort(key=lambda item: item["confidence"], reverse=True)
    return rows


def expected_counts(label_path: Path, task: str) -> Counter:
    counts = Counter()
    if not label_path.exists():
        return counts
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        cls_id = int(line.split()[0])
        name = "die" if task == "any_die" else DIE_RANKS[cls_id]
        counts[name] += 1
    return counts


def score_task(model, work_dir: Path, task: str, conf: float) -> dict:
    image_dir = work_dir / "images" / "val"
    label_dir = work_dir / "labels" / "val"
    rows = []
    count_match = 0
    rank_match = 0
    for image_path in sorted(image_dir.glob("*.jpg")):
        expected = expected_counts(label_dir / f"{image_path.stem}.txt", task)
        found = detections(model, image_path, conf)
        predicted = Counter(item["name"] for item in found)
        matched = predicted == expected
        count_match += int(matched)
        if task == "rank":
            rank_match += int(matched)
        rows.append(
            {
                "image": image_path.name,
                "expected": dict(expected),
                "predicted": dict(predicted),
                "count_match": matched,
                "detections": found,
            }
        )
    n = len(rows)
    summary = {
        "task": task,
        "images": n,
        "count_match": None if n == 0 else round(count_match / n, 4),
        "conf": conf,
    }
    if task == "rank":
        summary["rank_count_match"] = None if n == 0 else round(rank_match / n, 4)
    return {"summary": summary, "images": rows}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--any-weights", type=Path, default=None)
    parser.add_argument("--rank-weights", type=Path, default=None)
    return parser.parse_args()


def default_weights(results: Path, task: str) -> Path:
    onnx = results / task / "best.onnx"
    pt = ROOT / "dice_yolo" / "runs" / task / "weights" / "best.pt"
    return onnx if onnx.exists() else pt


def main() -> None:
    args = parse_args()
    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        raise SystemExit("Install ultralytics first: pip install -r dice_yolo/requirements.txt") from exc

    enable_cuda_nms_fallback()

    report = {}
    for task, override in (("any_die", args.any_weights), ("rank", args.rank_weights)):
        weights = override or default_weights(args.results, task)
        if not weights.exists():
            raise SystemExit(f"Weights not found for {task}: {weights}")
        model = YOLO(str(weights))
        report[task] = score_task(model, args.work / task, task, args.conf)

    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "eval.json").write_text(json.dumps(report, indent=2))
    summary = {task: report[task]["summary"] for task in report}
    (args.results / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
