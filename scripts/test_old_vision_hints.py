#!/usr/bin/env python3
"""Check DiceTowerVision rank-hint semantics on Better Lens photos."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cv2 as cv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_old_vision_batch import DEFAULT_RAW, build_die_set, build_roi  # noqa: E402
from DiceTowerVision import LOG_LEVEL_FATAL  # noqa: E402


def read_rgb(path: Path):
    image = cv.imread(str(path), cv.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv.cvtColor(image, cv.COLOR_BGR2RGB)


def ranks(results) -> list[str]:
    return [result.best_die_match.die.name for result in results]


def main() -> None:
    raw = DEFAULT_RAW
    if not raw.exists():
        raise SystemExit(f"Better Lens folder not found: {raw}")

    roi = build_roi(raw)
    dieset = build_die_set(raw, roi)
    sample = read_rgb(raw / "Samples" / "D6" / "Group D6-6 (1).jpg")
    mixed = read_rgb(raw / "Rolls" / "d4d6d8d10d12d20d100 (1).jpg")

    unlimited_d6 = dieset.get_die_faces_from_image(
        sample, rolls={"6": -1}, roi_mask=roi, log_level=LOG_LEVEL_FATAL
    )
    assert ranks(unlimited_d6) == ["6"] * 5, ranks(unlimited_d6)

    capped_d6 = dieset.get_die_faces_from_image(
        sample, rolls={"6": 2}, roi_mask=roi, log_level=LOG_LEVEL_FATAL
    )
    assert ranks(capped_d6) == ["6"] * 2, ranks(capped_d6)

    only_d6_mixed = dieset.get_die_faces_from_image(
        mixed, rolls={"6": -1}, roi_mask=roi, log_level=LOG_LEVEL_FATAL
    )
    assert ranks(only_d6_mixed) == ["6"], ranks(only_d6_mixed)

    all_ranks = dieset.get_die_faces_from_image(
        mixed, rolls=None, roi_mask=roi, log_level=LOG_LEVEL_FATAL
    )
    assert sorted(ranks(all_ranks)) == ["10", "100", "12", "20", "4", "6", "8"], ranks(all_ranks)

    print("rank-hint checks passed")


if __name__ == "__main__":
    main()
