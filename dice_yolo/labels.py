"""Shared YOLO label helpers for the tray detectors."""

from __future__ import annotations

import json
from pathlib import Path

DIE_RANKS = ("d4", "d6", "d8", "d10", "d100", "d12", "d20")
RANK_TO_INDEX = {rank: index for index, rank in enumerate(DIE_RANKS)}

# Circumscribed radii from the old matcher on Better Lens templates.
RANK_RADIUS_PX = {
    "d4": 129.0,
    "d6": 118.0,
    "d8": 114.9,
    "d10": 121.1,
    "d100": 119.3,
    "d12": 111.1,
    "d20": 124.0,
}
BOX_SCALE = 1.20

JUNK_NEW = {
    "Rolls/New/20240921-104816.jpg",
    "Rolls/New/20240921-110138.jpg",
    "Rolls/New/20240921-110417.jpg",
}


def posix_rel(path: str) -> str:
    return str(path).replace("\\", "/")


def safe_stem(rel_path: str) -> str:
    return posix_rel(rel_path).replace("/", "__").replace(" ", "_").rsplit(".", 1)[0]


def yolo_box(center: list[int], rank: str, width: int, height: int) -> tuple[float, float, float, float]:
    radius = RANK_RADIUS_PX[rank] * BOX_SCALE
    cx, cy = float(center[0]), float(center[1])
    x0 = max(0.0, cx - radius)
    y0 = max(0.0, cy - radius)
    x1 = min(float(width), cx + radius)
    y1 = min(float(height), cy + radius)
    box_w = max(1.0, x1 - x0)
    box_h = max(1.0, y1 - y0)
    return (
        ((x0 + x1) / 2.0) / width,
        ((y0 + y1) / 2.0) / height,
        box_w / width,
        box_h / height,
    )


def load_matcher_results(path: Path) -> list[dict]:
    payload = json.loads(path.read_text())
    return payload["images"]
