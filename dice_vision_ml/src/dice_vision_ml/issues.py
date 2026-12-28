"""Issue flags for physical landing problems and interpretation problems."""

from __future__ import annotations

import cv2
import numpy as np

from dice_vision_ml.glare import glare_ratio
from dice_vision_ml.schema import (
    ISSUE_COCKED,
    ISSUE_GLARE,
    ISSUE_LOW_CONFIDENCE,
    ISSUE_OCCLUDED,
    ISSUE_STACKED,
)
from dice_vision_ml.segment import DieBlob


def blob_solidity(blob: DieBlob) -> float:
    hull = cv2.convexHull(blob.contour)
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= 1:
        return 0.0
    return float(blob.area) / hull_area


def flag_die_issues(
    crop_bgr: np.ndarray,
    blob: DieBlob,
    rank_confidence: float,
    face_confidence: float,
    median_area: float,
    cfg: dict,
) -> list[str]:
    issues: list[str] = []
    infer = cfg["inference"]
    if median_area > 0 and blob.area > infer["stacked_area_ratio"] * median_area:
        issues.append(ISSUE_STACKED)
    solidity = blob_solidity(blob)
    x, y, w, h = blob.bbox
    aspect = max(w, h) / max(min(w, h), 1)
    if solidity < infer["cocked_solidity_max"] or aspect > 1.85:
        issues.append(ISSUE_COCKED)
    if glare_ratio(crop_bgr) >= infer["glare_ratio"]:
        issues.append(ISSUE_GLARE)
    # Partial tray-edge cuts or heavy overlap show up as a bbox kissing the crop oddly
    # or a contour that is much smaller than its bounding box.
    fill = blob.area / max(float(w * h), 1.0)
    if fill < 0.45:
        issues.append(ISSUE_OCCLUDED)
    if min(rank_confidence, face_confidence) < infer["low_confidence"]:
        issues.append(ISSUE_LOW_CONFIDENCE)
    # Preserve a stable order matching the schema docs.
    order = [ISSUE_STACKED, ISSUE_COCKED, ISSUE_OCCLUDED, ISSUE_GLARE, ISSUE_LOW_CONFIDENCE]
    return [name for name in order if name in issues]
