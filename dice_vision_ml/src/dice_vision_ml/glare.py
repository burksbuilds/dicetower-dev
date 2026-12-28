"""Synthetic bevel glare and glare scoring for glossy dice."""

from __future__ import annotations

import cv2
import numpy as np


def glare_ratio(crop_bgr: np.ndarray, mask: np.ndarray | None = None) -> float:
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    val = hsv[:, :, 2]
    sat = hsv[:, :, 1]
    highlight = ((val >= 230) & (sat <= 80)).astype(np.uint8)
    if mask is None:
        mask = (cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) > 12).astype(np.uint8)
    denom = max(int(mask.sum()), 1)
    return float(highlight[mask > 0].sum()) / float(denom)


def add_bevel_glare(
    crop_bgr: np.ndarray,
    rng: np.random.Generator,
    strength: float | None = None,
) -> np.ndarray:
    """Paint a bright specular streak along a random bevel of a die crop."""
    out = crop_bgr.copy()
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    mask = (gray > 12).astype(np.uint8) * 255
    if cv2.countNonZero(mask) < 20:
        return out
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return out
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(contour) < 8:
        return out
    start = int(rng.integers(0, len(contour)))
    length = int(rng.integers(max(8, len(contour) // 10), max(9, len(contour) // 3)))
    pts = np.array([contour[(start + i) % len(contour)] for i in range(length)], np.int32)
    overlay = out.copy()
    thickness = int(rng.integers(2, 6))
    cv2.polylines(overlay, [pts], False, (255, 255, 255), thickness, lineType=cv2.LINE_AA)
    alpha = float(strength if strength is not None else rng.uniform(0.35, 0.85))
    blended = cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0)
    # Keep glare on the die body.
    blended[mask == 0] = out[mask == 0]
    # Soft bloom
    bloom = cv2.GaussianBlur(blended, (0, 0), sigmaX=1.2)
    return bloom
