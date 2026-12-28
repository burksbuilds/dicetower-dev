"""Composite labeled cutouts onto empty tray backgrounds, with optional glare."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from dice_vision_ml.glare import add_bevel_glare
from dice_vision_ml.segment import crop_die, find_die_blobs, tray_mask_from_backgrounds
from dice_vision_ml.dataset import load_bgr, load_calibration_backgrounds, iter_images
from dice_vision_ml.labels import parse_sample_name, parse_template_name


def extract_rgba_cutout(image_bgr: np.ndarray, tray_mask: np.ndarray) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    blobs = find_die_blobs(image_bgr, tray_mask=tray_mask)
    cutouts = []
    for blob in blobs:
        x, y, w, h = blob.bbox
        pad = 4
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(image_bgr.shape[1], x + w + pad), min(image_bgr.shape[0], y + h + pad)
        rgb = cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        alpha = blob.mask[y0:y1, x0:x1]
        rgba = np.dstack([rgb, alpha])
        cutouts.append((rgba, (x0, y0, x1 - x0, y1 - y0)))
    return cutouts


def paste_rgba(canvas_bgr: np.ndarray, rgba: np.ndarray, center: tuple[int, int], angle_deg: float) -> np.ndarray:
    h, w = rgba.shape[:2]
    rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    rotated = cv2.warpAffine(rgba, rot, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    cx, cy = center
    x0 = int(cx - w / 2)
    y0 = int(cy - h / 2)
    x1, y1 = x0 + w, y0 + h
    canvas_h, canvas_w = canvas_bgr.shape[:2]
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(canvas_w, x1), min(canvas_h, y1)
    sx1 = sx0 + (dx1 - dx0)
    sy1 = sy0 + (dy1 - dy0)
    if dx1 <= dx0 or dy1 <= dy0:
        return canvas_bgr
    patch = rotated[sy0:sy1, sx0:sx1]
    alpha = (patch[:, :, 3:4].astype(np.float32) / 255.0)
    rgb = cv2.cvtColor(patch[:, :, :3], cv2.COLOR_RGB2BGR).astype(np.float32)
    roi = canvas_bgr[dy0:dy1, dx0:dx1].astype(np.float32)
    canvas_bgr[dy0:dy1, dx0:dx1] = (alpha * rgb + (1.0 - alpha) * roi).astype(np.uint8)
    return canvas_bgr


def make_synthetic_tray(
    background_bgr: np.ndarray,
    cutouts: list[np.ndarray],
    rng: np.random.Generator,
    glare_prob: float = 0.5,
) -> np.ndarray:
    canvas = background_bgr.copy()
    h, w = canvas.shape[:2]
    placed: list[tuple[int, int]] = []
    for rgba in cutouts:
        crop_bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
        if rng.random() < glare_prob:
            glared = add_bevel_glare(crop_bgr, rng)
            rgba = rgba.copy()
            rgba[:, :, :3] = cv2.cvtColor(glared, cv2.COLOR_BGR2RGB)
        for _ in range(40):
            cx = int(rng.integers(int(w * 0.22), int(w * 0.78)))
            cy = int(rng.integers(int(h * 0.22), int(h * 0.78)))
            if all((cx - px) ** 2 + (cy - py) ** 2 > 180**2 for px, py in placed):
                placed.append((cx, cy))
                paste_rgba(canvas, rgba, (cx, cy), float(rng.uniform(0, 360)))
                break
    return canvas


def build_cutout_bank(raw_dir: Path, tray_mask: np.ndarray) -> list[dict]:
    bank = []
    for path in iter_images(raw_dir / "Templates"):
        if path.parent.name in {"Purple D10", "Tetrahedron D4"}:
            continue
        parsed = parse_template_name(path.name)
        if not parsed:
            continue
        image = load_bgr(path)
        for rgba, _bbox in extract_rgba_cutout(image, tray_mask):
            bank.append({"die_rank": parsed[0], "face_value": parsed[1], "rgba": rgba, "source": str(path)})
    for path in iter_images(raw_dir / "Samples"):
        parsed = parse_sample_name(path.name)
        if not parsed:
            continue
        image = load_bgr(path)
        for rgba, _bbox in extract_rgba_cutout(image, tray_mask):
            bank.append({"die_rank": parsed[0], "face_value": parsed[1], "rgba": rgba, "source": str(path)})
    return bank
