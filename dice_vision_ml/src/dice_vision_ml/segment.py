"""Tray ROI and die proposals for top-down black-felt frames."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DieBlob:
    bbox: tuple[int, int, int, int]
    center: tuple[float, float]
    polygon: np.ndarray
    mask: np.ndarray
    area: float
    contour: np.ndarray


def tray_mask_from_backgrounds(backgrounds: list[np.ndarray], dark_value_max: int = 28) -> np.ndarray:
    if not backgrounds:
        raise ValueError("At least one empty-tray calibration image is required")
    masks = []
    for image in backgrounds:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        dark = cv2.inRange(gray, 0, dark_value_max)
        dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        masks.append(dark)
    stacked = np.median(np.stack(masks, axis=0), axis=0).astype(np.uint8)
    contours, _ = cv2.findContours(stacked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return stacked
    tray = max(contours, key=cv2.contourArea)
    mask = np.zeros_like(stacked)
    cv2.drawContours(mask, [tray], -1, 255, thickness=cv2.FILLED)
    # Drop metal rails and the bright wood border around the felt.
    mask = cv2.erode(mask, np.ones((45, 45), np.uint8), iterations=1)
    return mask


def tray_mask_from_frame(image_bgr: np.ndarray, dark_value_max: int = 28) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    dark = cv2.inRange(gray, 0, dark_value_max)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros(gray.shape, np.uint8)
    if not contours:
        mask[:] = 255
        return mask
    tray = max(contours, key=cv2.contourArea)
    cv2.drawContours(mask, [tray], -1, 255, thickness=cv2.FILLED)
    return cv2.erode(mask, np.ones((21, 21), np.uint8), iterations=1)


def _foreground_mask(image_bgr: np.ndarray, tray_mask: np.ndarray, value_min: int = 42) -> np.ndarray:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    # Black felt is dark, but JPEG chroma makes its HSV saturation meaningless.
    # Dice, including glare-whitened bevels, are brighter than the felt.
    fg = cv2.inRange(hsv[:, :, 2], value_min, 255)
    fg = cv2.bitwise_and(fg, tray_mask)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return fg


def _split_touching(mask: np.ndarray, min_area: int) -> list[np.ndarray]:
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if dist.max() <= 0:
        return []
    _, sure = cv2.threshold(dist, 0.45 * dist.max(), 255, cv2.THRESH_BINARY)
    sure = sure.astype(np.uint8)
    n_labels, markers = cv2.connectedComponents(sure)
    if n_labels <= 2:
        return [mask]
    markers = markers + 1
    unknown = cv2.subtract(mask, sure)
    markers[unknown == 255] = 0
    color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(color, markers.astype(np.int32))
    parts = []
    for label in range(2, n_labels + 1):
        part = np.zeros_like(mask)
        part[markers == label] = 255
        if cv2.countNonZero(part) >= min_area:
            parts.append(part)
    return parts or [mask]


def _contour_stats(contour: np.ndarray) -> tuple[float, tuple[int, int, int, int], float, float]:
    area = float(cv2.contourArea(contour))
    x, y, w, h = cv2.boundingRect(contour)
    fill = area / max(float(w * h), 1.0)
    aspect = max(w, h) / max(min(w, h), 1)
    return area, (int(x), int(y), int(w), int(h)), fill, aspect


def _is_die_like(
    area: float,
    bbox: tuple[int, int, int, int],
    fill: float,
    aspect: float,
    min_area: int,
    max_area: int,
    min_fill: float,
    max_aspect: float,
) -> bool:
    _, _, w, h = bbox
    if area < min_area or area > max_area:
        return False
    if fill < min_fill or aspect > max_aspect:
        return False
    if max(w, h) > 340:
        return False
    return True


def find_die_blobs(
    image_bgr: np.ndarray,
    tray_mask: np.ndarray | None = None,
    min_area: int = 12000,
    max_area: int = 90000,
    split_area_ratio: float = 1.45,
    min_fill: float = 0.42,
    max_aspect: float = 2.4,
) -> list[DieBlob]:
    if tray_mask is None:
        tray_mask = tray_mask_from_frame(image_bgr)
    fg = _foreground_mask(image_bgr, tray_mask)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_masks: list[np.ndarray] = []
    areas = []
    for contour in contours:
        area, bbox, fill, aspect = _contour_stats(contour)
        if area < min_area or fill < min_fill:
            continue
        mask = np.zeros(fg.shape, np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
        raw_masks.append(mask)
        areas.append(area)
        _ = (bbox, aspect)
    median_area = float(np.median(areas)) if areas else 0.0
    split_masks: list[np.ndarray] = []
    for mask, area in zip(raw_masks, areas):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        _, bbox, _, _ = _contour_stats(max(contours, key=cv2.contourArea))
        wide = max(bbox[2], bbox[3]) > 330
        large = median_area and area > split_area_ratio * median_area and area > 45000
        if (wide or large) and area < max_area * 2.5:
            split_masks.extend(_split_touching(mask, min_area))
        elif area <= max_area * 2.5:
            split_masks.append(mask)

    blobs: list[DieBlob] = []
    for mask in split_masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area, bbox, fill, aspect = _contour_stats(contour)
        if not _is_die_like(area, bbox, fill, aspect, min_area, max_area, min_fill, max_aspect):
            continue
        x, y, w, h = bbox
        moments = cv2.moments(contour)
        if moments["m00"]:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
        else:
            cx, cy = x + w / 2.0, y + h / 2.0
        epsilon = 0.01 * cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        blobs.append(
            DieBlob(
                bbox=(int(x), int(y), int(w), int(h)),
                center=(float(cx), float(cy)),
                polygon=polygon,
                mask=mask,
                area=area,
                contour=contour,
            )
        )
    blobs.sort(key=lambda blob: (blob.center[1], blob.center[0]))
    return blobs


def crop_die(
    image_bgr: np.ndarray,
    blob: DieBlob,
    size: int = 128,
    margin: float = 0.12,
) -> np.ndarray:
    x, y, w, h = blob.bbox
    pad = int(round(max(w, h) * margin))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(image_bgr.shape[1], x + w + pad)
    y1 = min(image_bgr.shape[0], y + h + pad)
    crop = image_bgr[y0:y1, x0:x1].copy()
    mask = blob.mask[y0:y1, x0:x1]
    crop[mask == 0] = 0
    side = max(crop.shape[0], crop.shape[1])
    canvas = np.zeros((side, side, 3), np.uint8)
    oy = (side - crop.shape[0]) // 2
    ox = (side - crop.shape[1]) // 2
    canvas[oy : oy + crop.shape[0], ox : ox + crop.shape[1]] = crop
    interp = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return cv2.resize(canvas, (size, size), interpolation=interp)


def simplify_polygon(contour: np.ndarray, max_points: int = 24) -> np.ndarray:
    peri = cv2.arcLength(contour, True)
    epsilon = 0.01 * peri
    poly = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(poly) > max_points:
        idx = np.linspace(0, len(poly) - 1, max_points).astype(int)
        poly = poly[idx]
    return poly
