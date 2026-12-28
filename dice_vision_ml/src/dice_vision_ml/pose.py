"""Die pose metrics for review crops: rotation, scale, aspect, and skew."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from dice_vision_ml.segment import DieBlob


@dataclass(frozen=True)
class DiePose:
    rotation_deg: float
    scale_px: float
    aspect_ratio: float
    skew: float


def pose_from_blob(blob: DieBlob) -> DiePose:
    """Measure silhouette pose.

    ``rotation_deg`` is the clockwise angle of the die's longer min-area-rect
    side from the image x-axis, in ``[0, 180)``. A square or round outline has
    no unique 360-degree heading, so this is a deskew angle rather than a
    reading of which way the printed number faces.
    """
    rect = cv2.minAreaRect(blob.contour)
    (_cx, _cy), (width, height), angle = rect
    width = float(width)
    height = float(height)
    angle = float(angle)
    if width < height:
        width, height = height, width
        angle += 90.0
    rotation = angle % 180.0
    long_side = max(width, 1.0)
    short_side = max(height, 1.0)
    rect_area = max(width * height, 1.0)
    skew = max(0.0, 1.0 - float(blob.area) / rect_area)
    return DiePose(
        rotation_deg=rotation,
        scale_px=long_side,
        aspect_ratio=long_side / short_side,
        skew=skew,
    )


def rotate_bound(image_bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate clockwise by ``angle_deg`` and keep the whole die in frame."""
    if abs(angle_deg) < 1e-3:
        return image_bgr
    height, width = image_bgr.shape[:2]
    center = (width / 2.0, height / 2.0)
    # OpenCV positive angles are counter-clockwise.
    matrix = cv2.getRotationMatrix2D(center, -angle_deg, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int(round(height * sin + width * cos))
    new_h = int(round(height * cos + width * sin))
    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(
        image_bgr,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderValue=(0, 0, 0),
    )


def rotate_square(image_bgr: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate clockwise in place and keep the original crop size."""
    if abs(angle_deg) < 1e-3:
        return image_bgr
    height, width = image_bgr.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), -angle_deg, 1.0)
    return cv2.warpAffine(
        image_bgr,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderValue=(0, 0, 0),
    )


def deskew_crop(crop_bgr: np.ndarray, rotation_deg: float) -> np.ndarray:
    """Rotate a crop so the measured silhouette angle becomes axis-aligned."""
    return rotate_square(crop_bgr, -rotation_deg)
