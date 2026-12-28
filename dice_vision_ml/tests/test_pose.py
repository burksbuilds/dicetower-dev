from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dice_vision_ml.pose import deskew_crop, pose_from_blob, rotate_square
from dice_vision_ml.segment import DieBlob


def _square_blob(angle_deg: float) -> DieBlob:
    image = np.zeros((160, 160), np.uint8)
    rect = ((80.0, 80.0), (70.0, 40.0), angle_deg)
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillConvexPoly(image, box, 255)
    contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contour)
    return DieBlob(
        bbox=(x, y, w, h),
        center=(80.0, 80.0),
        polygon=contour.reshape(-1, 2),
        mask=image,
        area=float(cv2.contourArea(contour)),
        contour=contour,
    )


def test_pose_reports_scale_and_aspect():
    pose = pose_from_blob(_square_blob(0.0))
    assert pose.scale_px > pose.scale_px / pose.aspect_ratio
    assert pose.aspect_ratio > 1.4
    assert 0.0 <= pose.rotation_deg < 180.0
    assert 0.0 <= pose.skew < 0.25


def test_deskew_keeps_crop_size():
    crop = np.zeros((128, 128, 3), np.uint8)
    crop[40:90, 30:100] = (0, 180, 255)
    rotated = rotate_square(crop, 25.0)
    deskewed = deskew_crop(rotated, 25.0)
    assert rotated.shape == crop.shape
    assert deskewed.shape == crop.shape
