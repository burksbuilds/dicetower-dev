from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dice_vision_ml.models import prepare_face_crop
from dice_vision_ml.pose import deskew_crop, pose_from_blob, rotate_square
from dice_vision_ml.train import face_curriculum_jitter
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


def _mask_aspect_and_area(crop: np.ndarray) -> tuple[float, float]:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mask = (gray > 12).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    (_cx, _cy), (width, height), _angle = cv2.minAreaRect(contour)
    long_side = max(float(width), float(height), 1.0)
    short_side = max(min(float(width), float(height)), 1.0)
    return long_side / short_side, float(cv2.contourArea(contour))


def test_rotate_square_preserves_aspect_and_keeps_corners():
    crop = np.zeros((128, 128, 3), np.uint8)
    # A wide rectangle whose corners sit near the crop edge.
    cv2.rectangle(crop, (8, 40), (120, 88), (0, 180, 255), thickness=-1)
    before_aspect, before_area = _mask_aspect_and_area(crop)
    rotated = rotate_square(crop, 45.0)
    after_aspect, after_area = _mask_aspect_and_area(rotated)
    assert rotated.shape == crop.shape
    assert abs(after_aspect - before_aspect) < 0.08
    assert after_area > 0.9 * before_area


def test_face_curriculum_starts_small_and_reaches_a_full_turn():
    assert face_curriculum_jitter(1, 80, 180) == 15
    assert face_curriculum_jitter(80, 80, 180) == 180
    mid = face_curriculum_jitter(25, 80, 180)
    assert 15 < mid < 180


def test_d8_face_crop_zooms_the_center():
    crop = np.zeros((128, 128, 3), np.uint8)
    crop[48:80, 48:80] = (0, 200, 0)
    crop[0:10, 0:10] = (0, 0, 255)
    focused = prepare_face_crop(crop, "d8")
    assert focused.shape == crop.shape
    assert focused[64, 64, 1] > 100
    assert focused[2, 2, 2] < 40
    assert prepare_face_crop(crop, "d6") is crop
