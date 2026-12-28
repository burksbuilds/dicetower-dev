from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dice_vision_ml.glare import add_bevel_glare, glare_ratio
from dice_vision_ml.segment import crop_die, find_die_blobs, tray_mask_from_frame


def _synthetic_tray():
    image = np.zeros((480, 640, 3), np.uint8)
    image[:] = (8, 8, 8)
    cv2.rectangle(image, (40, 40), (600, 440), (12, 12, 12), thickness=-1)
    cv2.circle(image, (200, 220), 48, (40, 180, 40), thickness=-1)
    cv2.circle(image, (420, 250), 52, (30, 30, 200), thickness=-1)
    return image


def test_finds_two_dice_on_black_felt():
    image = _synthetic_tray()
    tray = tray_mask_from_frame(image, dark_value_max=40)
    blobs = find_die_blobs(image, tray_mask=tray, min_area=1000, max_area=30000, min_fill=0.3)
    assert len(blobs) == 2
    crop = crop_die(image, blobs[0], size=128)
    assert crop.shape == (128, 128, 3)


def test_synthetic_glare_increases_highlight_ratio():
    image = _synthetic_tray()
    crop = image[160:280, 140:260]
    before = glare_ratio(crop)
    after = glare_ratio(add_bevel_glare(crop, np.random.default_rng(0), strength=0.9))
    assert after >= before
