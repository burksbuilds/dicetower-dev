from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dice_vision_ml.dataset import is_minority_d100_sample


def _blob(cx: float, cy: float):
    return SimpleNamespace(center=(cx, cy))


def test_minority_d100_is_bottom_left_of_five():
    blobs = [
        _blob(1200, 400),
        _blob(700, 420),
        _blob(680, 900),
        _blob(660, 1450),
        _blob(1210, 1470),
    ]
    flags = [is_minority_d100_sample("d100", "Samples", blobs, blob) for blob in blobs]
    assert flags == [False, False, False, True, False]


def test_minority_filter_ignores_templates_and_other_ranks():
    blobs = [_blob(660, 1450), _blob(1210, 1470), _blob(700, 400), _blob(1200, 420), _blob(680, 900)]
    assert not is_minority_d100_sample("d100", "Templates", blobs, blobs[0])
    assert not is_minority_d100_sample("d20", "Samples", blobs, blobs[0])
    assert not is_minority_d100_sample("d100", "Samples", blobs[:4], blobs[0])
