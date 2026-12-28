from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dice_vision_ml.labels import parse_roll_expectation, parse_sample_name, parse_template_name
from dice_vision_ml.schema import DieReading, RollReading


def test_template_and_sample_parsers():
    assert parse_template_name("D10 (A) (1).jpg") == ("d10", 0, "A")
    assert parse_template_name("D10 (A) (2).jpg") == ("d10", 1, "A")
    assert parse_template_name("D10 (A) (10).jpg") == ("d10", 9, "A")
    assert parse_template_name("D100 (A) (0).jpg") == ("d100", 0, "A")
    assert parse_template_name("D100 (A) (3).jpg") == ("d100", 30, "A")
    assert parse_template_name("D4 (E) (2).jpg") == ("d4", 2, "E")
    assert parse_sample_name("Gorup D20-13 (1).jpg") == ("d20", 13, "1")
    assert parse_sample_name("GroupD10-2 (2).jpg") == ("d10", 2, "2")
    assert parse_sample_name("Group D10-0 (1).jpg") == ("d10", 0, "1")
    assert parse_sample_name("Group D100-0 (1).jpg") == ("d100", 0, "1")
    assert parse_sample_name("Group D100-10 (1).jpg") == ("d100", 10, "1")
    assert parse_sample_name("Group D100-90 (2).jpg") == ("d100", 90, "2")


def test_roll_expectations():
    counts, tags = parse_roll_expectation("5d6 (3).jpg")
    assert counts == {"d6": 5}
    counts, tags = parse_roll_expectation("stack d8 (2).jpg")
    assert counts is None
    assert "stacked" in tags
    counts, tags = parse_roll_expectation("d4d6d8d10d12d20d100 (1).jpg")
    assert counts == {"d4": 1, "d6": 1, "d8": 1, "d10": 1, "d12": 1, "d20": 1, "d100": 1}
    counts, tags = parse_roll_expectation("d4d6d8d10d100d12 (1).jpg")
    assert counts == {"d4": 1, "d6": 1, "d8": 1, "d10": 1, "d12": 1, "d100": 1}
    counts, tags = parse_roll_expectation("brightness d4d6d8d10d100d12d20 (1).jpg")
    assert counts == {"d4": 1, "d6": 1, "d8": 1, "d10": 1, "d12": 1, "d20": 1, "d100": 1}
    assert "brightness_variant" in tags
    counts, tags = parse_roll_expectation("20240916-143148.jpg")
    assert counts is None
    assert "real_roll" in tags


def test_schema_round_trip():
    die = DieReading(
        die_rank="d20",
        face_value=17,
        confidence=0.91,
        rank_confidence=0.95,
        face_confidence=0.91,
        bbox=[10, 20, 30, 40],
        center=[25.0, 40.0],
        polygon=[[10.0, 20.0], [40.0, 20.0], [40.0, 60.0]],
        rotation_deg=12.5,
        upright_rotation_deg=77.5,
        scale_px=42.0,
        aspect_ratio=1.1,
        skew=0.08,
        issues=["glare"],
    )
    roll = RollReading(2592, 1944, [die], 0.91, ["glare"], {"runtime": "onnxruntime"})
    payload = roll.to_dict()
    assert payload["dice"][0]["die_rank"] == "d20"
    assert payload["dice"][0]["face_value"] == 17
    assert payload["dice"][0]["rotation_deg"] == 12.5
    assert payload["dice"][0]["upright_rotation_deg"] == 77.5
    assert payload["dice"][0]["scale_px"] == 42.0
    assert "unknown" != payload["dice"][0]["face_value"]
