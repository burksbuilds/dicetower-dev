import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from apply_d12_angle_review import apply_review  # noqa: E402


def _label(crop_id: str, angle: str = "12.000") -> dict:
    return {
        "crop_id": crop_id,
        "die_rank": "d12",
        "upright_rotation_deg": angle,
        "angle_trusted": "1",
        "angle_source": "old_mv_top_match_angle",
        "skip_reason": "",
        "rotationally_symmetric": "0",
    }


def test_apply_review_corrects_and_drops_d12_angles():
    labels = [_label("keep"), _label("fix"), _label("drop"), _label("later")]
    review = [
        {"crop_id": "keep", "matcher_ok": "yes", "corrected_upright_deg": ""},
        {"crop_id": "fix", "matcher_ok": "no", "corrected_upright_deg": "90"},
        {"crop_id": "drop", "matcher_ok": "no", "corrected_upright_deg": ""},
        {"crop_id": "later", "matcher_ok": "", "corrected_upright_deg": ""},
    ]
    result = apply_review(labels, review)
    by_id = {row["crop_id"]: row for row in labels}
    assert result["kept"] == 1
    assert result["corrected"] == 1
    assert result["dropped"] == 1
    assert result["unchanged"] == 1
    assert by_id["keep"]["upright_rotation_deg"] == "12.000"
    assert by_id["fix"]["upright_rotation_deg"] == "90.000"
    assert by_id["fix"]["angle_source"] == "manual_review"
    assert by_id["drop"]["angle_trusted"] == "0"
    assert by_id["drop"]["skip_reason"] == "manual_review_rejected"
    assert by_id["later"]["angle_trusted"] == "1"
