import math

import torch

from dice_vision_ml.models import build_face_angle_model, decode_upright_rotation
from dice_vision_ml.train_face_angle import circular_delta_deg


def test_decode_upright_rotation_round_trip():
    for degrees in (0.0, 15.0, 90.0, 180.0, 270.0, 359.0):
        radians = math.radians(degrees)
        decoded = decode_upright_rotation((math.sin(radians), math.cos(radians)))
        assert circular_delta_deg(decoded, degrees) < 1e-4


def test_face_angle_model_outputs_unit_angle():
    model = build_face_angle_model("d6")
    model.eval()
    logits, angle = model(torch.zeros(2, 3, 128, 128))
    assert tuple(logits.shape) == (2, 6)
    assert tuple(angle.shape) == (2, 2)
    norms = angle.norm(dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
