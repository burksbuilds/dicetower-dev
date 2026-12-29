"""Tiny CNNs sized for Raspberry Pi 5 CPU inference."""

from __future__ import annotations

import torch
from torch import nn

from dice_vision_ml.labels import ALL_FACE_VALUES, DIE_RANKS


class TinyDiceCNN(nn.Module):
    """Rank classifier. Global pooling is enough for die color and silhouette."""

    def __init__(self, num_classes: int, width: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, 3, padding=1),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, 3, padding=1),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 4, width * 4, 3, padding=1),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(width * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x).flatten(1)
        return self.classifier(feats)


class SpatialFaceCNN(nn.Module):
    """Face classifier that keeps a coarse spatial map so digits stay readable."""

    def __init__(self, num_classes: int, width: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, 3, padding=1),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, 3, padding=1),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 4, width * 4, 3, padding=1),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(width * 4 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_rank_model() -> TinyDiceCNN:
    return TinyDiceCNN(num_classes=len(DIE_RANKS), width=24)


def build_face_model(die_rank: str | None = None) -> SpatialFaceCNN:
    if die_rank is None:
        return SpatialFaceCNN(num_classes=len(ALL_FACE_VALUES), width=32)
    from dice_vision_ml.labels import FACE_VALUES

    return SpatialFaceCNN(num_classes=len(FACE_VALUES[die_rank]), width=32)


class SpatialFaceAngleCNN(nn.Module):
    """Face classifier that also predicts the clockwise upright rotation.

    The angle head returns a unit ``(sin, cos)`` pair. Decode it with
    ``atan2(sin, cos)``. The shared spatial map is the same one the face-only
    model uses, so a face-only checkpoint can warm-start the body and face head.
    """

    def __init__(self, num_classes: int, width: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, 3, padding=1),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, 3, padding=1),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 4, width * 4, 3, padding=1),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        flat = width * 4 * 4 * 4
        self.face_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )
        self.angle_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.features(x)
        logits = self.face_head(feats)
        angle = self.angle_head(feats)
        angle = angle / angle.norm(dim=1, keepdim=True).clamp_min(1e-6)
        return logits, angle

    def load_face_checkpoint(self, state_dict: dict) -> None:
        """Copy a ``SpatialFaceCNN`` checkpoint into the shared body and face head."""
        mapped = {}
        for key, value in state_dict.items():
            if key.startswith("classifier."):
                mapped["face_head." + key[len("classifier.") :]] = value
            else:
                mapped[key] = value
        missing, unexpected = self.load_state_dict(mapped, strict=False)
        unexpected = [key for key in unexpected if not key.startswith("angle_head.")]
        missing = [key for key in missing if not key.startswith("angle_head.")]
        if missing or unexpected:
            raise RuntimeError(f"Face checkpoint did not match: missing={missing} unexpected={unexpected}")


def build_face_angle_model(die_rank: str) -> SpatialFaceAngleCNN:
    from dice_vision_ml.labels import FACE_VALUES

    return SpatialFaceAngleCNN(num_classes=len(FACE_VALUES[die_rank]), width=32)


def decode_upright_rotation(angle_vec) -> float:
    """Return clockwise upright rotation in degrees, in ``[0, 360)``."""
    import math

    sin_a = float(angle_vec[0])
    cos_a = float(angle_vec[1])
    return math.degrees(math.atan2(sin_a, cos_a)) % 360.0


# d8 top faces are small triangles surrounded by three large neighbors.
# Zooming the center keeps the printed number and drops most of that shared layout.
D8_FACE_ZOOM = 0.62


def prepare_face_crop(crop_bgr, die_rank: str | None):
    """Return the crop view the face model for ``die_rank`` was trained on."""
    if die_rank != "d8":
        return crop_bgr
    import cv2

    height, width = crop_bgr.shape[:2]
    side = max(1, int(round(min(height, width) * D8_FACE_ZOOM)))
    y0 = (height - side) // 2
    x0 = (width - side) // 2
    zoomed = crop_bgr[y0 : y0 + side, x0 : x0 + side]
    return cv2.resize(zoomed, (width, height), interpolation=cv2.INTER_CUBIC)


def preprocess_bgr(crop_bgr, size: int = 128) -> torch.Tensor:
    import cv2

    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != size or rgb.shape[1] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(rgb).float().permute(2, 0, 1) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return (tensor - mean) / std
