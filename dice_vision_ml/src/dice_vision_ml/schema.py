"""Structured roll-reading schema. The reader interprets; the caller judges."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


ISSUE_STACKED = "stacked"
ISSUE_COCKED = "cocked"
ISSUE_OCCLUDED = "occluded"
ISSUE_GLARE = "glare"
ISSUE_LOW_CONFIDENCE = "low_confidence"

PHYSICAL_ISSUES = (ISSUE_STACKED, ISSUE_COCKED)
INTERPRETATION_ISSUES = (ISSUE_OCCLUDED, ISSUE_GLARE, ISSUE_LOW_CONFIDENCE)
ALL_ISSUES = PHYSICAL_ISSUES + INTERPRETATION_ISSUES


@dataclass
class DieReading:
    die_rank: str
    face_value: int | str
    confidence: float
    rank_confidence: float
    face_confidence: float
    bbox: list[int]
    center: list[float]
    polygon: list[list[float]]
    rotation_deg: float = 0.0
    upright_rotation_deg: float = 0.0
    scale_px: float = 0.0
    aspect_ratio: float = 1.0
    skew: float = 0.0
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["confidence"] = round(float(self.confidence), 4)
        payload["rank_confidence"] = round(float(self.rank_confidence), 4)
        payload["face_confidence"] = round(float(self.face_confidence), 4)
        payload["center"] = [round(float(v), 2) for v in self.center]
        payload["polygon"] = [[round(float(x), 2), round(float(y), 2)] for x, y in self.polygon]
        payload["rotation_deg"] = round(float(self.rotation_deg), 2)
        payload["upright_rotation_deg"] = round(float(self.upright_rotation_deg), 2)
        payload["scale_px"] = round(float(self.scale_px), 2)
        payload["aspect_ratio"] = round(float(self.aspect_ratio), 3)
        payload["skew"] = round(float(self.skew), 3)
        return payload


@dataclass
class RollReading:
    image_width: int
    image_height: int
    dice: list[DieReading]
    global_confidence: float
    issues: list[str] = field(default_factory=list)
    model: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_width": self.image_width,
            "image_height": self.image_height,
            "dice": [die.to_dict() for die in self.dice],
            "global_confidence": round(float(self.global_confidence), 4),
            "issues": list(self.issues),
            "model": self.model,
        }
