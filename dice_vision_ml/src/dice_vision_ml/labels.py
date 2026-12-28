"""Filename parsers and face/rank vocabularies for the Better Lens set."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DIE_RANKS = ("d4", "d6", "d8", "d10", "d100", "d12", "d20")
RANK_TO_INDEX = {name: i for i, name in enumerate(DIE_RANKS)}

FACE_VALUES: dict[str, tuple[int, ...]] = {
    "d4": (1, 2, 3, 4),
    "d6": (1, 2, 3, 4, 5, 6),
    "d8": (1, 2, 3, 4, 5, 6, 7, 8),
    "d10": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    "d100": (0, 10, 20, 30, 40, 50, 60, 70, 80, 90),
    "d12": tuple(range(1, 13)),
    "d20": tuple(range(1, 21)),
}

# Shared face head uses a padded vocabulary. Rank-invalid logits are masked at inference.
ALL_FACE_VALUES: tuple[int, ...] = tuple(sorted({v for values in FACE_VALUES.values() for v in values}))
FACE_TO_INDEX = {value: i for i, value in enumerate(ALL_FACE_VALUES)}

TEMPLATE_RE = re.compile(
    r"^D(?P<die>100|10|12|20|4|6|8) \((?P<variant>[A-Z])\) \((?P<face>[0-9]+)\)\.jpe?g$",
    re.I,
)
SAMPLE_RE = re.compile(
    r"^G(?:roup|orup) *D(?P<die>100|10|12|20|4|6|8)-(?P<face>[0-9]+) \((?P<shot>[0-9]+)\)\.jpe?g$",
    re.I,
)
ROLL_COUNT_RE = re.compile(r"^(?P<count>[0-9]+)d(?P<die>100|10|12|20|4|6|8) \((?P<shot>[0-9]+)\)\.jpe?g$", re.I)
STACK_RE = re.compile(r"^stack d(?P<die>6|8) \((?P<shot>[0-9]+)\)\.jpe?g$", re.I)
MIXED_RE = re.compile(
    r"^(?:brightness )?(?:d4d6d8d10d100d12(?:d20)?|d4d6d8d10d12d20d100) \((?P<shot>[0-9]+)\)\.jpe?g$",
    re.I,
)
TIMESTAMP_RE = re.compile(r"^(?P<stamp>[0-9]{8}-[0-9]{6})\.jpe?g$", re.I)


def rank_name(die: str | int) -> str:
    text = str(die).lower().lstrip("d")
    return f"d{text}"


def normalize_template_face(die: str, face_token: int, filename: str) -> int:
    if die == "10":
        # Better Lens / PassiveAppImages: file (1) is printed 0, file (10) is printed 9.
        if 1 <= face_token <= 10:
            return face_token - 1
        return face_token
    if die == "100":
        # Better Lens source of truth: (0)=00, (1)=10, ... (9)=90.
        # PassiveAppImages used (1)=00 ... (10)=90; accept that only when (0) is absent
        # by treating a lone (10) as 00 if the caller asks. Default is Better Lens.
        if face_token == 0:
            return 0
        if 1 <= face_token <= 9:
            return face_token * 10
        if face_token == 10:
            return 0
        return face_token
    return face_token


@dataclass(frozen=True)
class LabeledImage:
    path: Path
    split: str
    die_rank: str | None
    face_value: int | None
    expected_counts: dict[str, int] | None
    tags: tuple[str, ...]


def parse_template_name(name: str) -> tuple[str, int, str] | None:
    match = TEMPLATE_RE.match(name)
    if not match:
        return None
    die = match["die"]
    face = normalize_template_face(die, int(match["face"]), name)
    return rank_name(die), face, match["variant"].upper()


def parse_sample_name(name: str) -> tuple[str, int, str] | None:
    match = SAMPLE_RE.match(name)
    if not match:
        return None
    die = match["die"]
    face = int(match["face"])
    if die == "10" and face == 10:
        face = 0
    return rank_name(die), face, match["shot"]


def parse_roll_expectation(name: str) -> tuple[dict[str, int] | None, tuple[str, ...]]:
    tags: list[str] = []
    stack = STACK_RE.match(name)
    if stack:
        tags.append("stacked")
        # Stacked clusters often hide dice, so rank counts are not a hard expected detection count.
        return None, tuple(tags)
    counted = ROLL_COUNT_RE.match(name)
    if counted:
        return {rank_name(counted["die"]): int(counted["count"])}, tuple(tags)
    mixed = MIXED_RE.match(name)
    if mixed:
        ranks = ["d4", "d6", "d8", "d10", "d12"]
        lower = name.lower()
        if "d100" in lower:
            ranks.append("d100")
        if "d20" in lower:
            ranks.append("d20")
        if lower.startswith("brightness"):
            tags.append("brightness_variant")
        return {rank: 1 for rank in ranks}, tuple(tags)
    if name.lower().startswith("edge "):
        tags.append("edge")
        return None, tuple(tags)
    if TIMESTAMP_RE.match(name):
        tags.append("real_roll")
        return None, tuple(tags)
    return None, tuple(tags)


def expected_sample_count(die_rank: str) -> int:
    # Better Lens group samples place five matching dice on the tray.
    return 5
