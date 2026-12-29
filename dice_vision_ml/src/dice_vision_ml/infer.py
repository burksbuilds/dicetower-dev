"""ONNX Runtime inference for a single tray frame."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from dice_vision_ml.config import load_config
from dice_vision_ml.issues import flag_die_issues
from dice_vision_ml.labels import DIE_RANKS, FACE_VALUES
from dice_vision_ml.models import prepare_face_crop
from dice_vision_ml.pose import pose_from_blob, rotate_square
from dice_vision_ml.schema import DieReading, RollReading
from dice_vision_ml.segment import crop_die, find_die_blobs, tray_mask_from_backgrounds, tray_mask_from_frame


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _preprocess(crop_bgr: np.ndarray, size: int = 128) -> np.ndarray:
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != size or rgb.shape[1] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    tensor = rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = (tensor - mean) / std
    return np.transpose(tensor, (2, 0, 1))[None, ...]


class DiceReader:
    def __init__(
        self,
        rank_model: str | Path,
        face_model: str | Path,
        config_path: str | Path | None = None,
        calibration_dir: str | Path | None = None,
    ):
        self.cfg = load_config(config_path)
        providers = self.cfg["inference"].get("providers", ["CPUExecutionProvider"])
        rank_path = Path(rank_model)
        rank_data = rank_path.with_name(rank_path.name + ".data")
        if rank_path.exists() and rank_path.stat().st_size < 100_000 and not rank_data.exists():
            raise FileNotFoundError(
                f"Missing rank model weights: {rank_data}. "
                "The rank.onnx export also needs rank.onnx.data."
            )
        self.rank_session = ort.InferenceSession(str(rank_path), providers=providers)
        face_path = Path(face_model)
        face_dir = face_path if face_path.is_dir() else face_path.parent
        self.face_sessions = {}
        missing = []
        for rank in DIE_RANKS:
            candidate = face_dir / f"face_{rank}.onnx"
            data_file = candidate.with_name(candidate.name + ".data")
            if not candidate.exists():
                missing.append(candidate.name)
                continue
            if candidate.stat().st_size < 100_000 and not data_file.exists():
                missing.append(data_file.name)
                continue
            self.face_sessions[rank] = ort.InferenceSession(str(candidate), providers=providers)
        if missing:
            raise FileNotFoundError(
                f"Missing face model files in {face_dir}: {', '.join(missing)}. "
                "Each face_*.onnx export also needs its face_*.onnx.data weights file."
            )
        self.tray_mask = None
        if calibration_dir:
            backgrounds = []
            for path in sorted(Path(calibration_dir).glob("*.jpg")):
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is not None:
                    backgrounds.append(image)
            if backgrounds:
                self.tray_mask = tray_mask_from_backgrounds(
                    backgrounds, dark_value_max=self.cfg["tray"]["dark_value_max"]
                )

    def read_image(self, image_bgr: np.ndarray) -> RollReading:
        tray = self.tray_mask
        if tray is None or tray.shape[:2] != image_bgr.shape[:2]:
            tray = tray_mask_from_frame(image_bgr, dark_value_max=self.cfg["tray"]["dark_value_max"])
        blobs = find_die_blobs(
            image_bgr,
            tray_mask=tray,
            min_area=self.cfg["tray"]["min_die_area"],
            max_area=self.cfg["tray"]["max_die_area"],
            split_area_ratio=self.cfg["tray"]["split_area_ratio"],
            min_fill=self.cfg["tray"].get("min_fill", 0.42),
            max_aspect=self.cfg["tray"].get("max_aspect", 2.4),
        )
        median_area = float(np.median([blob.area for blob in blobs])) if blobs else 0.0
        readings: list[DieReading] = []
        for blob in blobs:
            crop = crop_die(
                image_bgr,
                blob,
                size=self.cfg["crops"]["size"],
                margin=self.cfg["crops"]["margin"],
            )
            pose = pose_from_blob(blob)
            rank_name, rank_conf = self._classify_rank(crop)
            face_value, face_conf = self._classify_face(crop, rank_name)
            upright = self._upright_rotation(crop, rank_name)
            issues = flag_die_issues(crop, blob, rank_conf, face_conf, median_area, self.cfg)
            readings.append(
                DieReading(
                    die_rank=rank_name,
                    face_value=face_value,
                    confidence=float(min(rank_conf, face_conf)),
                    rank_confidence=float(rank_conf),
                    face_confidence=float(face_conf),
                    bbox=[int(v) for v in blob.bbox],
                    center=[float(blob.center[0]), float(blob.center[1])],
                    polygon=[[float(x), float(y)] for x, y in blob.polygon.tolist()],
                    rotation_deg=pose.rotation_deg,
                    upright_rotation_deg=upright,
                    scale_px=pose.scale_px,
                    aspect_ratio=pose.aspect_ratio,
                    skew=pose.skew,
                    issues=issues,
                )
            )
        global_conf = float(min((die.confidence for die in readings), default=0.0))
        roll_issues = sorted({issue for die in readings for issue in die.issues})
        return RollReading(
            image_width=int(image_bgr.shape[1]),
            image_height=int(image_bgr.shape[0]),
            dice=readings,
            global_confidence=global_conf,
            issues=roll_issues,
            model={"rank": "onnx", "face": "onnx-per-rank", "runtime": "onnxruntime"},
        )

    def read_path(self, image_path: str | Path) -> RollReading:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(image_path)
        return self.read_image(image)

    def _classify_rank(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        tensor = _preprocess(crop_bgr, size=self.cfg["crops"]["size"])
        rank_logits = self.rank_session.run(None, {"image": tensor})[0][0]
        rank_probs = _softmax(rank_logits)
        rank_idx = int(rank_probs.argmax())
        rank_conf = float(rank_probs[rank_idx])
        rank_name = DIE_RANKS[rank_idx]
        if rank_conf < self.cfg["inference"]["rank_confidence_unknown"]:
            rank_name = "unknown"
        return rank_name, rank_conf

    def _classify_face(self, crop_bgr: np.ndarray, rank_name: str) -> tuple[int | str, float]:
        if rank_name not in self.face_sessions:
            return "unknown", 0.0
        view = prepare_face_crop(crop_bgr, rank_name)
        tensor = _preprocess(view, size=self.cfg["crops"]["size"])
        face_logits = self.face_sessions[rank_name].run(None, {"image": tensor})[0][0]
        face_probs = _softmax(face_logits)
        face_idx = int(face_probs.argmax())
        face_conf = float(face_probs[face_idx])
        face_value: int | str = int(FACE_VALUES[rank_name][face_idx])
        if face_conf < self.cfg["inference"]["face_confidence_unknown"]:
            face_value = "unknown"
        return face_value, face_conf

    def _upright_rotation(self, crop_bgr: np.ndarray, rank_name: str) -> float:
        """Clockwise rotation that makes the printed face read upright for review.

        Silhouette angle alone is not enough: a barrel d4 can be axis-aligned
        while the printed number is still sideways. The face model scores
        candidate turns and the most confident reading wins.
        """
        if rank_name not in self.face_sessions:
            return 0.0
        best_conf = -1.0
        chosen = 0.0
        for angle in range(0, 360, 15):
            rotated = rotate_square(crop_bgr, float(angle))
            _face, face_conf = self._classify_face(rotated, rank_name)
            if face_conf > best_conf:
                best_conf = face_conf
                chosen = float(angle)
        return chosen
