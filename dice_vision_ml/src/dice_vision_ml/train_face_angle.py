"""Train per-rank face models that also predict upright rotation."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from dice_vision_ml.glare import add_bevel_glare
from dice_vision_ml.labels import DIE_RANKS, FACE_VALUES
from dice_vision_ml.models import build_face_angle_model, decode_upright_rotation, prepare_face_crop, preprocess_bgr
from dice_vision_ml.pose import rotate_square
from dice_vision_ml.train import face_curriculum_jitter, load_crop_rows, split_rows

FACE_VAL_ANGLES = (0.0, 45.0, 90.0, 135.0, 180.0, 270.0)
ANGLE_LOSS_WEIGHT = 0.5


def load_angle_labels(path: Path) -> dict[str, dict]:
    with path.open(newline="") as handle:
        return {row["crop_id"]: row for row in csv.DictReader(handle)}


def circular_delta_deg(pred: float, truth: float) -> float:
    delta = abs((pred - truth) % 360.0)
    return min(delta, 360.0 - delta)


def angle_vector(degrees: float) -> tuple[float, float]:
    radians = math.radians(degrees)
    return math.sin(radians), math.cos(radians)


class FaceAngleDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        crops_dir: Path,
        angle_labels: dict[str, dict],
        train: bool,
        glare_prob: float,
        seed: int,
        face_values: tuple[int, ...],
        rotation_jitter_deg: float,
        rotation_copies: int,
        die_rank: str,
    ):
        self.rows = rows
        self.crops_dir = crops_dir
        self.angle_labels = angle_labels
        self.train = train
        self.glare_prob = glare_prob
        self.rng = np.random.default_rng(seed)
        self.face_to_local = {value: i for i, value in enumerate(face_values)}
        self.rotation_jitter_deg = rotation_jitter_deg
        self.rotation_copies = rotation_copies if train else 1
        self.die_rank = die_rank

    def __len__(self) -> int:
        return len(self.rows) * self.rotation_copies

    def __getitem__(self, index: int):
        row = self.rows[index % len(self.rows)]
        crop = cv2.imread(str(self.crops_dir / row["crop_path"]), cv2.IMREAD_COLOR)
        if crop is None:
            raise FileNotFoundError(row["crop_path"])
        applied = 0.0
        if self.train:
            applied = float(self.rng.uniform(-self.rotation_jitter_deg, self.rotation_jitter_deg))
            crop = rotate_square(crop, applied)
            if self.rng.random() < self.glare_prob:
                crop = add_bevel_glare(crop, self.rng)
            if self.rng.random() < 0.5:
                crop = cv2.convertScaleAbs(
                    crop,
                    alpha=float(self.rng.uniform(0.85, 1.15)),
                    beta=int(self.rng.integers(-12, 13)),
                )
        crop = prepare_face_crop(crop, self.die_rank)
        tensor = preprocess_bgr(crop)
        face = self.face_to_local[int(row["face_value"])]
        label = self.angle_labels.get(row["crop_id"], {})
        trusted = label.get("angle_trusted") == "1" and label.get("rotationally_symmetric") != "1"
        if trusted:
            upright = (float(label["upright_rotation_deg"]) - applied) % 360.0
            sin_a, cos_a = angle_vector(upright)
            angle_mask = 1.0
        else:
            sin_a, cos_a, angle_mask = 0.0, 1.0, 0.0
        return (
            tensor,
            torch.tensor(face, dtype=torch.long),
            torch.tensor([sin_a, cos_a], dtype=torch.float32),
            torch.tensor(angle_mask, dtype=torch.float32),
        )


def _loader(dataset: Dataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


@torch.no_grad()
def evaluate_face_angle(
    model: nn.Module,
    rows: list[dict],
    crops_dir: Path,
    angle_labels: dict[str, dict],
    face_values: tuple[int, ...],
    die_rank: str,
    device: str,
    angles: tuple[float, ...] = (0.0,),
) -> dict:
    model.eval()
    face_to_local = {value: i for i, value in enumerate(face_values)}
    face_correct = 0
    face_total = 0
    angle_errors: list[float] = []
    for row in rows:
        crop = cv2.imread(str(crops_dir / row["crop_path"]), cv2.IMREAD_COLOR)
        if crop is None:
            raise FileNotFoundError(row["crop_path"])
        label = angle_labels.get(row["crop_id"], {})
        trusted = label.get("angle_trusted") == "1" and label.get("rotationally_symmetric") != "1"
        face_label = face_to_local[int(row["face_value"])]
        for applied in angles:
            view = rotate_square(crop, applied) if applied else crop
            view = prepare_face_crop(view, die_rank)
            tensor = preprocess_bgr(view).unsqueeze(0).to(device)
            logits, angle_vec = model(tensor)
            pred = int(logits.argmax(dim=1).item())
            face_correct += int(pred == face_label)
            face_total += 1
            if trusted:
                truth = (float(label["upright_rotation_deg"]) - applied) % 360.0
                predicted = decode_upright_rotation(angle_vec[0].detach().cpu().numpy())
                angle_errors.append(circular_delta_deg(predicted, truth))
    angle_errors.sort()
    median = None
    if angle_errors:
        mid = len(angle_errors) // 2
        median = angle_errors[mid] if len(angle_errors) % 2 else 0.5 * (angle_errors[mid - 1] + angle_errors[mid])
    return {
        "face_acc": face_correct / max(face_total, 1),
        "angle_count": len(angle_errors),
        "angle_median_deg": median,
        "angle_within_15_deg": None
        if not angle_errors
        else sum(error <= 15.0 for error in angle_errors) / len(angle_errors),
    }


def train_one_rank(
    rows: list[dict],
    crops_dir: Path,
    angle_labels: dict[str, dict],
    out_dir: Path,
    die_rank: str,
    epochs: int,
    batch_size: int,
    lr: float,
    val_fraction: float,
    glare_prob: float,
    seed: int,
    device: str,
    rotation_jitter_deg: float,
    rotation_copies: int,
    warm_start: Path | None,
) -> dict:
    torch.manual_seed(seed)
    face_values = FACE_VALUES[die_rank]
    train_rows, val_rows = split_rows(rows, val_fraction, seed)
    model = build_face_angle_model(die_rank)
    warmed = False
    if warm_start is not None and warm_start.exists():
        payload = torch.load(warm_start, map_location="cpu", weights_only=False)
        model.load_face_checkpoint(payload["state_dict"])
        warmed = True
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    face_loss_fn = nn.CrossEntropyLoss()
    train_loader = _loader(
        FaceAngleDataset(
            train_rows,
            crops_dir,
            angle_labels,
            True,
            glare_prob,
            seed,
            face_values,
            rotation_jitter_deg,
            rotation_copies,
            die_rank,
        ),
        batch_size,
        True,
    )
    history = []
    best_score = -1.0
    best_metrics = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"face_{die_rank}_best.pt"

    for epoch in range(1, epochs + 1):
        train_loader.dataset.rotation_jitter_deg = face_curriculum_jitter(epoch, epochs, rotation_jitter_deg)
        model.train()
        running = 0.0
        seen = 0
        for images, faces, angles, masks in tqdm(train_loader, desc=f"{die_rank} epoch {epoch}/{epochs}"):
            images = images.to(device)
            faces = faces.to(device)
            angles = angles.to(device)
            masks = masks.to(device)
            opt.zero_grad()
            logits, pred_angle = model(images)
            face_loss = face_loss_fn(logits, faces)
            cosine = (pred_angle * angles).sum(dim=1)
            angle_loss = ((1.0 - cosine) * masks).sum() / masks.sum().clamp_min(1.0)
            loss = face_loss + ANGLE_LOSS_WEIGHT * angle_loss
            loss.backward()
            opt.step()
            running += float(loss.item()) * len(faces)
            seen += len(faces)
        val_plain = evaluate_face_angle(model, val_rows, crops_dir, angle_labels, face_values, die_rank, device)
        val_rotated = evaluate_face_angle(
            model,
            val_rows,
            crops_dir,
            angle_labels,
            face_values,
            die_rank,
            device,
            angles=FACE_VAL_ANGLES,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": running / max(seen, 1),
                "val_face_acc": val_plain["face_acc"],
                "val_face_acc_rotated": val_rotated["face_acc"],
                "val_angle_median_deg": val_rotated["angle_median_deg"],
                "val_angle_within_15_deg": val_rotated["angle_within_15_deg"],
            }
        )
        angle_term = 0.0 if val_rotated["angle_within_15_deg"] is None else 0.01 * val_rotated["angle_within_15_deg"]
        score = val_rotated["face_acc"] + angle_term
        if score >= best_score:
            best_score = score
            best_metrics = {
                "val_face_acc": val_plain["face_acc"],
                "val_face_acc_rotated": val_rotated["face_acc"],
                "val_angle_median_deg": val_rotated["angle_median_deg"],
                "val_angle_within_15_deg": val_rotated["angle_within_15_deg"],
            }
            torch.save(
                {
                    "task": "face_angle",
                    "die_rank": die_rank,
                    "state_dict": model.state_dict(),
                    "classes": list(face_values),
                    "warm_start": warmed,
                    **best_metrics,
                },
                ckpt_path,
            )
    metrics = {
        "task": "face_angle",
        "die_rank": die_rank,
        "warm_start": warmed,
        "train_crops": len(train_rows),
        "val_crops": len(val_rows),
        "trusted_train_angles": sum(
            1
            for row in train_rows
            if angle_labels.get(row["crop_id"], {}).get("angle_trusted") == "1"
            and angle_labels.get(row["crop_id"], {}).get("rotationally_symmetric") != "1"
        ),
        **best_metrics,
        "history": history,
        "checkpoint": str(ckpt_path),
        "device": device,
    }
    (out_dir / f"{die_rank}_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def train_face_angle_models(
    crops_dir: Path,
    angle_labels_path: Path,
    out_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    val_fraction: float,
    glare_prob: float,
    seed: int,
    device: str | None,
    rotation_jitter_deg: float,
    rotation_copies: int,
    warm_start_dir: Path | None,
    ranks: tuple[str, ...] = DIE_RANKS,
) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_crop_rows(crops_dir)
    angle_labels = load_angle_labels(angle_labels_path)
    missing = [row["crop_id"] for row in rows if row["crop_id"] not in angle_labels]
    if missing:
        raise SystemExit(f"Angle labels missing for {len(missing)} crops, including {missing[0]}")
    per_rank = {}
    for rank in ranks:
        rank_rows = [row for row in rows if row["die_rank"] == rank]
        warm = None if warm_start_dir is None else warm_start_dir / f"face_{rank}_best.pt"
        per_rank[rank] = train_one_rank(
            rows=rank_rows,
            crops_dir=crops_dir,
            angle_labels=angle_labels,
            out_dir=out_dir,
            die_rank=rank,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            val_fraction=val_fraction,
            glare_prob=glare_prob,
            seed=seed,
            device=device,
            rotation_jitter_deg=rotation_jitter_deg,
            rotation_copies=rotation_copies,
            warm_start=warm,
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "face_angle_metrics.json"
    if metrics_path.exists() and set(ranks) != set(DIE_RANKS):
        previous = json.loads(metrics_path.read_text())
        merged = dict(previous.get("per_rank", {}))
        merged.update(per_rank)
        per_rank = merged
    metrics = {
        "task": "face_angle",
        "device": device,
        "best_val_face_acc_rotated": {rank: item["val_face_acc_rotated"] for rank, item in per_rank.items()},
        "best_val_angle_median_deg": {rank: item["val_angle_median_deg"] for rank, item in per_rank.items()},
        "per_rank": per_rank,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))
    return metrics
