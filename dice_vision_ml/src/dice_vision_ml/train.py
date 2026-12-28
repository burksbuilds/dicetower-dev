"""Shared training loop for Stage 1 rank and Stage 2 face models."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from dice_vision_ml.glare import add_bevel_glare
from dice_vision_ml.labels import DIE_RANKS, FACE_VALUES, RANK_TO_INDEX
from dice_vision_ml.models import build_face_model, build_rank_model, prepare_face_crop, preprocess_bgr
from dice_vision_ml.pose import rotate_square

FACE_VAL_ANGLES = (0.0, 45.0, 90.0, 135.0, 180.0)
FACE_ROTATION_START_DEG = 15.0


def face_curriculum_jitter(epoch: int, epochs: int, max_jitter_deg: float) -> float:
    """Widen face rotation from a small jitter to the full turn.

    A d20 model trained from scratch on random full-turn rotations stayed
    unstable. Starting near the photographed orientations, then widening over
    the first 60% of training, let the same model read every angle.
    """
    if max_jitter_deg <= FACE_ROTATION_START_DEG:
        return max_jitter_deg
    warm = max(epochs * 0.6, 1.0)
    progress = (epoch - 1) / warm
    return min(max_jitter_deg, FACE_ROTATION_START_DEG + (max_jitter_deg - FACE_ROTATION_START_DEG) * progress)


class CropDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        crops_dir: Path,
        task: str,
        train: bool,
        glare_prob: float,
        seed: int,
        face_values: tuple[int, ...] | None = None,
        rotation_jitter_deg: float = 15.0,
        rotation_copies: int = 1,
        die_rank: str | None = None,
    ):
        self.rows = rows
        self.crops_dir = crops_dir
        self.task = task
        self.train = train
        self.glare_prob = glare_prob
        self.rng = np.random.default_rng(seed)
        self.face_to_local = {value: i for i, value in enumerate(face_values or ())}
        self.rotation_jitter_deg = rotation_jitter_deg
        self.rotation_copies = rotation_copies if train and task == "face" else 1
        self.die_rank = die_rank

    def __len__(self) -> int:
        return len(self.rows) * self.rotation_copies

    def __getitem__(self, index: int):
        row = self.rows[index % len(self.rows)]
        crop = cv2.imread(str(self.crops_dir / row["crop_path"]), cv2.IMREAD_COLOR)
        if crop is None:
            raise FileNotFoundError(row["crop_path"])
        if self.train:
            if self.task == "face":
                angle = float(self.rng.uniform(-self.rotation_jitter_deg, self.rotation_jitter_deg))
            else:
                angle = float(self.rng.uniform(0, 360))
            crop = rotate_square(crop, angle)
            if self.rng.random() < self.glare_prob:
                crop = add_bevel_glare(crop, self.rng)
            if self.rng.random() < 0.5:
                crop = cv2.convertScaleAbs(
                    crop,
                    alpha=float(self.rng.uniform(0.85, 1.15)),
                    beta=int(self.rng.integers(-12, 13)),
                )
        if self.task == "face":
            crop = prepare_face_crop(crop, self.die_rank or row["die_rank"])
        tensor = preprocess_bgr(crop)
        if self.task == "rank":
            label = RANK_TO_INDEX[row["die_rank"]]
        else:
            label = self.face_to_local[int(row["face_value"])]
        return tensor, label


def load_crop_rows(crops_dir: Path) -> list[dict]:
    manifest = crops_dir / "manifest.csv"
    with manifest.open() as handle:
        return list(csv.DictReader(handle))


def split_rows(rows: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["die_rank"], str(row["face_value"])), []).append(row)
    train, val = [], []
    for group in grouped.values():
        items = group[:]
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_fraction))) if len(items) > 1 else 0
        val.extend(items[:n_val])
        train.extend(items[n_val:] or items)
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def train_task(
    task: str,
    crops_dir: Path,
    out_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    val_fraction: float,
    glare_prob: float,
    seed: int,
    device: str | None = None,
    rotation_jitter_deg: float = 15.0,
    rotation_copies: int = 1,
) -> dict:
    if task == "face":
        return train_face_models(
            crops_dir=crops_dir,
            out_dir=out_dir,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            val_fraction=val_fraction,
            glare_prob=glare_prob,
            seed=seed,
            device=device,
            rotation_jitter_deg=rotation_jitter_deg,
            rotation_copies=rotation_copies,
        )
    return _train_one(
        task="rank",
        rows=load_crop_rows(crops_dir),
        crops_dir=crops_dir,
        out_dir=out_dir,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        val_fraction=val_fraction,
        glare_prob=glare_prob,
        seed=seed,
        device=device,
        face_values=None,
        rotation_jitter_deg=rotation_jitter_deg,
        rotation_copies=1,
        checkpoint_name="rank_best.pt",
        classes=list(DIE_RANKS),
    )


def train_face_models(
    crops_dir: Path,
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
) -> dict:
    rows = load_crop_rows(crops_dir)
    per_rank = {}
    for rank in DIE_RANKS:
        rank_rows = [row for row in rows if row["die_rank"] == rank]
        per_rank[rank] = _train_one(
            task="face",
            rows=rank_rows,
            crops_dir=crops_dir,
            out_dir=out_dir,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            val_fraction=val_fraction,
            glare_prob=glare_prob,
            seed=seed,
            device=device,
            face_values=FACE_VALUES[rank],
            rotation_jitter_deg=rotation_jitter_deg,
            rotation_copies=rotation_copies,
            checkpoint_name=f"face_{rank}_best.pt",
            classes=list(FACE_VALUES[rank]),
            die_rank=rank,
        )
    metrics = {
        "task": "face",
        "best_val_acc": {rank: item["best_val_acc"] for rank, item in per_rank.items()},
        "best_val_acc_rotated": {rank: item["best_val_acc_rotated"] for rank, item in per_rank.items()},
        "per_rank": per_rank,
        "device": device or ("cuda" if torch.cuda.is_available() else "cpu"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "face_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def _train_one(
    task: str,
    rows: list[dict],
    crops_dir: Path,
    out_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    val_fraction: float,
    glare_prob: float,
    seed: int,
    device: str | None,
    face_values: tuple[int, ...] | None,
    rotation_jitter_deg: float,
    rotation_copies: int,
    checkpoint_name: str,
    classes: list,
    die_rank: str | None = None,
) -> dict:
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_rank_model() if task == "rank" else build_face_model(die_rank)
    train_rows, val_rows = split_rows(rows, val_fraction, seed)
    train_loader = DataLoader(
        CropDataset(
            train_rows,
            crops_dir,
            task,
            True,
            glare_prob,
            seed,
            face_values,
            rotation_jitter_deg,
            rotation_copies,
            die_rank,
        ),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        CropDataset(
            val_rows,
            crops_dir,
            task,
            False,
            0.0,
            seed,
            face_values,
            rotation_jitter_deg,
            1,
            die_rank,
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    best_acc = -1.0
    best_upright = -1.0
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / checkpoint_name
    label = die_rank or task

    for epoch in range(1, epochs + 1):
        if task == "face":
            train_loader.dataset.rotation_jitter_deg = face_curriculum_jitter(
                epoch, epochs, rotation_jitter_deg
            )
        model.train()
        running = 0.0
        n = 0
        for images, labels in tqdm(train_loader, desc=f"{label} epoch {epoch}/{epochs}"):
            images = images.to(device)
            labels = labels.to(device)
            opt.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            opt.step()
            running += float(loss.item()) * len(labels)
            n += len(labels)
        train_eval = DataLoader(
            CropDataset(
                train_rows,
                crops_dir,
                task,
                False,
                0.0,
                seed,
                face_values,
                rotation_jitter_deg,
                1,
                die_rank,
            ),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
        train_acc = evaluate_loader(model, train_eval, device)
        val_acc = evaluate_loader(model, val_loader, device)
        val_acc_rotated = val_acc
        if task == "face":
            val_acc_rotated = evaluate_rotated(
                model,
                val_rows,
                crops_dir,
                face_values or (),
                die_rank,
                device,
            )
        history.append(
            {
                "epoch": epoch,
                "train_loss": running / max(n, 1),
                "train_acc": train_acc,
                "val_acc": val_acc,
                "val_acc_rotated": val_acc_rotated,
            }
        )
        score = val_acc_rotated if task == "face" else val_acc
        if score >= best_acc:
            best_acc = score
            best_upright = val_acc
            torch.save(
                {
                    "task": task,
                    "die_rank": die_rank,
                    "state_dict": model.state_dict(),
                    "classes": classes,
                    "val_acc": val_acc,
                    "val_acc_rotated": val_acc_rotated,
                },
                ckpt_path,
            )
    metrics = {
        "task": task,
        "die_rank": die_rank,
        "best_val_acc": best_upright if task == "face" else best_acc,
        "best_val_acc_rotated": best_acc if task == "face" else None,
        "history": history,
        "checkpoint": str(ckpt_path),
        "device": device,
    }
    (out_dir / f"{label}_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


@torch.no_grad()
def evaluate_rotated(
    model: nn.Module,
    rows: list[dict],
    crops_dir: Path,
    face_values: tuple[int, ...],
    die_rank: str | None,
    device: str,
    angles: tuple[float, ...] = FACE_VAL_ANGLES,
) -> float:
    """Mean face accuracy after rigid rotations of the held-out crops."""
    model.eval()
    face_to_local = {value: i for i, value in enumerate(face_values)}
    correct = 0
    total = 0
    for row in rows:
        crop = cv2.imread(str(crops_dir / row["crop_path"]), cv2.IMREAD_COLOR)
        if crop is None:
            raise FileNotFoundError(row["crop_path"])
        label = face_to_local[int(row["face_value"])]
        for angle in angles:
            view = rotate_square(crop, angle)
            view = prepare_face_crop(view, die_rank or row["die_rank"])
            tensor = preprocess_bgr(view).unsqueeze(0).to(device)
            pred = int(model(tensor).argmax(dim=1).item())
            correct += int(pred == label)
            total += 1
    return correct / max(total, 1)


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: str) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        pred = model(images).argmax(dim=1)
        correct += int((pred == labels).sum().item())
        total += len(labels)
    return correct / max(total, 1)
