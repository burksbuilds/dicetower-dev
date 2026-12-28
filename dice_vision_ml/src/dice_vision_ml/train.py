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
from dice_vision_ml.models import build_face_model, build_rank_model, preprocess_bgr
from dice_vision_ml.pose import rotate_square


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
    ):
        self.rows = rows
        self.crops_dir = crops_dir
        self.task = task
        self.train = train
        self.glare_prob = glare_prob
        self.rng = np.random.default_rng(seed)
        self.face_to_local = {value: i for i, value in enumerate(face_values or ())}
        self.rotation_jitter_deg = rotation_jitter_deg

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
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
            checkpoint_name=f"face_{rank}_best.pt",
            classes=list(FACE_VALUES[rank]),
            die_rank=rank,
        )
    metrics = {
        "task": "face",
        "best_val_acc": {rank: item["best_val_acc"] for rank, item in per_rank.items()},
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
    checkpoint_name: str,
    classes: list,
    die_rank: str | None = None,
) -> dict:
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_rank_model() if task == "rank" else build_face_model(die_rank)
    train_rows, val_rows = split_rows(rows, val_fraction, seed)
    train_loader = DataLoader(
        CropDataset(train_rows, crops_dir, task, True, glare_prob, seed, face_values, rotation_jitter_deg),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        CropDataset(val_rows, crops_dir, task, False, 0.0, seed, face_values, rotation_jitter_deg),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    best_acc = -1.0
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / checkpoint_name
    label = die_rank or task

    for epoch in range(1, epochs + 1):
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
            CropDataset(train_rows, crops_dir, task, False, 0.0, seed, face_values, rotation_jitter_deg),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
        train_acc = evaluate_loader(model, train_eval, device)
        val_acc = evaluate_loader(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": running / max(n, 1),
                "train_acc": train_acc,
                "val_acc": val_acc,
            }
        )
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "task": task,
                    "die_rank": die_rank,
                    "state_dict": model.state_dict(),
                    "classes": classes,
                    "val_acc": val_acc,
                },
                ckpt_path,
            )
    metrics = {
        "task": task,
        "die_rank": die_rank,
        "best_val_acc": best_acc,
        "history": history,
        "checkpoint": str(ckpt_path),
        "device": device,
    }
    (out_dir / f"{label}_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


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
