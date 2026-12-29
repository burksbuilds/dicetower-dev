"""Deterministic derived-data cache built only from the raw Better Lens folder."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from dice_vision_ml import __version__
from dice_vision_ml.dataset import build_manifests, extract_cutouts

CACHE_VERSION = 3


def raw_fingerprint(raw_dir: Path) -> dict:
    files = []
    for path in sorted(p for p in raw_dir.rglob("*") if p.is_file()):
        rel = str(path.relative_to(raw_dir)).replace("\\", "/")
        files.append({"path": rel, "size": path.stat().st_size})
    digest = hashlib.sha256()
    for item in files:
        digest.update(f"{item['path']}:{item['size']}\n".encode())
    return {
        "raw_dir": str(raw_dir.resolve()),
        "file_count": len(files),
        "sha256_paths_sizes": digest.hexdigest(),
    }


def cache_meta_path(cache_dir: Path) -> Path:
    return cache_dir / "cache_meta.json"


def cache_is_current(raw_dir: Path, cache_dir: Path, crop_size: int) -> bool:
    meta_path = cache_meta_path(cache_dir)
    crops_manifest = cache_dir / "crops" / "manifest.csv"
    if not meta_path.exists() or not crops_manifest.exists():
        return False
    meta = json.loads(meta_path.read_text())
    fingerprint = raw_fingerprint(raw_dir)
    return (
        meta.get("cache_version") == CACHE_VERSION
        and meta.get("code_version") == __version__
        and meta.get("crop_size") == crop_size
        and meta.get("fingerprint", {}).get("sha256_paths_sizes") == fingerprint["sha256_paths_sizes"]
        and meta.get("fingerprint", {}).get("file_count") == fingerprint["file_count"]
    )


def prepare_cache(
    raw_dir: Path,
    cache_dir: Path,
    crop_size: int = 128,
    force: bool = False,
) -> dict:
    raw_dir = raw_dir.resolve()
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw Better Lens folder not found: {raw_dir}. "
            "Pass --raw to your local copy of the OneDrive folder."
        )
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not force and cache_is_current(raw_dir, cache_dir, crop_size):
        return json.loads(cache_meta_path(cache_dir).read_text())

    manifests_dir = cache_dir / "manifests"
    crops_dir = cache_dir / "crops"
    manifests = build_manifests(raw_dir, manifests_dir)
    cutouts = extract_cutouts(raw_dir, crops_dir, crop_size=crop_size)
    meta = {
        "cache_version": CACHE_VERSION,
        "code_version": __version__,
        "crop_size": crop_size,
        "fingerprint": raw_fingerprint(raw_dir),
        "manifests": manifests,
        "cutouts": {
            "count": cutouts["cutouts"],
            "per_rank": cutouts["per_rank"],
            "anomaly_count": len(cutouts["anomalies"]),
        },
        "source_of_truth": "raw Better Lens folder with original filenames",
        "rebuild": "python scripts/prepare_dataset.py --raw <local Better Lens path>",
    }
    cache_meta_path(cache_dir).write_text(json.dumps(meta, indent=2))
    (cache_dir / "cutout_summary.json").write_text(json.dumps(cutouts, indent=2))
    return meta


def ensure_cache(raw_dir: Path, cache_dir: Path, crop_size: int = 128) -> dict:
    return prepare_cache(raw_dir, cache_dir, crop_size=crop_size, force=False)


def default_raw_dir(package_root: Path) -> Path:
    return package_root / "data" / "raw" / "04 Better Lens"


def default_cache_dir(package_root: Path) -> Path:
    return package_root / "data" / "cache"
