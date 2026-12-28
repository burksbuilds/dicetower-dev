#!/usr/bin/env python3
"""Rebuild the derived cache from a local Better Lens folder.

The raw OneDrive images are the only source of truth. Crops, manifests, and
other generated files are a cache. Re-run this script on any machine that has
the original folder; do not copy crops between computers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dice_vision_ml.cache import default_cache_dir, default_raw_dir, prepare_cache  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=default_raw_dir(ROOT))
    parser.add_argument("--cache", type=Path, default=default_cache_dir(ROOT))
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--force", action="store_true", help="Rebuild even if the cache fingerprint matches")
    args = parser.parse_args()
    meta = prepare_cache(args.raw, args.cache, crop_size=args.crop_size, force=args.force)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
