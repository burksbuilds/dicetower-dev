#!/usr/bin/env python3
"""Point the project at a local copy of the Better Lens dataset.

The raw JPEGs stay out of git. Copy or sync this OneDrive folder first:

  Projects/Dice Tower/Test Tower/Images/04 Better Lens

Then run:

  python scripts/fetch_better_lens.py --source "/path/to/04 Better Lens"
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = ROOT / "data" / "raw" / "04 Better Lens"
ONEDRIVE_HINT = "Projects/Dice Tower/Test Tower/Images/04 Better Lens"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=None, help="Local Better Lens folder")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--copy", action="store_true", help="Copy files instead of symlinking")
    args = parser.parse_args()

    source = args.source
    if source is None:
        env = os.environ.get("DICETOWER_BETTER_LENS")
        source = Path(env) if env else None
    if source is None or not source.exists():
        raise SystemExit(
            "Provide --source or set DICETOWER_BETTER_LENS to a local copy of "
            f"{ONEDRIVE_HINT}"
        )

    args.dest.parent.mkdir(parents=True, exist_ok=True)
    if args.dest.exists() or args.dest.is_symlink():
        if args.dest.is_symlink() or args.dest.is_file():
            args.dest.unlink()
        else:
            shutil.rmtree(args.dest)

    if args.copy:
        shutil.copytree(source, args.dest)
        print(f"copied {source} -> {args.dest}")
    else:
        args.dest.symlink_to(source.resolve(), target_is_directory=True)
        print(f"linked {args.dest} -> {source.resolve()}")


if __name__ == "__main__":
    main()
