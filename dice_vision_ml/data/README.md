# Data

Raw images are **not** stored in git.

## Source of truth

The immutable training source is the OneDrive folder, with original filenames:

```text
Projects/Dice Tower/Test Tower/Images/04 Better Lens/
  Calibration/
  Templates/
  Samples/
  Rolls/
  Rolls/OLD/
  Rolls/New/
```

A local copy of that folder is enough. You do **not** need crops, synthetic trays, or any other generated files.

## Derived cache

```bash
python scripts/prepare_dataset.py --raw "/path/to/04 Better Lens"
```

This rebuilds `data/cache/` deterministically from the raw folder:

- `data/cache/manifests/` filename indexes
- `data/cache/crops/` 128×128 cutouts
- `data/cache/cache_meta.json` fingerprint of the raw file list

If the raw folder or crop settings change, the next prepare/train run rebuilds the cache. Training scripts call the same prepare step automatically.

Synthetic trays are optional and also regenerated from the raw folder:

```bash
python scripts/make_synthetic.py --raw "/path/to/04 Better Lens" --seed 7
```
