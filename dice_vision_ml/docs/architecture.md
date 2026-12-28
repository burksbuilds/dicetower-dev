# Architecture

The reader is a two-stage pipeline designed for a Raspberry Pi 5 that is also driving motors, lights, and a screen.

```text
2592x1944 tray frame
        |
        v
 tray ROI from Calibration backgrounds
        |
        v
 die proposals (felt segmentation + optional watershed split)
        |
        +--> Stage 1 rank CNN (ONNX) --> d4/d6/d8/d10/d100/d12/d20/unknown
        |
        +--> Stage 2 face CNN for that rank (ONNX) --> face or unknown
        |
        v
 issue flags + confidences  (no re-roll decision)
```

## Why this split

Black felt makes localization cheap and stable. Rank and face are the learned parts. The rank CNN uses global pooling because die color and silhouette are enough. Each face CNN keeps a coarse spatial map so the printed number stays readable. After rank is known, only that die's face model runs.

Stage 1 here means "what die is this proposal?" after geometric detection. Stage 2 means "which face is up?"

## Issue flags

Physical landing problems:

- `stacked`
- `cocked`

Interpretation problems:

- `occluded`
- `glare`
- `low_confidence`

The caller applies its own thresholds.

## Export

`scripts/export_onnx.py` writes `models/rank.onnx` and one `models/face_<rank>.onnx` file per die. NCNN conversion can be added later from those ONNX files if the Pi needs it.
