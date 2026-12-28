# Inference schema

Input: one raw camera JPEG or array, typically 2592×1944.

```json
{
  "image_width": 2592,
  "image_height": 1944,
  "dice": [
    {
      "die_rank": "d20",
      "face_value": 17,
      "confidence": 0.91,
      "rank_confidence": 0.97,
      "face_confidence": 0.91,
      "bbox": [100, 200, 180, 190],
      "center": [190.0, 295.0],
      "polygon": [[110.0, 210.0], [270.0, 220.0]],
      "rotation_deg": 18.5,
      "upright_rotation_deg": 71.5,
      "scale_px": 186.0,
      "aspect_ratio": 1.08,
      "skew": 0.07,
      "issues": ["glare"]
    }
  ],
  "global_confidence": 0.91,
  "issues": ["glare"],
  "model": {"rank": "onnx", "face": "onnx", "runtime": "onnxruntime"}
}
```

`die_rank` may be `unknown`. `face_value` may be `unknown`. d10 reports `0` for the zero face. d100 reports `0` for `00`. The reader never adds d10 and d100 together.

Pose fields are for review and diagnostics:

- `rotation_deg`: clockwise angle of the die outline, in `[0, 180)`. This describes the silhouette. It does not by itself say which way the printed number faces.
- `upright_rotation_deg`: clockwise rotation to apply to the crop so the face reads upright for a person. This is chosen from the printed face, not from the outline alone.
- `scale_px`: longer side of the die outline, in pixels.
- `aspect_ratio`: long side divided by short side.
- `skew`: `0` means the outline fills its rotated bounding box; higher values mean a more irregular or cocked silhouette.
