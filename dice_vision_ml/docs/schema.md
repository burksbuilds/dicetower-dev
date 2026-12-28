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
      "issues": ["glare"]
    }
  ],
  "global_confidence": 0.91,
  "issues": ["glare"],
  "model": {"rank": "onnx", "face": "onnx", "runtime": "onnxruntime"}
}
```

`die_rank` may be `unknown`. `face_value` may be `unknown`. d10 reports `0` for the zero face. d100 reports `0` for `00`. The reader never adds d10 and d100 together.
