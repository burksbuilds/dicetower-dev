# Workstation training checklist

These steps are meant for Andrew's local GPU box. Cloud agents should not need that machine.

1. Copy `04 Better Lens` from OneDrive to a local folder.
2. `cd dice_vision_ml && python -m venv .venv && source .venv/bin/activate`
3. Install CUDA PyTorch for that machine, then `pip install -r requirements.txt`.
4. Point at your local OneDrive copy. Crops do not need to be copied from anywhere:

```bash
python scripts/prepare_dataset.py --raw "C:\Users\aburks\OneDrive\Projects\Dice Tower\Test Tower\Images\04 Better Lens"
```

Training scripts also rebuild that cache automatically if it is missing or stale.

5. Optional: `python scripts/make_synthetic.py --raw "/path/to/04 Better Lens" --count 64`
6. `python scripts/train_stage1_rank.py --raw "C:\Users\aburks\OneDrive\Projects\Dice Tower\Test Tower\Images\04 Better Lens" --device cuda`
7. `python scripts/train_stage2_face.py --raw "C:\Users\aburks\OneDrive\Projects\Dice Tower\Test Tower\Images\04 Better Lens" --device cuda`
8. `pip install onnxscript` if export reports that module missing, then `python scripts/export_onnx.py`
9. `python scripts/evaluate_rolls.py`
10. Spot-check `Rolls/New/` frames that look glared or cocked:

```bash
python scripts/infer.py "data/raw/04 Better Lens/Rolls/New/20240916-143148.jpg"
```

If a roll is cocked or glare-heavy and the flags miss it, send the filename so the issue heuristics can be tightened.

## Retrain faces on the reviewed roll crops

Run these from the repo root after the Better Lens folder is local. Leave the current ONNX files in `dice_vision_ml/models` so the old-vs-new comparison can still load them.

```bash
python scripts/run_old_vision_batch.py --raw "C:\Users\aburks\OneDrive\Projects\Dice Tower\Test Tower\Images\04 Better Lens"
python scripts/compare_mv_ml_faces.py --raw "C:\Users\aburks\OneDrive\Projects\Dice Tower\Test Tower\Images\04 Better Lens"
python scripts/export_mv_training_crops.py --raw "C:\Users\aburks\OneDrive\Projects\Dice Tower\Test Tower\Images\04 Better Lens"
python scripts/build_reviewed_face_set.py
python dice_vision_ml/scripts/train_stage2_face.py --crops outputs/reviewed_face_crops --skip-prepare --out dice_vision_ml/models_reviewed --device cuda
python dice_vision_ml/scripts/export_onnx.py --models dice_vision_ml/models_reviewed
python scripts/compare_old_new_face_models.py
```

Pass the same `--raw` Better Lens folder to the first three commands. Keep every `dice_vision_ml/models/*.onnx` file together with its matching `*.onnx.data` weights file. `outputs/mv_training_crops/summary.json` should report 766 gold crops, 590 candidates, and 271 review crops, and it should skip 177 dice from the three junk `Rolls/New` frames. Training uses CUDA when `--device cuda` is set. The comparison report is `outputs/old_new_face_compare/summary.json`. After export, commit the ONNX files:

```bash
git add dice_vision_ml/models_reviewed/*.onnx dice_vision_ml/models_reviewed/*.onnx.data
```

## Train face-and-angle models

The reviewed crops must already exist. Angle labels are committed in `dice_vision_ml/labels/face_angles.csv`.

```bash
python scripts/run_face_angle_gpu_train.py --device cuda
python scripts/validate_face_angle_models.py
```

If the d12 angles need a manual check, build the review crops, fill `review/d12_angle_review.csv`, apply the corrections, and retrain only the d12:

```bash
python scripts/build_d12_angle_review.py
python scripts/apply_d12_angle_review.py
python scripts/run_face_angle_gpu_train.py --device cuda --rank d12
python scripts/validate_face_angle_models.py
```

Push the new exports and reports:

```bash
git add dice_vision_ml/models_face_angle/*.onnx dice_vision_ml/models_face_angle/*.onnx.data dice_vision_ml/models_face_angle/*.json dice_vision_ml/models_face_angle/*.csv
```
