# Dice Vision ML

Fresh vision stack for the Automatic Dice Tower. This folder is independent of the 2024 `DiceTowerVision/` prototype.

The reader takes one 2592×1944 top-down tray frame and returns structured per-die readings. It interprets the tray. It does not decide whether to re-roll.

## What this first drop includes

- Dataset fetch helper and filename manifests for `04 Better Lens`
- Cutout extraction from Templates and Samples
- Synthetic tray compositor with bevel-glare augmentation
- Stage 1 rank classifier and Stage 2 face classifier
- ONNX export aimed at Raspberry Pi 5 CPU inference
- Inference CLI that prints the JSON schema
- Evaluation harness for `Rolls/`, `Rolls/OLD/`, and `Rolls/New/`

Images, crops, and synthetic frames stay out of git. ONNX exports and their `.onnx.data` weight files can be committed. PyTorch `.pt` checkpoints stay local.

## Setup

```bash
cd dice_vision_ml
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Andrew's workstation, install the CUDA build of PyTorch instead of the default CPU wheel if a GPU is available.

## Data

Sync or copy:

```text
OneDrive/Projects/Dice Tower/Test Tower/Images/04 Better Lens
```

Then:

```bash
python scripts/prepare_dataset.py --raw "/path/to/04 Better Lens"
python scripts/make_synthetic.py --raw "/path/to/04 Better Lens" --count 32
```

The raw folder is the only source of truth. Crops and synthetic trays are a local cache and can be rebuilt on any machine from that folder.

## Train on the workstation GPU

```bash
python scripts/train_stage1_rank.py --raw "/path/to/04 Better Lens" --device cuda
python scripts/train_stage2_face.py --raw "/path/to/04 Better Lens" --device cuda
python scripts/export_onnx.py
```

CPU also works for a smoke run; drop `--device cuda`. Face training starts with a small rotation and widens to a full turn, so a real roll can land at any angle. The printed `best_val_acc_rotated` is the held-out score after those rotations. Rebuild the crop cache before retraining: each d100 sample group now leaves out the minority bottom-left die.

To retrain faces on the reviewed roll crops, run these from the repo root. Keep the current ONNX files in `dice_vision_ml/models` as the old baseline. Write the new checkpoints to `dice_vision_ml/models_reviewed`.

```bash
python scripts/run_old_vision_batch.py --raw "/path/to/04 Better Lens"
python scripts/compare_mv_ml_faces.py --raw "/path/to/04 Better Lens"
python scripts/export_mv_training_crops.py --raw "/path/to/04 Better Lens"
python scripts/build_reviewed_face_set.py
python dice_vision_ml/scripts/train_stage2_face.py --crops outputs/reviewed_face_crops --skip-prepare --out dice_vision_ml/models_reviewed --device cuda
python dice_vision_ml/scripts/export_onnx.py --models dice_vision_ml/models_reviewed
python scripts/compare_old_new_face_models.py
```

`build_reviewed_face_set.py` keeps gold Template/Sample labels and every reviewed crop whose `true_value` is a printed face. Crops marked `None` stay out. It looks up each reviewed crop by id, so a local export can place that file in `candidates` or `review`. `export_onnx.py` skips the rank model when that folder only has face checkpoints. The comparison writes `outputs/old_new_face_compare/summary.json`. Pass the same `--raw` Better Lens folder to the old-vision, compare, and export steps.

## Train face models that also predict upright rotation

Angle labels live in `dice_vision_ml/labels/face_angles.csv`. A crop gets a trusted angle only when the old matcher accepted a face and that face equals the reviewed value. `upright_rotation_deg` is the clockwise turn that makes the printed number read upright. Face value `0` is marked rotationally symmetric and is left out of the angle loss.

From the repo root, with the reviewed crops already built:

```bash
python scripts/run_face_angle_gpu_train.py --device cuda
```

That trains all seven ranks, exports ONNX, and writes `dice_vision_ml/models_face_angle/summary.json`. After the run, score the new models with:

```bash
python scripts/validate_face_angle_models.py
```

The validation summary is `dice_vision_ml/models_face_angle/validation.json`. Commit the ONNX files, their `.onnx.data` weights, and the JSON or CSV reports.

To review the d12 matcher angles before a retrain:

```bash
python scripts/build_d12_angle_review.py
```

That writes review cards under `outputs/d12_angle_review` and a worksheet at `review/d12_angle_review.csv`. Each card shows the original crop, the matcher upright, and the model upright. If the matcher panel is not upright, open the matching angle-pick sheet and write the clockwise angle that is upright. Then apply the worksheet and retrain only the d12:

```bash
python scripts/apply_d12_angle_review.py
python scripts/run_face_angle_gpu_train.py --device cuda --rank d12
```

## Infer and evaluate

```bash
python scripts/infer.py "data/raw/04 Better Lens/Rolls/d4d6d8d10d12d20d100 (1).jpg"
python scripts/evaluate_rolls.py
```

## Output schema

Each die reports:

- `die_rank`: `d4|d6|d8|d10|d100|d12|d20|unknown`
- `face_value`: integer, or `unknown`
- `confidence`, `rank_confidence`, `face_confidence`
- `bbox`, `center`, `polygon`
- `rotation_deg`, `upright_rotation_deg`, `scale_px`, `aspect_ratio`, `skew`
- `issues`: any of `stacked`, `cocked`, `occluded`, `glare`, `low_confidence`

Reading conventions:

- d10 `0` is reported as `0`
- d100 `00` is reported as `0`
- d10 and d100 are **not** combined

See `docs/` for architecture, dataset roles, and the workstation training checklist.
