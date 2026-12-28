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

Images, crops, synthetic frames, and model weights stay out of git.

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
