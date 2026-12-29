# Dice YOLO detectors

Exploratory tray detectors. One model finds any die. The other predicts the die rank with the box. Face reading stays on the existing high-resolution crop models.

Labels come from the old matcher centers. They are pseudo-labels, so a matcher miss becomes a missed training box.

## Setup

```bash
pip install -r dice_yolo/requirements.txt
```

Install the CUDA build of PyTorch first if this machine trains on a GPU. Torch and torchvision must be a matching pair. If torchvision is the CPU build, training can start and then fail on the first validation pass with `torchvision::nms` missing for CUDA. The train script falls back to Ultralytics NMS in that case. To install the matching CUDA torchvision, reinstall torch and torchvision from the same CUDA wheel index.

## Train on the workstation GPU

From the repo root:

```bat
python dice_yolo/scripts/run_gpu_train.py --raw "C:\Users\aburks\OneDrive\Projects\Dice Tower\Test Tower\Images\04 Better Lens" --device cuda
```

That command rebuilds labels, prepares a local dataset, trains both YOLO11n models, exports ONNX, and writes `dice_yolo/results/summary.json`.

The committed labels are enough for a normal run. Pass `--rebuild-labels` only after a new matcher export.

## What to push back

Keep these paths:

- `dice_yolo/results/summary.json`
- `dice_yolo/results/eval.json`
- `dice_yolo/results/any_die_train.json`
- `dice_yolo/results/rank_train.json`
- `dice_yolo/results/any_die/best.onnx`
- `dice_yolo/results/rank/best.onnx`
- `dice_yolo/results/any_die/results.csv`
- `dice_yolo/results/rank/results.csv`
- `dice_yolo/results/any_die/confusion_matrix.png`
- `dice_yolo/results/rank/confusion_matrix.png`

`dice_yolo/work/`, `*.pt`, and raw JPEGs stay out of git.
