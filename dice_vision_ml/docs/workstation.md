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
