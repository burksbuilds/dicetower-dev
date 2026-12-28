# Dataset

Work starts on `04 Better Lens`. Jan 20 is a later recapture with intentionally bad lighting.

| Folder | Role |
| --- | --- |
| `Templates/` | Gold-standard training. One die per image. Face is in the filename. |
| `Samples/` | Gold-standard training. Usually five dice showing the same labeled face. |
| `Rolls/` | Evaluation. Filenames encode expected ranks/counts, including `stack d6` and `stack d8`. |
| `Rolls/OLD/` | Evaluation. Older mixed rolls and brightness variants. |
| `Rolls/New/` | Evaluation. Timestamped real rolls with more glare and cocked examples. Face labels are not in the filename. |
| `Calibration/` | Empty tray backgrounds for the ROI mask. |

Physical scope is the main 7 dice only: barrel d4, d6, d8, pink d10, d100, d12, d20. `Templates/Purple D10` and `Templates/Tetrahedron D4` are ignored.

Better Lens is the source of truth. d10 template files are numbered from 1: `(1)` is printed `0`, `(10)` is printed `9`. d100 templates use `(0)` for `00` and `(1)`..`(9)` for `10`..`90`. Sample quirks such as `Gorup D20-13` and `GroupD10-2` are parsed.

Crops and synthetic trays are a derived cache. Rebuild them from the raw folder with `python scripts/prepare_dataset.py --raw <local Better Lens path>`. Do not copy the cache between machines. The crop manifest also stores each die's outline rotation, scale, aspect ratio, and skew.

Each `Samples/D100` group photo contains one minority d100: the bottom-left die, with thicker strokes and different neighboring numbers. Rolls use the majority die, so that bottom-left sample die is left out of the cutouts. d100 templates are kept.

Rolls filenames do not include face values, so the evaluation harness scores rank counts. Face accuracy is measured on held-out Templates/Samples cutouts after training.
