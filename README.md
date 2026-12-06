# Wildfire spread: cross-region transfer

**Title:** Evaluating and Improving the Cross-Region Transferability of Deep Neural Networks for Next-Day Wildfire Spread Prediction

This repo is private. It holds our code and notes.

## The idea

Fire models are trained on one dataset (NDWS) and then tested on fires from
another source (WSTS, 2018–2021). We check how well they still work.

- **Stage 1:** train known models and find where they fail.
- **Stage 2:** build 2–3 of our own models (small, medium, large) that fix those problems.

## Folders

| Folder | What is inside |
|---|---|
| `notebooks/` | Kaggle notebooks, ready to import (File → Import Notebook) |
| `builders/` | Python scripts that write the notebooks |
| `tests/` | Scripts that run a notebook on tiny fake data on a laptop |

Steps 1–6 were made by hand on Kaggle and are not in this repo yet.

## Notebooks

| Step | Notebook | What it does |
|---|---|---|
| 6b | `wildfire-step-6b-wsts-missing-fires` | Finds WSTS fires that were missing |
| 7 | `wildfire-step-7-match-wsts-to-ndws` | Turns WSTS into 64×64 tiles at 1 km, the same as NDWS |
| 8 | `wildfire-step-8-ndws-models-on-wsts` | Tests our Step 5 models on WSTS |
| 9 | `wildfire-step-9-stage1-known-models` | Stage 1: trains 4 known models (UNet, UNet++, DeepLabV3+, SegFormer), 3 seeds each |
| 10 | `wildfire-step-10-stage2-our-models` | Stage 2: our FireUNet S/M/L with fixes for the Stage 1 problems, plus ablation (see `docs/stage2-plan.md`) |

## How to rebuild and test a notebook

```
python builders/buildStep9.py notebooks
python tests/testStep9.py notebooks/wildfire-step-9-stage1-known-models.ipynb D:/temp/step9test
```

`buildNotebooks.py` builds Steps 6b and 7. Tests need `torch`,
`segmentation-models-pytorch`, `scikit-learn`, `pandas` and `matplotlib`.

## Team rules

- Names use camelCase, with no underscores.
- Labels: 1 = fire, 0 = no fire, −1 = unknown (left out of the loss and the scores).
- Never report accuracy. Report AP, plus precision, recall, F1 and area ratio
  at a threshold picked on the eval set (best F1 between 0.05 and 0.95).
- Always compare with persistence ("tomorrow's fire = today's fire").
- Run 3 seeds and report the mean.

## Results so far (AP)

| Model | NDWS test | WSTS random | WSTS centered |
|---|---|---|---|
| U-Net v1 | 0.359 | 0.415 | 0.469 |
| U-Net v2 | 0.258 | 0.588 | 0.588 |
| Pixel v2 | 0.140 | 0.431 | 0.435 |
| Persistence | 0.107 | 0.399 | 0.401 |

Main problems found:

- The best model at home is not the best model on new fires.
- U-Net v1 does better when the fire sits in the middle of the tile, which is a shortcut.
- The models draw fire areas about 2.4× too big.
- They beat persistence by only a small amount.

### Step 9: Stage 1, known models (mean of 3 seeds)

All 12 runs finished in 1.2 hours on a T4 GPU.

AP:

| Model | Size (M) | NDWS test | WSTS random | WSTS centered |
|---|---|---|---|---|
| Res18-UNet | 14.36 | 0.260 | 0.571 | 0.572 |
| EffB0-UNet++ | 6.57 | 0.257 | 0.552 | 0.553 |
| Res34-DeepLabV3+ | 22.47 | 0.230 | 0.456 | 0.457 |
| MiT-B0 SegFormer | 3.71 | 0.238 | 0.453 | 0.451 |
| Persistence | 0 | 0.107 | 0.399 | 0.401 |

WSTS random, at the threshold picked on NDWS eval:

| Model | F1 | Area ratio | F1 (best WSTS threshold) |
|---|---|---|---|
| Res18-UNet | 0.502 | 2.29 | 0.594 |
| EffB0-UNet++ | 0.469 | 2.53 | 0.567 |
| Res34-DeepLabV3+ | 0.449 | 2.57 | 0.509 |
| MiT-B0 SegFormer | 0.435 | 2.81 | 0.508 |
| Persistence | 0.628 | 1.06 | – |

What Step 9 shows:

- Every model has a higher AP than persistence, but at the chosen threshold
  persistence still has the best F1 (0.63). Even with the best possible WSTS
  threshold, no model beats it (best 0.59).
- All models draw fire areas 2.3–2.8× too big on WSTS.
- Bigger is not better: the largest model (DeepLabV3+) and the transformer
  (SegFormer) are the weakest on WSTS.
- Random and centered tiles score the same, so the random-crop training
  removed the "fire in the middle" shortcut.
- 2019 is the hardest year for every model.
