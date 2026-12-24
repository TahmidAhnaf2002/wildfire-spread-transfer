# Wildfire spread: transfer across datasets, years and environments

**Title:** Evaluating and Improving the Transferability of Deep Neural Networks for Next-Day Wildfire Spread Prediction

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25610658.svg)](https://doi.org/10.5281/zenodo.25610658)

Code and notes for the paper, by Ahnaf Tahmid Tausif and Md. Rafi Uddin Auntik (BRAC University).
Released under the MIT licence (see `LICENSE`). The version used in the PLOS ONE paper is v1.1.0 (EMS submission: v1.0.0),
archived on Zenodo at https://doi.org/10.5281/zenodo.25610658.

Preprint of the paper: https://doi.org/10.5281/zenodo.25343591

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
| `paper/` | Paper draft (LaTeX), figures and the script that draws them, outline |
| `paper-plos/` | PLOS ONE version of the paper, its supplement and figure scripts |
| `results/` | Result files behind the tables and figures, one folder per step (see `results/README.md`) |

Steps 1–6 were made by hand on Kaggle and are not in this repo yet.

## Notebooks

| Step | Notebook | What it does |
|---|---|---|
| 6b | `wildfire-step-6b-wsts-missing-fires` | Finds WSTS fires that were missing |
| 7 | `wildfire-step-7-match-wsts-to-ndws` | Turns WSTS into 64×64 tiles at 1 km, the same as NDWS |
| 8 | `wildfire-step-8-ndws-models-on-wsts` | Tests our Step 5 models on WSTS |
| 9 | `wildfire-step-9-stage1-known-models` | Stage 1: trains 4 known models (UNet, UNet++, DeepLabV3+, SegFormer), 3 seeds each |
| 10 | `wildfire-step-10-stage2-our-models` | Stage 2: our FireUNet S/M/L with fixes for the Stage 1 problems, plus ablation (see `docs/stage2-plan.md`) |
| 11 | `wildfire-step-11-why-persistence-wins` | Fire behaviour NDWS vs WSTS, stay / spread skill, hybrid rule, bootstrap over fires |
| 12 | `wildfire-step-12-adapt-from-past-fires` | Re-tune model scores to a new region using only its past fire maps (no labels) |
| 13 | `wildfire-step-13-more-transfer-directions` | Reverse, new year and new environment (elevation) transfer |
| 14 | `wildfire-step-14-check-then-retune` | Re-tune only when the past fire maps show a change |
| 15 | `wildfire-step-15-sensor-check` | Rebuild WSTS fire maps with stricter fire rules: how much of the gap is the satellite? |
| 16 | `wildfire-step-16-years-and-examples` | Results per year, example tiles for the paper, NDWS split sizes |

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

### Step 10: Stage 2, our models with fixes (mean of 3 seeds, WSTS random tiles)

| Model | Size (M) | NDWS AP | WSTS AP | F1 (NDWS thr) | F1 (area-matched) | Area ratio (area-matched) | F1 (oracle) |
|---|---|---|---|---|---|---|---|
| FireUNet-M base | 1.93 | 0.259 | 0.591 | 0.510 | 0.599 | 1.39 | 0.612 |
| FireUNet-M +plainLoss | 1.93 | 0.260 | 0.587 | 0.503 | 0.593 | 1.39 | 0.607 |
| FireUNet-M +prior | 1.93 | 0.260 | 0.596 | 0.523 | 0.599 | 1.39 | 0.620 |
| FireUNet-M +shiftAug | 1.93 | 0.255 | 0.589 | 0.482 | 0.593 | 1.39 | 0.604 |
| FireUNet-M all fixes | 1.93 | 0.260 | 0.597 | 0.495 | 0.600 | 1.39 | 0.613 |
| FireUNet-S all fixes | 0.48 | 0.263 | 0.591 | 0.466 | 0.593 | 1.39 | 0.605 |
| FireUNet-L all fixes | 7.71 | 0.266 | 0.600 | 0.484 | 0.601 | 1.39 | 0.615 |
| Res18-UNet all fixes | 14.36 | 0.263 | 0.576 | 0.478 | 0.584 | 1.39 | 0.594 |
| Persistence | 0 | 0.107 | 0.399 | 0.628 | 0.628 | 1.06 | 0.628 |

What Step 10 shows:

- **The area-matched threshold works.** It uses no WSTS labels and lifts F1 by
  0.09–0.13, to within 0.01–0.02 of the best possible threshold.
- **The training fixes barely matter.** AP moves by about 0.01, and the plain loss did
  not stop the over-prediction. The over-prediction comes from the threshold, not the loss.
- **Our small FireUNet (0.5–2 M) matches or beats Res18-UNet (14 M)** on WSTS.
- **Persistence still has the best F1.** Fires in WSTS keep burning much more than in
  NDWS: r (tomorrow area ÷ today area) is 1.32 in NDWS but 0.95 in WSTS. This is a change
  in fire behaviour between the datasets, not only a change in the inputs.
- Inputs do differ too: WSTS is drier (pdsi −0.5 std, erc +0.7 std), higher (+0.6 std),
  and has no population data.

### Step 11: why persistence wins on WSTS (Step 10 models, no training)

Fire behaviour:

| Data | Stay rate | New share of tomorrow's fire | New next to fire | Tomorrow / today area |
|---|---|---|---|---|
| NDWS train | 0.346 | 0.737 | 0.194 | 1.318 |
| NDWS test | 0.357 | 0.727 | 0.178 | 1.310 |
| WSTS | **0.611** | **0.355** | 0.150 | **0.947** |

Two skills (WSTS AP):

| Method | AP all | Stay AP | Spread AP |
|---|---|---|---|
| Persistence | 0.399 | 0.611 | 0.005 |
| Distance baseline | 0.498 | 0.611 | 0.123 |
| FireUNet-M base | 0.591 | 0.743 | 0.163 |
| FireUNet-M all fixes | 0.597 | 0.746 | 0.174 |
| FireUNet-L all fixes | 0.600 | 0.750 | 0.172 |
| Res18-UNet all fixes | 0.576 | 0.728 | 0.156 |

Bootstrap over fires (FireUNet-M all fixes unless named, 95% interval):

| Comparison | Difference |
|---|---|
| All fixes vs base: AP | +0.005 [+0.002, +0.008] |
| All fixes vs base: spread AP | +0.010 [+0.006, +0.013] |
| vs distance baseline: spread AP | +0.049 [+0.043, +0.055] |
| FireUNet-L vs FireUNet-M: AP | +0.004 [+0.002, +0.005] |
| FireUNet-M vs Res18-UNet: AP | +0.021 [+0.018, +0.024] |
| Area-matched vs NDWS threshold: F1 | +0.104 [+0.099, +0.109] |
| Area-matched vs persistence: F1 | −0.028 [−0.033, −0.023] |
| Hybrid (today + new) vs persistence: F1 | −0.157 / −0.095 (both worse) |

What Step 11 shows:

- **The two datasets have different fire behaviour.** In WSTS a burning pixel keeps
  burning almost twice as often (61% vs 35%), and much less of tomorrow's fire is new.
  This is a change in P(label | input), not only in the inputs.
- **The models do learn real skill.** They know which burning pixels keep burning
  (0.75 vs 0.61) and where new fire starts (0.17, which beats the distance baseline by 0.05).
- **F1 hides spread skill.** A pixel only helps F1 if its chance of fire is above about F1/2
  ≈ 0.31. New-fire pixels almost never reach that, so adding them makes F1 worse.
- The fixes give small but real gains (+0.005 AP, +0.010 spread AP). Our FireUNet-M beats
  Res18-UNet (+0.021 AP).

### Step 12: re-tune to the new region from its past fire maps (no labels)

WSTS F1 (mean of 3 seeds):

| Model | NDWS thr | Area (NDWS r) | Area (history r) | Fire-history re-tune | **Region re-tune** | True-rate re-tune* | Oracle thr* |
|---|---|---|---|---|---|---|---|
| FireUNet-M base | 0.510 | 0.599 | 0.603 | 0.601 | 0.616 | 0.627 | 0.612 |
| FireUNet-M all fixes | 0.495 | 0.600 | 0.603 | 0.602 | **0.620** | 0.627 | 0.613 |
| FireUNet-L all fixes | 0.483 | 0.601 | 0.604 | 0.604 | **0.620** | 0.627 | 0.615 |
| Res18-UNet all fixes | 0.478 | 0.584 | 0.587 | 0.601 | 0.618 | 0.627 | 0.594 |
| Persistence | 0.628 | | | | | | |

\* uses WSTS labels, reference only.

Bootstrap (FireUNet-M all fixes): region re-tune vs persistence −0.008 [−0.012, −0.004];
history re-tune vs NDWS threshold +0.107 [+0.091, +0.121].

What Step 12 shows:

- **Region re-tuning works best.** It uses only fire maps up to today and no labels.
  It lifts F1 from 0.495 to 0.620, closing about 95% of the gap to persistence. It also beats
  the best possible single threshold (0.613).
- **NDWS-trained models cannot beat persistence on WSTS F1.** Even with the true WSTS rates,
  they only reach 0.627. (Step 13 shows this is a limit of NDWS training: models trained
  on WSTS do beat persistence.)
- Per-tile re-tuning lowers AP (0.60 → 0.56), because each tile gets its own shift. It
  should be used only for the yes/no map, with the raw scores kept for ranking.
- The fire-history estimate over-counts new fire (0.59 vs a true 0.34), because day pairs
  where nothing was burning yet (ignition days) still add "new" pixels. Fixed in Step 13.

### Step 13: more transfer directions

New splits (whole fires, 3 seeds each): train on WSTS 2018–2020 and test on NDWS (reverse)
or on WSTS 2021 (new year); train on low-elevation WSTS fires and test on high-elevation ones,
and the other way. "Home" = a model trained on the same kind of data as the test set.

Fire behaviour (stay rate / new fire per burning pixel): NDWS 0.35 / 0.97; WSTS 2018–2020
0.58 / 0.36; WSTS 2021 0.66 / 0.30; low and high elevation both about 0.60 / 0.34.

FireUNet-M, mean of 3 seeds:

| Test set | Trained on | AP | F1 (source thr) | F1 (area) | F1 (region re-tune) |
|---|---|---|---|---|---|
| NDWS test | NDWS (home) | 0.260 | 0.350 | 0.357 | — |
| NDWS test | WSTS 2018–2020 | 0.265 | 0.329 | 0.328 | — |
| NDWS test | Persistence | 0.107 | 0.309 | | |
| WSTS 2021 | WSTS 2018–2020 (home) | 0.700 | 0.688 | 0.686 | 0.673 |
| WSTS 2021 | NDWS | 0.637 | 0.526 | 0.638 | 0.675 |
| WSTS 2021 | Persistence | 0.460 | 0.674 | | |
| WSTS low elev. | low (home) | 0.671 | 0.654 | 0.654 | 0.620 |
| WSTS low elev. | high | 0.646 | 0.642 | 0.641 | 0.618 |
| WSTS low elev. | NDWS | 0.612 | 0.496 | 0.603 | 0.624 |
| WSTS low elev. | Persistence | 0.398 | 0.626 | | |
| WSTS high elev. | high (home) | 0.628 | 0.629 | 0.628 | 0.614 |
| WSTS high elev. | low | 0.614 | 0.629 | 0.627 | 0.611 |
| WSTS high elev. | NDWS | 0.561 | 0.495 | 0.591 | 0.617 |
| WSTS high elev. | Persistence | 0.384 | 0.616 | | |

Bootstrap, 95% intervals:

| Test set | Comparison | F1 difference |
|---|---|---|
| NDWS test | home vs persistence | +0.040 [+0.032, +0.049] |
| NDWS test | home vs WSTS-trained | +0.021 [+0.012, +0.030] |
| WSTS 2021 | home vs persistence | +0.014 [+0.009, +0.019] |
| WSTS 2021 | home vs NDWS-trained (source thr) | +0.162 [+0.150, +0.173] |
| WSTS 2021 | NDWS-trained, re-tuned vs persistence | +0.001 [−0.001, +0.002] |
| WSTS low elev. | home vs persistence | +0.028 [+0.018, +0.042] |
| WSTS low elev. | home vs high-trained | +0.012 [+0.005, +0.024] |
| WSTS low elev. | NDWS-trained, re-tuned vs persistence | −0.002 [−0.009, +0.007] |
| WSTS high elev. | home vs persistence | +0.014 [+0.007, +0.022] |
| WSTS high elev. | home vs low-trained | +0.001 [−0.002, +0.003] |
| WSTS high elev. | NDWS-trained, re-tuned vs persistence | +0.001 [−0.003, +0.006] |
| WSTS low / high | re-tuning a WSTS-trained model vs its own threshold | −0.024 / −0.017 (worse) |

What Step 13 shows:

- **Models trained on WSTS beat persistence on WSTS**, on every test set (+0.014 to
  +0.028 F1, all solid). So persistence wins only when the model was trained on data
  whose fires behave differently.
- **The size of the drop follows the change in fire behaviour.** Low ↔ high elevation has
  almost the same behaviour and loses little (AP −0.01 to −0.03, F1 ≤ 0.012). NDWS → WSTS
  changes the stay rate by about 0.3 and loses AP 0.06 and F1 0.14–0.17.
- **The drop is not symmetric.** WSTS → NDWS keeps the same AP (0.265 vs 0.260) and loses
  only 0.02 F1. A model that learned "fire stays" still ranks NDWS pixels well; a model
  that learned "fire moves" under-rates staying fire on WSTS.
- **Region re-tuning brings NDWS-trained models up to persistence** on all three WSTS test
  sets (difference within ±0.002, not solid), with no labels. It does not reach the home model.
- **Re-tuning hurts when there is no behaviour change.** It lowers F1 for WSTS-trained models
  on WSTS by 0.015–0.035. So re-tune only when the region's past fire maps show rates far
  from the training rates. This check needs no labels.
### Step 14: check first, then re-tune

Before re-tuning, compare the region's rates from its past fire maps (no labels) with the
training rates. Re-tune only if the stay rate differs by more than 0.10 or new fire by more
than 1.5x. These limits were fixed before the run.

WSTS F1 (mean of 3 seeds):

| Test set | Trained on | Never re-tune | Always re-tune | Check per tile | **Check per region** | Persistence |
|---|---|---|---|---|---|---|
| WSTS 2021 | WSTS 2018-2020 (M) | 0.688 | 0.673 | 0.684 | **0.688** | 0.674 |
| WSTS 2021 | NDWS (M) | 0.526 | 0.675 | 0.675 | **0.675** | 0.674 |
| WSTS low elev. | low (M) | 0.654 | 0.620 | 0.637 | **0.654** | 0.626 |
| WSTS low elev. | high (M) | 0.642 | 0.618 | 0.632 | **0.642** | 0.626 |
| WSTS low elev. | NDWS (M) | 0.496 | 0.624 | 0.614 | **0.624** | 0.626 |
| WSTS high elev. | low (M) | 0.629 | 0.611 | 0.624 | **0.629** | 0.616 |
| WSTS high elev. | high (M) | 0.629 | 0.614 | 0.624 | **0.629** | 0.616 |
| WSTS high elev. | NDWS (M) | 0.495 | 0.617 | 0.612 | **0.617** | 0.616 |

FireUNet-L gives the same picture.

Label-free rate estimates (median over tiles) vs true:

| Test set | Estimated stay / new | True stay / new | NDWS training | WSTS training |
|---|---|---|---|---|
| WSTS 2021 | 0.61 / 0.36 | 0.66 / 0.30 | 0.35 / 0.97 | 0.58 / 0.36 |
| WSTS low elev. | 0.55-0.59 / 0.39-0.40 | 0.61 / 0.33 | 0.35 / 0.97 | 0.60-0.62 / 0.33-0.35 |
| WSTS high elev. | 0.58 / 0.39-0.42 | 0.60 / 0.35 | 0.35 / 0.97 | 0.60-0.62 / 0.33-0.35 |

What Step 14 shows:

- **The region check picks the right choice in all 12 cases** (4 models x 3 test sets, both
  sizes). It turns re-tuning on for every NDWS-trained model and off for every WSTS-trained
  model, so it is never worse than the better of "never" and "always".
- **The choice is not close.** For WSTS-trained models the estimated rates differ from the
  training rates by at most 0.04 (stay) and 1.17x (new fire). For NDWS-trained models the gap is at
  least 0.21 and 2.3x. Any stay limit from about 0.05 to 0.20 gives the same decisions.
- **Checking per tile is worse.** One tile has too little history: 20-40% of tiles are
  re-tuned for WSTS-trained models when they should not be (F1 −0.004 to −0.017), and the
  sweep over limits shows it is sensitive to the limits. Use the region check.
- **The history fix works.** New fire estimate is now 0.36-0.42 (true 0.30-0.35), against
  0.59 in Step 12. Stay is still a little low (by 0.02-0.05).

**Main method:** a model trained on any source, plus the region check. Re-tune from past
fire maps only when the check fires. No labels from the new region are needed.

### Step 15: is the gap partly the satellite?

NDWS fire comes from MODIS (1 km), WSTS fire from VIIRS (375 m). We rebuilt the WSTS fire
maps so a 1 km cell is on fire only if more than 25% or 50% of its VIIRS pixels burn.
Rebuilding with the old rule gives back exactly the old tiles (agreement 1.00000).

| WSTS fire rule | Stay | New per burning pixel | Growth | Persistence F1 | M: NDWS thr | M: area | M: check, then re-tune | M: oracle |
|---|---|---|---|---|---|---|---|---|
| Any VIIRS pixel (as before) | 0.611 | 0.336 | 0.947 | 0.628 | 0.495 | 0.600 | 0.625 | 0.613 |
| More than 25% | 0.537 | 0.410 | 0.947 | 0.551 | 0.416 | 0.538 | 0.549 | 0.546 |
| More than 50% | 0.463 | 0.481 | 0.944 | 0.476 | 0.361 | 0.476 | 0.475 | 0.479 |
| NDWS train (MODIS) | 0.346 | 0.972 | 1.318 | | | | | |

Check, then re-tune vs persistence: −0.003 [−0.006, −0.000], −0.002 [−0.006, +0.002],
−0.001 [−0.006, +0.004].

What Step 15 shows:

- About half of the stay gap and a quarter of the new-fire gap come from the fire rule;
  none of the growth gap does. So the change in recorded fire behaviour is **partly the
  sensor and partly real**.
- Under every rule, the NDWS threshold is far worse than persistence, and check-then-re-tune
  brings the model level with persistence.

Note: the notebook in `notebooks/` has one later display fix (the "check fired" column is
averaged as a number). The results above come from the run before it and are not affected.

### Step 16: results per year and example tiles

NDWS split sizes from the data: 14,979 train, 1,877 eval, 1,689 test (18,545 in total).

FireUNet-M trained on NDWS, WSTS random tiles of each year (mean of 3 seeds). Each year is
its own region for the check and the re-tuning.

| Year | Fires | Stay rate | Persistence AP | Persistence F1 | M: NDWS thr | M: check, then re-tune | M: oracle | Check − persistence |
|---|---|---|---|---|---|---|---|---|
| 2018 | 176 | 0.586 | 0.370 | 0.604 | 0.469 | 0.608 | 0.604 | +0.004 [+0.000, +0.007] |
| 2019 | 74 | 0.449 | 0.240 | 0.486 | 0.355 | 0.490 | 0.505 | +0.004 [−0.001, +0.011] |
| 2020 | 201 | 0.581 | 0.365 | 0.599 | 0.490 | 0.587 | 0.586 | −0.012 [−0.018, −0.005] |
| 2021 | 156 | 0.662 | 0.460 | 0.674 | 0.526 | 0.675 | 0.648 | +0.001 [−0.001, +0.002] |
| All years | 607 | 0.611 | 0.399 | 0.628 | 0.495 | 0.625 | 0.613 | −0.003 [−0.006, −0.000] |

What Step 16 shows:

- The main result holds every year: the NDWS threshold loses 0.11–0.15 F1 to persistence,
  and the check fires every year.
- With check-then-re-tune the model ties persistence in 2018, 2019 and 2021. In 2020 it is
  0.012 behind; that is the year where the label-free stay estimate is furthest off
  (0.51 vs a true 0.58).
- 2019 is the hardest year for the model (AP 0.457) and for persistence (F1 0.486).
- Example tiles (Figure 8 in the paper): with the NDWS threshold the model draws a ring of
  new fire around every burning area; re-tuning removes it. The tiles were picked at random
  (seed 0) before looking at any result. The maps are in `results/step16/examples.npz`
  (not in git; download it from the Step 16 Kaggle output).

### Step 17: what do the models look at? (no training)

FireUNet-M (all fixes), 3 seeds, trained on NDWS or on WSTS 2018-2020. Numbers in `results/step17/`.

- **Which inputs matter** (AP drop when one input is scrambled between tiles): today's fire is far ahead
  (0.22-0.24 on NDWS test, 0.62-0.68 on WSTS 2021). Then vegetation (0.025-0.032), elevation and fire
  danger (ERC). Weather on the day adds under 0.006; drought index and population add nothing.
  Both models use the same inputs in almost the same order; only rain matters more on WSTS 2021.
- **Persistence prior**: a = 3.16 / 3.29, b = 0.59 / 0.65, c = -4.03 / -4.11 (NDWS / WSTS model),
  close to the start values. The region difference is stored in the network, not in the prior.
- **Calibration** (NDWS model on WSTS): burning pixels get too low a chance (says 0.45, real 0.66) and
  other pixels too high (says 0.24, real 0.14). After check-then-re-tune: 0.455 vs 0.513 and 0.238 vs
  0.218. About 12,000 of 32 million other pixels stay over-confident (above 0.4 predicted, about 0.28 real).
- **Heat maps** (gradient x input, 3 example tiles): today's fire 41%, elevation 15%, drought index 9%.
  The push sits on and just around today's fire. `attribution-maps.npz` (not in git) is needed for fig11.

### Steps 18-21: four further tests

Numbers in `results/step18/` ... `results/step21/`. F1, mean of 3 seeds:

| | WSTS 2021 | Low elevation | High elevation |
|---|---|---|---|
| Persistence | 0.674 | 0.626 | 0.616 |
| NDWS model, check-then-re-tune (2 groups) | 0.675 | 0.614 | 0.612 |
| Step 18: re-tune by distance (3 groups) | 0.675 | 0.615 | 0.610 |
| Step 19: learn from past days | 0.659 | 0.617 | 0.546 |
| In region, one day | 0.688 | 0.654 | 0.629 |
| Step 21: in region, multi-day | 0.691 | 0.664 | 0.638 |

- **Step 18** (burning / near 2 km / far): almost the same as 2 groups. Two groups are enough.
- **Step 19** (fine-tune the NDWS model month by month on past tiles): AP goes up (0.637 -> 0.675 on
  WSTS 2021) but F1 goes down against the simple re-tune. Too few past tiles to change a network safely.
- **Step 20** ("how sure are we?" maps, conformal, 90% target): coverage 0.90-0.91 at home and 0.87-0.93
  in new regions. 30-47% of burning pixels become "sure fire" (72-74% right); the naive 0.9/0.1 rule
  marks almost none. Picture: `results/step20/confidence-maps.png` (Figure 12).
- **Step 21** (add fire maps of 1 and 2 days ago): AP +0.019 to +0.033, F1 +0.003 to +0.010, beats
  persistence in all 5 cases. WSTS only: NDWS has no past days.

## Paper

The draft is in `paper/`. Build it with any LaTeX tool (we use Tectonic):

```
cd paper
tectonic main.tex
```

Redraw the figures with `python paper/figures/makeFigures.py`. Figure 8 needs
`results/step16/examples.npz`.
