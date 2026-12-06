# Stage 2 plan

## Problems found in Stage 1 (Steps 8 and 9)

| # | Problem | Evidence | Kind |
|---|---|---|---|
| P1 | Fire areas drawn too big | Area ratio 2.3–2.8 on WSTS, 1.8–2.3 on NDWS | training (pos_weight 3 pushes scores up) |
| P2 | The threshold does not carry over to a new region | F1 0.50 with the NDWS threshold vs 0.59 with the best WSTS threshold | evaluation / method |
| P3 | Small gain over persistence; persistence wins on F1 | Persistence F1 0.63 vs best model 0.50 | model design |
| P4 | Picking the "best epoch" is noisy | Eval AP jumps ±0.02 between epochs | training |
| P5 | Bigger / coarser models transfer worse | DeepLabV3+ and SegFormer (output at 1/4 size) are the weakest | model design |
| P6 | Inputs may look different in the new region | Different satellites and weather sources | data |
| P7 | "Fire in the middle" shortcut | Fixed already by random 32×32 crops (random = centered) | fixed |

No code bugs were found in Stage 1. The checks: wind flips, masked loss, persistence AP formula,
label and fireToday rules in Step 7 (both "any 375 m pixel on fire").

## Fixes

| Fix | Solves | What it is |
|---|---|---|
| F1 Plain loss | P1 | BCE with pos_weight 1, so scores are real chances |
| F2 Persistence prior | P3 | The model's output is added to a learned "today's fire + its neighbours" score. The network only has to learn the change. |
| F3 Area-matched threshold | P2 | In the new region, pick the threshold so that predicted fire area = r × today's fire area. r is learned on NDWS train. Needs no labels from the new region. |
| F4 Shift augmentation | P6 | During training, randomly shift, scale or blank weather and land channels |
| F5 Weight averaging (EMA) | P4 | Keep a smooth average of the weights and score that one |
| F6 Full-size output | P5 | Our models give their answer at full 1 km size, with no 1/4-size head |

## Models (one family, three sizes)

| Name | Width | Size |
|---|---|---|
| FireUNet-S | 16 | about 0.5 M |
| FireUNet-M | 32 | about 1.9 M |
| FireUNet-L | 64 | about 7.8 M |

## Runs (Step 10), 3 seeds each

1. Ablation on FireUNet-M, adding one fix at a time:
   base (Stage 1 recipe) → +F1 → +F2 → +F4 → +F5 (= all fixes)
2. FireUNet-S and FireUNet-L with all fixes
3. Res18-UNet with all fixes, to show the fixes help a known model too

Each run is scored with three thresholds: NDWS threshold, area-matched (F3, no labels) and
oracle (best possible, for reference only). Persistence is always shown.

## Later

- Bootstrap over fires to check that the differences are real.
- Explainability: which inputs the models use.
