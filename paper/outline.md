# Paper outline (draft, not in the repo)

All numbers are means of 3 seeds, from Kaggle Steps 9–14. Figures are in `figures/`
(re-make them with `python figures/makeFigures.py`).

---

## Title (decided)

"Evaluating and Improving the Cross-Region Transferability of Deep Neural Networks for
Next-Day Wildfire Spread Prediction"

> Because both datasets are from the US, the text should define "region" clearly. It covers
> a new dataset with its own sensor, a new year, and a new environment (elevation), all
> inside the US. Say this in the introduction and the limitations.

## The one-sentence story

Models trained on one wildfire dataset lose most of their yes/no-map skill on another,
because the **fire behaviour recorded in the labels changes** (how often fire stays, how much
new fire appears). The models still rank pixels well. A simple check-then-re-tune step, using
only the new region's past fire maps, recovers the lost skill without any labels.

## Contributions (for the end of the introduction)

1. **A careful transfer test** of 4 known models and our own model family between NDWS and
   WSTS, with 4 transfer directions (NDWS→WSTS, WSTS→NDWS, new year, new environment).
   Scores: AP, stay AP, spread AP, F1 with honest thresholds, persistence always, 3 seeds,
   and a bootstrap over fires.
2. **A diagnosis.** The failure is a change in fire behaviour (P(label | input)), not mainly
   a change in inputs. The drop grows with the size of that change, and it only goes one way.
3. **A finding about scores.** F1 at a fixed threshold hides real skill. The models beat
   persistence on stay AP (0.75 vs 0.61) and on spread AP (0.17 vs 0.12 for the distance
   baseline) even when they lose on F1.
4. **A label-free fix.** Estimate the new region's stay rate and new-fire rate from its past
   fire maps, check whether they differ from the training rates, and only then re-tune each
   tile's scores. It reaches persistence from NDWS (F1 0.50 → 0.62–0.68). It never hurts a
   model that does not need it: the right choice in all 12 cases.
5. **A small, strong model.** FireUNet-M (1.9 M parameters) matches or beats Res18-UNet
   (14 M) and SegFormer / DeepLabV3+ on transfer.

---

## 1. Introduction (about 1 page)

- Why next-day spread matters: planning crews, evacuation, resources.
- Deep models are trained on one public dataset and used elsewhere. Does this work?
- What we find, in short: big F1 drops, persistence wins, yet AP says the models are better.
  This contradiction is our starting point.
- Our answer in one paragraph: fire behaviour changes, F1 needs a threshold that matches it,
  and we can fix the threshold from past fire maps without labels.
- The contributions list above.
- **Figure 2** (AP vs F1, Stage 1) can go here as the "hook" figure.

## 2. Related work (about 0.75 page)

- **Spread datasets and models.** NDWS (Huot et al.), WildfireSpreadTS (Gerard et al.),
  later NDWS versions. Models are mostly U-Nets / CNN-LSTMs / transformers, scored on the
  same dataset they were trained on.
- **Persistence as a baseline.** Often reported, rarely beaten on F1. Our result explains why.
- **Dataset shift.** Covariate shift vs label shift / prior shift. Classic prior adjustment
  (Saerens et al. 2002), black-box shift estimation (Lipton et al. 2018), test-time
  adaptation (e.g. TENT). Our re-tuning is a spatial, per-tile form of prior adjustment, with
  the priors taken from the region's own past fire maps instead of from model outputs.
- **Threshold choice and calibration under shift.**
- *(Check every citation before writing; I listed these from memory.)*

## 3. Data and setup (about 1 page)

- **NDWS:** 64×64 tiles at 1 km, MODIS fire, 12 inputs plus today's fire. Train / eval / test
  as published.
- **WSTS → 1 km:** our matching pipeline (Step 7). Same channels, area-averaged from 375 m,
  "any VIIRS fire pixel" = fire, population set to 0 (not in WSTS). Random and centred tiles.
  607 fires, 2018–2021.
- **Labels:** 1 / 0 / −1, and −1 is never scored.
- **Say clearly:** our WSTS scores (AP about 0.6) are **not comparable** to the original WSTS
  paper. That paper uses 375 m, several input days and its own fire rule. Ours is a 1 km,
  one-day, NDWS-style version made for a fair transfer test.
- **Cost:** every run fits on a free Kaggle T4 (training takes minutes per model). The reasons:
  1 km cells, one input day, 32×32 crops, data kept on the GPU, small models, and early
  stopping. Worth one line, as a plus for reproducibility.
- **Splits (Step 13):** whole fires only, so no fire is in both train and test. Year split
  (2018–2020 → 2021). Environment split: each fire's mean elevation, cut at the median, then
  70 / 10 / 20.
- **Scores:**
  - AP for ranking.
  - F1, precision, recall and area ratio at a threshold chosen without test labels.
  - Stay AP and spread AP.
  - Persistence and a distance baseline always.
  - 3 seeds, and a bootstrap over fires (1000 draws) for every claimed difference.
  - No accuracy, because almost every pixel is "no fire".
- **Table 1:** dataset summary (tiles, fires, fire rate, stay rate, new fire per burning pixel).

## 4. Stage 1: how known models transfer (about 1 page)

- Models: Res18-UNet, EffB0-UNet++, Res34-DeepLabV3+, MiT-B0 SegFormer.
- **Result:** AP on WSTS is 0.45–0.57, all above persistence (0.40). But F1 at the NDWS
  threshold is 0.44–0.50 vs persistence 0.63. Even the best WSTS threshold (uses labels)
  only reaches 0.59.
- Fire areas drawn 2.3–2.8× too big.
- Bigger is not better: DeepLabV3+ and SegFormer, which output at 1/4 size, are weakest.
- Random-crop training removes the "fire in the middle" shortcut: random tiles score the
  same as centred ones.
- **Figure 2.** **Table 2:** Stage 1 AP / F1 / area ratio.

## 5. Why the models fail (about 1.25 pages) — the core of the paper

- **5.1 Fire behaviour differs (Figure 1).** Stay rate 0.35 (NDWS) vs 0.58–0.66 (WSTS). New
  fire per burning pixel 0.97 vs 0.30–0.36. Tomorrow-to-today area 1.32 vs 0.95. Inside WSTS,
  low vs high elevation is almost the same (0.60 / 0.34).
- **5.2 Inputs differ too, but that is not the main cause.**
  - Inputs: WSTS is drier (pdsi −0.5 std, erc +0.7 std), higher (+0.6 std), and has no
    population data.
  - Training-side fixes for input shift (shift augmentation, plain loss, EMA) move AP by only
    about 0.005.
- **5.3 Two skills hidden by F1 (Figure 3).** Stay AP 0.75 vs 0.61; spread AP 0.17 vs 0.12.
  A pixel helps F1 only if p > F1/2 ≈ 0.31. New-fire pixels almost never reach that, so F1
  rewards copying today's map.
- **5.4 The drop follows the behaviour change and is one-sided (Figure 4).**

  | Direction | Stay-rate change | AP drop | F1 drop |
  |---|---|---|---|
  | NDWS → WSTS | about −0.3 | about 0.06 | 0.14–0.17 |
  | Low ↔ high elevation | about 0 | 0.01–0.03 | ≤ 0.012 |
  | WSTS → NDWS | +0.22 to +0.26 | about 0 | about 0.02 |

  - Explanation: a model that learned "fire stays" still ranks NDWS pixels well. A model
    that learned "fire moves" under-rates staying fire on WSTS.
- **5.5 Persistence is beatable at home.** WSTS-trained models beat persistence on all 3 WSTS
  test sets: +0.014 to +0.028 F1, all solid in the bootstrap. So "persistence wins" is a
  transfer problem, not a limit of deep models.

## 6. Method: check, then re-tune (about 1 page)

- **Figure 7** (diagram).
- **Step A, estimate.** For each test tile, use the region's past day pairs (day d−1 → d,
  d ≤ today) and skip ignition days (nothing burning yet). Pool the burning, stayed and new
  pixel counts, and pull them toward the training rates with a prior of 100 pixels.
- **Step B, check.** At region level (median over tiles), compare with the training rates.
  Re-tune if the stay rate differs by more than 0.10 or new fire by more than 1.5×. We fixed
  these limits before the run.
- **Step C, re-tune.** For each tile, find two logit shifts by bisection: one for burning
  pixels, one for the others. They make the expected number of staying and new pixels match
  the estimates. Then pick the threshold that maximises the **expected** F1 under the
  re-tuned probabilities. This needs no labels.
- **Use re-tuning only for the yes/no map.** Keep the raw scores for ranking, because per-tile
  shifts lower AP (0.60 → 0.56).
- **Our models:**
  - FireUNet S / M / L (0.5 / 1.9 / 7.7 M parameters): 3-level U-Net with full-size output.
  - A persistence prior: logit = net + a·today + b·near-today + c.
  - Random 32×32 crops, wind-aware flips and rotations, shift augmentation, and EMA.
  - Put this in a short sub-section or the appendix. It is not the main contribution.

## 7. Results (about 1.5 pages)

- **7.1 Threshold rules, NDWS → WSTS (Figure 5, Table 3).**
  - NDWS threshold: 0.495
  - Area-matched: 0.600
  - Region re-tuning: **0.620**
  - Best single threshold (uses labels): 0.613
  - True-rate re-tuning (uses labels): 0.627
  - Persistence: 0.628
  - Re-tuning vs persistence: −0.008 [−0.012, −0.004].
  - NDWS-trained models cannot beat persistence here, even with the true rates.
- **7.2 Four transfer directions (Table 4).** The Step 13 main table: AP, stay AP, spread AP
  and F1 for each rule, for every source → target pair.
- **7.3 Check-then-re-tune (Figure 6, Table 5).**
  - The check makes the right choice in all 12 cases.
  - With the check, NDWS-trained models reach persistence (difference within ±0.002), and
    WSTS-trained models keep their lead.
  - The safe range of limits is wide: stay 0.05–0.20.
  - A per-tile check is worse (−0.004 to −0.017), because one tile has too little history.
- **7.4 Model size and fixes (Table 6, ablation).**
  - All fixes vs base: +0.005 AP, +0.010 spread AP.
  - FireUNet-M vs Res18-UNet: +0.021 AP.
  - L vs M: +0.004 AP.
  - These gains are small but solid. Say so plainly.
- **7.5 How good are the label-free estimates?**
  - Estimated vs true: stay 0.55–0.61 vs 0.60–0.66; new 0.36–0.42 vs 0.30–0.35.
  - Close enough to make the right decision, though stay is a little low. The ignition-day
    fix took the new-fire estimate from 0.59 down to 0.36–0.42.

## 8. Discussion and limits (about 0.75 page)

- **Sensor and label definition (Step 15).** MODIS (1 km) vs VIIRS (375 m) fire.
  - A stricter WSTS fire rule closes about half of the stay-rate gap, but none of the growth
    gap (1.32 vs 0.95).
  - So the change is partly in how fire is recorded and partly real.
  - The fix works the same under every rule, because it does not care about the cause.
  - Put the Step 15 table in the paper as a robustness check.
- **Only US data.** Both datasets are US-based (West-heavy). We test across datasets, years
  and environments, not across countries.
- **No population data in WSTS** (set to 0).
- **The fix needs past fire maps** of the new region. True on the first day of a new fire
  season? We shrink toward the training rates, so with little history it falls back safely.
- **Re-tuning is for yes/no maps only.** Use raw scores for ranking and risk maps.
- **Practical message:** before trusting a spread model somewhere new, compare its training
  fire behaviour with the region's recent fire maps. It is cheap and needs no labels.

## 9. Conclusion (about 0.25 page)

## Appendix

- WSTS → 1 km matching details (Step 7), channel table, the full rules.
- Per-year results (2019 is the hardest year).
- Full ablation and training curves (Step 10), random vs centred tiles.
- The gate sweep (20 limit pairs), per-tile vs per-region.
- Bootstrap tables for every claim.
- Reproducibility: Kaggle notebooks, seeds, run times (all steps fit on a free T4).

---

## Figures (made, in `figures/`)

| # | File | What it shows | Section |
|---|---|---|---|
| 1 | fig1-fire-behaviour | Stay rate vs new fire for every data group | 5.1 |
| 2 | fig2-stage1-ap-vs-f1 | Known models: better AP than persistence, worse F1 | 1 / 4 |
| 3 | fig3-stay-and-spread | Stay AP and spread AP vs baselines | 5.3 |
| 4 | fig4-behaviour-change-vs-drop | Drop grows with behaviour change, one-sided | 5.4 |
| 5 | fig5-threshold-rules | F1 of every threshold rule, NDWS → WSTS | 7.1 |
| 6 | fig6-check-then-retune | Never / always / check, 6 cases | 7.3 |
| 7 | fig7-method | Method diagram | 6 |

**Still to make:**
- An example-tile figure: today's fire, true tomorrow, model, and re-tuned map for 3 tiles.
  This needs a small Kaggle run to save the maps.
- An optional reliability plot (predicted vs true chance) before and after re-tuning.

## Tables to build

1. Dataset summary.
2. Stage 1 models.
3. Threshold rules.
4. Four transfer directions.
5. Check-then-re-tune with bootstrap.
6. Ablation and sizes.

---

## Where to submit (my suggestion)

- **A Q1 journal suits this work best:** a careful diagnosis plus a simple, label-free fix.
  Good matches:
  - *Environmental Modelling & Software*
  - *IEEE Transactions on Geoscience and Remote Sensing* / *IEEE JSTARS*
  - *International Journal of Wildland Fire*
  - *Remote Sensing of Environment* (a higher bar)
- **An A\* conference** (NeurIPS, ICML, KDD, AAAI) expects a stronger ML method, or a new
  dataset or benchmark. Realistic routes:
  - The KDD Applied Data Science track.
  - The AAAI AI for Social Impact track.
  - The NeurIPS Datasets & Benchmarks track, if we turn this into a transfer benchmark.
- Check each venue's page limit and deadline before writing. I have not checked them.

## Risks a reviewer will raise (and what we can do)

1. **"Cross-region" with US-only data.**
   - Easy fix: retitle to cross-dataset.
   - Stronger fix: add a non-US test set (Canada or Australia fire maps, at least for the
     behaviour analysis and the check).
2. **Sensor confound (MODIS vs VIIRS).** Inside WSTS (same sensor) the behaviour barely
   changes, so part of the NDWS ↔ WSTS gap may be the sensor.
   - **Step 15 (done):** we rebuilt the WSTS fire maps with stricter rules (more than 25%, or
     more than 50%, of the 1 km cell burning). Rebuilding with the old rule gave back the old
     tiles exactly.

     | Fire rule | Stay rate | New per burning pixel | Tomorrow / today |
     |---|---|---|---|
     | Any VIIRS pixel (used so far) | 0.611 | 0.336 | 0.947 |
     | More than 25% | 0.537 | 0.410 | 0.947 |
     | More than 50% | 0.463 | 0.481 | 0.944 |
     | NDWS (MODIS) | 0.346 | 0.972 | 1.318 |

     - **About half of the stay-rate gap is the fire rule;** about a quarter of the new-fire
       gap is. **None of the growth gap is:** NDWS fires grow (1.32), WSTS fires do not
       (0.95) under every rule. So part of the difference is real.
     - Under every rule, NDWS-trained FireUNet-M loses to persistence at its own threshold
       (−0.115 to −0.135 F1). Check-then-re-tune brings it to persistence (−0.001 to −0.003;
       not solid at 25% and 50%). The check fired in every case.
     - **Wording for the paper:** "the *recorded* fire behaviour differs". Say it comes
       partly from the sensor and fire rule, and partly from the fires themselves.
     - Caveat: a share threshold is only a rough stand-in for MODIS. MODIS detection also
       depends on fire heat, overpass times and clouds.
   - Either answer is useful: the method works for both causes, and the paper becomes more
     honest.
3. **"The fix only reaches persistence."**
   - Answer: it does so without labels.
   - The models' real gain is in ranking (stay and spread AP), which the fix keeps.
   - At home, models do beat persistence.
4. **Small gains from training fixes.** Report them as small, and do not oversell.
5. **Limits of the check chosen by hand.** We fixed them before the run, and the sweep shows
   a wide safe range.
6. **Only FireUNet re-trained on WSTS.** Optional: add Res18-UNet trained on WSTS to the
   Step 13 table.

## Order of work from here

1. Step 15, the sensor check (one Kaggle run). This decides the wording of Section 5.
2. The example-tile figure (small Kaggle run).
3. Write Sections 3–7 first (results), then 1, 2, 8, 9.
4. Add the Steps 1–5 notebooks to the repo, then the final repo clean-up, when you say so.
