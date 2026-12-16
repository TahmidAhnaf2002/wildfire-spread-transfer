# Plan: fixes before submitting to Environmental Modelling & Software

Written after a self-review "as a reviewer". All new runs follow the team rules: Kaggle notebooks
with markdown cells, camelCase, labels 1/0/-1 (-1 masked), no accuracy, persistence always, 3 seeds,
bootstrap over fires. No new training unless a step says so: the Step 10 and Step 13 models are reused.

## Part 1. Must fix

### 1. The check sees the future (Step 23, part A)
- Problem (confirmed in `builders/buildStep14.py` line 107): the region decision uses
  `np.median(stayEst)` over **all** tiles of the test set, so a June tile is decided with help
  from August fire maps.
- Fix: a "running" check. For a tile on day t, use only tiles with day <= t (median of their
  estimates). Before enough history exists (fewer than ~20 past tiles), do not re-tune.
- Report: decisions (expected: still 12/12), F1, and how many days each region needs before the
  check switches on.
- Paper: replace the method text (Section 6.2) and Table "check" numbers.

### 2. Title and claims say "cross-region", but all data are US (DONE: title and wording changed; AFSeq dropped)
- Fix in the paper, no runs: change title to e.g. "...across datasets, sensors, years and
  environments", and say "region" means these four settings in the abstract and introduction.
- Keep the US-only limitation, and name AFSeq as the next step (download failed: Dataverse too slow).

### 3. No comparison with standard label-free fixes (Step 23, part B)
Add these baselines, all on the same models and tiles:
- **EM prior adjustment** (Saerens et al. 2002): estimates the new fire rate from the model's own
  outputs, then re-weights. One global prior.
- **BBSE** (Lipton et al. 2018): prior from the confusion matrix on the source check set.
- **One global shift**: one logit shift for the whole region, matched to the region's fire rate
  from past maps (tests whether our two groups matter).
- **TENT-style test-time adaptation** (Wang et al. 2021): update batch-norm statistics and affine
  weights on the test tiles by entropy minimisation (no labels).
- Expected story: the global methods fix part of the gap; our two-group method fixes more because
  staying and new fire shift in opposite directions.

### 4. Code must be public
- Make `TahmidAhnaf2002/wildfire-spread-transfer` public, add a licence (MIT for code), a short
  README "how to reproduce", and a Zenodo DOI (free) for the version used in the paper.
- Owner action: the user does this on GitHub (not Claude).

## Part 2. Should add (cheap: reuse trained models)

### 5. Borderline cases for the check (Step 23, part C)
- Use the stricter WSTS fire rules (>25%, >50% of the cell burning) as extra target regions, and
  each WSTS year on its own. These sit between NDWS and WSTS behaviour.
- Report for each case: shift size, check decision, F1 never/always/check. Shows the check is
  not just "which dataset did the model come from".

### 6. Sensitivity tests (Step 23, part D)
- kappa (prior strength): 0, 25, 100, 400, 1600 pixels.
- Ring width for the distance re-tune: 1, 2, 4 km.
- Gate limits: already swept (20 pairs); add the running check to the sweep.

### 7. Statistics
- Holm correction over the main bootstrap comparisons (one table in the appendix).
- Say clearly why 3 seeds (free GPU budget) and show the spread over seeds (mean +- sd).

## Part 3. Good to have

### 8. Simple baselines (Step 24)
- Logistic regression and a small gradient-boosted tree on per-pixel inputs (same 14 channels +
  distance to fire). Trained on NDWS, tested on WSTS, with and without check-then-re-tune.
- Environmental Modelling & Software readers expect a non-deep baseline.

### 9. Error analysis (Step 24)
- F1 and area error (km^2) by fire size (small / medium / large burning area today), by days
  since ignition, and growing vs dying fires.
- Gives the "what does this mean for a fire manager" paragraph.

### 10. NDWS label noise and the tile split
- Paper text only: NDWS tiles are split randomly, not by fire, so home NDWS numbers may be
  optimistic; NDWS labels have known MODIS gaps (clouds, missed small fires). Cite and discuss.

### 11. Shorten the paper
- Move FireUNet details, the four follow-up tests and the per-year table to an appendix /
  supplementary file. Target about 25 pages in the Elsevier preprint layout.

### 12. Related work
- Add a paragraph on domain adaptation in remote sensing and spatial transfer of environmental
  ML models (to be checked with a literature search; only verified references).

## Optional (expensive, only if time allows)
- WSTS at native 375 m with multi-day inputs (Step 25): retrain on WSTS only, to show the 1 km
  conversion does not drive the main conclusions.
- Non-US data (AFSeq) if the download becomes possible (Dataverse was ~2 MB/s with stalls).

## Order of work
1. Step 23 notebook (parts A-D): one Kaggle run, no training except TENT (minutes).
2. Paper text fixes: title/claims (2), running check (1), baselines (3), borderline (5),
   sensitivity (6), statistics (7), NDWS split note (10).
3. Step 24 notebook (simple baselines + error analysis), then paper text (8, 9).
4. Shorten and restructure (11), related work (12).
5. User: make repo public + licence + Zenodo DOI (4); fill the CRediT and AI-use statements.
6. Final proofread of the PDF, then arXiv, then submit.
