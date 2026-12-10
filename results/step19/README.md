# Step 19 results: learn from the new region's past days

Copied from the Kaggle output of `wildfire-step-19-learn-from-past-days` (Version 3, GPU T4 x2).
`months.csv` and `results-per-seed.csv` stay on Kaggle.

- Fine-tuning the NDWS model month by month on the region's past tiles raises AP on WSTS 2021 (0.637 -> 0.675),
  mostly on pixels that are already burning (stay AP 0.757 -> 0.798). Spread AP does not improve.
- F1 is **lower** than the simple check-then-re-tune of Step 14 on WSTS 2021 (0.659 vs 0.675) and on high elevation
  (0.546 vs 0.612); on low elevation they tie (0.617 vs 0.614, not solid).
- It never beats persistence solidly and stays below the model trained in the region.
- Early months have too few past tiles (fewer than 40), so they fall back to check-then-re-tune.
