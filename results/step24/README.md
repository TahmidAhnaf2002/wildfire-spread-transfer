# Step 24: simple baselines and an error analysis

Kaggle notebook `wildfire-step-24-simple-baselines-and-errors`, version 1 (GPU T4 x2, 0.64 h).
Copied from the Kaggle output by hand; the F1 sd column of error-analysis.csv is left out (all at most 0.024).

- `simple-baselines.csv`: logistic regression and gradient-boosted trees on single pixels, trained on NDWS
  (3 pixel-sample seeds), against persistence and FireUNet-M. The check is the running check of Step 23.
- `error-analysis.csv`: WSTS 2021 test tiles split by fire size (today's area, cuts at 19 and 72 km2),
  days since the fire's first mapped day, and growing / same / dying (uses labels). Area error is
  predicted minus true tomorrow area, km2 per tile.
