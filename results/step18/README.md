# Step 18 results: re-tuning by distance from the fire

Copied from the Kaggle output of `wildfire-step-18-retune-by-distance` (Version 2, 5 min on GPU T4 x2).
`results-per-seed.csv` stays on Kaggle.

- 3 groups (burning / near 2 km / far) gives almost the same F1 as Step 14's 2 groups (changes of 0.000 to 0.005).
- The gain is small but solid for models trained in WSTS; for NDWS models it is not solid.
- The near-ring calibration error goes down a little (for example 0.013 -> 0.010 for FireUNet-M (NDWS) on WSTS 2021).
- NDWS models after re-tuning are still not above persistence (WSTS 2021: 0.675 vs 0.674).
