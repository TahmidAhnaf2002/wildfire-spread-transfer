# Step 21 results: multi-day inputs (fire maps of 1 and 2 days ago)

Copied from the Kaggle output of `wildfire-step-21-multi-day-inputs` (Version 1, GPU T4 x2).
`results-per-seed.csv` and `training-history.csv` stay on Kaggle. 81% of tiles have a fire map from yesterday.

- Adding the two past fire maps raises AP in every case (+0.019 to +0.033), and spread AP the most (e.g. 0.223 -> 0.249 on WSTS 2021).
- F1 goes up by 0.003-0.010; 4 of 5 gains are solid (the high-elevation test with the low-elevation model is not).
- Multi-day models beat persistence solidly in all 5 cases, in-region and moved between elevations.
- NDWS has no past days, so NDWS models cannot use this.
