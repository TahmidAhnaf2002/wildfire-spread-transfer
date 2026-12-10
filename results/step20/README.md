# Step 20 results: "how sure are we?" maps (conformal prediction)

Copied from the Kaggle output of `wildfire-step-20-confidence-maps` (Version 2, GPU T4 x2).
`results-per-seed.csv` stays on Kaggle. `confidence-maps.png` is the Kaggle picture.

Target: the true answer is inside the set for at least 90% of pixels (alpha = 0.10), per group.

- Home (NDWS test): coverage 0.90-0.91 in every group, as promised.
- New regions (WSTS), calibrated month by month on past days: coverage 0.87-0.93; burning pixels on WSTS 2021
  and low elevation fall a little short (0.874, 0.871).
- Conformal sets mark 30-47% of burning pixels as "sure fire" in WSTS (72-74% of those are right);
  the naive 0.9 / 0.1 cut marks almost none and leaves every burning pixel "unsure".
- Near and far pixels: almost all become "sure no fire"; near pixels are much less often "unsure" than with the naive cut.
