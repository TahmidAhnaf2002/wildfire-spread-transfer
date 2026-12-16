# Step 23: checking the check

Kaggle notebooks `wildfire-step-23-checking-the-check` (version 1) and `wildfire-step-23-checking-the-check-v2`
(version 1, same code with the Holm p-value fix: z test with the bootstrap standard error instead of counting
draws, which cannot go below about 0.002 with 1000 draws). Both give the same main table. GPU T4 x2, 0.28 h.
Rebuild agreement of the WSTS tiles: 1.000 (labels and today's fire).

`main-table.csv` is copied from the Kaggle output (mean of 3 seeds; seed sd of the running check at most 0.002).
The other files (per-seed results, kappa and gate sweeps, borderline cases, Holm table) stay in the Kaggle output;
the numbers used in the paper are in paper-ems/sections/07-results.tex (tables tab:gate, tab:baselines, tab:holm,
tab:years and section sec:sensitivity).

Holm summary (132 comparisons, running check against ...; better / worse after Holm, NDWS cases | WSTS cases):
- never re-tune: 6/0 | 0/2 (the 2018-2020 models on 2021, -0.006 / -0.007)
- always re-tune (running): 0/0 | 6/0
- check, whole test set: 0/0 | 0/2
- persistence: 0/0 | 4/0
- one shift, EM, BBSE: 6/0 | 1/0 each
- TENT (4 settings): 24/0 | 11/0
