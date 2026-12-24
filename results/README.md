# Result files

One folder per notebook step, copied from the Kaggle outputs. Trained weights are not included.

- `results-per-seed.csv` (and other `*-per-seed.csv`): one row per model, test set and random seed. The tables in the
  paper are means over the three seeds.
- `main-table.csv`: the means.
- `bootstrap*.csv`: differences with 95% intervals from resampling whole fires.
- `*-raw.csv`: the file as Kaggle wrote it, where the file without `-raw` is a shorter or averaged version.

| Paper (PLOS ONE version) | Files |
|---|---|
| Table 1, all models from NDWS to WSTS | `step9/`, `step10/`, `step24/simple-baselines*.csv` |
| Fire behaviour, Fig 2 | `step13/`, `step15/`, `step16/behaviour-by-year.csv`, `step23/fire-behaviour.csv` |
| Loss against change in stay rate, Fig 3 | `step13/results-per-seed.csv` |
| Calibration, Fig 4 | `step17/reliability*.csv` |
| F1 on the three test sets | `step23/main-table.csv`, `main-table-sd.csv`, `results-per-seed.csv` |
| Tests against other corrections | `step23/bootstrap-holm.csv` |
| Sensitivity and stricter fire labels | `step23/kappa-sweep.csv`, `gate-sweep*.csv`, `borderline*.csv` |
| Errors by kind of fire | `step24/error-analysis.csv` |
| Follow-up tests | `step18/` to `step21/` |
