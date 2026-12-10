# Step 17 results (copied from the Kaggle output page)

Notebook `wildfire-step-17-what-models-look-at`, version 1, ran in 3378 s on a T4.
FireUNet-M (all fixes), 3 seeds, trained on NDWS (Step 10) or on WSTS 2018-2020 (Step 13).

- `importance-mean.csv`: drop in AP when one input is scrambled between tiles (mean of 3 seeds, 3 repeats each).
- `prior-weights.csv`: the learned a, b, c of the persistence prior (start values 3.5, 0.5, -4.0).
- `reliability.csv`: NDWS-trained model; predicted chance vs real fire rate, mean of 3 seeds. WSTS = all random tiles 2018-2021; the check fired.
- `attribution-share.csv`: share of |gradient x input| per input, NDWS model seed 0, the 3 Step 16 example tiles.