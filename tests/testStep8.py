"""Runs the Step 8 notebook's code on small fake inputs."""
import json, os, sys, shutil
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")

nbPath, work = sys.argv[1], sys.argv[2]
shutil.rmtree(work, ignore_errors=True)
inp = f"{work}/input"
channels = ["elevation", "vs", "tmmn", "tmmx", "sph", "pr", "pdsi", "NDVI", "population", "erc",
            "windSin", "windCos", "fireToday", "noDataToday"]
rng = np.random.default_rng(0)

def fakeTiles(n, size=64):
    x = rng.standard_normal((n, 14, size, size)).astype(np.float16)
    fire = np.zeros((n, size, size), bool)
    for i in range(n):
        r, c = rng.integers(10, 50, 2)
        fire[i, r:r + 6, c:c + 6] = True
    x[:, 12] = fire
    y = np.zeros((n, size, size), np.int8)
    for i in range(n):
        y[i] = np.roll(fire[i], 1, axis=1)
    y[:, :2] = -1
    return x, y

os.makedirs(f"{inp}/step3/clean")
json.dump({"channels": channels, "stats": {}}, open(f"{inp}/step3/clean/stats.json", "w"))
for split, n in [("eval", 20), ("test", 24)]:
    x, y = fakeTiles(n)
    np.save(f"{inp}/step3/clean/{split}-x.npy", x)
    np.save(f"{inp}/step3/clean/{split}-y.npy", y)

# checkpoints: build the classes from the notebook and save random weights
nb = json.load(open(nbPath, encoding="utf-8"))
codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
modelCell = next(c for c in codes if "class SmallUNet" in c)
ns = {"torch": torch, "nn": torch.nn, "np": np}
exec(modelCell.split("def loadModel")[0], ns)
ck = f"{inp}/step5/checkpoints"
os.makedirs(ck)
for s in range(3):
    torch.save(ns["SmallUNet"](14, 8).state_dict(), f"{ck}/unet-v1-full-seed{s}-best.pt")
    torch.save(ns["SmallUNet"](14, 8).state_dict(), f"{ck}/unet-v2-seed{s}-best.pt")
torch.save({"model": ns["PixelModel"](14).state_dict(), "optim": {}}, f"{ck}/pixel-v2-best.pt")

# WSTS tiles + per-fire npz with fireFrac
for year in [2018, 2019, 2020, 2021]:
    d = f"{inp}/step7/wsts1km/{year}"
    os.makedirs(d)
    H, W, days = 50, 90, 5                       # smaller than a tile in one direction -> padding
    frac = rng.random((days, H, W)).astype(np.float16) * (rng.random((days, H, W)) < 0.1)
    dates = np.array([f"{year}-07-0{k + 1}" for k in range(days)])
    np.savez(f"{d}/fire_{year}.npz", x=np.zeros((days, 14, H, W), np.float16), fireFrac=frac, dates=dates)
    for name in ["random", "centered"]:
        metas, ys = [], []
        for t in range(1, days):
            r0, c0 = -7, int(rng.integers(0, W - 64))
            yt = np.full((64, 64), -1, np.int8)
            yt[7:7 + H, :] = (frac[t, :, c0:c0 + 64] > 0)
            ys.append(yt)
            metas.append({"fireId": f"fire_{year}", "dateToday": dates[t - 1], "row0": r0, "col0": c0})
        x, _ = fakeTiles(len(ys))
        np.save(f"{d}/tiles-{name}-x.npy", x)
        np.save(f"{d}/tiles-{name}-y.npy", np.stack(ys))
        pd.DataFrame(metas).to_csv(f"{d}/tiles-{name}-meta.csv", index=False)

scope = {"display": print}
for code in codes:
    code = code.replace('inputRoot = "/kaggle/input"', f'inputRoot = r"{inp}"')
    code = code.replace('outDir = "/kaggle/working/step8"', f'outDir = r"{work}/out"')
    code = code.replace("batchSize = 128", "batchSize = 7")
    exec(code, scope)

# extra checks
s = scope
year = 2019
y = s["wsts"][("random", year)][1]
frac = np.load(f"{inp}/step7/wsts1km/{year}/fire_{year}.npz")["fireFrac"].astype(np.float32)
meta = s["wsts"][("random", year)][2]
ys = s["strictY"][(0.5, "random", year)]
i = 2; c0 = meta.col0[i]
expect = np.where((y[i] == 1) & (np.pad(frac[i + 1, :, c0:c0 + 64], ((7, 7), (0, 0)))[:64] < 0.5), -1, y[i])
print("\n--- extra checks ---")
print("strict label matches a hand computation:", bool((expect == ys[i]).all()))
print("strict label only removes fire pixels:", bool(((ys != y) <= (y == 1)).all()))
print("rows per model:", s["results"].groupby("model").size().to_dict())
