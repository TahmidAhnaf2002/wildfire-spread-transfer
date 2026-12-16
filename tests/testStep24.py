"""Runs the Step 24 notebook on small fake data whose tiles really come from the fake fire maps (2 seeds)."""
import json, os, sys, shutil
import numpy as np
import pandas as pd
import torch

nbPath, work = sys.argv[1], sys.argv[2]
shutil.rmtree(work, ignore_errors=True)
inp = f"{work}/input"
channels = ["elevation", "vs", "tmmn", "tmmx", "sph", "pr", "pdsi", "NDVI", "population", "erc",
            "windSin", "windCos", "fireToday", "noDataToday"]
rng = np.random.default_rng(0)

def cut(a, r0, c0, fill):
    out = np.full((64, 64), fill, a.dtype)
    H, W = a.shape
    rs, re, cs, ce = max(r0, 0), min(r0 + 64, H), max(c0, 0), min(c0 + 64, W)
    out[rs - r0:re - r0, cs - c0:ce - c0] = a[rs:re, cs:ce]
    return out

os.makedirs(f"{inp}/step3/clean")
json.dump({"channels": channels, "stats": {}}, open(f"{inp}/step3/clean/stats.json", "w"))
for split, n in [("train", 30), ("eval", 12), ("test", 12)]:
    x = rng.standard_normal((n, 14, 64, 64)).astype(np.float16)
    fire = rng.random((n, 64, 64)) < 0.05
    x[:, 12] = fire
    y = (np.roll(fire, 1, axis=2) | (rng.random((n, 64, 64)) < 0.03)).astype(np.int8)
    np.save(f"{inp}/step3/clean/{split}-x.npy", x)
    np.save(f"{inp}/step3/clean/{split}-y.npy", y)

for year in [2018, 2019, 2020, 2021]:
    d = f"{inp}/step7/wsts1km/{year}"
    os.makedirs(d)
    xs, ys, meta = [], [], []
    for f in range(10):
        fid = f"fire{f}"
        frac = rng.choice([0, 0, 0, 0, 0.1, 0.3, 0.6, 0.9], size=(6, 40, 40)).astype(np.float16)
        frac[0] = 0
        dates = [f"{year}-07-{k + 1:02d}" for k in range(6)]
        np.savez(f"{d}/{fid}.npz", fireFrac=frac, dates=np.array(dates))
        for j in range(1, 5):
            r0, c0 = int(rng.integers(-20, 1)), int(rng.integers(-20, 1))
            x = np.zeros((14, 64, 64), np.float16)
            x[:12] = rng.standard_normal((12, 64, 64))
            x[0] += 2.0 if f % 2 else -2.0
            x[12] = cut(frac[j].astype(np.float32) > 0, r0, c0, False)
            y = cut((frac[j + 1].astype(np.float32) > 0).astype(np.int8), r0, c0, -1)
            xs.append(x); ys.append(y)
            meta.append({"fireId": fid, "dateToday": dates[j], "row0": r0, "col0": c0})
    for name in ["random", "centered"]:
        np.save(f"{d}/tiles-{name}-x.npy", np.stack(xs))
        np.save(f"{d}/tiles-{name}-y.npy", np.stack(ys))
        pd.DataFrame(meta).to_csv(f"{d}/tiles-{name}-meta.csv", index=False)

nb = json.load(open(nbPath, encoding="utf-8"))
codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
modelCell = next(c for c in codes if "class FireUNet" in c)
ns = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "np": np, "channelNames": channels, "todayChannel": 12}
exec(modelCell.split("shiftIndex =")[0], ns)
ck = f"{inp}/step10/stage2/checkpoints"
os.makedirs(ck)
for run, arch in [("FireUNet-M all fixes", "FireUNet-M"), ("FireUNet-L all fixes", "FireUNet-L")]:
    for s in range(3):
        torch.manual_seed(s)
        torch.save(ns["buildModel"](arch).state_dict(), f"{ck}/{run.replace(' ', '-')}-seed{s}-best.pt")

ck13 = f"{inp}/step13out/step13/checkpoints"
os.makedirs(ck13)
for src_, arch in [("WSTS 2018-2020", "FireUNet-M"), ("WSTS 2018-2020", "FireUNet-L"),
                   ("WSTS low elevation", "FireUNet-M"), ("WSTS high elevation", "FireUNet-M")]:
    for s_ in range(3):
        torch.manual_seed(s_)
        torch.save(ns["buildModel"](arch).state_dict(), f"{ck13}/{src_.replace(' ', '-')}-{arch}-seed{s_}-best.pt")

scope = {"display": print}
for code in codes:
    code = code.replace('inputRoot = "/kaggle/input"', f'inputRoot = r"{inp}"')
    code = code.replace('outDir = "/kaggle/working/step24"', f'outDir = r"{work}/out"')
    code = code.replace("seeds = [0, 1, 2]", "seeds = [0, 1]")
    code = code.replace("bootstrapRepeats = 1000", "bootstrapRepeats = 30")
    code = code.replace("minHistory = 20 ", "minHistory = 5 ")
    code = code.replace("sweepHistory = [5, 20, 50]", "sweepHistory = [2, 5]")
    exec(code, scope)


s = scope
out = f"{work}/out"
t = pd.read_csv(f"{out}/simple-baselines-per-seed.csv")
print("\nCHECK simple models x seeds:", (t.model == "Logistic regression").sum() == 3 and (t.model == "Gradient-boosted trees").sum() == 3,
      "| FireUNet-M rows:", (t.model == "FireUNet-M").sum() == 2)
m = t[t.model != "Persistence"]
print("CHECK scores in [0, 1]:", bool(m[["NDWS AP", "WSTS AP", "WSTS F1 (own threshold)", "WSTS F1 (check, running)"]].stack().between(0, 1).all()))
f = s["pixelFeatures"](np.asarray(s["ndws"]["test"]["x"][:4]))
t0 = f[..., 12] > 0.5
print("CHECK distance is 0 on fire and >= 1 off fire:", bool((f[..., 14][t0] == 0).all() and (f[..., 14][~t0] >= 1).all()),
      "| 3x3 count includes the pixel:", bool((f[..., 15][t0] >= 1).all()))
e = pd.read_csv(f"{out}/error-analysis.csv")
print("CHECK error groupings:", set(e.grouping) == {"fire size today", "days since start", "trend", "all tiles"})
print("CHECK models in error table:", set(e.model) == {"Persistence", "NDWS model, own threshold", "NDWS model, check then re-tune", "Home model (WSTS 2018-2020)"})
allT = e[e.grouping == "all tiles"]
print("CHECK persistence signed area error = today - tomorrow:", np.isclose(allT[allT.model == "Persistence"]["area error km2 (signed)"].iloc[0],
      (s["todayArea"] - s["trueArea"]).mean(), atol=1e-3))
print("CHECK files:", sorted(os.listdir(out)))
