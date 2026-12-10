"""Runs the Step 16 notebook on small fake data whose tiles really come from the fake fire maps."""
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

scope = {"display": print}
for code in codes:
    code = code.replace('inputRoot = "/kaggle/input"', f'inputRoot = r"{inp}"')
    code = code.replace('outDir = "/kaggle/working/step16"', f'outDir = r"{work}/out"')
    code = code.replace("seeds = [0, 1, 2]", "seeds = [0, 1]")
    code = code.replace("bootstrapRepeats = 1000", "bootstrapRepeats = 30")
    exec(code, scope)

import matplotlib
s = scope
t = s["yearTable"]
print("\nCHECK NDWS sizes:", s["ndwsSizes"])
print("CHECK one row per year and model:", len(t) == 5 * 3)
print("CHECK example file has 12 tiles:", np.load(f"{work}/out/examples.npz")["today"].shape[0] == 12)
print("CHECK all-years persistence F1 matches a direct count:",
      abs(s["results"].query("year == 'all years' and model == 'Persistence'")["F1 (NDWS threshold)"].iloc[0] - s["f1Of"](s["counts"](s["today"], {"keep": s["keep"], "fire": s["fire"]}))) < 1e-9)
print("CHECK files:", sorted(os.listdir(f"{work}/out")))