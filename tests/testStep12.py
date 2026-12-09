"""Runs the Step 12 notebook on tiny fake data with random-weight checkpoints and fake per-fire histories."""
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

def fakeTiles(n):
    x = rng.standard_normal((n, 14, 64, 64)).astype(np.float16)
    fire = np.zeros((n, 64, 64), bool)
    for i in range(n):
        r, c = rng.integers(10, 50, 2)
        fire[i, r:r + 6, c:c + 6] = True
    x[:, 12] = fire
    y = np.roll(fire, 1, axis=2).astype(np.int8)
    y[:, :2] = -1
    return x, y

os.makedirs(f"{inp}/step3/clean")
json.dump({"channels": channels, "stats": {}}, open(f"{inp}/step3/clean/stats.json", "w"))
for split, n in [("train", 30), ("eval", 12), ("test", 12)]:
    x, y = fakeTiles(n)
    np.save(f"{inp}/step3/clean/{split}-x.npy", x)
    np.save(f"{inp}/step3/clean/{split}-y.npy", y)
for year in [2018, 2019, 2020, 2021]:
    d = f"{inp}/step7/wsts1km/{year}"
    os.makedirs(d)
    x, y = fakeTiles(6)
    np.save(f"{d}/tiles-random-x.npy", x)
    np.save(f"{d}/tiles-random-y.npy", y)
    metas = []
    for f in range(2):
        dates = [f"{year}-07-{k + 1:02d}" for k in range(5)]
        frac = (rng.random((5, 30, 30)) < 0.05).astype(np.float16)
        np.savez(f"{d}/fire{f}.npz", fireFrac=frac, dates=np.array(dates))
        metas += [{"fireId": f"fire{f}", "dateToday": dates[k], "row0": 0, "col0": 0} for k in range(3)]
    pd.DataFrame(metas).to_csv(f"{d}/tiles-random-meta.csv", index=False)

nb = json.load(open(nbPath, encoding="utf-8"))
codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
modelCell = next(c for c in codes if "class FireUNet" in c)
import segmentation_models_pytorch as smp
ns = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "np": np, "smp": smp,
      "channelNames": channels, "todayChannel": 12}
exec(modelCell.split("@torch.no_grad()")[0], ns)
ck = f"{inp}/step10/stage2/checkpoints"
os.makedirs(ck)
for run, arch, prior in [("FireUNet-M base", "FireUNet-M", False), ("FireUNet-M all fixes", "FireUNet-M", True),
                         ("FireUNet-L all fixes", "FireUNet-L", True), ("Res18-UNet all fixes", "Res18-UNet", True)]:
    for s in range(3):
        torch.save(ns["buildModel"](arch, prior).state_dict(), f"{ck}/{run.replace(' ', '-')}-seed{s}-best.pt")

scope = {"display": print}
for code in codes:
    code = code.replace('inputRoot = "/kaggle/input"', f'inputRoot = r"{inp}"')
    code = code.replace('outDir = "/kaggle/working/step12"', f'outDir = r"{work}/out"')
    code = code.replace("bootstrapRepeats = 1000", "bootstrapRepeats = 50")
    exec(code, scope)

# checks
s = scope
w = s["w"]
z = s["logits"]["FireUNet-M all fixes"][0]["wsts"]
stay = np.full(len(z), 0.6); newPer = np.full(len(z), 0.3)
p = s["retune"](z, stay, newPer)
burning = w["today"] & w["keep"]; other = ~w["today"] & w["keep"]
nb_ = burning.sum(axis=(1, 2))
print("\nCHECK re-tuned stay rate per tile ~0.6:", np.round((p * burning).sum(axis=(1, 2)) / nb_, 3)[:5])
print("CHECK re-tuned new per burning ~0.3:", np.round((p * other).sum(axis=(1, 2)) / nb_, 3)[:5])
row = s["meta"].iloc[2]
pt = s["pairsTable"]
past = pt[(pt.year == row.year) & (pt.fireId == row.fireId) & (pt.date <= pd.Timestamp(row.dateToday).date())]
print("CHECK history uses only days up to today:", past.date.max(), "<=", row.dateToday)
