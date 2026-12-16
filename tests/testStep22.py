"""Runs the Step 22 notebook on tiny fake data (2 seeds), with untrained checkpoints and fake AFSeq fires."""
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

def fakeTiles(n, elev=0.0):
    x = rng.standard_normal((n, 14, 64, 64)).astype(np.float16)
    x[:, 0] += elev
    fire = np.zeros((n, 64, 64), bool)
    for i in range(n):
        r, c = rng.integers(10, 50, 2)
        fire[i, r:r + 6, c:c + 6] = True
    x[:, 12] = fire
    y = np.roll(fire, 1, axis=2).astype(np.int8)
    y[:, :2] = -1
    return x, y

os.makedirs(f"{inp}/step3/clean")
stats = {"elevation": [0, 3533, 938, 847], "vs": [0, 9.4, 3.6, 1.27], "tmmn": [0, 300, 281.8, 18.1],
         "tmmx": [0, 317, 297.6, 19.1], "sph": [0, 0.0194, 0.00638, 0.00364], "pr": [-0.1, 24.1, 0.33, 1.6],
         "pdsi": [-6, 6.4, -0.79, 2.41], "NDVI": [-3783, 9258, 5318, 2188], "population": [0, 100, 10, 20],
         "erc": [0, 110, 60, 20]}
json.dump({"channels": channels, "stats": {k: dict(zip(["low", "high", "mean", "std"], v)) for k, v in stats.items()}},
          open(f"{inp}/step3/clean/stats.json", "w"))
for split, n in [("train", 30), ("eval", 12), ("test", 12)]:
    x, y = fakeTiles(n)
    np.save(f"{inp}/step3/clean/{split}-x.npy", x)
    np.save(f"{inp}/step3/clean/{split}-y.npy", y)
for year in [2018, 2019, 2020, 2021]:
    d = f"{inp}/step7/wsts1km/{year}"
    os.makedirs(d)
    fires = [f"fire{f}" for f in range(10)]
    for f in fires:
        dates = [f"{year}-07-{k + 1:02d}" for k in range(5)]
        frac = (rng.random((5, 30, 30)) < 0.05).astype(np.float16)
        frac[0] = 0                                     # an ignition day with nothing burning
        np.savez(f"{d}/{f}.npz", fireFrac=frac, dates=np.array(dates))
    for name in ["random", "centered"]:
        xs, ys, meta = [], [], []
        for k, f in enumerate(fires):
            x, y = fakeTiles(3, elev=2.0 if k % 2 else -2.0)
            xs.append(x); ys.append(y)
            meta += [{"fireId": f, "dateToday": f"{year}-07-{j + 2:02d}", "row0": 0, "col0": 0} for j in range(3)]
        np.save(f"{d}/tiles-{name}-x.npy", np.concatenate(xs))
        np.save(f"{d}/tiles-{name}-y.npy", np.concatenate(ys))
        pd.DataFrame(meta).to_csv(f"{d}/tiles-{name}-meta.csv", index=False)

af = f"{inp}/afseq/afseq1km"
os.makedirs(af)
rawNames = ["elevation", "windSpeed", "windSin", "windCos", "specificHumidity", "precip", "NDVI", "airTempMean"]
afRows = []
for k, (region, country) in enumerate([("South America", "Chile"), ("Southern Europe", "Spain"), ("United States", "United States")] * 4):
    event = f"id_{k:04d}"
    h, w = (40, 70) if k % 2 else (80, 55)
    days = 4
    raw = np.stack([rng.uniform(0, 1000, (days, h, w)), rng.uniform(0, 8, (days, h, w)), np.full((days, h, w), 0.6),
                    np.full((days, h, w), 0.8), rng.uniform(0.002, 0.012, (days, h, w)), np.zeros((days, h, w)),
                    rng.uniform(1000, 8000, (days, h, w)), rng.uniform(280, 305, (days, h, w))], 1)
    raw[:, 1, :3] = np.nan
    frac = np.zeros((days, h, w))
    for t in range(days):
        frac[t, 20:24 + 2 * t, 20:25 + t] = 0.4
    dates = [f"2024-0{k % 3 + 6}-{d + 1:02d}" for d in range(days)]
    if k == 0:
        dates[3] = "2024-06-09"                                  # a gap: no pair across it
    np.savez(f"{af}/{event}.npz", raw=raw.astype(np.float16), fireFrac=frac.astype(np.float16), dates=np.array(dates),
             rawNames=np.array(rawNames))
    afRows.append({"event": event, "region": region, "country": country, "days": days})
afRows.append({"event": "id_9999", "region": "South America", "country": "Chile", "days": 0})
pd.DataFrame(afRows).to_csv(f"{af}/afseq-fires.csv", index=False)

nb = json.load(open(nbPath, encoding="utf-8"))
codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
modelCell = next(c for c in codes if "class FireUNet" in c)
ns = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "np": np,
      "channelNames": channels, "todayChannel": 12}
exec(modelCell.split("shiftIndex =")[0], ns)
ck = f"{inp}/step10/stage2/checkpoints"
os.makedirs(ck)
for run, arch in [("FireUNet-M all fixes", "FireUNet-M"), ("FireUNet-L all fixes", "FireUNet-L")]:
    for s in range(3):
        torch.save(ns["buildModel"](arch).state_dict(), f"{ck}/{run.replace(' ', '-')}-seed{s}-best.pt")

ck13 = f"{inp}/step13out/step13/checkpoints"
os.makedirs(ck13)
for src, arch in [("WSTS 2018-2020", "FireUNet-M"), ("WSTS 2018-2020", "FireUNet-L"),
                  ("WSTS low elevation", "FireUNet-M"), ("WSTS high elevation", "FireUNet-M")]:
    for s in range(3):
        torch.manual_seed(s)
        torch.save(ns["buildModel"](arch).state_dict(), f"{ck13}/{src.replace(' ', '-')}-{arch}-seed{s}-best.pt")

scope = {"display": print}
for code in codes:
    code = code.replace('inputRoot = "/kaggle/input"', f'inputRoot = r"{inp}"')
    code = code.replace('outDir = "/kaggle/working/step22"', f'outDir = r"{work}/out"')
    code = code.replace("seeds = [0, 1, 2]", "seeds = [0, 1]")
    code = code.replace("maxEpochs = 50", "maxEpochs = 2")
    code = code.replace("batchSize = 64", "batchSize = 16")
    code = code.replace("bootstrapRepeats = 1000", "bootstrapRepeats = 30")
    exec(code, scope)

s = scope
res = s["results"]
m = res[res.model != "Persistence"]
print("\nCHECK rows:", len(m) == 3 * len(s["models"]), "| persistence rows:", (res.model == "Persistence").sum() == 3)
print("CHECK gated equals never where no tile is re-tuned:",
      bool(((m["tiles re-tuned"] > 0) | (m["F1 (check, then re-tune)"] - m["F1 (never re-tune)"]).abs().lt(1e-12)).all()))
print("CHECK tiles: pairs with fire today, gap skipped:", len(s["ameta"]) == 11 * 3 + 2, len(s["afPairs"]) == len(s["ameta"]))
print("CHECK labels only 1/0/-1 and padding masked:", set(np.unique(s["ay"])) <= {-1, 0, 1}, (s["ay"] == -1).any())
ti = s["channelNames"].index("tmmn")
print("CHECK temperature missing = 0, filled != 0:", float(np.abs(s["ax"][:, ti]).max()) == 0, float(np.abs(s["axTemp"][:, ti]).max()) > 0)
print("CHECK no NaN in inputs:", not np.isnan(s["ax"].astype(np.float32)).any())
print("CHECK fireToday equals any fire:", bool(((s["ax"][:, 12] > 0.5) <= (s["ay"] != -1)).all()))
print("CHECK bootstrap rows:", len(s["bootstrap"]) == 2 * len(m.groupby(["target", "model"])))
print("CHECK files:", sorted(os.listdir(f"{work}/out")))
