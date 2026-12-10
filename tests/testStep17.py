"""Runs the Step 17 notebook on tiny fake data (2 seeds), with untrained checkpoints."""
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
json.dump({"channels": channels, "stats": {}}, open(f"{inp}/step3/clean/stats.json", "w"))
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
    code = code.replace('outDir = "/kaggle/working/step17"', f'outDir = r"{work}/out"')
    code = code.replace("seeds = [0, 1, 2]", "seeds = [0, 1]")
    code = code.replace("maxEpochs = 50", "maxEpochs = 2")
    code = code.replace("batchSize = 64", "batchSize = 16")
    code = code.replace("bootstrapRepeats = 1000", "bootstrapRepeats = 30")
    code = code.replace("exampleMinBurning = 40", "exampleMinBurning = 10")   # fake fires are only 6x6
    exec(code, scope)

s = scope
imp = s["importance"]
print("\nCHECK importance rows:", len(imp) == 2 * 2 * 2 * len(s["inputGroups"]))
print("CHECK wind direction is one input:", "wind direction" in s["inputGroups"] and len(s["inputGroups"]["wind direction"]) == 2)
print("CHECK scrambling today's fire hurts most (NDWS model, NDWS test):",
      imp[(imp["trained on"] == "NDWS") & (imp["test set"] == "NDWS test")].groupby("input")["AP drop"].mean().idxmax())
print("CHECK prior weights read:", len(s["priorTable"]) == 4)
print("CHECK reliability cases:", sorted(s["rel"].case.unique()))
print("CHECK attribution shares sum to 1:", s["attrShare"].groupby("tile")["share of attribution"].sum().round(6).eq(1).all())
print("CHECK files:", sorted(os.listdir(f"{work}/out")))