"""Runs the Step 19 notebook on tiny fake data (2 seeds), with untrained checkpoints."""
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
        mo = "06" if int(f[4:]) % 2 == 0 else "07"      # two months, so July has past tiles
        dates = [f"{year}-{mo}-{k + 1:02d}" for k in range(5)]
        frac = (rng.random((5, 30, 30)) < 0.05).astype(np.float16)
        frac[0] = 0                                     # an ignition day with nothing burning
        np.savez(f"{d}/{f}.npz", fireFrac=frac, dates=np.array(dates))
    for name in ["random", "centered"]:
        xs, ys, meta = [], [], []
        for k, f in enumerate(fires):
            x, y = fakeTiles(3, elev=2.0 if k % 2 else -2.0)
            xs.append(x); ys.append(y)
            meta += [{"fireId": f, "dateToday": f"{year}-{'06' if k % 2 == 0 else '07'}-{j + 2:02d}", "row0": 0, "col0": 0} for j in range(3)]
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
    code = code.replace('outDir = "/kaggle/working/step19"', f'outDir = r"{work}/out"')
    code = code.replace("seeds = [0, 1, 2]", "seeds = [0, 1]")
    code = code.replace("maxEpochs = 50", "maxEpochs = 2")
    code = code.replace("batchSize = 64", "batchSize = 16")
    code = code.replace("bootstrapRepeats = 1000", "bootstrapRepeats = 30")
    code = code.replace("minPastTiles = 40", "minPastTiles = 5").replace("adaptSteps = 200", "adaptSteps = 3")
    exec(code, scope)

s = scope
res = s["results"]
print("\nCHECK methods:", sorted(res.method.unique()))
fine = res[(res.method == "Learn from past days") & (res.target == "WSTS 2021")]["tiles fine-tuned"]
print("CHECK WSTS 2021: some tiles fine-tuned, not all:", bool((fine > 0).all() and (fine < 1).all()))
mo = s["months"]
print("CHECK June never fine-tuned (no past):", not mo[mo.month.str.endswith("-06")]["fine-tuned"].any())
pool = s["poolFor"]("WSTS 2021")
mo0 = np.datetime64("2021-07-01")
past = pool[(s["wmeta"].year.values[pool] == 2021) & (s["labelDay"].values[pool] < mo0)]
print("CHECK no future leak: past label days all before July:", len(past) > 0 and bool((s["labelDay"].values[past] < mo0).all())
      and not (s["wmeta"].dateToday.values[past] >= "2021-07").any())
print("CHECK bootstrap rows:", len(s["bootstrap"]) == 3 * 3)
print("CHECK files:", sorted(os.listdir(f"{work}/out")))