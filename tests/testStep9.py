"""Runs the Step 9 notebook on tiny fake data (no pretrained weights, 2 epochs)."""
import json, os, sys, shutil, random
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
for split, n in [("train", 40), ("eval", 12), ("test", 12)]:
    x, y = fakeTiles(n)
    np.save(f"{inp}/step3/clean/{split}-x.npy", x)
    np.save(f"{inp}/step3/clean/{split}-y.npy", y)
for year in [2018, 2019, 2020, 2021]:
    d = f"{inp}/step7/wsts1km/{year}"
    os.makedirs(d)
    for name in ["random", "centered"]:
        x, y = fakeTiles(5)
        np.save(f"{d}/tiles-{name}-x.npy", x)
        np.save(f"{d}/tiles-{name}-y.npy", y)

nb = json.load(open(nbPath, encoding="utf-8"))
scope = {"display": print}
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    code = "".join(cell["source"])
    code = code.replace('inputRoot = "/kaggle/input"', f'inputRoot = r"{inp}"')
    code = code.replace('outDir = "/kaggle/working/stage1"', f'outDir = r"{work}/out"')
    code = code.replace("seeds = [0, 1, 2]", "seeds = [0, 1]")
    code = code.replace("maxEpochs = 50", "maxEpochs = 2")
    code = code.replace("pretrained = True", "pretrained = False")
    code = code.replace("batchSize = 64", "batchSize = 16")
    exec(code, scope)
    if "def makeBatch" in code:
        # wind check: a marker placed downwind must stay in the direction (windSin, windCos) points
        s = scope
        tx = torch.zeros(1, 14, 64, 64)
        tx[0, s["sinChannel"]], tx[0, s["cosChannel"]] = 0.6, 0.8          # east 0.6, north 0.8
        tx[0, 0, 32 - 16, 32 + 12] = 1                                   # 16 px north (up), 12 px east
        s["trainX"], s["trainY"] = tx.half(), torch.zeros(1, 64, 64, dtype=torch.int8)
        s["cropSize"] = 64
        ok = True
        for k in range(40):
            random.seed(k)
            xb, _ = s["makeBatch"]([0])
            r, c = [int(v) for v in torch.nonzero(xb[0, 0])[0]]
            east, north = c - 32, -(r - 32)
            if xb.shape[-1] == 64:
                pass
            sinV, cosV = float(xb[0, s["sinChannel"], 0, 0]), float(xb[0, s["cosChannel"], 0, 0])
            ok &= abs(east / 20 - sinV) < 0.06 and abs(north / 20 - cosV) < 0.06
        print("WIND CHECK (marker stays along the wind after flips/turns):", ok)
        # restore real data
        s["trainX"] = torch.from_numpy(s["ndws"]["train"][0].astype(np.float16)).to(s["device"])
        s["trainY"] = torch.from_numpy(s["ndws"]["train"][1].astype(np.int8)).to(s["device"])
        s["cropSize"] = 32
print("\nruns:", scope["trained"])
