"""Runs the Step 10 notebook on tiny fake data (no pretrained weights, 2 epochs, 2 seeds)."""
import json, os, sys, shutil, random
import numpy as np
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
    code = code.replace('outDir = "/kaggle/working/stage2"', f'outDir = r"{work}/out"')
    code = code.replace("seeds = [0, 1, 2]", "seeds = [0, 1]")
    code = code.replace("maxEpochs = 50", "maxEpochs = 2")
    code = code.replace("pretrained = True", "pretrained = False")
    code = code.replace("batchSize = 64", "batchSize = 16")
    exec(code, scope)
    s = scope
    if "def makeBatch" in code:
        # 1) wind check, with shift augmentation on (wind channels must not be touched by it)
        tx = torch.zeros(1, 14, 64, 64)
        tx[0, s["sinChannel"]], tx[0, s["cosChannel"]] = 0.6, 0.8
        tx[0, 12, 32 - 16, 32 + 12] = 1
        s["trainX"], s["trainY"] = tx.half(), torch.zeros(1, 64, 64, dtype=torch.int8)
        s["cropSize"] = 64
        ok = True
        for k in range(40):
            random.seed(k)
            xb, _ = s["makeBatch"]([0], shiftAug=True)
            r, c = [int(v) for v in torch.nonzero(xb[0, 12])[0]]
            east, north = c - 32, -(r - 32)
            sinV, cosV = float(xb[0, s["sinChannel"], 0, 0]), float(xb[0, s["cosChannel"], 0, 0])
            ok &= abs(east / 20 - sinV) < 0.06 and abs(north / 20 - cosV) < 0.06
        print("WIND CHECK with shift aug:", ok)
        # 2) shift aug changes weather channels but never fire / wind channels
        tx = torch.randn(4, 14, 64, 64)
        s["trainX"] = tx.half()
        s["trainY"] = torch.zeros(4, 64, 64, dtype=torch.int8)
        torch.manual_seed(0); random.seed(0)
        plain, _ = s["makeBatch"]([0, 1, 2, 3], shiftAug=False)
        torch.manual_seed(0); random.seed(0)
        shifted, _ = s["makeBatch"]([0, 1, 2, 3], shiftAug=True)
        fixed = [12, 13, 10, 11]
        print("SHIFT AUG leaves fire/wind alone:", bool((plain[:, fixed] == shifted[:, fixed]).all()),
              "| changes weather:", bool((plain[:, 2] != shifted[:, 2]).any()))
        s["trainX"] = torch.from_numpy(s["ndws"]["train"][0].astype(np.float16)).to(s["device"])
        s["trainY"] = torch.from_numpy(s["ndws"]["train"][1].astype(np.int8)).to(s["device"])
        s["cropSize"] = 32
    if "class WithPrior" in code:
        # prior at start: fire today -> 50%, nothing near -> about 2%
        m = s["WithPrior"](lambda x: torch.zeros(x.shape[0], 1, *x.shape[2:]), s["todayChannel"])
        tx = torch.zeros(1, 14, 8, 8); tx[0, 12, 4, 4] = 1
        p = torch.sigmoid(m(tx))[0, 0]
        print(f"PRIOR start: today {p[4, 4]:.2f}, neighbour {p[4, 5]:.3f}, far {p[0, 0]:.3f}")

# area-matched threshold: marks r x today's area pixels
s = scope
probs = np.random.default_rng(1).random((3, 64, 64)).astype(np.float16)
today = np.zeros((3, 64, 64)); today[:, :10, :10] = 1
y = np.zeros((3, 64, 64), np.int8)
thr = s["areaThreshold"](probs, today, y)
print("AREA CHECK: marked", int((probs >= thr).sum()), "target", round(s["areaRatioR"] * 300))
print("\nruns:", len(s["trained"]))
print(open(f"{work}/out/overview.csv").read())
