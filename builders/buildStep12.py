"""Builds the Step 12 notebook: adapt the models to a new region using only its past fire maps (no labels)."""
import json
import sys

outFolder = sys.argv[1]


def makeNotebook(cells, path):
    nb = {"cells": [], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    for k, (kind, text) in enumerate(cells):
        lines = text.strip("\n").split("\n")
        cell = {"cell_type": kind, "id": f"cell{k:02d}", "metadata": {},
                "source": [line + "\n" for line in lines[:-1]] + [lines[-1]]}
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        nb["cells"].append(cell)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)


step12 = [
("markdown", r"""
# Wildfire Step 12: adapt to a new region using only its past fire maps

**What Step 11 found:**
- Fires behave differently in the two datasets. In NDWS only **35%** of burning pixels still burn the next day, and **73%** of tomorrow's fire is new. In WSTS **61%** keep burning and only **35%** is new.
- The models really do learn something. On WSTS, stay AP is 0.75 (vs 0.61 for persistence), and spread AP is 0.17 (vs 0.12 for the distance baseline and 0.005 for persistence).
- But the models learned NDWS behaviour: "a burning pixel will probably go out, and lots of new fire will appear". So on WSTS they score burning pixels too low and new pixels too high.
- Adding new pixels to persistence (the hybrid rule) made F1 worse. A pixel only helps F1 if its chance of fire is above about F1 / 2 ≈ 0.31, and new pixels almost never reach that.

**Idea (no labels from the new region):** on any day, the region's *past* fire maps are already known. From them we can measure how fires behave *there*:
- **stay rate:** how often a burning pixel kept burning the next day
- **new per burning pixel:** how much new fire appeared next to each burning pixel

Then we **re-tune each model's scores**, with one shift for burning pixels and one for the other pixels, so the expected stay rate and new fire match the measured values. After that we pick the threshold that gives the best *expected* F1 under the re-tuned scores. No WSTS labels are used. Only fire maps up to and including "today" are used, never tomorrow's.

**Rules compared:** NDWS threshold · area-matched (NDWS r) · area-matched (history r) · **history re-tuning** · re-tuning with the true WSTS rates (reference, uses labels) · oracle threshold (reference) · persistence. Bootstrap over fires.

**Inputs to attach:** `wildfire-step-3-look-at-data`, `wildfire-step-7-match-wsts-to-ndws`, `wildfire-step-10-stage2-our-models`.
Settings: **GPU T4**, **Internet ON** (only to install the model library). Expected time: about 20–40 minutes.
"""),
("markdown", "## 1. Settings"),
("code", r"""
inputRoot = "/kaggle/input"
outDir = "/kaggle/working/step12"
seeds = [0, 1, 2]
years = [2018, 2019, 2020, 2021]
runs = [   # (run name in Step 10, architecture, uses the prior)
    ("FireUNet-M base", "FireUNet-M", False),
    ("FireUNet-M all fixes", "FireUNet-M", True),
    ("FireUNet-L all fixes", "FireUNet-L", True),
    ("Res18-UNet all fixes", "Res18-UNet", True),
]
shrinkPixels = 100        # history estimates are pulled toward the wider estimate until they have this many burning pixels
bootstrapRepeats = 1000
"""),
("code", r"""
import subprocess, sys
try:
    import segmentation_models_pytorch as smp
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch"], check=True)
    import segmentation_models_pytorch as smp

import os, glob, json, time, datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(outDir, exist_ok=True)
start = time.time()
print("Device:", device)
"""),
("markdown", "## 2. Load the data"),
("code", r"""
def findOne(pattern, hint):
    found = sorted(glob.glob(f"{inputRoot}/**/{pattern}", recursive=True))
    assert found, f"Not found: {pattern}. {hint}"
    return found[0]

cleanDir = os.path.dirname(findOne("clean/stats.json", "Attach wildfire-step-3-look-at-data"))
wstsDir = os.path.dirname(os.path.dirname(findOne("wsts1km/2018/tiles-random-x.npy",
                                                  "Attach wildfire-step-7-match-wsts-to-ndws")))
checkpointDir = os.path.dirname(findOne("stage2/checkpoints/FireUNet-M-base-seed0-best.pt",
                                        "Attach wildfire-step-10-stage2-our-models"))
channelNames = json.load(open(f"{cleanDir}/stats.json"))["channels"]
todayChannel = channelNames.index("fireToday")

ndwsEval = {"x": np.load(f"{cleanDir}/eval-x.npy", mmap_mode="r"), "y": np.load(f"{cleanDir}/eval-y.npy")}
ndwsTrainY = np.load(f"{cleanDir}/train-y.npy")
ndwsTrainToday = np.asarray(np.load(f"{cleanDir}/train-x.npy", mmap_mode="r")[:, todayChannel], dtype=np.float32) > 0.5

xs, ys, metas = [], [], []
for year in years:
    xs.append(np.load(f"{wstsDir}/{year}/tiles-random-x.npy", mmap_mode="r"))
    ys.append(np.load(f"{wstsDir}/{year}/tiles-random-y.npy"))
    metas.append(pd.read_csv(f"{wstsDir}/{year}/tiles-random-meta.csv").assign(year=year))
meta = pd.concat(metas, ignore_index=True)
w = {"x": xs, "y": np.concatenate(ys)}
w["keep"] = w["y"] != -1
w["fire"] = (w["y"] == 1) & w["keep"]
w["today"] = np.concatenate([np.asarray(p[:, todayChannel], dtype=np.float32) > 0.5 for p in xs])
for d in [ndwsEval]:
    d["keep"] = d["y"] != -1
    d["fire"] = (d["y"] == 1) & d["keep"]
    d["today"] = np.asarray(d["x"][:, todayChannel], dtype=np.float32) > 0.5
fireIndex = pd.factorize(meta.year.astype(str) + "-" + meta.fireId)[0]
print("WSTS tiles:", len(meta), "| fires:", fireIndex.max() + 1)

keepTrain = ndwsTrainY != -1
todayTrain = ndwsTrainToday & keepTrain
ndwsStay = float(((ndwsTrainY == 1) & todayTrain).sum() / todayTrain.sum())
ndwsNewPer = float(((ndwsTrainY == 1) & ~ndwsTrainToday).sum() / todayTrain.sum())
trueStay = float((w["fire"] & w["today"]).sum() / (w["today"] & w["keep"]).sum())
trueNewPer = float((w["fire"] & ~w["today"]).sum() / (w["today"] & w["keep"]).sum())
print(f"NDWS train: stay {ndwsStay:.3f}, new per burning pixel {ndwsNewPer:.3f}")
print(f"WSTS true (uses labels, reference only): stay {trueStay:.3f}, new per burning pixel {trueNewPer:.3f}")
"""),
("markdown", r"""
## 3. Measure fire behaviour from the past (no labels)
For each tile with "today" = day *t*, we only use day pairs (d−1 → d) with d ≤ t:
- **region history:** all fires of the same year (season) whose day d is on or before day t
- **fire history:** the tile's own fire up to day t, pulled toward the region value while it has fewer than 100 burning pixels

The region value is itself pulled toward the NDWS value while it has few pixels.
"""),
("code", r"""
def consecutive(dates):
    days = [datetime.date.fromisoformat(str(d)) for d in dates]
    return [j for j in range(1, len(days)) if (days[j] - days[j - 1]).days == 1], days

pairRows = []         # one row per (fire, consecutive day pair): counts from fire maps only
for year in years:
    for fireId in meta[meta.year == year].fireId.unique():
        npz = np.load(f"{wstsDir}/{year}/{fireId}.npz")
        burning = npz["fireFrac"].astype(np.float32) > 0
        pairs, days = consecutive(npz["dates"])
        for j in pairs:
            before, after = burning[j - 1], burning[j]
            pairRows.append({"year": year, "fireId": fireId, "date": days[j], "burning": int(before.sum()),
                             "stayed": int((before & after).sum()), "new": int((after & ~before).sum())})
pairsTable = pd.DataFrame(pairRows)
print("day pairs:", len(pairsTable))

def shrink(stayed, new, burning, priorStay, priorNew):
    return (stayed + shrinkPixels * priorStay) / (burning + shrinkPixels), (new + shrinkPixels * priorNew) / (burning + shrinkPixels)

est = []
for i, row in meta.iterrows():
    today = datetime.date.fromisoformat(str(row.dateToday))
    region = pairsTable[(pairsTable.year == row.year) & (pairsTable.date <= today)]
    rStay, rNew = shrink(region.stayed.sum(), region.new.sum(), region.burning.sum(), ndwsStay, ndwsNewPer)
    own = region[region.fireId == row.fireId]
    fStay, fNew = shrink(own.stayed.sum(), own.new.sum(), own.burning.sum(), rStay, rNew)
    est.append({"regionStay": rStay, "regionNew": rNew, "fireStay": fStay, "fireNew": fNew,
                "historyPixels": int(own.burning.sum())})
est = pd.DataFrame(est)
est.to_csv(f"{outDir}/history-estimates.csv", index=False)
print(est.describe().round(3))
print(f"mean fire-history estimate: stay {est.fireStay.mean():.3f} (true {trueStay:.3f}), "
      f"new {est.fireNew.mean():.3f} (true {trueNewPer:.3f})")
"""),
("markdown", "## 4. Models: get the raw scores (logits)"),
("code", r"""
class ConvBlock(nn.Sequential):
    def __init__(self, inC, outC):
        super().__init__(nn.Conv2d(inC, outC, 3, padding=1, bias=False), nn.BatchNorm2d(outC), nn.ReLU(inplace=True),
                         nn.Conv2d(outC, outC, 3, padding=1, bias=False), nn.BatchNorm2d(outC), nn.ReLU(inplace=True))

class FireUNet(nn.Module):
    def __init__(self, inC, width):
        super().__init__()
        w_ = width
        self.enc1, self.enc2, self.enc3 = ConvBlock(inC, w_), ConvBlock(w_, 2 * w_), ConvBlock(2 * w_, 4 * w_)
        self.bottom = ConvBlock(4 * w_, 8 * w_)
        self.up3, self.dec3 = nn.ConvTranspose2d(8 * w_, 4 * w_, 2, 2), ConvBlock(8 * w_, 4 * w_)
        self.up2, self.dec2 = nn.ConvTranspose2d(4 * w_, 2 * w_, 2, 2), ConvBlock(4 * w_, 2 * w_)
        self.up1, self.dec1 = nn.ConvTranspose2d(2 * w_, w_, 2, 2), ConvBlock(2 * w_, w_)
        self.head = nn.Conv2d(w_, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottom(F.max_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([self.up3(b), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)

class WithPrior(nn.Module):
    def __init__(self, net, todayIndex):
        super().__init__()
        self.net, self.todayIndex = net, todayIndex
        self.a, self.b, self.c = nn.Parameter(torch.tensor(3.5)), nn.Parameter(torch.tensor(0.5)), nn.Parameter(torch.tensor(-4.0))

    def forward(self, x):
        today = (x[:, self.todayIndex:self.todayIndex + 1] > 0.5).float()
        near = F.max_pool2d(today, 3, stride=1, padding=1)
        return self.net(x) + self.a * today + self.b * near + self.c

def buildModel(arch, prior):
    c = len(channelNames)
    if arch.startswith("FireUNet-"):
        net = FireUNet(c, {"S": 16, "M": 32, "L": 64}[arch[-1]])
    else:
        net = smp.Unet("resnet18", encoder_weights=None, in_channels=c, classes=1)
    return WithPrior(net, todayChannel) if prior else net

@torch.no_grad()
def logitsOf(model, x, size=128):
    model.eval()
    parts = x if isinstance(x, list) else [x]
    out = []
    for part in parts:
        for i in range(0, len(part), size):
            batch = torch.from_numpy(np.asarray(part[i:i + size], dtype=np.float32)).to(device)
            out.append(model(batch).float().squeeze(1).clamp(-30, 30).cpu().numpy())
    return np.nan_to_num(np.concatenate(out)).astype(np.float16)

logits = {}
for runName, arch, prior in runs:
    logits[runName] = []
    for seed in seeds:
        path = f"{checkpointDir}/{runName.replace(' ', '-').replace('+', 'plus-')}-seed{seed}-best.pt"
        model = buildModel(arch, prior).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        logits[runName].append({"eval": logitsOf(model, ndwsEval["x"]), "wsts": logitsOf(model, w["x"])})
        del model
    print(f"{runName}: done ({time.time() - start:.0f}s)")
"""),
("markdown", r"""
## 5. Re-tune the scores per tile
For each tile we find two shifts with bisection:
- **δ burning:** added to the scores of today's burning pixels, so their average chance = estimated stay rate
- **δ other:** added to all other pixels, so their summed chance = estimated (new per burning pixel) × (burning pixels in the tile)

Then we pick the threshold with the best **expected** F1, worked out from the re-tuned chances themselves (no labels).
"""),
("code", r"""
sigmoid = lambda z: 1 / (1 + np.exp(-z))

def solveShift(z, mask, target):
    # per tile: find delta so that sum of sigmoid(z + delta) over mask = target (bisection, on the GPU)
    lo = torch.full((len(z),), -20.0, device=device)
    hi = torch.full((len(z),), 20.0, device=device)
    for _ in range(40):
        mid = (lo + hi) / 2
        s = (torch.sigmoid(z + mid[:, None, None]) * mask).sum(dim=(1, 2))
        tooHigh = s > target
        hi = torch.where(tooHigh, mid, hi)
        lo = torch.where(tooHigh, lo, mid)
    return (lo + hi) / 2

def retune(z16, stay, newPer):
    burningAll = w["today"] & w["keep"]
    out = np.zeros(z16.shape, np.float32)
    for i0 in range(0, len(z16), 512):
        sl = slice(i0, i0 + 512)
        z = torch.from_numpy(z16[sl].astype(np.float32)).to(device)
        burning = torch.from_numpy(burningAll[sl]).to(device).float()
        other = torch.from_numpy(~w["today"][sl] & w["keep"][sl]).to(device).float()
        nBurning = burning.sum(dim=(1, 2))
        dB = solveShift(z, burning, torch.from_numpy(stay[sl]).to(device).float() * nBurning)
        dO = solveShift(z, other, torch.from_numpy(newPer[sl]).to(device).float() * nBurning)
        isToday = torch.from_numpy(w["today"][sl]).to(device)
        out[sl] = torch.sigmoid(z + torch.where(isToday, dB[:, None, None], dO[:, None, None])).cpu().numpy()
    return out

def expectedF1Threshold(p):
    q = p[w["keep"]].astype(np.float32)
    total = q.sum()
    best, bestT = -1, 0.5
    for t in np.arange(0.05, 0.96, 0.01):
        m = q >= t
        f1 = 2 * q[m].sum() / max(m.sum() + total, 1e-9)
        if f1 > best:
            best, bestT = f1, t
    return float(bestT)
"""),
("markdown", "## 6. Score every rule"),
("code", r"""
thresholdGrid = np.r_[0.01, 0.02, 0.03, 0.04, np.arange(0.05, 0.96, 0.05)]

def tileCounts(pred):
    tp = (pred & w["fire"]).sum(axis=(1, 2)); fp = (pred & w["keep"] & ~w["fire"]).sum(axis=(1, 2))
    fn = (~pred & w["fire"]).sum(axis=(1, 2))
    return np.stack([tp, fp, fn], 1).astype(np.int64)

def scoreCounts(c):
    tp, fp, fn = c.sum(0)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"Precision": p, "Recall": r, "F1": 2 * p * r / max(p + r, 1e-9), "Area ratio": (tp + fp) / max(tp + fn, 1)}

def topThreshold(p, n):
    v = np.sort(p[w["keep"]].astype(np.float32))[::-1]
    return float(v[min(max(int(round(n)), 1), len(v)) - 1])

def bestF1Threshold(p, d):
    def f1(t):
        pred = (p >= t) & d["keep"]
        tp = (pred & d["fire"]).sum(); fp = (pred & ~d["fire"]).sum(); fn = (~pred & d["fire"]).sum()
        return 2 * tp / max(2 * tp + fp + fn, 1)
    return float(max(thresholdGrid, key=f1))

burningPerTile = (w["today"] & w["keep"]).sum(axis=(1, 2))
historyR = est.fireStay.values + est.fireNew.values
counts, rows, apRows = {}, [], []
for runName, perSeed in logits.items():
    for k, z in enumerate(perSeed):
        p = sigmoid(z["wsts"].astype(np.float32))
        pEval = sigmoid(z["eval"].astype(np.float32))
        tuned = {"history re-tuning": retune(z["wsts"], est.fireStay.values, est.fireNew.values),
                 "region re-tuning": retune(z["wsts"], est.regionStay.values, est.regionNew.values),
                 "true-rate re-tuning (uses labels)": retune(z["wsts"], np.full(len(est), trueStay), np.full(len(est), trueNewPer))}
        preds = {"NDWS threshold": p >= bestF1Threshold(pEval, ndwsEval),
                 "area-matched (NDWS r)": p >= topThreshold(p, (ndwsStay + ndwsNewPer) * burningPerTile.sum()),
                 "area-matched (history r)": p >= topThreshold(p, (historyR * burningPerTile).sum()),
                 "oracle threshold (uses labels)": p >= bestF1Threshold(p, w)}
        for name, pt in tuned.items():
            preds[name] = pt >= expectedF1Threshold(pt)
            apRows.append({"method": runName, "seed": k, "scores": name, "AP": float(average_precision_score(
                w["fire"][w["keep"]], pt[w["keep"]]))})
        apRows.append({"method": runName, "seed": k, "scores": "raw", "AP": float(average_precision_score(
            w["fire"][w["keep"]], p[w["keep"]]))})
        for rule, pred in preds.items():
            c = tileCounts(pred & w["keep"])
            counts.setdefault((runName, rule), []).append(c)
            rows.append({"method": runName, "seed": k, "rule": rule, **scoreCounts(c)})
    print(f"{runName}: scored ({time.time() - start:.0f}s)")
c = tileCounts(w["today"] & w["keep"])
counts[("Persistence", "-")] = [c]
rows.append({"method": "Persistence", "seed": 0, "rule": "-", **scoreCounts(c)})

results = pd.DataFrame(rows)
results.to_csv(f"{outDir}/rules-per-seed.csv", index=False)
table = results.groupby(["method", "rule"], sort=False)[["Precision", "Recall", "F1", "Area ratio"]].agg(["mean", "std"]).round(3)
table.to_csv(f"{outDir}/rules.csv")
f1View = results.pivot_table(index="method", columns="rule", values="F1", sort=False).round(3)
f1View.to_csv(f"{outDir}/f1-by-rule.csv")
display(f1View)
apTable = pd.DataFrame(apRows).pivot_table(index="method", columns="scores", values="AP", sort=False).round(3)
apTable.to_csv(f"{outDir}/ap-after-retuning.csv")
display(apTable)
"""),
("markdown", "## 7. Bootstrap over fires (1000 repeats, 95% intervals)"),
("code", r"""
nFires = fireIndex.max() + 1
def perFire(c):
    return np.stack([np.bincount(fireIndex, weights=c[:, j], minlength=nFires) for j in range(3)], 1)
fireCounts = {key: [perFire(c) for c in cs] for key, cs in counts.items()}

def f1(key, weights):
    vals = []
    for c in fireCounts[key]:
        tp, fp, fn = weights @ c
        vals.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(vals))

best = "FireUNet-M all fixes"
comparisons = [
    (f"{best}: history re-tuning vs persistence", (best, "history re-tuning"), ("Persistence", "-")),
    (f"{best}: region re-tuning vs persistence", (best, "region re-tuning"), ("Persistence", "-")),
    (f"{best}: history re-tuning vs area-matched (NDWS r)", (best, "history re-tuning"), (best, "area-matched (NDWS r)")),
    (f"{best}: area-matched history r vs NDWS r", (best, "area-matched (history r)"), (best, "area-matched (NDWS r)")),
    (f"{best}: history re-tuning vs NDWS threshold", (best, "history re-tuning"), (best, "NDWS threshold")),
    ("FireUNet-L all fixes: history re-tuning vs persistence", ("FireUNet-L all fixes", "history re-tuning"), ("Persistence", "-")),
    ("FireUNet-M base: history re-tuning vs persistence", ("FireUNet-M base", "history re-tuning"), ("Persistence", "-")),
    ("Res18-UNet all fixes: history re-tuning vs persistence", ("Res18-UNet all fixes", "history re-tuning"), ("Persistence", "-")),
]
rng = np.random.default_rng(0)
draws = [np.bincount(rng.integers(0, nFires, nFires), minlength=nFires).astype(float) for _ in range(bootstrapRepeats)]
ones = np.ones(nFires)
rows = []
for label, a, b in comparisons:
    point = f1(a, ones) - f1(b, ones)
    diffs = np.array([f1(a, wt) - f1(b, wt) for wt in draws])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    rows.append({"comparison": label, "F1 difference": point, "95% low": lo, "95% high": hi,
                 "solid?": "yes" if (lo > 0 or hi < 0) else "no"})
    print(f"{label}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
bootstrap = pd.DataFrame(rows).round(4)
bootstrap.to_csv(f"{outDir}/bootstrap.csv", index=False)
display(bootstrap)
json.dump({"ndwsStay": ndwsStay, "ndwsNewPer": ndwsNewPer, "trueStay": trueStay, "trueNewPer": trueNewPer,
           "historyStayMean": float(est.fireStay.mean()), "historyNewMean": float(est.fireNew.mean()),
           "minutes": (time.time() - start) / 60}, open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files:", sorted(os.listdir(outDir)))
"""),
]

makeNotebook(step12, f"{outFolder}/wildfire-step-12-adapt-from-past-fires.ipynb")
print("written")
