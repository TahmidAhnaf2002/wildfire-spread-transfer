"""Builds the Step 11 notebook: why the models do not beat persistence on WSTS (uses Step 10 checkpoints)."""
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


step11 = [
("markdown", r"""
# Wildfire Step 11: why don't the models beat persistence on WSTS?

**What Step 10 showed** (WSTS random tiles, all years):
- Every model has a higher AP than persistence (about 0.59 vs 0.40), but **persistence still has the best F1 (0.63)**. Even the best possible threshold only reaches 0.61–0.62.
- The area-matched threshold (no WSTS labels) raised F1 from about 0.50 to 0.60, close to the best possible.
- The training fixes (plain loss, prior, shift augmentation, EMA) hardly changed anything. Differences are about 0.01.

**Questions in this notebook** (no training, only the Step 10 checkpoints):
1. **Fire behaviour:** does a burning pixel keep burning as often in WSTS as in NDWS? How much of tomorrow's fire is *new* fire?
2. **Two skills:** split each model's AP into *"which burning pixels keep burning"* (stay AP) and *"which new pixels catch fire"* (spread AP). We also add a simple **distance baseline**: the closer to today's fire, the higher the score.
3. **Hybrid rule:** keep all of today's fire and add only the model's best *new* pixels. Can this beat persistence?
4. **Are the differences real?** Bootstrap over whole fires (1000 repeats), 95% intervals.

**Inputs to attach:** `wildfire-step-3-look-at-data`, `wildfire-step-7-match-wsts-to-ndws`, `wildfire-step-10-stage2-our-models`.
Settings: **GPU T4**, **Internet ON** (only to install the model library). Expected time: about 30–60 minutes.
"""),
("markdown", "## 1. Settings"),
("code", r"""
inputRoot = "/kaggle/input"
outDir = "/kaggle/working/step11"
seeds = [0, 1, 2]
years = [2018, 2019, 2020, 2021]
runs = [   # (run name in Step 10, architecture, uses the prior)
    ("FireUNet-M base", "FireUNet-M", False),
    ("FireUNet-M all fixes", "FireUNet-M", True),
    ("FireUNet-L all fixes", "FireUNet-L", True),
    ("Res18-UNet all fixes", "Res18-UNet", True),
]
bootstrapRepeats = 1000
histBins = 200
"""),
("code", r"""
import subprocess, sys
try:
    import segmentation_models_pytorch as smp
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch"], check=True)
    import segmentation_models_pytorch as smp

import os, glob, json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import average_precision_score

thresholdGrid = np.r_[0.01, 0.02, 0.03, 0.04, np.arange(0.05, 0.96, 0.05)]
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

data = {}
for split in ["train", "eval", "test"]:
    x = np.load(f"{cleanDir}/{split}-x.npy", mmap_mode="r")
    data[f"NDWS {split}"] = {"x": x, "y": np.load(f"{cleanDir}/{split}-y.npy")}
xs, ys, fireIds = [], [], []
for year in years:
    xs.append(np.load(f"{wstsDir}/{year}/tiles-random-x.npy", mmap_mode="r"))
    ys.append(np.load(f"{wstsDir}/{year}/tiles-random-y.npy"))
    fireIds += [f"{year}-{f}" for f in pd.read_csv(f"{wstsDir}/{year}/tiles-random-meta.csv")["fireId"]]
data["WSTS"] = {"x": xs, "y": np.concatenate(ys), "fireId": np.array(fireIds)}

def todayOf(part):
    x = part["x"]
    parts = x if isinstance(x, list) else [x]
    return np.concatenate([np.asarray(p[:, todayChannel], dtype=np.float32) > 0.5 for p in parts])

for name, part in data.items():
    part["today"] = todayOf(part)
    part["keep"] = part["y"] != -1
    part["fire"] = (part["y"] == 1) & part["keep"]
    print(f"{name}: {len(part['y'])} tiles")
print("WSTS fires:", len(np.unique(data["WSTS"]["fireId"])))
"""),
("markdown", r"""
## 3. Fire behaviour: NDWS vs WSTS
- **stay rate:** of the pixels burning today, how many still burn tomorrow
- **new share:** of tomorrow's fire, how much is on pixels that were *not* burning today
- **new next to fire / far away:** chance that a non-burning pixel catches fire, if it touches today's fire or not
"""),
("code", r"""
def nearFire(today):
    t = torch.from_numpy(today[:, None].astype(np.float32))
    return (F.max_pool2d(t, 3, stride=1, padding=1)[:, 0].numpy() > 0) & ~today

rows = []
for name in ["NDWS train", "NDWS test", "WSTS"]:
    p = data[name]
    t, f, k = p["today"] & p["keep"], p["fire"], p["keep"]
    near = nearFire(p["today"]) & k
    far = k & ~p["today"] & ~near
    rows.append({"data": name, "fire rate tomorrow": f.sum() / k.sum(), "stay rate": (f & t).sum() / t.sum(),
                 "new share": (f & ~p["today"]).sum() / f.sum(), "new next to fire": (f & near).sum() / near.sum(),
                 "new far away": (f & far).sum() / far.sum(), "tomorrow / today area": f.sum() / t.sum()})
dynamics = pd.DataFrame(rows).round(4)
dynamics.to_csv(f"{outDir}/fire-behaviour.csv", index=False)
display(dynamics)
r = float(dynamics.set_index("data").loc["NDWS train", "tomorrow / today area"])
newPerToday = float(((data["NDWS train"]["fire"] & ~data["NDWS train"]["today"]).sum())
                    / (data["NDWS train"]["today"] & data["NDWS train"]["keep"]).sum())
print(f"From NDWS train: r = {r:.3f}, new fire pixels per burning pixel = {newPerToday:.3f}")
"""),
("markdown", "## 4. Models and baselines"),
("code", r"""
class ConvBlock(nn.Sequential):
    def __init__(self, inC, outC):
        super().__init__(nn.Conv2d(inC, outC, 3, padding=1, bias=False), nn.BatchNorm2d(outC), nn.ReLU(inplace=True),
                         nn.Conv2d(outC, outC, 3, padding=1, bias=False), nn.BatchNorm2d(outC), nn.ReLU(inplace=True))

class FireUNet(nn.Module):
    def __init__(self, inC, width):
        super().__init__()
        w = width
        self.enc1, self.enc2, self.enc3 = ConvBlock(inC, w), ConvBlock(w, 2 * w), ConvBlock(2 * w, 4 * w)
        self.bottom = ConvBlock(4 * w, 8 * w)
        self.up3, self.dec3 = nn.ConvTranspose2d(8 * w, 4 * w, 2, 2), ConvBlock(8 * w, 4 * w)
        self.up2, self.dec2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), ConvBlock(4 * w, 2 * w)
        self.up1, self.dec1 = nn.ConvTranspose2d(2 * w, w, 2, 2), ConvBlock(2 * w, w)
        self.head = nn.Conv2d(w, 1, 1)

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
def predict(model, x, size=128):
    model.eval()
    parts = x if isinstance(x, list) else [x]
    out = []
    for part in parts:
        for i in range(0, len(part), size):
            batch = torch.from_numpy(np.asarray(part[i:i + size], dtype=np.float32)).to(device)
            out.append(torch.sigmoid(model(batch).float()).squeeze(1).cpu().numpy())
    return np.nan_to_num(np.concatenate(out)).astype(np.float16)

def distanceScore(today):
    # 1 on today's fire, then 1 / (1 + distance in km) to the nearest burning pixel; 0 if no fire in the tile
    out = np.zeros(today.shape, np.float16)
    for i in range(len(today)):
        if today[i].any():
            out[i] = 1 / (1 + distance_transform_edt(~today[i]))
    return out

splitNames = ["NDWS eval", "NDWS test", "WSTS"]
scores = {}   # method -> list over seeds of {split: probs}
scores["Persistence"] = [{s: data[s]["today"].astype(np.float16) for s in splitNames}]
scores["Distance baseline"] = [{s: distanceScore(data[s]["today"]) for s in splitNames}]
for runName, arch, prior in runs:
    scores[runName] = []
    for seed in seeds:
        path = f"{checkpointDir}/{runName.replace(' ', '-').replace('+', 'plus-')}-seed{seed}-best.pt"
        model = buildModel(arch, prior).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        scores[runName].append({s: predict(model, data[s]["x"]) for s in splitNames})
        del model
    print(f"{runName}: predicted ({time.time() - start:.0f}s)")
"""),
("markdown", r"""
## 5. Two skills: stay AP and spread AP
- **AP all:** the usual AP
- **stay AP:** only pixels burning today. Does the model know which ones keep burning?
- **spread AP:** only pixels *not* burning today. Does the model know where new fire appears? Persistence has no skill here (its AP = the base rate).
"""),
("code", r"""
def ap(probs, mask, fire):
    m = mask.ravel()
    if fire.ravel()[m].sum() == 0:
        return np.nan
    return float(average_precision_score(fire.ravel()[m], probs.ravel()[m].astype(np.float32)))

rows = []
for method, perSeed in scores.items():
    for k, probsBySplit in enumerate(perSeed):
        for s in ["NDWS test", "WSTS"]:
            p, d = probsBySplit[s], data[s]
            rows.append({"method": method, "seed": k, "data": s,
                         "AP all": ap(p, d["keep"], d["fire"]),
                         "stay AP": ap(p, d["keep"] & d["today"], d["fire"]),
                         "spread AP": ap(p, d["keep"] & ~d["today"], d["fire"])})
skills = pd.DataFrame(rows)
skillTable = skills.groupby(["data", "method"], sort=False)[["AP all", "stay AP", "spread AP"]].mean().round(3)
skills.to_csv(f"{outDir}/skills-per-seed.csv", index=False)
skillTable.to_csv(f"{outDir}/skills.csv")
display(skillTable)
"""),
("markdown", r"""
## 6. Decision rules
All rules except the oracle ones use **no WSTS labels**.

| Rule | What it marks as fire |
|---|---|
| NDWS threshold | score ≥ threshold with the best F1 on NDWS eval |
| area-matched | the top r × (today's area) pixels, with r from NDWS train |
| hybrid NDWS | all of today's fire, plus new pixels with score ≥ t (t = best hybrid F1 on NDWS eval) |
| hybrid area | all of today's fire, plus the best (new pixels per burning pixel from NDWS train) × (today's area) new pixels |
| oracle / hybrid oracle | the same with the best threshold on WSTS itself (upper limit only) |
"""),
("code", r"""
def counts(pred, d):
    k = d["keep"]
    tp = (pred & d["fire"]).sum(axis=(1, 2)); fp = (pred & k & ~d["fire"]).sum(axis=(1, 2))
    fn = (~pred & d["fire"]).sum(axis=(1, 2))
    return np.stack([tp, fp, fn], 1).astype(np.int64)            # per tile

def scoreCounts(c):
    tp, fp, fn = c.sum(0) if c.ndim == 2 else c
    p, r_ = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"Precision": p, "Recall": r_, "F1": 2 * p * r_ / max(p + r_, 1e-9), "Area ratio": (tp + fp) / max(tp + fn, 1)}

def plainPred(probs, d, t):
    return (probs >= t) & d["keep"]

def hybridPred(probs, d, t):
    return (d["today"] | (probs >= t)) & d["keep"]

def bestOnGrid(probs, d, makePred):
    return max(thresholdGrid, key=lambda t: scoreCounts(counts(makePred(probs, d, t), d))["F1"])

def topCount(values, n):
    v = np.sort(values.astype(np.float32))[::-1]
    return float(v[min(max(int(round(n)), 1), len(v)) - 1])

def rulePredictions(probsBySplit, onlyPlain=False):
    # returns {rule: {split: prediction}} for NDWS test and WSTS
    ev = data["NDWS eval"]
    tPlain = bestOnGrid(probsBySplit["NDWS eval"], ev, plainPred)
    tHybrid = bestOnGrid(probsBySplit["NDWS eval"], ev, hybridPred)
    out = {}
    for s in ["NDWS test", "WSTS"]:
        p, d = probsBySplit[s], data[s]
        todayArea = int((d["today"] & d["keep"]).sum())
        newMask = d["keep"] & ~d["today"]
        rules = {"NDWS threshold": plainPred(p, d, tPlain),
                 "area-matched": plainPred(p, d, topCount(p[d["keep"]], r * todayArea)),
                 "hybrid NDWS": hybridPred(p, d, tHybrid),
                 "hybrid area": hybridPred(p, d, topCount(p[newMask], newPerToday * todayArea))}
        if onlyPlain:            # persistence is a yes/no map: the other rules are the same or undefined
            rules = {"NDWS threshold": rules["NDWS threshold"]}
        elif s == "WSTS":
            rules["oracle"] = plainPred(p, d, bestOnGrid(p, d, plainPred))
            rules["hybrid oracle"] = hybridPred(p, d, bestOnGrid(p, d, hybridPred))
        for rule, pred in rules.items():
            out.setdefault(rule, {})[s] = pred
    return out

rows, wstsCounts = [], {}     # wstsCounts[(method, rule)] = array (seeds, tiles, 3)
for method, perSeed in scores.items():
    for k, probsBySplit in enumerate(perSeed):
        for rule, bySplit in rulePredictions(probsBySplit, method == "Persistence").items():
            for s, pred in bySplit.items():
                c = counts(pred, data[s])
                rows.append({"method": method, "seed": k, "data": s, "rule": rule, **scoreCounts(c)})
                if s == "WSTS":
                    wstsCounts.setdefault((method, rule), []).append(c)
    print(f"{method}: rules done ({time.time() - start:.0f}s)")
ruleResults = pd.DataFrame(rows)
ruleResults.to_csv(f"{outDir}/rules-per-seed.csv", index=False)
ruleTable = ruleResults.groupby(["data", "rule", "method"], sort=False)[["Precision", "Recall", "F1", "Area ratio"]].mean().round(3)
ruleTable.to_csv(f"{outDir}/rules.csv")
f1View = ruleResults[ruleResults.data == "WSTS"].pivot_table(index="method", columns="rule", values="F1", sort=False).round(3)
f1View.to_csv(f"{outDir}/wsts-f1-by-rule.csv")
display(f1View)
"""),
("markdown", r"""
## 7. Are the differences real? Bootstrap over fires
We draw whole WSTS fires with replacement 1000 times and recompute each comparison. A difference is solid if its 95% interval does not include 0. For models, each repeat averages the 3 seeds.
"""),
("code", r"""
fireIndex = pd.factorize(data["WSTS"]["fireId"])[0]
nFires = fireIndex.max() + 1

def perFire(perTile):                        # (tiles, k) -> (fires, k)
    return np.stack([np.bincount(fireIndex, weights=perTile[:, j], minlength=nFires) for j in range(perTile.shape[1])], 1)

def histPerFire(probs, mask, fire):          # (fires, 2, bins): counts of fire / no-fire pixels per score bin
    b = np.clip((probs.astype(np.float32) * histBins).astype(int), 0, histBins - 1)
    tileOf = np.broadcast_to(fireIndex[:, None, None], probs.shape)
    key = tileOf * histBins + b
    out = np.zeros((nFires, 2, histBins))
    for j, label in enumerate([True, False]):
        m = mask & (fire == label)
        out[:, j] = np.bincount(key[m], minlength=nFires * histBins).reshape(nFires, histBins)
    return out

def apFromHist(h):                           # h: (2, bins)
    pos, neg = h[0][::-1].cumsum(), h[1][::-1].cumsum()
    if pos[-1] == 0:
        return np.nan
    precision, recall = pos / np.maximum(pos + neg, 1), pos / pos[-1]
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))

def f1FromCounts(c):
    tp, fp, fn = c
    return 2 * tp / max(2 * tp + fp + fn, 1)

d = data["WSTS"]
fireCounts = {key: [perFire(c) for c in cs] for key, cs in wstsCounts.items()}
hists = {}
for method, perSeed in scores.items():
    hists[(method, "all")] = [histPerFire(p["WSTS"], d["keep"], d["fire"]) for p in perSeed]
    hists[(method, "spread")] = [histPerFire(p["WSTS"], d["keep"] & ~d["today"], d["fire"]) for p in perSeed]

def metric(kind, key, weights):
    if kind == "F1":
        return np.mean([f1FromCounts(weights @ c) for c in fireCounts[key]])
    return np.mean([apFromHist(np.tensordot(weights, h, axes=1)) for h in hists[key]])

comparisons = [   # (label, kind, key A, key B): difference = A - B
    ("All fixes vs base (FireUNet-M): AP", "AP", ("FireUNet-M all fixes", "all"), ("FireUNet-M base", "all")),
    ("All fixes vs base (FireUNet-M): spread AP", "AP", ("FireUNet-M all fixes", "spread"), ("FireUNet-M base", "spread")),
    ("FireUNet-M all fixes vs distance baseline: spread AP", "AP", ("FireUNet-M all fixes", "spread"), ("Distance baseline", "spread")),
    ("FireUNet-L all fixes vs FireUNet-M all fixes: AP", "AP", ("FireUNet-L all fixes", "all"), ("FireUNet-M all fixes", "all")),
    ("FireUNet-M all fixes vs Res18-UNet all fixes: AP", "AP", ("FireUNet-M all fixes", "all"), ("Res18-UNet all fixes", "all")),
    ("Area-matched vs NDWS threshold (FireUNet-M all fixes): F1", "F1", ("FireUNet-M all fixes", "area-matched"), ("FireUNet-M all fixes", "NDWS threshold")),
    ("FireUNet-M all fixes, area-matched vs persistence: F1", "F1", ("FireUNet-M all fixes", "area-matched"), ("Persistence", "NDWS threshold")),
    ("FireUNet-M all fixes, hybrid NDWS vs persistence: F1", "F1", ("FireUNet-M all fixes", "hybrid NDWS"), ("Persistence", "NDWS threshold")),
    ("FireUNet-M all fixes, hybrid area vs persistence: F1", "F1", ("FireUNet-M all fixes", "hybrid area"), ("Persistence", "NDWS threshold")),
    ("Distance baseline, hybrid NDWS vs persistence: F1", "F1", ("Distance baseline", "hybrid NDWS"), ("Persistence", "NDWS threshold")),
]
rng = np.random.default_rng(0)
draws = [np.bincount(rng.integers(0, nFires, nFires), minlength=nFires).astype(float) for _ in range(bootstrapRepeats)]
ones = np.ones(nFires)
rows = []
for label, kind, a, b in comparisons:
    point = metric(kind, a, ones) - metric(kind, b, ones)
    diffs = np.array([metric(kind, a, w) - metric(kind, b, w) for w in draws])
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    rows.append({"comparison": label, "difference": point, "95% low": lo, "95% high": hi,
                 "share of repeats <= 0": float(np.mean(diffs <= 0)),
                 "solid?": "yes" if (lo > 0 or hi < 0) else "no"})
    print(f"{label}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
bootstrap = pd.DataFrame(rows).round(4)
bootstrap.to_csv(f"{outDir}/bootstrap.csv", index=False)
display(bootstrap)
json.dump({"fires": int(nFires), "r": r, "newPerToday": newPerToday, "minutes": (time.time() - start) / 60},
          open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files:", sorted(os.listdir(outDir)))
"""),
]

makeNotebook(step11, f"{outFolder}/wildfire-step-11-why-persistence-wins.ipynb")
print("written")
