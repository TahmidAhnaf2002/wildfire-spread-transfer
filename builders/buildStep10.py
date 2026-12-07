"""Builds the Step 10 notebook (Stage 2: our own models plus the fixes for the Stage 1 problems)."""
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


step10 = [
("markdown", r"""
# Wildfire Step 10: Stage 2 — our own models, with fixes for the Stage 1 problems

**Stage 1 (Step 9) found these problems** when models trained on NDWS were tested on WildfireSpreadTS (WSTS):

| # | Problem | Fix in this notebook |
|---|---|---|
| P1 | Fire areas drawn 2.3–2.8× too big | **F1 plain loss:** BCE with pos_weight 1, so scores are real chances |
| P2 | The NDWS threshold does not carry over (F1 0.50 vs 0.59 with the best WSTS threshold) | **F3 area-matched threshold:** in the new region, pick the threshold so predicted fire area = r × today's fire area (r learned on NDWS train). Needs **no** WSTS labels. |
| P3 | Persistence still has the best F1 (0.63) | **F2 persistence prior:** the output is added to a learned "today's fire + neighbours" score, so the network only learns the change |
| P4 | "Best epoch" pick is noisy (eval AP jumps ±0.02) | **F5 weight averaging (EMA)** |
| P5 | Models with a 1/4-size output head transfer worst | **F6:** our models answer at full 1 km size |
| P6 | Inputs may look different in a new region | **F4 shift augmentation:** random shift / scale / blanking of weather and land channels while training |

**Runs (3 seeds each):**
1. Ablation on **FireUNet-M**, adding one fix at a time: base (= Stage 1 recipe) → +plain loss → +prior → +shift aug → +EMA (= all fixes)
2. **FireUNet-S** and **FireUNet-L** with all fixes
3. **Res18-UNet** (best Stage 1 model) with all fixes — do the fixes help a known model too?

**Scoring:** NDWS test and WSTS (random / centered tiles, per year). Three thresholds: NDWS threshold, area-matched (no labels), oracle (best possible, reference only). Persistence always shown. AP + Precision / Recall / F1 / area ratio, mean ± std over seeds.

**Inputs to attach:** `wildfire-step-3-look-at-data`, `wildfire-step-7-match-wsts-to-ndws`.
Settings: **GPU T4**, **Internet ON** (library + ImageNet weights for Res18). Save & Run All (Commit). Expected time: about 2–3 hours.
"""),
("markdown", "## 1. Settings"),
("code", r"""
inputRoot = "/kaggle/input"
outDir = "/kaggle/working/stage2"
seeds = [0, 1, 2]
years = [2018, 2019, 2020, 2021]
tileSetNames = ["random", "centered"]
cropSize = 32
batchSize = 64
maxEpochs = 50
patience = 8
learningRate = 1e-3
emaDecay = 0.998
pretrained = True
maxHours = 10.5            # stop starting new training runs after this

base = {"posWeight": 3.0, "prior": False, "shiftAug": False, "ema": False}
allFixes = {"posWeight": 1.0, "prior": True, "shiftAug": True, "ema": True}
configs = [   # (run name, architecture, settings)
    ("FireUNet-M base", "FireUNet-M", base),
    ("FireUNet-M +plainLoss", "FireUNet-M", {**base, "posWeight": 1.0}),
    ("FireUNet-M +prior", "FireUNet-M", {**base, "posWeight": 1.0, "prior": True}),
    ("FireUNet-M +shiftAug", "FireUNet-M", {**base, "posWeight": 1.0, "prior": True, "shiftAug": True}),
    ("FireUNet-M all fixes", "FireUNet-M", allFixes),
    ("FireUNet-S all fixes", "FireUNet-S", allFixes),
    ("FireUNet-L all fixes", "FireUNet-L", allFixes),
    ("Res18-UNet all fixes", "Res18-UNet", allFixes),
]
"""),
("code", r"""
import subprocess, sys
try:
    import segmentation_models_pytorch as smp
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch"], check=True)
    import segmentation_models_pytorch as smp

import os, glob, json, time, random, copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(f"{outDir}/checkpoints", exist_ok=True)
notebookStart = time.time()
thresholds = np.arange(0.05, 0.96, 0.05)
print("Device:", device, "| smp", smp.__version__)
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
channelNames = json.load(open(f"{cleanDir}/stats.json"))["channels"]
todayChannel = channelNames.index("fireToday")
sinChannel, cosChannel = channelNames.index("windSin"), channelNames.index("windCos")
fixedChannels = {"fireToday", "noDataToday", "windSin", "windCos"}
shiftChannels = [i for i, c in enumerate(channelNames) if c not in fixedChannels]

ndws = {split: (np.load(f"{cleanDir}/{split}-x.npy"), np.load(f"{cleanDir}/{split}-y.npy"))
        for split in ["train", "eval", "test"]}
for split, (x, y) in ndws.items():
    print(f"NDWS {split}: {x.shape}, fire rate {100 * (y == 1).sum() / (y != -1).sum():.2f}%")

wsts = {}
for name in tileSetNames:
    for year in years:
        wsts[(name, year)] = (np.load(f"{wstsDir}/{year}/tiles-{name}-x.npy", mmap_mode="r"),
                              np.load(f"{wstsDir}/{year}/tiles-{name}-y.npy"))
    print("WSTS", name, {year: len(wsts[(name, year)][1]) for year in years})

trainX = torch.from_numpy(ndws["train"][0].astype(np.float16)).to(device)
trainY = torch.from_numpy(ndws["train"][1].astype(np.int8)).to(device)
"""),
("markdown", r"""
## 3. How different are the inputs in the new region? (P6)
Each NDWS channel is scaled to mean 0, std 1 on NDWS train. If WSTS were the same, its mean would be near 0 and its std near 1.
"""),
("code", r"""
rows = []
for k, c in enumerate(channelNames):
    ndwsPart = ndws["train"][0][:, k].astype(np.float32)
    wstsPart = np.concatenate([np.asarray(wsts[("random", yr)][0][:2000, k], dtype=np.float32).ravel()
                               for yr in years])
    rows.append({"channel": c, "NDWS mean": ndwsPart.mean(), "NDWS std": ndwsPart.std(),
                 "WSTS mean": wstsPart.mean(), "WSTS std": wstsPart.std()})
featureShift = pd.DataFrame(rows).round(3)
featureShift["mean shift (in NDWS std)"] = ((featureShift["WSTS mean"] - featureShift["NDWS mean"])
                                           / featureShift["NDWS std"].clip(lower=1e-6)).round(2)
featureShift.to_csv(f"{outDir}/feature-shift.csv", index=False)
display(featureShift)
"""),
("markdown", r"""
## 4. Area ratio r for the area-matched threshold (F3)
r = fire pixels tomorrow ÷ fire pixels today, measured on **NDWS train only**. In a new region we pick the threshold so the model marks r × (today's fire area) pixels. No labels from the new region are used.
"""),
("code", r"""
def todayAndKeep(x, y):
    keep = y != -1
    return (np.asarray(x[:, todayChannel], dtype=np.float32) > 0.5) & keep, keep

t, keep = todayAndKeep(ndws["train"][0], ndws["train"][1])
areaRatioR = float((ndws["train"][1] == 1).sum() / max(int(t.sum()), 1))
print(f"r from NDWS train = {areaRatioR:.3f}")
for name in tileSetNames:
    xs = [wsts[(name, yr)][0] for yr in years]
    ys = [wsts[(name, yr)][1] for yr in years]
    todaySum = sum(int(todayAndKeep(x, y)[0].sum()) for x, y in zip(xs, ys))
    print(f"(for reference only, uses labels) r on WSTS {name} = {sum(int((y == 1).sum()) for y in ys) / todaySum:.3f}")
"""),
("markdown", r"""
## 5. Models
**FireUNet** (ours): a plain U-Net with 3 down steps and a full-size output (F6). Width 16 / 32 / 64 gives the S / M / L sizes.

**Persistence prior (F2):** final score = network output + a·(fire today) + b·(fire next to a fire pixel today) + c. a, b, c are learned. At the start, "fire today" gives a 50% chance and "no fire nearby" gives about 2%. So the network starts as "same as today" and learns only the change.
"""),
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
        self.a = nn.Parameter(torch.tensor(3.5))     # fire today
        self.b = nn.Parameter(torch.tensor(0.5))     # fire next to a fire pixel today
        self.c = nn.Parameter(torch.tensor(-4.0))    # everywhere

    def forward(self, x):
        today = (x[:, self.todayIndex:self.todayIndex + 1] > 0.5).float()
        near = F.max_pool2d(today, 3, stride=1, padding=1)
        return self.net(x) + self.a * today + self.b * near + self.c

def buildModel(arch, settings):
    c = len(channelNames)
    if arch.startswith("FireUNet-"):
        net = FireUNet(c, {"S": 16, "M": 32, "L": 64}[arch[-1]])
    elif arch == "Res18-UNet":
        net = smp.Unet("resnet18", encoder_weights="imagenet" if pretrained else None, in_channels=c, classes=1)
    else:
        raise ValueError(arch)
    return WithPrior(net, todayChannel) if settings["prior"] else net

def countParams(model):
    return sum(p.numel() for p in model.parameters())

for arch in ["FireUNet-S", "FireUNet-M", "FireUNet-L", "Res18-UNet"]:
    print(f"{arch:12s} {countParams(buildModel(arch, base)) / 1e6:.2f} M parameters")
"""),
("markdown", r"""
## 6. Training
Same as Stage 1: random 32 × 32 crop, flips / 90° turns with the wind channels fixed to match, AdamW, early stop on NDWS eval AP.

**Shift augmentation (F4)**, for weather and land channels only (not fire, not wind): each sample gets a random offset (std 0.2) and scale (0.9–1.1) per channel, and each channel is blanked to its mean (0) with a 10% chance.

**EMA (F5):** a smooth running average of the weights is kept. It is the one that is scored and saved.
"""),
("code", r"""
shiftIndex = torch.tensor(shiftChannels, device=device)

def makeBatch(index, shiftAug=False):
    n = len(index)
    r0 = torch.randint(0, trainX.shape[2] - cropSize + 1, (n,))
    c0 = torch.randint(0, trainX.shape[3] - cropSize + 1, (n,))
    xb = torch.stack([trainX[i, :, r:r + cropSize, c:c + cropSize] for i, r, c in zip(index, r0, c0)]).float()
    yb = torch.stack([trainY[i, r:r + cropSize, c:c + cropSize] for i, r, c in zip(index, r0, c0)])
    if random.random() < 0.5:                                   # left-right flip
        xb, yb = xb.flip(3), yb.flip(2)
        xb[:, sinChannel] *= -1
    if random.random() < 0.5:                                   # up-down flip
        xb, yb = xb.flip(2), yb.flip(1)
        xb[:, cosChannel] *= -1
    for _ in range(random.randint(0, 3)):                       # 90 degree turns
        xb, yb = torch.rot90(xb, 1, (2, 3)), torch.rot90(yb, 1, (1, 2))
        s, c = xb[:, sinChannel].clone(), xb[:, cosChannel].clone()
        xb[:, sinChannel], xb[:, cosChannel] = -c, s
    if shiftAug:
        k = len(shiftChannels)
        part = xb[:, shiftIndex]
        scale = torch.empty(n, k, 1, 1, device=xb.device).uniform_(0.9, 1.1)
        offset = 0.2 * torch.randn(n, k, 1, 1, device=xb.device)
        blank = torch.rand(n, k, 1, 1, device=xb.device) < 0.1
        xb[:, shiftIndex] = torch.where(blank, torch.zeros_like(part), part * scale + offset)
    return xb, yb

def maskedLoss(logits, y, posWeight):
    keep = y != -1
    return F.binary_cross_entropy_with_logits(logits[keep], (y[keep] == 1).float(),
                                              pos_weight=torch.tensor(posWeight, device=logits.device))

@torch.no_grad()
def predictArray(model, x, size=128):
    # full float32 here (no float16): version 1 crashed when float16 scores overflowed to NaN
    model.eval()
    out = []
    for i in range(0, len(x), size):
        batch = torch.from_numpy(np.asarray(x[i:i + size], dtype=np.float32)).to(device)
        probs = torch.sigmoid(model(batch).float()).squeeze(1)
        out.append(probs.cpu().numpy().astype(np.float32))
    probs = np.concatenate(out)
    bad = int((~np.isfinite(probs)).sum())
    if bad:
        print(f"  warning: {bad} NaN scores set to 0")
        probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
    return probs

def computeAp(probs, y):
    keep = (y != -1).ravel()
    return float(average_precision_score(y.ravel()[keep] == 1, probs.ravel()[keep].astype(np.float32)))

def setSeed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def updateEma(ema, model):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.mul_(emaDecay).add_(p.detach(), alpha=1 - emaDecay)
    for be, b in zip(ema.buffers(), model.buffers()):
        be.copy_(b)

def checkpointPath(runName, seed):
    return f"{outDir}/checkpoints/{runName.replace(' ', '-').replace('+', 'plus-')}-seed{seed}-best.pt"

def trainOne(runName, arch, settings, seed):
    bestPath = checkpointPath(runName, seed)
    if os.path.exists(bestPath):
        print(f"{runName} seed {seed}: already trained")
        return bestPath, None
    setSeed(seed)
    model = buildModel(arch, settings).to(device)
    ema = copy.deepcopy(model) if settings["ema"] else None
    optim = torch.optim.AdamW(model.parameters(), lr=learningRate, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="max", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best, badEpochs, history = -1.0, 0, []
    for epoch in range(1, maxEpochs + 1):
        model.train()
        order = torch.randperm(len(trainX)).tolist()
        losses = []
        start = time.time()
        for i in range(0, len(order), batchSize):
            xb, yb = makeBatch(order[i:i + batchSize], settings["shiftAug"])
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(xb).squeeze(1)
            loss = maskedLoss(logits.float(), yb, settings["posWeight"])
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            if ema is not None:
                updateEma(ema, model)
            losses.append(loss.item())
        scored = ema if ema is not None else model
        evalAp = computeAp(predictArray(scored, ndws["eval"][0]), ndws["eval"][1])
        sched.step(evalAp)
        history.append({"run": runName, "seed": seed, "epoch": epoch, "loss": float(np.mean(losses)),
                        "evalAp": evalAp, "seconds": time.time() - start})
        if evalAp > best:
            best, badEpochs = evalAp, 0
            torch.save(scored.state_dict(), bestPath)
        else:
            badEpochs += 1
        print(f"{runName} seed {seed} epoch {epoch}: loss {np.mean(losses):.4f} | eval AP {evalAp:.4f} "
              f"| best {best:.4f} | {time.time() - start:.0f}s")
        if badEpochs >= patience:
            break
    return bestPath, history
"""),
("markdown", "## 7. Train every run with 3 seeds"),
("code", r"""
# Resume: if an earlier version of this notebook is attached as input, reuse its finished runs.
# (Version 1 trained 21 of 24 runs before it crashed.)
import shutil
for old in glob.glob(f"{inputRoot}/**/stage2/checkpoints/*-best.pt", recursive=True):
    new = f"{outDir}/checkpoints/{os.path.basename(old)}"
    if os.path.basename(old).startswith("Res18-UNet"):     # the run that crashed half-way: train it again
        continue
    if not os.path.exists(new):
        shutil.copy(old, new)
        print("reused", os.path.basename(old))

histories, trained = [], []
for runName, arch, settings in configs:
    for seed in seeds:
        if (time.time() - notebookStart) / 3600 > maxHours:
            print(f"Time limit: skipping {runName} seed {seed}")
            continue
        path, history = trainOne(runName, arch, settings, seed)
        trained.append((runName, arch, settings, seed, path))
        if history:
            histories += history
if histories:
    pd.DataFrame(histories).to_csv(f"{outDir}/training-history.csv", index=False)
print(f"Trained {len(trained)} runs in {(time.time() - notebookStart) / 3600:.1f} h")
"""),
("markdown", r"""
## 8. Score every run
Three threshold rules:
- **NDWS threshold:** best F1 on NDWS eval (same as Stage 1)
- **area-matched (F3):** predicted area = r × today's fire area, using no WSTS labels
- **oracle:** best F1 on the WSTS set itself — only to show the upper limit, never a real result
"""),
("code", r"""
def scoreAtThreshold(probs, y, threshold):
    keep = y != -1
    pred, true = (probs >= threshold) & keep, (y == 1) & keep
    tp = int((pred & true).sum()); fp = int((pred & ~true).sum()); fn = int((~pred & true).sum())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"Precision": precision, "Recall": recall, "F1": 2 * precision * recall / max(precision + recall, 1e-9),
            "Area ratio": (tp + fp) / max(tp + fn, 1)}

def pickThreshold(probs, y):
    return float(max(thresholds, key=lambda t: scoreAtThreshold(probs, y, t)["F1"]))

def areaThreshold(probs, fireToday, y):
    # threshold that marks r x (today's fire area) pixels; uses the -1 mask but no label values
    keep = y != -1
    target = areaRatioR * int(((np.asarray(fireToday, dtype=np.float32) > 0.5) & keep).sum())
    p = np.sort(probs[keep].astype(np.float32))[::-1]
    return float(p[min(max(int(round(target)), 1), len(p)) - 1])

def fullScores(probs, y, threshold):
    return {"AP": computeAp(probs, y), "threshold": threshold, **scoreAtThreshold(probs, y, threshold)}

def persistenceScores(fireToday, y):
    today = (np.asarray(fireToday, dtype=np.float32) > 0.5).astype(np.float16)
    s = scoreAtThreshold(today, y, 0.5)
    fireRate = (y == 1).sum() / max(int((y != -1).sum()), 1)
    return {"AP": s["Precision"] * s["Recall"] + fireRate * (1 - s["Recall"]), "threshold": 0.5, **s}

def wstsParts(name, year, probsPerYear=None):
    ys = years if year == "all" else [year]
    x = np.concatenate([np.asarray(wsts[(name, yr)][0][:, todayChannel:todayChannel + 1]) for yr in ys])
    y = np.concatenate([wsts[(name, yr)][1] for yr in ys])
    probs = None if probsPerYear is None else np.concatenate([probsPerYear[yr] for yr in ys])
    return x, y, probs

rows, priorRows = [], []
for runName, arch, settings, seed, path in trained:
    model = buildModel(arch, settings).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    if settings["prior"]:
        priorRows.append({"run": runName, "seed": seed, "a (fire today)": model.a.item(),
                          "b (next to fire)": model.b.item(), "c (everywhere)": model.c.item()})
    ndwsThreshold = pickThreshold(predictArray(model, ndws["eval"][0]), ndws["eval"][1])
    head = {"model": runName, "seed": seed, "params(M)": countParams(model) / 1e6}
    testProbs = predictArray(model, ndws["test"][0])
    rows.append({**head, "data": "NDWS test", "set": "-", "year": "-", "rule": "NDWS threshold",
                 **fullScores(testProbs, ndws["test"][1], ndwsThreshold)})
    for name in tileSetNames:
        probsPerYear = {yr: predictArray(model, wsts[(name, yr)][0]) for yr in years}
        for year in years + ["all"]:
            x1, y, probs = wstsParts(name, year, probsPerYear)
            where = {"data": "WSTS", "set": name, "year": year}
            rows.append({**head, **where, "rule": "NDWS threshold", **fullScores(probs, y, ndwsThreshold)})
            rows.append({**head, **where, "rule": "area-matched",
                         **fullScores(probs, y, areaThreshold(probs, x1[:, 0], y))})
            if year == "all":
                rows.append({**head, **where, "rule": "oracle", **fullScores(probs, y, pickThreshold(probs, y))})
    print(f"{runName} seed {seed}: scored (NDWS threshold {ndwsThreshold:.2f})")
    del model

head = {"model": "Persistence", "seed": 0, "params(M)": 0.0, "rule": "-"}
rows.append({**head, "data": "NDWS test", "set": "-", "year": "-",
             **persistenceScores(ndws["test"][0][:, todayChannel], ndws["test"][1])})
for name in tileSetNames:
    for year in years + ["all"]:
        x1, y, _ = wstsParts(name, year)
        rows.append({**head, "data": "WSTS", "set": name, "year": year, **persistenceScores(x1[:, 0], y)})

results = pd.DataFrame(rows)
results["year"] = results["year"].astype(str)
results.to_csv(f"{outDir}/results-per-seed.csv", index=False)
if priorRows:
    priors = pd.DataFrame(priorRows)
    priors.to_csv(f"{outDir}/prior-weights.csv", index=False)
    display(priors.groupby("run").mean(numeric_only=True).round(2))
print("Saved", len(results), "rows")
"""),
("markdown", "## 9. Main tables: mean ± std over seeds"),
("code", r"""
metrics = ["AP", "Precision", "Recall", "F1", "Area ratio", "threshold"]
keys = ["model", "params(M)", "data", "set", "year", "rule"]
summary = results.groupby(keys, sort=False)[metrics].agg(["mean", "std"])
summary.columns = [f"{m} {s}" for m, s in summary.columns]
summary = summary.reset_index()
summary.to_csv(f"{outDir}/results-summary.csv", index=False)

def meanStd(row, m):
    sd = row[f"{m} std"]
    return f"{row[f'{m} mean']:.3f}" + ("" if pd.isna(sd) else f" ± {sd:.3f}")

view = summary[keys].copy()
view["params(M)"] = view["params(M)"].round(2)
for m in ["AP", "Precision", "Recall", "F1", "Area ratio", "threshold"]:
    view[m] = summary.apply(lambda r: meanStd(r, m), axis=1)
mainView = view[view.year.isin(["all", "-"])].reset_index(drop=True)
mainView.to_csv(f"{outDir}/main-table.csv", index=False)

# one row per model: the numbers that matter most (WSTS random tiles, all years)
order = [c[0] for c in configs] + ["Persistence"]
def pick(data, setName, rule, metric):
    part = summary[(summary.data == data) & (summary.set == setName) & (summary.year.isin(["all", "-"]))
                   & (summary["rule"].isin([rule, "-"]))]
    return part.set_index("model")[f"{metric} mean"].reindex(order)

overview = pd.DataFrame({
    "params(M)": summary.drop_duplicates("model").set_index("model")["params(M)"].reindex(order),
    "NDWS test AP": pick("NDWS test", "-", "NDWS threshold", "AP"),
    "NDWS test F1": pick("NDWS test", "-", "NDWS threshold", "F1"),
    "WSTS AP": pick("WSTS", "random", "NDWS threshold", "AP"),
    "WSTS F1 (NDWS thr)": pick("WSTS", "random", "NDWS threshold", "F1"),
    "WSTS area ratio (NDWS thr)": pick("WSTS", "random", "NDWS threshold", "Area ratio"),
    "WSTS F1 (area-matched)": pick("WSTS", "random", "area-matched", "F1"),
    "WSTS area ratio (area-matched)": pick("WSTS", "random", "area-matched", "Area ratio"),
    "WSTS F1 (oracle)": pick("WSTS", "random", "oracle", "F1"),
}).round(3)
overview.to_csv(f"{outDir}/overview.csv")
display(overview)
"""),
("markdown", "## 10. AP and F1 per year (WSTS random tiles)"),
("code", r"""
perYear = summary[(summary.data == "WSTS") & (summary.year != "all") & (summary["rule"].isin(["NDWS threshold", "-"]))]
apTable = perYear.pivot_table(index=["set", "model"], columns="year", values="AP mean", sort=False).round(3)
apTable.to_csv(f"{outDir}/ap-per-year.csv")
display(apTable)
areaYear = summary[(summary.data == "WSTS") & (summary.year != "all") & (summary["rule"].isin(["area-matched", "-"]))]
f1Table = areaYear.pivot_table(index=["set", "model"], columns="year", values="F1 mean", sort=False).round(3)
f1Table.to_csv(f"{outDir}/f1-area-matched-per-year.csv")
display(f1Table)

part = perYear[perYear.set == "random"]
modelNames = list(dict.fromkeys(part.model))
fig, ax = plt.subplots(figsize=(13, 4))
width = 0.8 / len(modelNames)
for k, m in enumerate(modelNames):
    p = part[part.model == m].set_index("year").reindex([str(y) for y in years])
    ax.bar(np.arange(len(years)) + k * width, p["AP mean"], width, yerr=p["AP std"].fillna(0), label=m)
ax.set_xticks(np.arange(len(years)) + 0.4 - width / 2)
ax.set_xticklabels([str(y) for y in years])
ax.set_ylabel("AP")
ax.set_title("Stage 2: AP on WSTS random tiles per year")
ax.legend(fontsize=7, ncol=3)
plt.tight_layout()
plt.savefig(f"{outDir}/ap-per-year.png", dpi=120)
plt.show()

json.dump({"runs": [(r, s) for r, _, _, s, _ in trained], "areaRatioR": areaRatioR,
           "hours": (time.time() - notebookStart) / 3600}, open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files:", sorted(os.listdir(outDir)))
"""),
]

makeNotebook(step10, f"{outFolder}/wildfire-step-10-stage2-our-models.ipynb")
print("written")
