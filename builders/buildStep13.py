"""Builds the Step 13 notebook: more transfer directions (reverse, new year, new environment)."""
import json
import sys

outFolder = sys.argv[1] if len(sys.argv) > 1 else "."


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


step13 = [
("markdown", r"""
# Wildfire Step 13: more transfer directions

So far we tested only one direction: train on NDWS, test on WSTS. Here we add three more, so we can see whether our findings hold in general:

| Split | Train on | Test on | What changes |
|---|---|---|---|
| **reverse** | WSTS 2018–2020 | NDWS test | dataset (the other way round) |
| **new year** | WSTS 2018–2020 | WSTS 2021 | time only (same dataset) |
| **new environment** | WSTS low-elevation fires | WSTS high-elevation fires (and the other way) | landscape / climate |

Our WSTS files have no map coordinates, so we split by **environment** instead of by state: each fire's average elevation, cut at the median. Fires are split as whole fires (train 70% / check 10% / test 20%), so no fire is in both train and test.

On every test set we also score the **NDWS-trained models from Step 10**. That lets us compare, on the same test fires, a model trained "at home" with one trained elsewhere.

**Scores:** AP, stay AP, spread AP; F1 with the source threshold, area-matched (source r) and **region re-tuning** (past fire maps of the test region, no labels; ignition days are now skipped, which fixes the Step 12 over-count); oracle threshold (reference). Persistence always. Bootstrap over fires.

**Inputs to attach:** `wildfire-step-3-look-at-data`, `wildfire-step-7-match-wsts-to-ndws`, `wildfire-step-10-stage2-our-models`.
Settings: **GPU T4**, **Internet ON**. Expected time: about 2–4 hours.
"""),
("markdown", "## 1. Settings"),
("code", r"""
inputRoot = "/kaggle/input"
outDir = "/kaggle/working/step13"
seeds = [0, 1, 2]
years = [2018, 2019, 2020, 2021]
cropSize = 32
batchSize = 64
maxEpochs = 50
patience = 8
learningRate = 1e-3
emaDecay = 0.998
shrinkPixels = 100
bootstrapRepeats = 1000
maxHours = 10.0
# new training runs: (source name, architecture)
newRuns = [("WSTS 2018-2020", "FireUNet-M"), ("WSTS 2018-2020", "FireUNet-L"),
           ("WSTS low elevation", "FireUNet-M"), ("WSTS high elevation", "FireUNet-M")]
# Step 10 runs reused as the NDWS-trained models
ndwsRuns = [("FireUNet-M all fixes", "FireUNet-M"), ("FireUNet-L all fixes", "FireUNet-L")]
"""),
("code", r"""
import subprocess, sys
try:
    import segmentation_models_pytorch as smp
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch"], check=True)
    import segmentation_models_pytorch as smp

import os, glob, json, time, random, copy, datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(f"{outDir}/checkpoints", exist_ok=True)
start = time.time()
thresholdGrid = np.r_[0.01, 0.02, 0.03, 0.04, np.arange(0.05, 0.96, 0.05)]
print("Device:", device)
"""),
("markdown", "## 2. Load the data and make the splits"),
("code", r"""
def findOne(pattern, hint):
    found = sorted(glob.glob(f"{inputRoot}/**/{pattern}", recursive=True))
    assert found, f"Not found: {pattern}. {hint}"
    return found[0]

cleanDir = os.path.dirname(findOne("clean/stats.json", "Attach wildfire-step-3-look-at-data"))
wstsDir = os.path.dirname(os.path.dirname(findOne("wsts1km/2018/tiles-random-x.npy",
                                                  "Attach wildfire-step-7-match-wsts-to-ndws")))
step10Dir = os.path.dirname(findOne("stage2/checkpoints/FireUNet-M-all-fixes-seed0-best.pt",
                                    "Attach wildfire-step-10-stage2-our-models"))
channelNames = json.load(open(f"{cleanDir}/stats.json"))["channels"]
todayChannel = channelNames.index("fireToday")
sinChannel, cosChannel = channelNames.index("windSin"), channelNames.index("windCos")
elevChannel = channelNames.index("elevation")
shiftChannels = [i for i, c in enumerate(channelNames) if c not in {"fireToday", "noDataToday", "windSin", "windCos"}]

ndws = {s: {"x": np.load(f"{cleanDir}/{s}-x.npy", mmap_mode="r"), "y": np.load(f"{cleanDir}/{s}-y.npy")}
        for s in ["train", "eval", "test"]}

# all WSTS tiles (random and centered) in one table
parts, metas = {"x": [], "y": []}, []
for year in years:
    for name in ["random", "centered"]:
        parts["x"].append(np.load(f"{wstsDir}/{year}/tiles-{name}-x.npy"))
        parts["y"].append(np.load(f"{wstsDir}/{year}/tiles-{name}-y.npy"))
        metas.append(pd.read_csv(f"{wstsDir}/{year}/tiles-{name}-meta.csv").assign(year=year, tileSet=name))
wx, wy = np.concatenate(parts["x"]), np.concatenate(parts["y"])
wmeta = pd.concat(metas, ignore_index=True)
wmeta["fire"] = wmeta.year.astype(str) + "-" + wmeta.fireId.astype(str)
print("WSTS tiles:", len(wmeta), "| fires:", wmeta.fire.nunique())

# environment: each fire's mean elevation (inputs only), cut at the median of fires
elevTile = np.array([wx[i, elevChannel][wy[i] != -1].astype(np.float32).mean() for i in range(len(wx))])
fireElev = pd.Series(elevTile).groupby(wmeta.fire).mean()
fireGroup = (fireElev > fireElev.median()).map({True: "high", False: "low"})
rng = np.random.default_rng(0)
fireRole = {}
for g in ["low", "high"]:
    fires = rng.permutation(fireGroup[fireGroup == g].index.values)
    n = len(fires)
    for k, f in enumerate(fires):
        fireRole[f] = "train" if k < 0.7 * n else ("check" if k < 0.8 * n else "test")
wmeta["group"] = wmeta.fire.map(fireGroup)
wmeta["role"] = wmeta.fire.map(fireRole)
# the year split: check fires = 10% of 2018-2020 fires
fires1820 = rng.permutation(wmeta[wmeta.year < 2021].fire.unique())
yearCheck = set(fires1820[:len(fires1820) // 10])
print(pd.crosstab(wmeta.group, wmeta.role))

def wstsPick(mask, tileSets=("random",)):
    return np.where(mask & wmeta.tileSet.isin(tileSets).values)[0]

isRandom = ("random",)
both = ("random", "centered")
sources = {   # name -> (train tile index, check tile index)
    "WSTS 2018-2020": (wstsPick((wmeta.year < 2021) & ~wmeta.fire.isin(yearCheck), both),
                       wstsPick((wmeta.year < 2021) & wmeta.fire.isin(yearCheck))),
    "WSTS low elevation": (wstsPick((wmeta.group == "low") & (wmeta.role == "train"), both),
                           wstsPick((wmeta.group == "low") & (wmeta.role == "check"))),
    "WSTS high elevation": (wstsPick((wmeta.group == "high") & (wmeta.role == "train"), both),
                            wstsPick((wmeta.group == "high") & (wmeta.role == "check"))),
}
targets = {   # name -> tile index into WSTS (random tiles only), or "NDWS test"
    "NDWS test": None,
    "WSTS 2021": wstsPick(wmeta.year == 2021),
    "WSTS low elevation (test fires)": wstsPick((wmeta.group == "low") & (wmeta.role == "test")),
    "WSTS high elevation (test fires)": wstsPick((wmeta.group == "high") & (wmeta.role == "test")),
}
for k, (tr, ch) in sources.items():
    print(f"source {k}: {len(tr)} train tiles, {len(ch)} check tiles")
for k, v in targets.items():
    print(f"target {k}: {len(ndws['test']['y']) if v is None else len(v)} tiles")
"""),
("markdown", "## 3. Fire behaviour in every group"),
("code", r"""
def behaviour(x, y):
    keep = y != -1
    today = (np.asarray(x[:, todayChannel], dtype=np.float32) > 0.5) & keep
    fire = (y == 1) & keep
    nToday = max(int(today.sum()), 1)
    return {"stay rate": (fire & today).sum() / nToday, "new per burning pixel": (fire & ~today).sum() / nToday,
            "tomorrow / today area": fire.sum() / nToday}

rows = [{"group": "NDWS train", **behaviour(ndws["train"]["x"], ndws["train"]["y"])},
        {"group": "NDWS test", **behaviour(ndws["test"]["x"], ndws["test"]["y"])}]
for k, (tr, _) in sources.items():
    rows.append({"group": f"{k} (train)", **behaviour(wx[tr], wy[tr])})
for k, idx in targets.items():
    if idx is not None:
        rows.append({"group": k, **behaviour(wx[idx], wy[idx])})
behaviourTable = pd.DataFrame(rows).set_index("group").round(3)
behaviourTable.to_csv(f"{outDir}/fire-behaviour.csv")
display(behaviourTable)
sourceRates = {"NDWS": behaviour(ndws["train"]["x"], ndws["train"]["y"])}
for k, (tr, _) in sources.items():
    sourceRates[k] = behaviour(wx[tr], wy[tr])
"""),
("markdown", "## 4. Model and training (same recipe as Step 10 \"all fixes\")"),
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

def buildModel(arch):
    return WithPrior(FireUNet(len(channelNames), {"S": 16, "M": 32, "L": 64}[arch[-1]]), todayChannel)

shiftIndex = torch.tensor(shiftChannels, device=device)

def makeBatch(trainX, trainY, index):
    n = len(index)
    r0 = torch.randint(0, trainX.shape[2] - cropSize + 1, (n,))
    c0 = torch.randint(0, trainX.shape[3] - cropSize + 1, (n,))
    xb = torch.stack([trainX[i, :, r:r + cropSize, c:c + cropSize] for i, r, c in zip(index, r0, c0)]).float()
    yb = torch.stack([trainY[i, r:r + cropSize, c:c + cropSize] for i, r, c in zip(index, r0, c0)])
    if random.random() < 0.5:
        xb, yb = xb.flip(3), yb.flip(2)
        xb[:, sinChannel] *= -1
    if random.random() < 0.5:
        xb, yb = xb.flip(2), yb.flip(1)
        xb[:, cosChannel] *= -1
    for _ in range(random.randint(0, 3)):
        xb, yb = torch.rot90(xb, 1, (2, 3)), torch.rot90(yb, 1, (1, 2))
        s, c = xb[:, sinChannel].clone(), xb[:, cosChannel].clone()
        xb[:, sinChannel], xb[:, cosChannel] = -c, s
    k = len(shiftChannels)
    part = xb[:, shiftIndex]
    scale = torch.empty(n, k, 1, 1, device=xb.device).uniform_(0.9, 1.1)
    offset = 0.2 * torch.randn(n, k, 1, 1, device=xb.device)
    blank = torch.rand(n, k, 1, 1, device=xb.device) < 0.1
    xb[:, shiftIndex] = torch.where(blank, torch.zeros_like(part), part * scale + offset)
    return xb, yb

@torch.no_grad()
def logitsOf(model, x, size=128):
    model.eval()
    out = []
    for i in range(0, len(x), size):
        batch = torch.from_numpy(np.asarray(x[i:i + size], dtype=np.float32)).to(device)
        out.append(model(batch).float().squeeze(1).clamp(-30, 30).cpu().numpy())
    return np.nan_to_num(np.concatenate(out)).astype(np.float32)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def computeAp(probs, y):
    keep = (y != -1).ravel()
    return float(average_precision_score(y.ravel()[keep] == 1, probs.ravel()[keep]))

@torch.no_grad()
def updateEma(ema, model):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.mul_(emaDecay).add_(p.detach(), alpha=1 - emaDecay)
    for be, b in zip(ema.buffers(), model.buffers()):
        be.copy_(b)

def trainOne(sourceName, arch, seed):
    path = f"{outDir}/checkpoints/{sourceName.replace(' ', '-')}-{arch}-seed{seed}-best.pt"
    if os.path.exists(path):
        return path, []
    trIdx, chIdx = sources[sourceName]
    trainX = torch.from_numpy(wx[trIdx].astype(np.float16)).to(device)
    trainY = torch.from_numpy(wy[trIdx].astype(np.int8)).to(device)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = buildModel(arch).to(device)
    ema = copy.deepcopy(model)
    optim = torch.optim.AdamW(model.parameters(), lr=learningRate, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="max", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    best, bad, history = -1.0, 0, []
    for epoch in range(1, maxEpochs + 1):
        model.train()
        order = torch.randperm(len(trainX)).tolist()
        losses, t0 = [], time.time()
        for i in range(0, len(order), batchSize):
            xb, yb = makeBatch(trainX, trainY, order[i:i + batchSize])
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(xb).squeeze(1)
            keep = yb != -1
            loss = F.binary_cross_entropy_with_logits(logits.float()[keep], (yb[keep] == 1).float())
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            updateEma(ema, model)
            losses.append(loss.item())
        checkAp = computeAp(sigmoid(logitsOf(ema, wx[chIdx])), wy[chIdx])
        sched.step(checkAp)
        history.append({"source": sourceName, "arch": arch, "seed": seed, "epoch": epoch,
                        "loss": float(np.mean(losses)), "checkAp": checkAp})
        if checkAp > best:
            best, bad = checkAp, 0
            torch.save(ema.state_dict(), path)
        else:
            bad += 1
        print(f"{sourceName} {arch} seed {seed} epoch {epoch}: loss {np.mean(losses):.4f} | check AP {checkAp:.4f} "
              f"| best {best:.4f} | {time.time() - t0:.0f}s")
        if bad >= patience:
            break
    del trainX, trainY
    return path, history
"""),
("markdown", "## 5. Train the new models (3 seeds each)"),
("code", r"""
models, histories = [], []     # models: (source, arch, seed, checkpoint path)
for sourceName, arch in newRuns:
    for seed in seeds:
        if (time.time() - start) / 3600 > maxHours:
            print("Time limit: skipping", sourceName, arch, seed)
            continue
        path, h = trainOne(sourceName, arch, seed)
        models.append((sourceName, arch, seed, path))
        histories += h
if histories:
    pd.DataFrame(histories).to_csv(f"{outDir}/training-history.csv", index=False)
for runName, arch in ndwsRuns:
    for seed in seeds:
        models.append(("NDWS", arch, seed, f"{step10Dir}/{runName.replace(' ', '-')}-seed{seed}-best.pt"))
print(f"{len(models)} models ready ({(time.time() - start) / 3600:.2f} h)")
"""),
("markdown", r"""
## 6. Region history for re-tuning (no labels)
Day pairs (d−1 → d) from each test fire's own fire maps, pooled over the test fires of the same year with day d ≤ today. **Fix from Step 12:** pairs where nothing was burning on day d−1 (ignition days) are skipped, so they no longer add "new" fire without any burning pixels.
"""),
("code", r"""
pairRows = []
for (year, fireId), _ in wmeta.groupby(["year", "fireId"]):
    npz = np.load(f"{wstsDir}/{year}/{fireId}.npz")
    burning = npz["fireFrac"].astype(np.float32) > 0
    days = [datetime.date.fromisoformat(str(d)) for d in npz["dates"]]
    for j in range(1, len(days)):
        if (days[j] - days[j - 1]).days != 1 or not burning[j - 1].any():
            continue
        before, after = burning[j - 1], burning[j]
        pairRows.append({"fire": f"{year}-{fireId}", "year": year, "date": days[j], "burning": int(before.sum()),
                         "stayed": int((before & after).sum()), "new": int((after & ~before).sum())})
pairs = pd.DataFrame(pairRows)

def regionSums(idx):
    # per tile: burning / stayed / new pixel counts from the test fires' own past day pairs (day d <= today)
    m = wmeta.iloc[idx]
    pool = pairs[pairs.fire.isin(set(m.fire))]
    out = np.zeros((len(m), 3))
    for k, row in enumerate(m.itertuples()):
        today = datetime.date.fromisoformat(str(row.dateToday))
        p = pool[(pool.year == row.year) & (pool.date <= today)]
        out[k] = [p.burning.sum(), p.stayed.sum(), p.new.sum()]
    return out

def regionRates(sums, prior):
    # pulled toward the model's own training rates while there are few burning pixels
    b, s, n = sums[:, 0], sums[:, 1], sums[:, 2]
    return ((s + shrinkPixels * prior["stay rate"]) / (b + shrinkPixels),
            (n + shrinkPixels * prior["new per burning pixel"]) / (b + shrinkPixels))

def solveShift(z, mask, target):
    lo = torch.full((len(z),), -20.0, device=device)
    hi = torch.full((len(z),), 20.0, device=device)
    for _ in range(40):
        mid = (lo + hi) / 2
        s = (torch.sigmoid(z + mid[:, None, None]) * mask).sum(dim=(1, 2))
        hi = torch.where(s > target, mid, hi)
        lo = torch.where(s > target, lo, mid)
    return (lo + hi) / 2

def retune(z, today, keep, stay, newPer):
    out = np.zeros(z.shape, np.float32)
    for i0 in range(0, len(z), 512):
        sl = slice(i0, i0 + 512)
        zt = torch.from_numpy(z[sl]).to(device)
        burning = torch.from_numpy(today[sl] & keep[sl]).to(device).float()
        other = torch.from_numpy(~today[sl] & keep[sl]).to(device).float()
        nB = burning.sum(dim=(1, 2))
        dB = solveShift(zt, burning, torch.from_numpy(stay[sl]).to(device).float() * nB)
        dO = solveShift(zt, other, torch.from_numpy(newPer[sl]).to(device).float() * nB)
        isToday = torch.from_numpy(today[sl]).to(device)
        out[sl] = torch.sigmoid(zt + torch.where(isToday, dB[:, None, None], dO[:, None, None])).cpu().numpy()
    return out

def expectedF1Threshold(p, keep):
    q = p[keep]
    total = q.sum()
    best, bestT = -1, 0.5
    for t in np.arange(0.05, 0.96, 0.01):
        m = q >= t
        f1 = 2 * q[m].sum() / max(m.sum() + total, 1e-9)
        if f1 > best:
            best, bestT = f1, t
    return float(bestT)
"""),
("markdown", "## 7. Score every model on every test set"),
("code", r"""
def targetData(name):
    if name == "NDWS test":
        x, y = ndws["test"]["x"], ndws["test"]["y"]
        group = np.arange(len(y))                       # NDWS has no fire ids: bootstrap over tiles
    else:
        idx = targets[name]
        x, y = wx[idx], wy[idx]
        group = pd.factorize(wmeta.fire.values[idx])[0]
    keep = y != -1
    today = (np.asarray(x[:, todayChannel], dtype=np.float32) > 0.5) & keep
    return {"x": x, "y": y, "keep": keep, "fire": (y == 1) & keep, "today": today, "group": group}

def checkData(sourceName):
    if sourceName == "NDWS":
        return ndws["eval"]["x"], ndws["eval"]["y"]
    idx = sources[sourceName][1]
    return wx[idx], wy[idx]

def counts(pred, d):
    tp = (pred & d["fire"]).sum(axis=(1, 2)); fp = (pred & d["keep"] & ~d["fire"]).sum(axis=(1, 2))
    fn = (~pred & d["fire"]).sum(axis=(1, 2))
    return np.stack([tp, fp, fn], 1).astype(np.int64)

def f1Of(c):
    tp, fp, fn = c.sum(0)
    return 2 * tp / max(2 * tp + fp + fn, 1)

def bestThreshold(p, y):
    keep = y != -1
    fire = (y == 1) & keep
    def f1(t):
        pred = (p >= t) & keep
        tp = (pred & fire).sum(); fp = (pred & ~fire).sum(); fn = (~pred & fire).sum()
        return 2 * tp / max(2 * tp + fp + fn, 1)
    return float(max(thresholdGrid, key=f1))

def topThreshold(p, keep, n):
    v = np.sort(p[keep])[::-1]
    return float(v[min(max(int(round(n)), 1), len(v)) - 1])

def apOf(p, mask, fire):
    return float(average_precision_score(fire[mask], p[mask])) if fire[mask].any() else np.nan

loaded = {}
def loadModel(source, arch, seed, path):
    m = buildModel(arch).to(device)
    m.load_state_dict(torch.load(path, map_location=device))
    return m

checkLogits = {}
for source, arch, seed, path in models:
    m = loadModel(source, arch, seed, path)
    cx, cy = checkData(source)
    checkLogits[(source, arch, seed)] = bestThreshold(sigmoid(logitsOf(m, cx)), cy)
    del m

# which models may be scored on which test set (never on fires they were trained on)
allowed = {"NDWS": set(targets),
           "WSTS 2018-2020": {"NDWS test", "WSTS 2021"},
           "WSTS low elevation": {"NDWS test", "WSTS low elevation (test fires)", "WSTS high elevation (test fires)"},
           "WSTS high elevation": {"NDWS test", "WSTS low elevation (test fires)", "WSTS high elevation (test fires)"}}

rows, tileCounts = [], {}
for tName in targets:
    d = targetData(tName)
    sums = regionSums(targets[tName]) if tName != "NDWS test" else None
    c = counts(d["today"], d)
    tileCounts[(tName, "Persistence", "-")] = [c]
    rows.append({"target": tName, "source": "-", "model": "Persistence", "seed": 0,
                 "AP": float((c.sum(0)[0] / max(c.sum(0)[0] + c.sum(0)[1], 1)) * (c.sum(0)[0] / max(c.sum(0)[0] + c.sum(0)[2], 1))
                             + d["fire"].sum() / d["keep"].sum() * (1 - c.sum(0)[0] / max(c.sum(0)[0] + c.sum(0)[2], 1))),
                 "F1 (source threshold)": f1Of(c)})
    for source, arch, seed, path in models:
        if tName not in allowed[source]:
            continue
        m = loadModel(source, arch, seed, path)
        z = logitsOf(m, d["x"])
        del m
        p = sigmoid(z)
        rate = sourceRates[source]
        preds = {"F1 (source threshold)": p >= checkLogits[(source, arch, seed)],
                 "F1 (area-matched)": p >= topThreshold(p, d["keep"], rate["tomorrow / today area"] * d["today"].sum()),
                 "F1 (oracle, uses labels)": p >= bestThreshold(p, d["y"])}
        if tName != "NDWS test":
            stayEst, newEst = regionRates(sums, rate)
            pt = retune(z, d["today"], d["keep"], stayEst, newEst)
            preds["F1 (region re-tuning)"] = pt >= expectedF1Threshold(pt, d["keep"])
        row = {"target": tName, "source": source, "model": f"{arch} ({source})", "seed": seed,
               "AP": apOf(p, d["keep"], d["fire"]), "stay AP": apOf(p, d["keep"] & d["today"], d["fire"]),
               "spread AP": apOf(p, d["keep"] & ~d["today"], d["fire"])}
        for rule, pred in preds.items():
            c = counts(pred & d["keep"], d)
            row[rule] = f1Of(c)
            tileCounts.setdefault((tName, row["model"], rule), []).append(c)
        rows.append(row)
    print(f"{tName}: scored ({(time.time() - start) / 60:.0f} min)")

results = pd.DataFrame(rows)
results.to_csv(f"{outDir}/results-per-seed.csv", index=False)
cols = ["AP", "stay AP", "spread AP", "F1 (source threshold)", "F1 (area-matched)", "F1 (region re-tuning)", "F1 (oracle, uses labels)"]
mainTable = results.groupby(["target", "model"], sort=False)[cols].mean().round(3)
mainTable.to_csv(f"{outDir}/main-table.csv")
display(mainTable)
"""),
("markdown", r"""
## 8. Does a change in fire behaviour explain the drop?
For each (source → target) pair: the change in stay rate, and the AP drop compared with a model trained on the target's own kind of data.
"""),
("code", r"""
home = {"NDWS test": "NDWS", "WSTS 2021": "WSTS 2018-2020",
        "WSTS low elevation (test fires)": "WSTS low elevation", "WSTS high elevation (test fires)": "WSTS high elevation"}
targetRates = {t: behaviour(targetData(t)["x"], targetData(t)["y"]) for t in targets}
gapRows = []
for tName in targets:
    homeAp = results[(results.target == tName) & (results.source == home[tName])].AP.mean()
    for source in results[results.target == tName].source.unique():
        if source in ("-", home[tName]):
            continue
        part = results[(results.target == tName) & (results.source == source)]
        gapRows.append({"source": source, "target": tName,
                        "stay-rate change": sourceRates[source]["stay rate"] - targetRates[tName]["stay rate"],
                        "new-fire change": sourceRates[source]["new per burning pixel"] - targetRates[tName]["new per burning pixel"],
                        "AP drop vs home model": homeAp - part.AP.mean(),
                        "F1 drop (source thr)": results[(results.target == tName) & (results.source == home[tName])]["F1 (source threshold)"].mean()
                                                - part["F1 (source threshold)"].mean()})
gaps = pd.DataFrame(gapRows).round(3)
gaps.to_csv(f"{outDir}/transfer-gaps.csv", index=False)
display(gaps)
"""),
("markdown", "## 9. Bootstrap over fires (tiles for NDWS), 95% intervals"),
("code", r"""
def f1Boot(key, groupIdx, weights):
    vals = []
    for c in tileCounts[key]:
        g = np.stack([np.bincount(groupIdx, weights=c[:, j], minlength=len(weights)) for j in range(3)], 1)
        tp, fp, fn = weights @ g
        vals.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(vals))

rng = np.random.default_rng(0)
bootRows = []
for tName in targets:
    d = targetData(tName)
    nG = d["group"].max() + 1
    draws = [np.bincount(rng.integers(0, nG, nG), minlength=nG).astype(float) for _ in range(bootstrapRepeats)]
    ones = np.ones(nG)
    homeM = f"FireUNet-M ({home[tName]})"
    candidates = {"NDWS test": ["FireUNet-M (WSTS 2018-2020)", "FireUNet-M (WSTS low elevation)", "FireUNet-M (WSTS high elevation)"],
                  "WSTS 2021": ["FireUNet-M (NDWS)"],
                  "WSTS low elevation (test fires)": ["FireUNet-M (NDWS)", "FireUNet-M (WSTS high elevation)"],
                  "WSTS high elevation (test fires)": ["FireUNet-M (NDWS)", "FireUNet-M (WSTS low elevation)"]}[tName]
    tests = [((tName, homeM, "F1 (source threshold)"), (tName, "Persistence", "-"), "home model vs persistence")]
    for other in candidates:
        tests.append(((tName, homeM, "F1 (source threshold)"), (tName, other, "F1 (source threshold)"), f"home vs {other}: source threshold"))
        tests.append(((tName, other, "F1 (area-matched)"), (tName, other, "F1 (source threshold)"), f"{other}: area-matched vs source threshold"))
        if tName != "NDWS test":
            tests.append(((tName, other, "F1 (region re-tuning)"), (tName, "Persistence", "-"), f"{other}: region re-tuning vs persistence"))
            tests.append(((tName, other, "F1 (region re-tuning)"), (tName, other, "F1 (source threshold)"), f"{other}: region re-tuning vs source threshold"))
    for a, b, label in tests:
        if a not in tileCounts or b not in tileCounts:
            continue
        point = f1Boot(a, d["group"], ones) - f1Boot(b, d["group"], ones)
        diffs = np.array([f1Boot(a, d["group"], w_) - f1Boot(b, d["group"], w_) for w_ in draws])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        bootRows.append({"target": tName, "comparison": label, "F1 difference": point, "95% low": lo, "95% high": hi,
                         "solid?": "yes" if (lo > 0 or hi < 0) else "no"})
        print(f"{tName} | {label}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
bootstrap = pd.DataFrame(bootRows).round(4)
bootstrap.to_csv(f"{outDir}/bootstrap.csv", index=False)
json.dump({"models": len(models), "hours": (time.time() - start) / 3600}, open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files:", sorted(os.listdir(outDir)))
"""),
]

if __name__ == "__main__":
    makeNotebook(step13, f"{outFolder}/wildfire-step-13-more-transfer-directions.ipynb")
    print("written")
