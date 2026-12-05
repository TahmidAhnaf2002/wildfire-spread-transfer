"""Builds the Step 9 notebook (Stage 1: well-known models, train on NDWS, test on WSTS)."""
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


step9 = [
("markdown", r"""
# Wildfire Step 9: Stage 1 — well-known models, trained on NDWS, tested on WildfireSpreadTS

**Question:** do well-known image models (with ImageNet pretraining) transfer better than our small U-Net? Step 8 showed our U-Net v1 is best on NDWS but barely beats "same as today" on WSTS.

**Models** (from the `segmentation_models_pytorch` library, encoder pretrained on ImageNet):

| Name | Type | Why |
|---|---|---|
| Res18-UNet | CNN U-Net, ResNet-18 encoder | the main baseline of the WildfireSpreadTS paper |
| EffB0-UNet++ | CNN, EfficientNet-B0 encoder, nested skips | small, strong CNN |
| Res34-DeepLabV3+ | CNN with atrous (wide-view) pooling | sees a wider area |
| MiT-B0 SegFormer | vision transformer | attention-based model; a 1 × 1 layer maps 14 channels to 3 |

**Training (same for all, same as our U-Net v2 / the NDWS paper):** NDWS train set, random 32 × 32 crops + flips/rotations (wind channels fixed to match), masked BCE (pos_weight 3), AdamW lr 1e-3, early stop on NDWS eval AP (patience 8), **3 seeds**.

**Testing (same as Step 8):** threshold picked on NDWS eval (max F1). Scores on NDWS test and on WSTS (random / centered tiles, per year). Persistence always shown. AP + Precision / Recall / F1 / area ratio. Mean ± std over seeds.

**Inputs to attach:** `wildfire-step-3-look-at-data`, `wildfire-step-7-match-wsts-to-ndws`.

Settings: Accelerator **GPU T4**, **Internet ON** (to install the library and download ImageNet weights). Save & Run All (Commit). Expected time: about 3–6 hours. If it gets close to Kaggle's 12-hour limit, it stops starting new runs and still scores what is finished.
"""),
("markdown", "## 1. Settings"),
("code", r"""
inputRoot = "/kaggle/input"
outDir = "/kaggle/working/stage1"
archNames = ["Res18-UNet", "EffB0-UNet++", "Res34-DeepLabV3+", "MiT-B0 SegFormer"]
seeds = [0, 1, 2]
years = [2018, 2019, 2020, 2021]
tileSetNames = ["random", "centered"]
cropSize = 32
batchSize = 64
maxEpochs = 50
patience = 8
learningRate = 1e-3
posWeight = 3.0
pretrained = True
maxHours = 10.5            # stop starting new training runs after this
"""),
("code", r"""
import subprocess, sys
try:
    import segmentation_models_pytorch as smp
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch"], check=True)
    import segmentation_models_pytorch as smp

import os, glob, json, time, random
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

# training data lives on the GPU (about 2 GB as float16) so batches are fast
trainX = torch.from_numpy(ndws["train"][0].astype(np.float16)).to(device)
trainY = torch.from_numpy(ndws["train"][1].astype(np.int8)).to(device)
"""),
("markdown", r"""
## 3. Models
All models take 14 channels and give one fire score per pixel. For the CNN encoders, the library adapts the pretrained first layer to 14 channels. SegFormer's encoder only takes 3 channels, so a learned 1 × 1 layer maps 14 → 3 first.
"""),
("code", r"""
class WithStem(nn.Module):
    def __init__(self, inChannels, body):
        super().__init__()
        self.stem = nn.Conv2d(inChannels, 3, kernel_size=1)
        self.body = body

    def forward(self, x):
        return self.body(self.stem(x))

def buildModel(arch):
    weights = "imagenet" if pretrained else None
    c = len(channelNames)
    if arch == "Res18-UNet":
        return smp.Unet("resnet18", encoder_weights=weights, in_channels=c, classes=1)
    if arch == "EffB0-UNet++":
        return smp.UnetPlusPlus("efficientnet-b0", encoder_weights=weights, in_channels=c, classes=1)
    if arch == "Res34-DeepLabV3+":
        return smp.DeepLabV3Plus("resnet34", encoder_weights=weights, in_channels=c, classes=1)
    if arch == "MiT-B0 SegFormer":
        return WithStem(c, smp.Segformer("mit_b0", encoder_weights=weights, in_channels=3, classes=1))
    raise ValueError(arch)

def countParams(model):
    return sum(p.numel() for p in model.parameters())

for arch in archNames:
    print(f"{arch:18s} {countParams(buildModel(arch)) / 1e6:.2f} M parameters")
"""),
("markdown", r"""
## 4. Training
Random 32 × 32 crop, then random flip / 90° rotation. Wind is a direction, so the wind channels are changed to match:
- left-right flip → east-west part (windSin) changes sign
- up-down flip → north-south part (windCos) changes sign
- 90° turn (counter-clockwise) → new sin = −old cos, new cos = old sin
"""),
("code", r"""
def makeBatch(index):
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
    return xb, yb

def maskedLoss(logits, y):
    keep = y != -1
    return F.binary_cross_entropy_with_logits(logits[keep], (y[keep] == 1).float(),
                                              pos_weight=torch.tensor(posWeight, device=logits.device))

@torch.no_grad()
def predictArray(model, x, size=128):
    model.eval()
    out = []
    for i in range(0, len(x), size):
        batch = torch.from_numpy(np.asarray(x[i:i + size], dtype=np.float32)).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(batch)
        out.append(torch.sigmoid(logits.float()).squeeze(1).cpu().numpy().astype(np.float16))
    return np.concatenate(out)

def computeAp(probs, y):
    keep = (y != -1).ravel()
    return float(average_precision_score(y.ravel()[keep] == 1, probs.ravel()[keep].astype(np.float32)))

def setSeed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def trainOne(arch, seed):
    bestPath = f"{outDir}/checkpoints/{arch.replace(' ', '-')}-seed{seed}-best.pt"
    if os.path.exists(bestPath):
        print(f"{arch} seed {seed}: already trained")
        return bestPath, None
    setSeed(seed)
    model = buildModel(arch).to(device)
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
            xb, yb = makeBatch(order[i:i + batchSize])
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(xb).squeeze(1)
            loss = maskedLoss(logits.float(), yb)
            optim.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            losses.append(loss.item())
        evalAp = computeAp(predictArray(model, ndws["eval"][0]), ndws["eval"][1])
        sched.step(evalAp)
        history.append({"arch": arch, "seed": seed, "epoch": epoch, "loss": float(np.mean(losses)),
                        "evalAp": evalAp, "seconds": time.time() - start})
        if evalAp > best:
            best, badEpochs = evalAp, 0
            torch.save(model.state_dict(), bestPath)
        else:
            badEpochs += 1
        print(f"{arch} seed {seed} epoch {epoch}: loss {np.mean(losses):.4f} | eval AP {evalAp:.4f} "
              f"| best {best:.4f} | {time.time() - start:.0f}s")
        if badEpochs >= patience:
            break
    return bestPath, history
"""),
("markdown", "## 5. Train every model with 3 seeds"),
("code", r"""
histories, trained = [], []
for arch in archNames:
    for seed in seeds:
        if (time.time() - notebookStart) / 3600 > maxHours:
            print(f"Time limit: skipping {arch} seed {seed}")
            continue
        path, history = trainOne(arch, seed)
        trained.append((arch, seed, path))
        if history:
            histories += history
if histories:
    pd.DataFrame(histories).to_csv(f"{outDir}/training-history.csv", index=False)
print(f"Trained {len(trained)} runs in {(time.time() - notebookStart) / 3600:.1f} h")
"""),
("markdown", r"""
## 6. Score every model (same rules as Step 5 and Step 8)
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

def fullScores(probs, y, threshold):
    return {"AP": computeAp(probs, y), "threshold": threshold, **scoreAtThreshold(probs, y, threshold)}

def persistenceScores(fireToday, y):
    today = (np.asarray(fireToday, dtype=np.float32) > 0.5).astype(np.float16)
    s = scoreAtThreshold(today, y, 0.5)
    fireRate = (y == 1).sum() / max(int((y != -1).sum()), 1)
    return {"AP": s["Precision"] * s["Recall"] + fireRate * (1 - s["Recall"]), "threshold": 0.5, **s}

rows = []
for arch, seed, path in trained:
    model = buildModel(arch).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    threshold = pickThreshold(predictArray(model, ndws["eval"][0]), ndws["eval"][1])
    base = {"model": arch, "seed": seed, "params(M)": countParams(model) / 1e6}
    rows.append({**base, "data": "NDWS test", "set": "-", "year": "-",
                 **fullScores(predictArray(model, ndws["test"][0]), ndws["test"][1], threshold)})
    for name in tileSetNames:
        probsPerYear = {yr: predictArray(model, wsts[(name, yr)][0]) for yr in years}
        for year in years + ["all"]:
            if year == "all":
                probs = np.concatenate([probsPerYear[yr] for yr in years])
                y = np.concatenate([wsts[(name, yr)][1] for yr in years])
            else:
                probs, y = probsPerYear[year], wsts[(name, year)][1]
            rows.append({**base, "data": "WSTS", "set": name, "year": year, **fullScores(probs, y, threshold)})
            if year == "all":
                rows.append({**base, "data": "WSTS (oracle threshold)", "set": name, "year": year,
                             **fullScores(probs, y, pickThreshold(probs, y))})
    print(f"{arch} seed {seed}: scored (threshold {threshold:.2f})")
    del model

base = {"model": "Persistence", "seed": 0, "params(M)": 0.0}
rows.append({**base, "data": "NDWS test", "set": "-", "year": "-",
             **persistenceScores(ndws["test"][0][:, todayChannel], ndws["test"][1])})
for name in tileSetNames:
    todayPerYear = {yr: np.asarray(wsts[(name, yr)][0][:, todayChannel]) for yr in years}
    for year in years + ["all"]:
        if year == "all":
            today = np.concatenate([todayPerYear[yr] for yr in years])
            y = np.concatenate([wsts[(name, yr)][1] for yr in years])
        else:
            today, y = todayPerYear[year], wsts[(name, year)][1]
        rows.append({**base, "data": "WSTS", "set": name, "year": year, **persistenceScores(today, y)})

results = pd.DataFrame(rows)
results["year"] = results["year"].astype(str)
results.to_csv(f"{outDir}/results-per-seed.csv", index=False)
print("Saved", len(results), "rows")
"""),
("markdown", "## 7. Main table: mean ± std over seeds"),
("code", r"""
metrics = ["AP", "Precision", "Recall", "F1", "Area ratio", "threshold"]
keys = ["model", "params(M)", "data", "set", "year"]
summary = results.groupby(keys, sort=False)[metrics].agg(["mean", "std"])
summary.columns = [f"{m} {s}" for m, s in summary.columns]
summary = summary.reset_index()
summary.to_csv(f"{outDir}/results-summary.csv", index=False)

def meanStd(row, m):
    sd = row[f"{m} std"]
    return f"{row[f'{m} mean']:.3f}" + ("" if pd.isna(sd) else f" ± {sd:.3f}")

view = summary[keys].copy()
view["params(M)"] = view["params(M)"].round(2)
for m in ["AP", "Precision", "Recall", "F1", "Area ratio"]:
    view[m] = summary.apply(lambda r: meanStd(r, m), axis=1)
mainView = view[view.year.isin(["all", "-"])].sort_values(["data", "set", "model"]).reset_index(drop=True)
mainView.to_csv(f"{outDir}/main-table.csv", index=False)
display(mainView)

# one-line view: in-domain vs transfer, and gain over persistence
apAll = summary[summary.year.isin(["all", "-"])].pivot_table(index="model", columns=["data", "set"],
                                                             values="AP mean", sort=False)
apAll.columns = [f"{d} {s}".replace(" -", "") for d, s in apAll.columns]
for col in [c for c in apAll.columns if "oracle" not in c]:
    apAll[f"{col} gain vs persistence"] = apAll[col] - apAll.loc["Persistence", col]
apAll = apAll.round(3)
apAll.to_csv(f"{outDir}/ap-overview.csv")
display(apAll)
"""),
("markdown", "## 8. AP per year"),
("code", r"""
perYear = summary[summary.data == "WSTS"]
apTable = perYear.pivot_table(index=["set", "model"], columns="year", values="AP mean", sort=False).round(3)
apTable.to_csv(f"{outDir}/ap-per-year.csv")
display(apTable)

fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for ax, name in zip(axes, tileSetNames):
    part = perYear[perYear.set == name]
    modelNames = list(dict.fromkeys(part.model))
    width = 0.8 / len(modelNames)
    for k, m in enumerate(modelNames):
        p = part[part.model == m].set_index("year").reindex([str(y) for y in years] + ["all"])
        ax.bar(np.arange(len(p)) + k * width, p["AP mean"], width, yerr=p["AP std"].fillna(0), label=m)
    ax.set_xticks(np.arange(len(years) + 1) + 0.4 - width / 2)
    ax.set_xticklabels([str(y) for y in years] + ["all"])
    ax.set_title(f"WSTS {name} tiles")
    ax.set_ylabel("AP")
axes[0].legend(fontsize=8)
plt.suptitle("Stage 1: well-known models trained on NDWS, tested on WildfireSpreadTS")
plt.tight_layout()
plt.savefig(f"{outDir}/ap-per-year.png", dpi=120)
plt.show()

json.dump({"runs": [(a, s) for a, s, _ in trained], "hours": (time.time() - notebookStart) / 3600},
          open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files:", sorted(os.listdir(outDir)))
"""),
]

makeNotebook(step9, f"{outFolder}/wildfire-step-9-stage1-known-models.ipynb")
print("written")
