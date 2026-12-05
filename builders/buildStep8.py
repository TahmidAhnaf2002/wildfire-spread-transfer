"""Builds the Step 8 notebook (NDWS models scored on WSTS tiles)."""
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


step8 = [
("markdown", r"""
# Wildfire Step 8: First cross-benchmark test (NDWS models on WildfireSpreadTS)

**Question:** do models trained on NDWS still work on a different dataset (WildfireSpreadTS, 2018–2021, made to look like NDWS in Step 7)?

**What this notebook does**
1. Loads the NDWS models trained in Step 5 (no new training):
   - **U-Net v1**: full 64 × 64 tiles, seeds 0, 1, 2
   - **U-Net v2**: 32 × 32 random crops + flips, seeds 0, 1, 2
   - **Pixel model v2**: one 1 × 1 layer (logistic regression per pixel)
2. Picks each model's threshold on the **NDWS eval set** (max F1 over 0.05–0.95), the same way as Step 5
3. Scores every model on the **NDWS test set** (in-domain reference) and on the **WSTS tiles** from Step 7:
   - two tile sets: **random** (fire at a random spot) and **centered** (like NDWS)
   - per year (2018, 2019, 2020, 2021) and all years
   - **persistence** ("tomorrow = today") on the same tiles, always shown next to the models
4. Extra checks:
   - **Oracle threshold**: the best threshold picked on WSTS itself. This is *not* a fair score; it only shows how much is lost because the NDWS threshold does not fit WSTS
   - **Stricter fire label**: count a 1 km pixel as fire only if at least 25% / 50% of it burns (VIIRS 375 m vs MODIS 1 km difference)
   - **Missing population**: WSTS has no population channel (we set it to 0). We zero it on NDWS test too, to see if that alone hurts

**Metrics:** AP (main), and Precision / Recall / F1 / area ratio at the chosen threshold. Never accuracy. Pixels marked −1 are left out. Mean ± std over 3 seeds.

**Inputs to attach** (+ Add Input → Your Work → Notebooks):
`wildfire-step-3-look-at-data` (NDWS clean data), the **Step 5** notebook (checkpoints), `wildfire-step-7-match-wsts-to-ndws` (WSTS tiles).

Settings: Accelerator **GPU T4** (CPU works but is slow), Internet not needed. Save & Run All (Commit).
"""),
("markdown", "## 1. Settings"),
("code", r"""
inputRoot = "/kaggle/input"
outDir = "/kaggle/working/step8"
years = [2018, 2019, 2020, 2021]
tileSetNames = ["random", "centered"]
seeds = [0, 1, 2]
strictCuts = [0.25, 0.5]       # stricter fire label: share of the 1 km pixel that must burn
batchSize = 128
"""),
("code", r"""
import os, glob, json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score

thresholds = np.arange(0.05, 0.96, 0.05)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(outDir, exist_ok=True)
print("Device:", device)
"""),
("markdown", r"""
## 2. Find the inputs
"""),
("code", r"""
def findOne(pattern, hint):
    found = sorted(glob.glob(f"{inputRoot}/**/{pattern}", recursive=True))
    assert found, f"Not found: {pattern}. {hint}"
    return found[0]

cleanDir = os.path.dirname(findOne("clean/stats.json", "Attach wildfire-step-3-look-at-data"))
channelNames = json.load(open(f"{cleanDir}/stats.json"))["channels"]
todayChannel = channelNames.index("fireToday")
populationChannel = channelNames.index("population")
print("Channels:", channelNames)

checkpointDir = os.path.dirname(findOne("checkpoints/unet-v1-full-seed0-best.pt", "Attach the Step 5 notebook"))
wstsDir = os.path.dirname(os.path.dirname(findOne("wsts1km/2018/tiles-random-x.npy", "Attach wildfire-step-7-match-wsts-to-ndws")))
print("Checkpoints:", sorted(os.listdir(checkpointDir)))
print("WSTS tiles:", wstsDir)
"""),
("markdown", r"""
## 3. Models (same code as Step 5)
"""),
("code", r"""
class PixelModel(nn.Module):
    def __init__(self, inChannels):
        super().__init__()
        self.layer = nn.Conv2d(inChannels, 1, kernel_size=1)

    def forward(self, x):
        return self.layer(x).squeeze(1)

def convBlock(inC, outC):
    return nn.Sequential(nn.Conv2d(inC, outC, 3, padding=1), nn.BatchNorm2d(outC), nn.ReLU(inplace=True),
                         nn.Conv2d(outC, outC, 3, padding=1), nn.BatchNorm2d(outC), nn.ReLU(inplace=True))

class SmallUNet(nn.Module):
    def __init__(self, inChannels=14, base=32):
        super().__init__()
        b = base
        self.pool = nn.MaxPool2d(2)
        self.down1, self.down2, self.down3 = convBlock(inChannels, b), convBlock(b, 2 * b), convBlock(2 * b, 4 * b)
        self.middle = convBlock(4 * b, 8 * b)
        self.up3, self.dec3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, stride=2), convBlock(8 * b, 4 * b)
        self.up2, self.dec2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, stride=2), convBlock(4 * b, 2 * b)
        self.up1, self.dec1 = nn.ConvTranspose2d(2 * b, b, 2, stride=2), convBlock(2 * b, b)
        self.head = nn.Conv2d(b, 1, 1)

    def forward(self, x):
        a = self.down1(x)
        b = self.down2(self.pool(a))
        c = self.down3(self.pool(b))
        m = self.middle(self.pool(c))
        u = self.dec3(torch.cat([self.up3(m), c], 1))
        u = self.dec2(torch.cat([self.up2(u), b], 1))
        u = self.dec1(torch.cat([self.up1(u), a], 1))
        return self.head(u).squeeze(1)

def loadModel(fileName):
    state = torch.load(f"{checkpointDir}/{fileName}", map_location="cpu")
    if "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    if "layer.weight" in state:
        model = PixelModel(state["layer.weight"].shape[1])
    else:
        weight = state["down1.0.weight"]
        model = SmallUNet(weight.shape[1], weight.shape[0])
    model.load_state_dict(state)
    return model.to(device).eval()

@torch.no_grad()
def predictArray(model, x):
    out = []
    for i in range(0, len(x), batchSize):
        batch = torch.from_numpy(np.asarray(x[i:i + batchSize], dtype=np.float32)).to(device)
        out.append(torch.sigmoid(model(batch)).cpu().numpy().astype(np.float16))
    return np.concatenate(out)

modelList = [("U-Net v1 (full tiles)", s, f"unet-v1-full-seed{s}-best.pt") for s in seeds]
modelList += [("U-Net v2 (crops+flips)", s, f"unet-v2-seed{s}-best.pt") for s in seeds]
modelList += [("Pixel v2", 0, "pixel-v2-best.pt")]
modelList = [m for m in modelList if os.path.exists(f"{checkpointDir}/{m[2]}")]
for name, seed, fileName in modelList:
    print(f"{name:24s} seed {seed}: {fileName}")
"""),
("markdown", r"""
## 4. Scoring (same rules as Step 5)
- AP over all pixels that are not −1
- Threshold: max F1 over 0.05, 0.10, …, 0.95
- Area ratio = predicted fire pixels / true fire pixels (1 = right size)
"""),
("code", r"""
def computeAp(probs, y):
    keep = (y != -1).ravel()
    return float(average_precision_score(y.ravel()[keep] == 1, probs.ravel()[keep].astype(np.float32)))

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

def persistenceScores(x, y):
    # yes/no prediction: AP = precision * recall + fireRate * (1 - recall)
    today = (x[:, todayChannel] > 0.5).astype(np.float16)
    s = scoreAtThreshold(today, y, 0.5)
    keep = y != -1
    fireRate = (y == 1).sum() / max(int(keep.sum()), 1)
    return {"AP": s["Precision"] * s["Recall"] + fireRate * (1 - s["Recall"]), "threshold": 0.5, **s}
"""),
("markdown", r"""
## 5. Load the data
NDWS eval (for thresholds) and test (in-domain reference) from Step 3. WSTS tiles from Step 7, per year and tile set.
"""),
("code", r"""
ndws = {split: (np.load(f"{cleanDir}/{split}-x.npy", mmap_mode="r"), np.load(f"{cleanDir}/{split}-y.npy"))
        for split in ["eval", "test"]}
for split, (x, y) in ndws.items():
    print(f"NDWS {split}: {x.shape}, fire rate {100 * (y == 1).sum() / (y != -1).sum():.2f}%")

wsts = {}
for name in tileSetNames:
    for year in years:
        x = np.load(f"{wstsDir}/{year}/tiles-{name}-x.npy", mmap_mode="r")
        y = np.load(f"{wstsDir}/{year}/tiles-{name}-y.npy")
        meta = pd.read_csv(f"{wstsDir}/{year}/tiles-{name}-meta.csv")
        assert len(x) == len(y) == len(meta)
        wsts[(name, year)] = (x, y, meta)
    print(name, {year: len(wsts[(name, year)][1]) for year in years})
"""),
("markdown", r"""
### Stricter fire labels
Step 7 kept the share of each 1 km pixel that burns (`fireFrac`). A fire pixel with a share below the cut is set to −1 (not counted either way), so only clear fire pixels count as fire. Pixels with no fire stay 0.
"""),
("code", r"""
def strictLabels(name, year, cut):
    x, y, meta = wsts[(name, year)]
    out = y.copy()
    cache = {}
    for i, row in enumerate(meta.itertuples()):
        if row.fireId not in cache:
            data = np.load(f"{wstsDir}/{year}/{row.fireId}.npz")
            cache = {row.fireId: (data["fireFrac"], [str(d) for d in data["dates"]])}
        frac, dates = cache[row.fireId]
        t = dates.index(str(row.dateToday)) + 1          # tomorrow
        f = frac[t].astype(np.float32)
        size = y.shape[1]
        rs, re = max(row.row0, 0), min(row.row0 + size, f.shape[0])
        cs, ce = max(row.col0, 0), min(row.col0 + size, f.shape[1])
        tile = np.zeros((size, size), np.float32)
        tile[rs - row.row0:re - row.row0, cs - row.col0:ce - row.col0] = f[rs:re, cs:ce]
        out[i][(y[i] == 1) & (tile < cut)] = -1
    return out

strictY = {}
for cut in strictCuts:
    for name in tileSetNames:
        for year in years:
            strictY[(cut, name, year)] = strictLabels(name, year, cut)
    kept = sum((strictY[(cut, "random", yr)] == 1).sum() for yr in years)
    total = sum((wsts[("random", yr)][1] == 1).sum() for yr in years)
    print(f"cut {cut}: {kept}/{total} fire pixels kept ({100 * kept / total:.0f}%)")
"""),
("markdown", r"""
## 6. Score everything
For each model: predict NDWS eval → pick threshold → score NDWS test, NDWS test without population, and every WSTS set/year.
"""),
("code", r"""
def allYears(name, labels=None):
    x = np.concatenate([np.asarray(wsts[(name, yr)][0]) for yr in years])
    y = np.concatenate([wsts[(name, yr)][1] if labels is None else labels[yr] for yr in years])
    return x, y

rows = []
start = time.time()
for modelName, seed, fileName in modelList:
    model = loadModel(fileName)
    evalProbs = predictArray(model, ndws["eval"][0])
    threshold = pickThreshold(evalProbs, ndws["eval"][1])
    base = {"model": modelName, "seed": seed}

    testX, testY = ndws["test"]
    rows.append({**base, "data": "NDWS test", "set": "-", "year": "-", "label": "any",
                 **fullScores(predictArray(model, testX), testY, threshold)})
    noPop = np.array(testX, dtype=np.float32)
    noPop[:, populationChannel] = 0
    rows.append({**base, "data": "NDWS test, population = 0", "set": "-", "year": "-", "label": "any",
                 **fullScores(predictArray(model, noPop), testY, threshold)})
    del noPop

    for name in tileSetNames:
        probsPerYear = {yr: predictArray(model, wsts[(name, yr)][0]) for yr in years}
        for year in years + ["all"]:
            if year == "all":
                probs = np.concatenate([probsPerYear[yr] for yr in years])
                y = np.concatenate([wsts[(name, yr)][1] for yr in years])
            else:
                probs, y = probsPerYear[year], wsts[(name, year)][1]
            rows.append({**base, "data": "WSTS", "set": name, "year": year, "label": "any",
                         **fullScores(probs, y, threshold)})
            if year == "all":
                rows.append({**base, "data": "WSTS (oracle threshold)", "set": name, "year": year, "label": "any",
                             **fullScores(probs, y, pickThreshold(probs, y))})
                for cut in strictCuts:
                    ys = np.concatenate([strictY[(cut, name, yr)] for yr in years])
                    rows.append({**base, "data": "WSTS", "set": name, "year": year, "label": f"share>={cut}",
                                 **fullScores(probs, ys, threshold)})
    print(f"{modelName} seed {seed}: threshold {threshold:.2f} | {(time.time() - start) / 60:.1f} min")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

# persistence on the same data
base = {"model": "Persistence", "seed": 0}
rows.append({**base, "data": "NDWS test", "set": "-", "year": "-", "label": "any", **persistenceScores(*ndws["test"])})
for name in tileSetNames:
    for year in years + ["all"]:
        x, y = allYears(name) if year == "all" else wsts[(name, year)][:2]
        rows.append({**base, "data": "WSTS", "set": name, "year": year, "label": "any", **persistenceScores(x, y)})
        if year == "all":
            for cut in strictCuts:
                ys = np.concatenate([strictY[(cut, name, yr)] for yr in years])
                rows.append({**base, "data": "WSTS", "set": name, "year": year, "label": f"share>={cut}",
                             **persistenceScores(x, ys)})

results = pd.DataFrame(rows)
results["year"] = results["year"].astype(str)
results.to_csv(f"{outDir}/results-per-seed.csv", index=False)
print("Saved", len(results), "rows")
"""),
("markdown", r"""
## 7. Main table: mean ± std over seeds
"""),
("code", r"""
metrics = ["AP", "Precision", "Recall", "F1", "Area ratio", "threshold"]
keys = ["model", "data", "set", "year", "label"]
summary = results.groupby(keys, sort=False)[metrics].agg(["mean", "std"])
summary.columns = [f"{m} {s}" for m, s in summary.columns]
summary = summary.reset_index()
summary.to_csv(f"{outDir}/results-summary.csv", index=False)

def meanStd(row, m):
    sd = row[f"{m} std"]
    return f"{row[f'{m} mean']:.3f}" + ("" if pd.isna(sd) else f" ± {sd:.3f}")

view = summary[keys].copy()
for m in ["AP", "Precision", "Recall", "F1", "Area ratio"]:
    view[m] = summary.apply(lambda r: meanStd(r, m), axis=1)

print("In-domain (NDWS test) vs transfer (WSTS, all years, any-fire label, NDWS threshold)")
mainView = view[((view.data == "NDWS test") | ((view.data == "WSTS") & (view.year == "all") & (view.label == "any")))]
display(mainView.sort_values(["data", "set", "model"]).reset_index(drop=True))
mainView.to_csv(f"{outDir}/main-table.csv", index=False)
"""),
("markdown", r"""
## 8. AP per year (any-fire label, NDWS threshold)
"""),
("code", r"""
perYear = summary[(summary.data == "WSTS") & (summary.label == "any")]
apTable = perYear.pivot_table(index=["set", "model"], columns="year", values="AP mean", sort=False).round(3)
display(apTable)
apTable.to_csv(f"{outDir}/ap-per-year.csv")

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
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
plt.suptitle("NDWS-trained models on WildfireSpreadTS (mean ± std over seeds)")
plt.tight_layout()
plt.savefig(f"{outDir}/ap-per-year.png", dpi=120)
plt.show()
"""),
("markdown", r"""
## 9. Extra checks
- **Threshold gap**: NDWS threshold vs oracle threshold picked on WSTS
- **Stricter label**: does AP change a lot when tiny fire pixels are left out?
- **Population**: NDWS test with population set to 0
"""),
("code", r"""
allRows = view[(view.year.isin(["all", "-"]))]
print("Threshold gap (all years)")
display(allRows[allRows.data.str.startswith("WSTS") & (allRows.label == "any")]
        .sort_values(["set", "model", "data"]).reset_index(drop=True))
print("Stricter fire label (all years, NDWS threshold)")
display(allRows[(allRows.data == "WSTS")].sort_values(["set", "model", "label"]).reset_index(drop=True))
print("Missing population channel")
display(allRows[allRows.data.str.startswith("NDWS")].sort_values(["model", "data"]).reset_index(drop=True))
"""),
("markdown", r"""
## 10. Look at a few predictions (seed 0 models, random tiles)
"""),
("code", r"""
rng = np.random.default_rng(0)
name, year = "random", 2020
x, y, meta = wsts[(name, year)]
picks = sorted(rng.choice(np.nonzero((y == 1).any((1, 2)))[0], size=4, replace=False))
shown = [m for m in modelList if m[1] == 0]
fig, axes = plt.subplots(len(picks), 2 + len(shown), figsize=(2.2 * (2 + len(shown)), 2.2 * len(picks)))
preds = {m[0]: predictArray(loadModel(m[2]), x[picks]) for m in shown}
for r, i in enumerate(picks):
    axes[r, 0].imshow(np.asarray(x[i, todayChannel], np.float32), cmap="Reds", vmin=0, vmax=1)
    axes[r, 1].imshow(y[i], cmap="Reds", vmin=-1, vmax=1)
    for k, m in enumerate(shown):
        axes[r, 2 + k].imshow(preds[m[0]][r].astype(np.float32), cmap="Reds", vmin=0, vmax=1)
    for ax in axes[r]:
        ax.axis("off")
for k, title in enumerate(["fire today", "fire tomorrow"] + [m[0] for m in shown]):
    axes[0, k].set_title(title, fontsize=8)
plt.tight_layout()
plt.savefig(f"{outDir}/example-predictions.png", dpi=110)
plt.show()

json.dump({"models": [m[2] for m in modelList], "years": years, "sets": tileSetNames,
           "tilesPerSet": {n: int(sum(len(wsts[(n, yr)][1]) for yr in years)) for n in tileSetNames}},
          open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files in", outDir, ":", sorted(os.listdir(outDir)))
"""),
]

makeNotebook(step8, f"{outFolder}/wildfire-step-8-ndws-models-on-wsts.ipynb")
print("written")
