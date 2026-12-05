"""Builds the Step 6b and Step 7 notebooks as .ipynb files."""
import json
import sys

outFolder = sys.argv[1]


def makeNotebook(cells, path):
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    for k, (kind, text) in enumerate(cells):
        text = text.strip("\n")
        lines = text.split("\n")
        source = [line + "\n" for line in lines[:-1]] + [lines[-1]]
        cell = {"cell_type": kind, "id": f"cell{k:02d}", "metadata": {}, "source": source}
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        nb["cells"].append(cell)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)


# ---------------------------------------------------------------- Step 6b
step6b = [
("markdown", r"""
# Wildfire Step 6b: Convert the WildfireSpreadTS fires that failed

**What happened:** the four Step 6 runs (`wsts-2018` … `wsts-2021`) ran at the same time. Zenodo then refused some reads with **"403 Forbidden"** (too many requests). Result:

| Year | Fires in the zip | Converted | Failed |
|---|---|---|---|
| 2018 | 176 | 148 | 28 |
| 2019 | 74 | 74 | 0 |
| 2020 | 201 | 201 | 0 |
| 2021 | 156 | 148 | 8 |

**This notebook** converts only the 36 failed fires, in exactly the same format as Step 6 (`float16`, shape `(days, 23, H, W)`, active fire → 1/0). It is gentler on Zenodo: 2 threads instead of 8, and longer waits after an error.

Step 7 reads the fires from all five notebooks (`wsts-2018` … `wsts-2021` + this one), so nothing needs to be copied or merged by hand.

**How to run:** Settings → **Internet ON**, Accelerator **None**. Save Version → **Save & Run All (Commit)**. Run it **alone** (no other Zenodo notebook at the same time). About 3 GB, roughly 15–30 minutes.
"""),
("markdown", "## 1. Settings: the failed fires (copied from the Step 6 logs)"),
("code", r"""
missingFires = {
    2018: ["fire_21458836", "fire_21997775", "fire_21997770", "fire_21999260", "fire_21804980",
           "fire_21890054", "fire_21890098", "fire_22258087", "fire_21693353", "fire_21889808",
           "fire_21890115", "fire_22343666", "fire_21890134", "fire_21459242", "fire_21690073",
           "fire_21890101", "fire_22257882", "fire_21889672", "fire_21890643", "fire_21889953",
           "fire_21889947", "fire_21690064", "fire_21999354", "fire_21890003", "fire_21890063",
           "fire_21998157", "fire_22141683", "fire_21997854"],
    2021: ["fire_25295818", "fire_25548047", "fire_25294998", "fire_25204900", "fire_25295934",
           "fire_25295837", "fire_25204877", "fire_25548182"],
}
numWorkers = 2                # fewer parallel reads than Step 6 (8), to avoid "403 Forbidden"
zipUrl = "https://zenodo.org/records/8006177/files/WildfireSpreadTS.zip?download=1"
outRoot = "/kaggle/working/wsts"
print({year: len(fires) for year, fires in missingFires.items()}, "fires to convert")
"""),
("code", "!pip install -q remotezip rasterio"),
("code", r"""
import os, json, time, threading
import numpy as np
from rasterio.io import MemoryFile
from remotezip import RemoteZip
from concurrent.futures import ThreadPoolExecutor, as_completed

bandNames = ["M11", "I2", "I1", "NDVI", "EVI2", "precip", "windSpeed", "windDir", "tempMin", "tempMax",
             "erc", "humidity", "slope", "aspect", "elevation", "pdsi", "landCover", "precipForecastSum",
             "windSpeedForecast", "windDirForecast", "tempForecast", "humidityForecast", "activeFire"]
fireBand = bandNames.index("activeFire")
for year in missingFires:
    os.makedirs(f"{outRoot}/{year}", exist_ok=True)
"""),
("markdown", "## 2. Find the daily images of these fires in the zip"),
("code", r"""
with RemoteZip(zipUrl) as z:
    allTifs = [f.filename for f in z.infolist() if f.filename.endswith(".tif")]

filesPerFire = {}
for year, fires in missingFires.items():
    for fireId in fires:
        names = sorted(n for n in allTifs if n.split("/")[0] == str(year) and n.split("/")[1] == fireId)
        filesPerFire[(year, fireId)] = names
notFound = [key for key, names in filesPerFire.items() if not names]
print(f"{len(filesPerFire)} fires, {sum(len(v) for v in filesPerFire.values())} daily images")
print("Not found in the zip:", notFound if notFound else "none")
"""),
("markdown", r"""
## 3. Download + convert (same rules as Step 6)
- Each thread has its own connection. After an error it opens a new one and waits longer each time (20 s, 40 s, … up to 2 min)
- Fires that still fail are tried again one by one, after a 1-minute pause (up to 3 rounds)
- Finished fires are skipped, so you can rerun the cell
"""),
("code", r"""
threadData = threading.local()

def getZip():
    if not hasattr(threadData, "zip"):
        threadData.zip = RemoteZip(zipUrl)
    return threadData.zip

def readTif(name, tries=10):
    for attempt in range(tries):
        try:
            raw = getZip().read(name)
            with MemoryFile(raw) as mem, mem.open() as src:
                return src.read().astype(np.float32)
        except Exception:
            if attempt == tries - 1:
                raise
            if hasattr(threadData, "zip"):
                del threadData.zip
            time.sleep(min(20 * (attempt + 1), 120))

def convertFire(key):
    year, fireId = key
    outPath = f"{outRoot}/{year}/{fireId}.npy"
    names = filesPerFire[key]
    dates = [os.path.basename(n)[:-4] for n in names]
    if os.path.exists(outPath):
        return key, dates
    days = [readTif(n) for n in names]
    if len({d.shape for d in days}) > 1:
        raise ValueError(f"{fireId}: image size changes between days")
    stack = np.stack(days)                                   # (days, 23, H, W)
    fire = stack[:, fireBand]
    stack[:, fireBand] = np.where(np.isnan(fire), 0, fire > 0)
    np.save(outPath + ".tmp.npy", stack.astype(np.float16))
    os.replace(outPath + ".tmp.npy", outPath)
    return key, dates

start = time.time()
datesPerFire, todo = {}, [key for key in filesPerFire if filesPerFire[key]]
for attemptRound in range(4):
    if not todo:
        break
    if attemptRound > 0:
        print(f"Round {attemptRound + 1}: retrying {len(todo)} fires one by one after a 1-minute pause")
        time.sleep(60)
    failed = []
    with ThreadPoolExecutor(max_workers=numWorkers if attemptRound == 0 else 1) as pool:
        jobs = {pool.submit(convertFire, key): key for key in todo}
        for k, job in enumerate(as_completed(jobs), 1):
            try:
                key, dates = job.result()
                datesPerFire[key] = dates
            except Exception as error:
                failed.append(jobs[job])
                print("  failed:", jobs[job], str(error)[:120])
            if k % 5 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} fires | {(time.time() - start) / 60:.0f} min")
    todo = failed

for year in missingFires:
    yearDates = {fireId: dates for (y, fireId), dates in datesPerFire.items() if y == year}
    json.dump(yearDates, open(f"{outRoot}/{year}/dates.json", "w"))
    json.dump(bandNames, open(f"{outRoot}/{year}/bands.json", "w"))
print("Still failed after all rounds:", todo if todo else "none")
"""),
("markdown", "## 4. Check what was saved"),
("code", r"""
for year, fires in missingFires.items():
    saved = [f for f in fires if os.path.exists(f"{outRoot}/{year}/{f}.npy")]
    sizeGb = sum(os.path.getsize(f"{outRoot}/{year}/{f}.npy") for f in saved) / 1e9
    print(f"{year}: {len(saved)}/{len(fires)} fires saved, {sizeGb:.2f} GB")
    for f in saved[:3]:
        print("   ", f, np.load(f"{outRoot}/{year}/{f}.npy", mmap_mode="r").shape)
"""),
("markdown", r"""
**If some fires are still missing:** wait an hour (Zenodo's limit resets) and run cell 3 and 4 again. Finished fires are skipped.

**Next:** Step 7 attaches this notebook's output together with `wsts-2018` … `wsts-2021`.
"""),
]

# ---------------------------------------------------------------- Step 7
step7 = [
("markdown", r"""
# Wildfire Step 7: Make WildfireSpreadTS match NDWS

**Goal:** train on one benchmark and test on the other. For that, WildfireSpreadTS (WSTS) must look like NDWS to a model: the **same 14 input channels**, the **same 1 km pixels**, the **same 64 × 64 km tiles** and the **same scaling**.

**What this notebook does**
1. Reads every converted WSTS fire (Step 6 + Step 6b) and the NDWS scaling numbers (Step 3 `stats.json`)
2. Builds NDWS's 14 channels from WSTS bands, shrinks 375 m pixels to 1 km (area average), and scales with **NDWS training statistics**
3. Saves each fire at 1 km (`/kaggle/working/wsts1km/<year>/<fireId>.npz`)
4. Cuts **fixed test tiles** (day *t* inputs → day *t+1* fire) in two ways:
   - **random**: fire placed at a random spot in the tile (no center shortcut)
   - **centered**: tile centered on today's fire (like NDWS)
5. Checks: fire-location maps, persistence score, scaling check, and how much of the 1 km fire comes from tiny fires

**Inputs to attach** (+ Add Input → Your Work → Notebooks):
`wildfire-step-3-look-at-data`, `wsts-2018`, `wsts-2019`, `wsts-2020`, `wsts-2021`, and the Step 6b notebook.

Settings: **Internet OFF is fine**, Accelerator **None**. Save & Run All (Commit). About 30–60 minutes (mostly reading 46 GB).
"""),
("markdown", "## 1. Settings"),
("code", r"""
inputRoot = "/kaggle/input"
outDir = "/kaggle/working/wsts1km"
tileSize = 64                 # 64 x 64 km, same as NDWS
sourceRes = 375               # WSTS pixel size (m)
targetRes = 1000              # NDWS pixel size (m)
years = [2018, 2019, 2020, 2021]
expectedFires = {2018: 176, 2019: 74, 2020: 201, 2021: 156}
seed = 0
"""),
("code", r"""
import os, glob, json, time, datetime
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt

for year in years:
    os.makedirs(f"{outDir}/{year}", exist_ok=True)
"""),
("markdown", r"""
## 2. Find the inputs
If a year has fewer fires than expected, a notebook is not attached (or Step 6b did not finish). The notebook still runs, but tells you which fires are missing.
"""),
("code", r"""
statsFiles = glob.glob(f"{inputRoot}/**/clean/stats.json", recursive=True)
assert statsFiles, "Step 3 output not found: + Add Input -> Your Work -> Notebooks -> wildfire-step-3-look-at-data"
ndws = json.load(open(statsFiles[0]))
ndwsChannels, ndwsStats = ndws["channels"], ndws["stats"]
print("NDWS channels:", ndwsChannels)

firePaths = {}
for path in sorted(glob.glob(f"{inputRoot}/**/wsts/*/fire_*.npy", recursive=True)):
    if path.endswith(".tmp.npy"):
        continue
    year, fireId = int(os.path.basename(os.path.dirname(path))), os.path.basename(path)[:-4]
    firePaths.setdefault((year, fireId), path)

datesPerFire = {}
for path in glob.glob(f"{inputRoot}/**/wsts/*/dates.json", recursive=True):
    datesPerFire.update(json.load(open(path)))
bandFiles = glob.glob(f"{inputRoot}/**/wsts/*/bands.json", recursive=True)
assert bandFiles, "No WSTS output found: attach wsts-2018 ... wsts-2021 and Step 6b"
bandNames = json.load(open(bandFiles[0]))
bandIndex = {name: b for b, name in enumerate(bandNames)}

for year in years:
    found = sum(1 for (y, _) in firePaths if y == year)
    note = "" if found == expectedFires[year] else "  <-- missing fires"
    print(f"{year}: {found}/{expectedFires[year]} fires{note}")
noDates = [f for (_, f) in firePaths if f not in datesPerFire]
assert not noDates, f"No dates for {noDates[:5]}"
"""),
("markdown", r"""
## 3. Channel matching rules

| NDWS channel | From WSTS band | How |
|---|---|---|
| elevation, vs, tmmn, tmmx, sph, pr, pdsi, NDVI, erc | elevation, windSpeed, tempMin, tempMax, humidity, precip, pdsi, NDVI, erc | area average to 1 km, then **NDWS** clip + z-score |
| windSin, windCos | windDir (degrees clockwise from north, same as NDWS `th`) | sin / cos at 375 m, area average, rescale to length 1 |
| population | (not in WSTS) | 0 = NDWS average. A model can also drop this channel |
| fireToday | activeFire | 1 km pixel = fire if **any** 375 m pixel inside it is on fire |
| noDataToday | (WSTS has no "no data" fire value) | 0 |

The units already match (checked in Step 6): Kelvin, kg/kg, mm, NDVI × 10,000, wind in m/s.

**Known difference (write it in the paper):** NDWS fire comes from MODIS (1 km pixels), WSTS fire from VIIRS (375 m). VIIRS sees smaller fires, so "any fire" at 1 km can make WSTS fires look a bit bigger. We keep the **fire fraction** too, so we can test a stricter rule later.
"""),
("code", r"""
sourceBand = {"elevation": "elevation", "vs": "windSpeed", "tmmn": "tempMin", "tmmx": "tempMax",
              "sph": "humidity", "pr": "precip", "pdsi": "pdsi", "NDVI": "NDVI", "erc": "erc"}
fireTodayIdx = ndwsChannels.index("fireToday")
windSinIdx, windCosIdx = ndwsChannels.index("windSin"), ndwsChannels.index("windCos")

def areaMean(image, outH, outW):
    # Area average that ignores NaN: (sum of values) / (share of valid pixels)
    valid = ~np.isnan(image)
    total = cv2.resize(np.where(valid, image, 0).astype(np.float32), (outW, outH), interpolation=cv2.INTER_AREA)
    share = cv2.resize(valid.astype(np.float32), (outW, outH), interpolation=cv2.INTER_AREA)
    return np.where(share > 1e-6, total / np.maximum(share, 1e-6), np.nan)

def scaleChannel(values, name):
    s = ndwsStats[name]
    z = (np.clip(values, s["low"], s["high"]) - s["mean"]) / s["std"]
    return np.nan_to_num(z, nan=0.0)          # missing -> 0 = NDWS average

def toOneKm(image):
    # image: (23, H, W) at 375 m  ->  x: (14, h, w) at 1 km, fireFrac: (h, w)
    H, W = image.shape[1:]
    h, w = max(1, round(H * sourceRes / targetRes)), max(1, round(W * sourceRes / targetRes))
    x = np.zeros((len(ndwsChannels), h, w), np.float32)
    for c, name in enumerate(ndwsChannels):
        if name in sourceBand:
            x[c] = scaleChannel(areaMean(image[bandIndex[sourceBand[name]]], h, w), name)
    windRad = np.deg2rad(image[bandIndex["windDir"]])
    windSin, windCos = areaMean(np.sin(windRad), h, w), areaMean(np.cos(windRad), h, w)
    length = np.hypot(windSin, windCos)
    x[windSinIdx] = np.nan_to_num(windSin / np.maximum(length, 1e-6))
    x[windCosIdx] = np.nan_to_num(windCos / np.maximum(length, 1e-6))
    fireFrac = np.nan_to_num(areaMean(image[bandIndex["activeFire"]], h, w))
    x[fireTodayIdx] = fireFrac > 0
    return x, fireFrac
"""),
("markdown", r"""
## 4. Convert every fire to 1 km
Each fire is saved as one `.npz` file with `x` (days, 14, h, w), `fireFrac` (days, h, w) and `dates`. Finished fires are skipped, so the cell can be rerun.
"""),
("code", r"""
start = time.time()
fireRows = []
for k, ((year, fireId), path) in enumerate(sorted(firePaths.items()), 1):
    outPath = f"{outDir}/{year}/{fireId}.npz"
    if not os.path.exists(outPath):
        source = np.load(path, mmap_mode="r")
        xs, fracs = [], []
        for d in range(source.shape[0]):
            x, frac = toOneKm(np.asarray(source[d], dtype=np.float32))
            xs.append(x.astype(np.float16))
            fracs.append(frac.astype(np.float16))
        np.savez(outPath + ".tmp.npz", x=np.stack(xs), fireFrac=np.stack(fracs),
                 dates=np.array(datesPerFire[fireId]))
        os.replace(outPath + ".tmp.npz", outPath)
    data = np.load(outPath)
    frac = data["fireFrac"].astype(np.float32)
    fireRows.append({"year": year, "fireId": fireId, "days": frac.shape[0],
                     "height": frac.shape[1], "width": frac.shape[2],
                     "firePixels": int((frac > 0).sum()),
                     "tinyFirePixels": int(((frac > 0) & (frac < 0.25)).sum())})
    if k % 50 == 0 or k == len(firePaths):
        print(f"{k}/{len(firePaths)} fires | {(time.time() - start) / 60:.0f} min")

fires = pd.DataFrame(fireRows)
fires.to_csv(f"{outDir}/fires-1km.csv", index=False)
sizeGb = sum(os.path.getsize(p) for p in glob.glob(f"{outDir}/*/*.npz")) / 1e9
print(f"Saved {len(fires)} fires, {sizeGb:.1f} GB")
display(fires.groupby("year")[["days", "height", "width"]].describe().round(0))
"""),
("markdown", r"""
## 5. Cut fixed test tiles (inputs on day *t*, fire on day *t+1*)
- Only pairs of **consecutive days**, and only days with **fire today** (we place the tile using today's fire, never tomorrow's, so the label does not leak into the tile position)
- **random**: pick a random fire pixel of today and put it at a random spot in the tile
- **centered**: put the middle of today's fire in the middle of the tile (like NDWS)
- If the image is smaller than 64 km, the empty part is filled with 0 (inputs) and **−1** (label = no data, masked out of scoring)
- Labels: 1 = fire, 0 = no fire, −1 = no data. Same as NDWS
"""),
("code", r"""
rng = np.random.default_rng(seed)

def placeWindow(anchor, size):
    # top-left corner so that `anchor` lands at a random spot, kept inside the image when possible
    if size <= tileSize:
        return int(rng.integers(size - tileSize, 1))
    start = anchor - int(rng.integers(0, tileSize))
    return int(np.clip(start, 0, size - tileSize))

def centerWindow(anchor, size):
    if size <= tileSize:
        return (size - tileSize) // 2
    return int(np.clip(anchor - tileSize // 2, 0, size - tileSize))

def cutTile(x, y, r0, c0):
    xt = np.zeros((x.shape[0], tileSize, tileSize), np.float16)
    yt = np.full((tileSize, tileSize), -1, np.int8)
    rs, re = max(r0, 0), min(r0 + tileSize, x.shape[1])
    cs, ce = max(c0, 0), min(c0 + tileSize, x.shape[2])
    xt[:, rs - r0:re - r0, cs - c0:ce - c0] = x[:, rs:re, cs:ce]
    yt[rs - r0:re - r0, cs - c0:ce - c0] = y[rs:re, cs:ce]
    return xt, yt

def consecutivePairs(dates):
    days = [datetime.date.fromisoformat(str(d)) for d in dates]
    return [t for t in range(1, len(days)) if (days[t] - days[t - 1]).days == 1]

tileSets, pairRows = {}, []
for year in years:
    sets = {"random": ([], [], []), "centered": ([], [], [])}
    for fireId in sorted(f for (y, f) in firePaths if y == year):
        data = np.load(f"{outDir}/{year}/{fireId}.npz")
        x, frac, dates = data["x"], data["fireFrac"], data["dates"]
        pairs = consecutivePairs(dates)
        withFire = [t for t in pairs if x[t - 1, fireTodayIdx].any()]
        pairRows.append({"year": year, "fireId": fireId, "days": len(dates), "pairs": len(pairs),
                         "pairsWithFireToday": len(withFire)})
        for t in withFire:
            today, tomorrow = x[t - 1], (frac[t] > 0).astype(np.int8)
            rows, cols = np.nonzero(today[fireTodayIdx])
            pick = int(rng.integers(0, len(rows)))
            windows = {"random": (placeWindow(rows[pick], x.shape[2]), placeWindow(cols[pick], x.shape[3])),
                       "centered": (centerWindow(int(round(rows.mean())), x.shape[2]),
                                    centerWindow(int(round(cols.mean())), x.shape[3]))}
            for name, (r0, c0) in windows.items():
                xt, yt = cutTile(today, tomorrow, r0, c0)
                sets[name][0].append(xt)
                sets[name][1].append(yt)
                sets[name][2].append({"fireId": fireId, "dateToday": str(dates[t - 1]), "row0": r0, "col0": c0})
    for name, (xl, yl, meta) in sets.items():
        tx, ty = np.stack(xl), np.stack(yl)
        np.save(f"{outDir}/{year}/tiles-{name}-x.npy", tx)
        np.save(f"{outDir}/{year}/tiles-{name}-y.npy", ty)
        pd.DataFrame(meta).to_csv(f"{outDir}/{year}/tiles-{name}-meta.csv", index=False)
        tileSets[(year, name)] = (tx, ty)
    print(f"{year}: {len(sets['random'][0])} tiles per set")

pairTable = pd.DataFrame(pairRows).groupby("year")[["days", "pairs", "pairsWithFireToday"]].sum()
pairTable["skippedNoFireToday"] = pairTable.pairs - pairTable.pairsWithFireToday
pairTable.to_csv(f"{outDir}/pairs-per-year.csv")
display(pairTable)
"""),
("markdown", r"""
## 6. Check A: where is tomorrow's fire inside the tiles?
Same numbers as NDWS Step 5 Test A: fire rate in the **middle 16 × 16 km** vs the **outer 8 km border**. NDWS: 8.42% vs 0.27% → **31.6×**.

We expect the **random** set to be much flatter than the **centered** set. It will not be perfectly flat (ratio 1×): a large fire placed near the tile edge is partly cut off, so the middle still gets a little more fire. What matters is the **gap between the two sets**, which shows how much of NDWS's 31.6× comes from how tiles are cut.
"""),
("code", r"""
def locationMap(ty):
    valid = ty != -1
    return (ty == 1).sum(0) / np.maximum(valid.sum(0), 1)

def middleVsBorder(rate):
    border = np.ones_like(rate, bool)
    border[8:-8, 8:-8] = False
    return rate[24:40, 24:40].mean(), rate[border].mean()

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
locationRows = []
for ax, name in zip(axes, ["random", "centered"]):
    ty = np.concatenate([tileSets[(y, name)][1] for y in years])
    rate = locationMap(ty)
    middle, border = middleVsBorder(rate)
    locationRows.append({"set": name, "tiles": len(ty), "middle%": 100 * middle, "border%": 100 * border,
                         "ratio": middle / max(border, 1e-9)})
    ax.imshow(rate, cmap="inferno")
    ax.set_title(f"{name}: middle/border = {middle / max(border, 1e-9):.1f}x", fontsize=10)
    ax.axis("off")
plt.suptitle("WSTS at 1 km: where tomorrow's fire is inside the tile (NDWS was 31.6x)")
plt.tight_layout()
plt.savefig(f"{outDir}/tile-fire-location.png", dpi=120)
plt.show()
locationTable = pd.DataFrame(locationRows).round(3)
locationTable.to_csv(f"{outDir}/tile-fire-location.csv", index=False)
display(locationTable)
"""),
("markdown", r"""
## 7. Check B: persistence on the tiles (our baseline)
"Tomorrow's fire = today's fire". For a yes/no prediction, AP = precision × recall + fire rate × (1 − recall). Pixels marked −1 are left out, as in NDWS.

NDWS test: persistence AP **0.107** (ours) / 0.115 (paper), P 0.357, R 0.273.
"""),
("code", r"""
def persistenceScores(tx, ty):
    today = tx[:, fireTodayIdx] > 0.5
    valid = ty != -1
    tomorrow = ty == 1
    tp = int((today & tomorrow & valid).sum())
    fp = int((today & ~tomorrow & valid).sum())
    fn = int((~today & tomorrow & valid).sum())
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    fireRate = (tp + fn) / max(int(valid.sum()), 1)
    return {"AP": precision * recall + fireRate * (1 - recall), "Precision": precision, "Recall": recall,
            "F1": 2 * precision * recall / max(precision + recall, 1e-9),
            "Area ratio": (tp + fp) / max(tp + fn, 1), "fireRate%": 100 * fireRate,
            "noDataPixels%": 100 * (1 - valid.mean())}

persistenceRows = []
for name in ["random", "centered"]:
    for year in years + ["all"]:
        if year == "all":
            tx = np.concatenate([tileSets[(y, name)][0] for y in years])
            ty = np.concatenate([tileSets[(y, name)][1] for y in years])
        else:
            tx, ty = tileSets[(year, name)]
        persistenceRows.append({"set": name, "year": year, "tiles": len(tx), **persistenceScores(tx, ty)})
persistenceTable = pd.DataFrame(persistenceRows).round(3)
persistenceTable.to_csv(f"{outDir}/persistence-tiles.csv", index=False)
display(persistenceTable)
"""),
("markdown", r"""
## 8. Check C: does the scaling match NDWS?
After NDWS scaling, NDWS training data has mean ≈ 0 and std ≈ 1 for each scaled channel. If a WSTS channel is far from that (for example mean above 1 or below −1), its units or its source differ and we must look closer before transfer tests.
"""),
("code", r"""
tx = np.concatenate([tileSets[(y, "random")][0] for y in years])
ty = np.concatenate([tileSets[(y, "random")][1] for y in years])
valid = ty != -1
scaleRows = []
for c, name in enumerate(ndwsChannels):
    values = tx[:, c][valid].astype(np.float32)
    row = {"channel": name, "mean": values.mean(), "std": values.std(),
           "p1": np.percentile(values, 1), "p99": np.percentile(values, 99)}
    if name in sourceBand:
        row["flag"] = "CHECK" if abs(row["mean"]) > 1 or not 0.3 < row["std"] < 3 else ""
    scaleRows.append(row)
scaleTable = pd.DataFrame(scaleRows).round(3).fillna("")
scaleTable.to_csv(f"{outDir}/scaling-check.csv", index=False)
display(scaleTable)
"""),
("markdown", r"""
## 9. Check D: how much of the 1 km fire comes from tiny fires?
A 1 km pixel counts as fire if any 375 m pixel in it burns. If many 1 km fire pixels have less than 25% of their area on fire, the "any" rule makes WSTS fires look bigger than MODIS-based NDWS fires.
"""),
("code", r"""
tiny = fires.groupby("year")[["firePixels", "tinyFirePixels"]].sum()
tiny["tinyShare%"] = 100 * tiny.tinyFirePixels / tiny.firePixels.clip(lower=1)
tiny.to_csv(f"{outDir}/tiny-fire-share.csv")
display(tiny.round(1))
"""),
("markdown", "## 10. Look at a few random tiles"),
("code", r"""
tx, ty = tileSets[(2020, "random")]
pick = np.random.default_rng(1).choice(len(tx), size=5, replace=False)
show = [("elevation", ndwsChannels.index("elevation"), "terrain"), ("NDVI", ndwsChannels.index("NDVI"), "Greens"),
        ("fire today", fireTodayIdx, "Reds"), ("fire tomorrow", None, "Reds")]
fig, axes = plt.subplots(len(show), len(pick), figsize=(3 * len(pick), 3 * len(show)))
for col, i in enumerate(pick):
    for row, (title, c, cmap) in enumerate(show):
        image = ty[i].astype(np.float32) if c is None else tx[i, c].astype(np.float32)
        if c is None:
            image[ty[i] == -1] = np.nan
        axes[row, col].imshow(image, cmap=cmap)
        axes[row, col].set_title(title, fontsize=9)
        axes[row, col].axis("off")
plt.tight_layout()
plt.savefig(f"{outDir}/example-tiles.png", dpi=100)
plt.show()
"""),
("markdown", "## 11. Save a short summary"),
("code", r"""
summary = {
    "firesPerYear": fires.groupby("year").size().to_dict(),
    "expectedFires": expectedFires,
    "tilesPerYear": {str(y): int(len(tileSets[(y, "random")][0])) for y in years},
    "channels": ndwsChannels,
    "rules": {"resample": "area average 375 m -> 1 km", "fire": "any 375 m fire pixel", "population": 0,
              "noDataToday": 0, "scaling": "NDWS train clip + z-score (stats.json)",
              "tiles": "anchored on today's fire only; random and centered sets"},
    "location": locationTable.to_dict("records"),
    "persistence": persistenceTable.to_dict("records"),
}
json.dump(summary, open(f"{outDir}/summary.json", "w"), indent=1, default=str)
print(json.dumps({k: summary[k] for k in ["firesPerYear", "tilesPerYear"]}, indent=1, default=str))
"""),
("markdown", r"""
## What to send back
1. Fires per year (cell 2) and the pairs table (cell 5)
2. **Check A**: middle/border ratio for the random and centered sets
3. **Check B**: persistence table (both sets, per year)
4. **Check C**: any channel flagged `CHECK`
5. **Check D**: tiny-fire share

**Next (Step 8): the first cross-benchmark test.** Load the NDWS v1 and v2 checkpoints (Step 5) and score them on these WSTS tiles, random vs centered. Expectation from NDWS: v1 drops on the random set, v2 does not.
"""),
]

makeNotebook(step6b, f"{outFolder}/wildfire-step-6b-wsts-missing-fires.ipynb")
makeNotebook(step7, f"{outFolder}/wildfire-step-7-match-wsts-to-ndws.ipynb")
print("written")
