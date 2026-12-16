"""Builds the Step 24 notebook: simple (non-deep) baselines and an error analysis.

A. Logistic regression and gradient-boosted trees on per-pixel inputs (the 14 NDWS channels plus
   distance to today's fire and burning neighbours), trained on NDWS, tested on NDWS test and on
   WSTS, with and without the running check-then-re-tune of Step 23.
B. Error analysis on WSTS 2021: F1 and area error by fire size today, days since ignition, and
   growing against dying fires, for persistence, the NDWS model (own threshold and running check)
   and the home model trained on WSTS 2018-2020.

It reuses the Step 23 cells (data, models, helpers). Only the simple baselines are trained (CPU, minutes).
Usage: python buildStep24.py <outFolder>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from buildStep23 import step23, makeNotebook  # noqa: E402

c23 = {k: text for k, (kind, text) in enumerate(step23)}

settings = c23[2].replace('outDir = "/kaggle/working/step23"', 'outDir = "/kaggle/working/step24"')
settings += r"""
# simple baselines
pixelSeeds = [0, 1, 2]          # each seed draws its own training pixels
negativeShare = 0.05            # keep all fire pixels and this share of the other pixels (corrected later)
maxDistance = 10                # distance to today's fire, capped (km)
"""

step24 = [
("markdown", r"""
# Wildfire Step 24: simple baselines and an error analysis

Two more reviewer questions:

**A. Would a simple model do as well?** Environmental modelling readers expect a non-deep baseline. We train **logistic regression** and **gradient-boosted trees** (scikit-learn `HistGradientBoostingClassifier`) on single pixels. Inputs: the same 14 NDWS channels plus three fire-shape inputs (distance to today's fire, burning pixels in the 3×3 and 5×5 neighbourhood). Training data: all fire pixels of NDWS train and 5% of the other pixels (the probabilities are corrected for this sampling). Three seeds, each with its own pixel sample. The threshold is chosen on NDWS eval, as for the networks. Tested on NDWS test and on all WSTS random tiles, with and without the running check-then-re-tune of Step 23.

**B. What do the errors look like?** On WSTS 2021 (where a home model exists), F1 and area error (predicted minus true fire area, km² per tile) by:
- fire size today (small / medium / large burning area, cut at thirds),
- days since the fire's first mapped day,
- growing against dying fires (tomorrow's area larger or smaller than today's; uses labels, for analysis only).

**Inputs:** `wildfire-step-3-look-at-data`, `wildfire-step-7-match-wsts-to-ndws`, `wildfire-step-10-stage2-our-models`, `wildfire-step-13-more-transfer-directions`. GPU T4, Internet ON. About 1 hour.
"""),
("markdown", "## 1. Settings"),
("code", settings),
("code", c23[3]),
("markdown", "## 2. Data, fire behaviour, models and helpers (as in Step 23)"),
("code", c23[5]),
("code", c23[7]),
("code", c23[8]),
("code", c23[10]),
("code", c23[12]),
("code", c23[14]),
("code", c23[16]),
("code", c23[18]),
("markdown", r"""
## 3. Pixel inputs for the simple models

Per pixel: 14 channels, distance to today's fire (chessboard steps, capped at 10 km), and burning pixels in the 3×3 and 5×5 window. Computed on the GPU in batches.
"""),
("code", r"""
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier

featureNames = list(channelNames) + ["distance to fire", "burning 3x3", "burning 5x5"]

def pixelFeatures(x, size=256):
    # (tiles, 14, 64, 64) -> (tiles, 64, 64, 17) float32
    out = np.zeros((len(x), 64, 64, len(featureNames)), np.float32)
    for i in range(0, len(x), size):
        xb = torch.from_numpy(np.asarray(x[i:i + size], dtype=np.float32)).to(device)
        today = (xb[:, todayChannel:todayChannel + 1] > 0.5).float()
        dist = torch.full_like(today, float(maxDistance))
        grown = today
        dist[today > 0] = 0
        for step in range(1, maxDistance):
            grown = F.max_pool2d(grown, 3, stride=1, padding=1)
            dist = torch.where((grown > 0) & (dist == maxDistance), torch.full_like(dist, float(step)), dist)
        n3 = F.avg_pool2d(today, 3, stride=1, padding=1, count_include_pad=True) * 9
        n5 = F.avg_pool2d(today, 5, stride=1, padding=2, count_include_pad=True) * 25
        allF = torch.cat([xb, dist, n3, n5], 1).permute(0, 2, 3, 1)
        out[i:i + size] = allF.cpu().numpy()
    return out

def trainingPixels(seed):
    rngP = np.random.default_rng(seed)
    xs, ys = [], []
    X, Y = ndws["train"]["x"], ndws["train"]["y"]
    for i in range(0, len(Y), 1024):
        f = pixelFeatures(X[i:i + 1024])
        y = np.asarray(Y[i:i + 1024])
        keep = (y == 1) | ((y == 0) & (rngP.random(y.shape) < negativeShare))
        xs.append(f[keep]); ys.append(y[keep])
    return np.concatenate(xs), np.concatenate(ys).astype(np.int8)

def pixelLogits(clf, x, size=512):
    out = np.zeros((len(x), 64, 64), np.float32)
    for i in range(0, len(x), size):
        f = pixelFeatures(x[i:i + size])
        p = clf.predict_proba(f.reshape(-1, f.shape[-1]))[:, 1].clip(1e-7, 1 - 1e-7)
        out[i:i + size] = (np.log(p / (1 - p)) + np.log(negativeShare)).reshape(-1, 64, 64)   # undo the sampling
    return out.clip(-30, 30)
"""),
("markdown", "## 4. Part A: train and score the simple models (and FireUNet-M for comparison)"),
("code", r"""
evalIdx = wstsPick(np.ones(len(wmeta), bool))           # all WSTS random tiles, 2018-2021
wsts = {"x": wx[evalIdx], "y": wy[evalIdx]}
wsts["keep"] = wsts["y"] != -1
wsts["fire"] = (wsts["y"] == 1) & wsts["keep"]
wsts["today"] = (wsts["x"][:, todayChannel] > 0.5) & wsts["keep"]
wstsDay = dayKeyOf(evalIdx)
wstsSums = regionSums(evalIdx)
ndwsTest = targetData("NDWS test")
rate = sourceRates["NDWS"]

simpleRows = []
def scoreAll(modelName, seed, zN, zW, thr):
    pN, pW = sigmoid(zN), sigmoid(zW)
    stayEst, newEst = ratesWith(wstsSums, rate, shrinkPixels)
    pt = retune(zW, wsts["today"], wsts["keep"], stayEst, newEst)
    bT = binsOf(pt, wsts["keep"])
    kRun, _ = runningThreshold(bT, pt, wstsDay)
    gRun = runningGate(stayEst, newEst, rate, wstsDay, gateStay, gateRatio, minHistory)
    never = (pW >= thr) & wsts["keep"]
    check = np.where(gRun[:, None, None], bT >= kRun[:, None, None], never)
    simpleRows.append({"model": modelName, "seed": seed,
                       "NDWS AP": apOf(pN, ndwsTest["keep"], ndwsTest["fire"]),
                       "NDWS F1": f1Of(counts((pN >= thr) & ndwsTest["keep"], ndwsTest)),
                       "WSTS AP": apOf(pW, wsts["keep"], wsts["fire"]),
                       "WSTS stay AP": apOf(pW, wsts["keep"] & wsts["today"], wsts["fire"]),
                       "WSTS spread AP": apOf(pW, wsts["keep"] & ~wsts["today"], wsts["fire"]),
                       "WSTS F1 (own threshold)": f1Of(counts(never, wsts)),
                       "WSTS F1 (check, running)": f1Of(counts(check, wsts)),
                       "WSTS F1 (oracle, uses labels)": f1Of(counts((pW >= bestThreshold(pW, wsts["y"])) & wsts["keep"], wsts)),
                       "tiles re-tuned": float(gRun.mean())})
    print(simpleRows[-1])

simpleRows.append({"model": "Persistence", "seed": 0,
                   "NDWS F1": f1Of(counts(ndwsTest["today"], ndwsTest)), "WSTS F1 (own threshold)": f1Of(counts(wsts["today"], wsts)),
                   "WSTS F1 (check, running)": f1Of(counts(wsts["today"], wsts))})

evalY = ndws["eval"]["y"]
for seed in pixelSeeds:
    fX, fY = trainingPixels(seed)
    print(f"seed {seed}: {len(fY)} training pixels, fire share {fY.mean():.3f} ({(time.time() - start) / 60:.0f} min)")
    simple = {"Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)),
              "Gradient-boosted trees": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                                                       early_stopping=True, random_state=seed)}
    for name, clf in simple.items():
        clf.fit(fX, fY)
        thr = bestThreshold(sigmoid(pixelLogits(clf, ndws["eval"]["x"])), evalY)
        scoreAll(name, seed, pixelLogits(clf, ndwsTest["x"]), pixelLogits(clf, wsts["x"]), thr)
    del fX, fY

for source, arch, seed, path in models:
    if source == "NDWS" and arch == "FireUNet-M":
        m = loadModel(source, arch, seed, path)
        scoreAll("FireUNet-M", seed, logitsOf(m, ndwsTest["x"]), logitsOf(m, wsts["x"]), checkLogits[(source, arch, seed)])
        del m

simpleTable = pd.DataFrame(simpleRows)
simpleTable.to_csv(f"{outDir}/simple-baselines-per-seed.csv", index=False)
cols = [c for c in simpleTable.columns if c not in ("model", "seed")]
summary = simpleTable.groupby("model", sort=False)[cols].agg(["mean", "std"]).round(3)
summary.to_csv(f"{outDir}/simple-baselines.csv")
display(simpleTable.groupby("model", sort=False)[cols].mean().round(3))
"""),
("markdown", r"""
## 5. Part B: error analysis on WSTS 2021

Per tile: F1 counts and the area error (predicted minus true fire pixels; 1 pixel = 1 km²). Groups:
- **fire size today**: burning pixels today, cut at the thirds of WSTS 2021 tiles,
- **days since first mapped fire day**: 1–2, 3–5, 6–10, more than 10,
- **growing / dying**: tomorrow's burning area larger / smaller than today's (uses labels; for analysis only).
"""),
("code", r"""
def daysSinceStart(idx):
    out = np.zeros(len(idx), int)
    m = wmeta.iloc[idx].reset_index(drop=True)
    for (year, fireId), part in m.groupby(["year", "fireId"]):
        npz = np.load(f"{wstsDir}/{year}/{fireId}.npz")
        burningDay = npz["fireFrac"].astype(np.float32).reshape(len(npz["dates"]), -1).max(1) > 0
        dates = [str(dd)[:10] for dd in npz["dates"]]
        first = dates[int(np.argmax(burningDay))] if burningDay.any() else dates[0]
        for k, row in part.iterrows():
            out[k] = (datetime.date.fromisoformat(str(row.dateToday)[:10]) - datetime.date.fromisoformat(first)).days
    return out

tName = "WSTS 2021"
idx = targets[tName]
d = targetData(tName)
dayKey = dayKeyOf(idx)
sums = regionSums(idx)
todayArea = d["today"].sum(axis=(1, 2))
trueArea = d["fire"].sum(axis=(1, 2))
cuts = np.quantile(todayArea, [1 / 3, 2 / 3])
sizeGroup = np.where(todayArea <= cuts[0], "small", np.where(todayArea <= cuts[1], "medium", "large"))
age = daysSinceStart(idx)
ageGroup = pd.cut(age, [-1, 2, 5, 10, 10 ** 6], labels=["1-2 days", "3-5 days", "6-10 days", "over 10 days"]).astype(str)
trend = np.where(trueArea > todayArea, "growing", np.where(trueArea < todayArea, "dying", "same size"))

preds = {"Persistence": [d["today"]]}
for source, arch, seed, path in models:
    if arch != "FireUNet-M" or source not in ("NDWS", "WSTS 2018-2020"):
        continue
    m = loadModel(source, arch, seed, path)
    z = logitsOf(m, d["x"])
    del m
    p = sigmoid(z)
    never = (p >= checkLogits[(source, arch, seed)]) & d["keep"]
    if source == "NDWS":
        stayEst, newEst = ratesWith(sums, rate, shrinkPixels)
        pt = retune(z, d["today"], d["keep"], stayEst, newEst)
        bT = binsOf(pt, d["keep"])
        kRun, _ = runningThreshold(bT, pt, dayKey)
        g = runningGate(stayEst, newEst, rate, dayKey, gateStay, gateRatio, minHistory)
        preds.setdefault("NDWS model, own threshold", []).append(never)
        preds.setdefault("NDWS model, check then re-tune", []).append(np.where(g[:, None, None], bT >= kRun[:, None, None], never))
    else:
        preds.setdefault("Home model (WSTS 2018-2020)", []).append(never)

errorRows = []
for groupName, labels in [("fire size today", sizeGroup), ("days since start", ageGroup), ("trend", trend),
                          ("all tiles", np.array(["all"] * len(idx)))]:
    for g in pd.unique(labels):
        sel = labels == g
        for modelName, plist in preds.items():
            f1s, signed, absolute = [], [], []
            for pr in plist:
                cc = counts(pr[sel], {k: v[sel] for k, v in d.items() if k in ("fire", "keep")})
                f1s.append(f1Of(cc))
                err = pr[sel].sum(axis=(1, 2)) - trueArea[sel]
                signed.append(err.mean()); absolute.append(np.abs(err).mean())
            errorRows.append({"grouping": groupName, "group": g, "tiles": int(sel.sum()), "model": modelName,
                              "F1": np.mean(f1s), "F1 sd": np.std(f1s, ddof=1) if len(f1s) > 1 else 0.0,
                              "area error km2 (signed)": np.mean(signed), "area error km2 (absolute)": np.mean(absolute),
                              "true area km2": float(trueArea[sel].mean())})
errors = pd.DataFrame(errorRows).round(3)
errors.to_csv(f"{outDir}/error-analysis.csv", index=False)
display(errors.pivot_table(index=["grouping", "group", "tiles"], columns="model", values="F1").round(3))
display(errors.pivot_table(index=["grouping", "group"], columns="model", values="area error km2 (signed)").round(1))
json.dump({"pixelSeeds": pixelSeeds, "negativeShare": negativeShare, "sizeCuts": [float(c) for c in cuts],
           "hours": (time.time() - start) / 3600}, open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files:", sorted(os.listdir(outDir)))
"""),
]

if __name__ == "__main__":
    outFolder = sys.argv[1]
    makeNotebook(step24, f"{outFolder}/wildfire-step-24-simple-baselines-and-errors.ipynb")
    print("written")
