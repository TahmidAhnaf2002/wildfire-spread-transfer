"""Builds the Step 22 notebook: test the trained models on new continents (AFSeq: South America,
Southern Europe, United States 2023-2026). No training.

Reuses the Step 13/14/18 cells. Usage: python buildStep22.py <outFolder>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from buildStep13 import step13, makeNotebook  # noqa: E402

code = {k: text for k, (kind, text) in enumerate(step13)}

settings = code[2].replace('outDir = "/kaggle/working/step13"', 'outDir = "/kaggle/working/step22"')
settings += r"""
gateStay, gateRatio = 0.10, 1.5   # the Step 14 check, unchanged
tileSize = 64                     # 64 x 64 km, as NDWS and WSTS
tileSeed = 0
regions = ["South America", "Southern Europe", "United States"]
"""
scoreHelpers = code[15].split("# which models may be scored")[0]
modelList = r"""
step13Dir = os.path.dirname(findOne("step13/checkpoints/WSTS-2018-2020-FireUNet-M-seed0-best.pt",
                                    "Attach wildfire-step-13-more-transfer-directions"))
models = []
for sourceName, arch in newRuns:
    for seed in seeds:
        models.append((sourceName, arch, seed, f"{step13Dir}/{sourceName.replace(' ', '-')}-{arch}-seed{seed}-best.pt"))
for runName, arch in ndwsRuns:
    for seed in seeds:
        models.append(("NDWS", arch, seed, f"{step10Dir}/{runName.replace(' ', '-')}-seed{seed}-best.pt"))
missing = [m[3] for m in models if not os.path.exists(m[3])]
assert not missing, f"Missing checkpoints: {missing[:3]}"
print(len(models), "models found")
"""

step22 = [
("markdown", r"""
# Wildfire Step 22: new continents (AFSeq)

So far every test region was in the United States (NDWS 2012-2020, WSTS 2018-2021). Here we test the **same trained models** on fires from **other continents**, taken from the AFSeq benchmark (Guillen et al., WACV 2027, CC BY 4.0):

- **South America**: Chile, Argentina, Bolivia
- **Southern Europe**: Portugal, Spain, France, Italy
- **United States** (2023-2026, newer than all our training data)

AFSeq gives daily VIIRS fire maps plus weather, land and vegetation layers at 200 m. We converted it on our own computer to our 1 km format (area average, as WSTS in Step 7) and uploaded only the small result. This notebook scales the inputs with the **NDWS** training statistics, cuts 64 × 64 km test tiles, and scores:

- persistence (tomorrow's fire = today's fire),
- every trained model (NDWS and WSTS, FireUNet-M and -L, 3 seeds) with its own source threshold ("never re-tune"),
- always re-tune, and the Step 14 **check-then-re-tune** (no labels: only the region's own past fire maps),
- the oracle threshold (uses labels, only as an upper limit).

**Inputs that AFSeq does not have** are set to 0 (the NDWS average): min and max temperature, drought index (pdsi), fire danger (erc), population, no-data flag. As a side check we also fill min and max temperature with AFSeq's daily mean air temperature.

**Inputs:** `wildfire-step-3-look-at-data`, `wildfire-step-7-match-wsts-to-ndws`, `wildfire-step-10-stage2-our-models`, `wildfire-step-13-more-transfer-directions`, `afseq-1km` (our converted AFSeq). GPU T4. No training.
"""),
("markdown", "## 1. Settings"),
("code", settings),
("code", code[3]),
("markdown", "## 2. NDWS and WSTS data (as in Step 13; needed for the source thresholds and source rates)"),
("code", code[5]),
("code", code[7]),
("markdown", "## 3. Model code and the trained models (Steps 10 and 13)"),
("code", code[9]),
("code", modelList),
("markdown", "## 4. Re-tuning code (as in Steps 13 and 14) and the source thresholds"),
("code", code[13]),
("code", scoreHelpers),
("markdown", r"""
## 5. AFSeq: scale the inputs and cut test tiles

| NDWS channel | From AFSeq | How |
|---|---|---|
| elevation | DEM elevation (m) | area average to 1 km |
| vs | ERA5 wind speed (m/s) | area average |
| windSin, windCos | ERA5 wind direction (degrees, where the wind comes from, same as NDWS `th`) | sin / cos, area average, length 1 |
| sph | from ERA5 dew point and surface pressure | specific humidity (kg/kg) |
| pr | CHIRPS daily rain (mm) | area average |
| NDVI | MODIS NDVI × 10,000 | area average |
| fireToday | VIIRS active fire (200 m) | 1 km pixel = fire if **any** 200 m pixel inside is on fire |
| tmmn, tmmx, pdsi, erc, population, noDataToday | (not in AFSeq) | 0 = NDWS average |

All values are clipped and z-scored with the **NDWS** training statistics, as in Step 7. Tiles: only consecutive day pairs with fire today; a random fire pixel of today is put at a random spot in the tile (the "random" set of Step 7). Parts of the tile outside the AFSeq window get label −1 (masked).
"""),
("code", r"""
afDir = os.path.dirname(findOne("afseq1km/afseq-fires.csv", "Attach afseq-1km"))
afFires = pd.read_csv(f"{afDir}/afseq-fires.csv")
afFires = afFires[(afFires.days > 0) & afFires.region.isin(regions)].reset_index(drop=True)
ndwsStats = json.load(open(f"{cleanDir}/stats.json"))["stats"]
rawFor = {"elevation": "elevation", "vs": "windSpeed", "sph": "specificHumidity", "pr": "precip", "NDVI": "NDVI"}

def scaleRaw(values, name):
    s = ndwsStats[name]
    return np.nan_to_num((np.clip(values, s["low"], s["high"]) - s["mean"]) / s["std"], nan=0.0)

def toNdws(raw, frac, rawNames, fillTemp=False):
    # raw: (8, h, w) physical units  ->  (14, h, w) NDWS channels
    x = np.zeros((len(channelNames), raw.shape[1], raw.shape[2]), np.float32)
    for c, name in enumerate(channelNames):
        if name in rawFor:
            x[c] = scaleRaw(raw[rawNames.index(rawFor[name])], name)
        elif name in ("tmmn", "tmmx") and fillTemp:
            x[c] = scaleRaw(raw[rawNames.index("airTempMean")], name)
    x[sinChannel] = np.nan_to_num(raw[rawNames.index("windSin")])
    x[cosChannel] = np.nan_to_num(raw[rawNames.index("windCos")])
    x[todayChannel] = frac > 0
    return x

rng = np.random.default_rng(tileSeed)

def placeWindow(anchor, size):
    if size <= tileSize:
        return int(rng.integers(size - tileSize, 1))
    return int(np.clip(anchor - int(rng.integers(0, tileSize)), 0, size - tileSize))

def cutTile(x, y, r0, c0):
    xt = np.zeros((x.shape[0], tileSize, tileSize), np.float16)
    yt = np.full((tileSize, tileSize), -1, np.int8)
    rs, re = max(r0, 0), min(r0 + tileSize, x.shape[1])
    cs, ce = max(c0, 0), min(c0 + tileSize, x.shape[2])
    xt[:, rs - r0:re - r0, cs - c0:ce - c0] = x[:, rs:re, cs:ce]
    yt[rs - r0:re - r0, cs - c0:ce - c0] = y[rs:re, cs:ce]
    return xt, yt

xs, xsTemp, ys, metaRows, afPairRows = [], [], [], [], []
for row in afFires.itertuples():
    npz = np.load(f"{afDir}/{row.event}.npz")
    raw, frac = npz["raw"].astype(np.float32), np.nan_to_num(npz["fireFrac"].astype(np.float32))
    rawNames = [str(n) for n in npz["rawNames"]]
    days = [datetime.date.fromisoformat(str(d)) for d in npz["dates"]]
    for t in range(1, len(days)):
        if (days[t] - days[t - 1]).days != 1:
            continue
        before, after = frac[t - 1] > 0, frac[t] > 0
        if not before.any():
            continue
        afPairRows.append({"fire": row.event, "year": days[t].year, "date": days[t], "burning": int(before.sum()),
                           "stayed": int((before & after).sum()), "new": int((after & ~before).sum())})
        rr, cc = np.nonzero(before)
        k = int(rng.integers(0, len(rr)))
        r0, c0 = placeWindow(rr[k], frac.shape[1]), placeWindow(cc[k], frac.shape[2])
        xt, yt = cutTile(toNdws(raw[t - 1], frac[t - 1], rawNames), after.astype(np.int8), r0, c0)
        xtT, _ = cutTile(toNdws(raw[t - 1], frac[t - 1], rawNames, fillTemp=True), after.astype(np.int8), r0, c0)
        xs.append(xt); xsTemp.append(xtT); ys.append(yt)
        metaRows.append({"fire": row.event, "region": row.region, "country": row.country, "year": days[t - 1].year,
                         "dateToday": str(days[t - 1]), "row0": r0, "col0": c0})
ax, axTemp, ay = np.stack(xs), np.stack(xsTemp), np.stack(ys)
ameta = pd.DataFrame(metaRows)
afPairs = pd.DataFrame(afPairRows)
del xs, xsTemp, ys
tileTable = ameta.groupby("region").agg(fires=("fire", "nunique"), tiles=("fire", "size"))
tileTable["fires in AFSeq"] = afFires.groupby("region").size()
tileTable.to_csv(f"{outDir}/afseq-tiles.csv")
display(tileTable)
display(ameta.groupby(["region", "country"]).size().rename("tiles"))
"""),
("markdown", r"""
## 6. How different are the new regions?
Fire behaviour (stay rate, new fire per burning pixel) and the average input value on burning-area tiles, in NDWS z-score units (0 = NDWS average).
"""),
("code", r"""
afTargets = {f"AFSeq {r}": np.where(ameta.region.values == r)[0] for r in regions}
bRows = [{"group": "NDWS train", **sourceRates["NDWS"]}, {"group": "WSTS 2018-2020 (train)", **sourceRates["WSTS 2018-2020"]}]
for name, idx in afTargets.items():
    bRows.append({"group": name, **behaviour(ax[idx], ay[idx])})
behaviourTable = pd.DataFrame(bRows).set_index("group").round(3)
behaviourTable.to_csv(f"{outDir}/fire-behaviour.csv")
display(behaviourTable)

def channelMeans(x, y):
    keep = y != -1
    return {c: float(np.asarray(x[:, i], dtype=np.float32)[keep].mean()) for i, c in enumerate(channelNames)}

iRows = [{"group": "NDWS test", **channelMeans(ndws["test"]["x"][:2000], ndws["test"]["y"][:2000])},
         {"group": "WSTS 2021", **channelMeans(wx[targets["WSTS 2021"]], wy[targets["WSTS 2021"]])}]
for name, idx in afTargets.items():
    iRows.append({"group": name, **channelMeans(ax[idx], ay[idx])})
inputTable = pd.DataFrame(iRows).set_index("group").round(2)
inputTable.to_csv(f"{outDir}/input-means.csv")
display(inputTable)
"""),
("markdown", "## 7. Score every model on every new region"),
("code", r"""
def afData(idx, xArr):
    x, y = xArr[idx], ay[idx]
    keep = y != -1
    today = (np.asarray(x[:, todayChannel], dtype=np.float32) > 0.5) & keep
    return {"x": x, "y": y, "keep": keep, "fire": (y == 1) & keep, "today": today,
            "group": pd.factorize(ameta.fire.values[idx])[0]}

def afRegionSums(idx):
    # per tile: burning / stayed / new from the same region's past day pairs (same year, day <= today), no labels
    m = ameta.iloc[idx]
    pool = afPairs[afPairs.fire.isin(set(m.fire))]
    out = np.zeros((len(m), 3))
    for k, row in enumerate(m.itertuples()):
        today = datetime.date.fromisoformat(row.dateToday)
        p = pool[(pool.year == row.year) & (pool.date <= today)]
        out[k] = [p.burning.sum(), p.stayed.sum(), p.new.sum()]
    return out

def gateOf(stayEst, newEst, rate):
    ratio = np.maximum(newEst / rate["new per burning pixel"], rate["new per burning pixel"] / newEst)
    return (np.abs(stayEst - rate["stay rate"]) > gateStay) | (ratio > gateRatio)

def prfa(c):
    tp, fp, fn = c.sum(0)
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "area ratio": (tp + fp) / max(tp + fn, 1)}

def persistenceAp(c, d):
    tp, fp, fn = c.sum(0)
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return float(prec * rec + d["fire"].sum() / d["keep"].sum() * (1 - rec))

rows, tileCounts = [], {}
for tName, idx in afTargets.items():
    d, dT = afData(idx, ax), afData(idx, axTemp)
    sums = afRegionSums(idx)
    c = counts(d["today"], d)
    tileCounts[(tName, "Persistence", "-")] = [c]
    rows.append({"target": tName, "model": "Persistence", "seed": 0, "AP": persistenceAp(c, d),
                 "F1 (never re-tune)": f1Of(c), "F1 (check, then re-tune)": f1Of(c), **prfa(c)})
    for source, arch, seed, path in models:
        m = loadModel(source, arch, seed, path)
        z, zT = logitsOf(m, d["x"]), logitsOf(m, dT["x"])
        del m
        p = sigmoid(z)
        rate = sourceRates[source]
        stayEst, newEst = regionRates(sums, rate)
        gate = gateOf(stayEst, newEst, rate)
        pr = retune(z, d["today"], d["keep"], stayEst, newEst)
        cNever = counts((p >= checkLogits[(source, arch, seed)]) & d["keep"], d)
        cAlways = counts((pr >= expectedF1Threshold(pr, d["keep"])) & d["keep"], d)
        cGated = np.where(gate[:, None], cAlways, cNever)
        cOracle = counts((p >= bestThreshold(p, d["y"])) & d["keep"], d)
        # side check: min / max temperature filled with the daily mean air temperature
        pT = sigmoid(zT)
        prT = retune(zT, dT["today"], dT["keep"], stayEst, newEst)
        cT = np.where(gate[:, None], counts((prT >= expectedF1Threshold(prT, dT["keep"])) & dT["keep"], dT),
                      counts((pT >= checkLogits[(source, arch, seed)]) & dT["keep"], dT))
        model = f"{arch} ({source})"
        rows.append({"target": tName, "model": model, "seed": seed, "AP": apOf(p, d["keep"], d["fire"]),
                     "stay AP": apOf(p, d["keep"] & d["today"], d["fire"]),
                     "spread AP": apOf(p, d["keep"] & ~d["today"], d["fire"]),
                     "F1 (never re-tune)": f1Of(cNever), "F1 (always re-tune)": f1Of(cAlways),
                     "F1 (check, then re-tune)": f1Of(cGated), "F1 (oracle, uses labels)": f1Of(cOracle),
                     "tiles re-tuned": float(gate.mean()), **prfa(cGated),
                     "AP (temperature filled)": apOf(pT, dT["keep"], dT["fire"]),
                     "F1 (temperature filled, check then re-tune)": f1Of(cT)})
        for rule, cc in [("never", cNever), ("check", cGated)]:
            tileCounts.setdefault((tName, model, rule), []).append(cc)
        del z, zT, p, pr, pT, prT
    print(f"{tName}: scored ({(time.time() - start) / 60:.0f} min)")

results = pd.DataFrame(rows)
results.to_csv(f"{outDir}/results-per-seed.csv", index=False)
cols = ["AP", "stay AP", "spread AP", "F1 (never re-tune)", "F1 (always re-tune)", "F1 (check, then re-tune)",
        "F1 (oracle, uses labels)", "precision", "recall", "area ratio", "tiles re-tuned",
        "AP (temperature filled)", "F1 (temperature filled, check then re-tune)"]
mainTable = results.groupby(["target", "model"], sort=False)[cols].mean().round(3)
mainTable.to_csv(f"{outDir}/main-table.csv")
display(mainTable)
"""),
("markdown", "## 8. Bootstrap over fires, 95% intervals"),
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
for tName, idx in afTargets.items():
    group = pd.factorize(ameta.fire.values[idx])[0]
    nG = group.max() + 1
    draws = [np.bincount(rng.integers(0, nG, nG), minlength=nG).astype(float) for _ in range(bootstrapRepeats)]
    ones = np.ones(nG)
    for model in results[(results.target == tName) & (results.model != "Persistence")].model.unique():
        tests = [((tName, model, "check"), (tName, model, "never"), "check-then-re-tune vs never"),
                 ((tName, model, "check"), (tName, "Persistence", "-"), "check-then-re-tune vs persistence")]
        for a, b, label in tests:
            point = f1Boot(a, group, ones) - f1Boot(b, group, ones)
            diffs = np.array([f1Boot(a, group, w_) - f1Boot(b, group, w_) for w_ in draws])
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            bootRows.append({"target": tName, "model": model, "comparison": label, "F1 difference": point,
                             "95% low": lo, "95% high": hi, "solid?": "yes" if (lo > 0 or hi < 0) else "no"})
            print(f"{tName} | {model} | {label}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
bootstrap = pd.DataFrame(bootRows).round(4)
bootstrap.to_csv(f"{outDir}/bootstrap.csv", index=False)
json.dump({"tiles": int(len(ameta)), "fires": int(ameta.fire.nunique()), "models": len(models),
           "hours": (time.time() - start) / 3600}, open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files:", sorted(os.listdir(outDir)))
"""),
]

if __name__ == "__main__":
    makeNotebook(step22, f"{sys.argv[1]}/wildfire-step-22-new-continents.ipynb")
    print("written")
