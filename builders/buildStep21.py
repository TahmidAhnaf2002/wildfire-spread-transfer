"""Builds the Step 21 notebook: do multi-day inputs transfer better? (adds the last two days' fire)

Reuses the Step 13 cells. Usage: python buildStep21.py <outFolder>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from buildStep13 import step13, makeNotebook  # noqa: E402

outFolder = sys.argv[1]
code = {k: text for k, (kind, text) in enumerate(step13)}

settings = code[2].replace('outDir = "/kaggle/working/step13"', 'outDir = "/kaggle/working/step21"')
settings = settings.replace('''newRuns = [("WSTS 2018-2020", "FireUNet-M"), ("WSTS 2018-2020", "FireUNet-L"),
           ("WSTS low elevation", "FireUNet-M"), ("WSTS high elevation", "FireUNet-M")]''',
                            '''newRuns = [("WSTS 2018-2020", "FireUNet-M"), ("WSTS low elevation", "FireUNet-M"),
           ("WSTS high elevation", "FireUNet-M")]''')
assert '("WSTS 2018-2020", "FireUNet-L")' not in settings, "newRuns not replaced"
settings += r"""
gateStay, gateRatio = 0.10, 1.5   # the Step 14 check
extraDays = 2                     # add the fire maps of 1 and 2 days before today
"""
scoreHelpers = code[15].split("# which models may be scored")[0]
noCheck = scoreHelpers.replace("checkLogits = {}\nfor source, arch, seed, path in models:",
                               "checkLogits = {}   # thresholds are found per model below\nfor source, arch, seed, path in []:")
assert noCheck != scoreHelpers, "helper cell changed"

step21 = [
("markdown", r"""
# Wildfire Step 21: do multi-day inputs transfer better?

All our models so far see **one day**: today's fire and today's weather. Earlier work found that seeing a few past days helps **inside** a dataset. Here we ask whether it also helps when the model is **moved**.

We add two inputs: the fire map of **yesterday** and of **two days ago** (zero when that day is missing). Then we train FireUNet-M with the same recipe, splits and seeds as Step 13 and compare it with the one-day models of Step 13:

| Train on | Test on |
|---|---|
| WSTS 2018–2020 | WSTS 2021 (new year) |
| WSTS low-elevation fires | high-elevation test fires (and its own low-elevation test fires) |
| WSTS high-elevation fires | low-elevation test fires (and its own high-elevation test fires) |

NDWS has no past days, so this test is inside WSTS only.

**Scores:** AP, stay AP, spread AP, F1 (own threshold, and with check-then-re-tune), persistence, bootstrap over fires.

**Inputs:** `wildfire-step-3-look-at-data`, `wildfire-step-7-match-wsts-to-ndws`, `wildfire-step-10-stage2-our-models`, `wildfire-step-13-more-transfer-directions`. GPU T4. About 2–3 hours (9 training runs).
"""),
("markdown", "## 1. Settings"),
("code", settings),
("code", code[3]),
("markdown", "## 2. Data and splits (as in Step 13)"),
("code", code[5]),
("code", code[7]),
("markdown", "## 3. The past days' fire maps for every WSTS tile"),
("code", r"""
def isoDay(d):
    return datetime.date.fromisoformat(str(d)[:10])

extra = np.zeros((len(wmeta), extraDays, 64, 64), np.float16)
for (year, fireId), part in wmeta.groupby(["year", "fireId"]):
    npz = np.load(f"{wstsDir}/{year}/{fireId}.npz")
    frac = npz["fireFrac"].astype(np.float32)
    days = [isoDay(d) for d in npz["dates"]]
    H, W = frac.shape[1:]
    for k, row in part.iterrows():
        t = days.index(isoDay(row.dateToday))
        r0, c0 = int(row.row0), int(row.col0)
        rs, re, cs, ce = max(r0, 0), min(r0 + 64, H), max(c0, 0), min(c0 + 64, W)
        for back in range(1, extraDays + 1):
            want = days[t] - datetime.timedelta(days=back)
            if want in days:
                extra[k, back - 1, rs - r0:re - r0, cs - c0:ce - c0] = frac[days.index(want), rs:re, cs:ce] > 0
print("tiles with a fire map yesterday:", f"{(extra[:, 0].reshape(len(extra), -1).max(1) > 0).mean():.0%}")
"""),
("markdown", "## 4. Model code; Step 13 one-day models"),
("code", code[9]),
("code", r"""
step13Dir = os.path.dirname(findOne("step13/checkpoints/WSTS-2018-2020-FireUNet-M-seed0-best.pt",
                                    "Attach wildfire-step-13-more-transfer-directions"))
oneDay = [(s_, a_, seed, f"{step13Dir}/{s_.replace(' ', '-')}-{a_}-seed{seed}-best.pt") for s_, a_ in newRuns for seed in seeds]
assert all(os.path.exists(m[3]) for m in oneDay), "Missing Step 13 checkpoints"
allowed = {"WSTS 2018-2020": ["WSTS 2021"],
           "WSTS low elevation": ["WSTS low elevation (test fires)", "WSTS high elevation (test fires)"],
           "WSTS high elevation": ["WSTS low elevation (test fires)", "WSTS high elevation (test fires)"]}
"""),
("markdown", "## 5. Region history and check-then-re-tune (as in Steps 13 and 14)"),
("code", code[13]),
("code", noCheck),
("markdown", "## 6. Score a list of models (one-day or multi-day inputs)"),
("code", r"""
def gateOf(stayEst, newEst, rate):
    ratio = np.maximum(newEst / rate["new per burning pixel"], rate["new per burning pixel"] / newEst)
    return (np.abs(stayEst - rate["stay rate"]) > gateStay) | (ratio > gateRatio)

rows, tileCounts = [], {}
regionCache = {t: regionSums(targets[t]) for t in sorted({t for v in allowed.values() for t in v})}

def scoreModels(modelList, label):
    for source, arch, seed, path in modelList:
        m = loadModel(source, arch, seed, path)
        cx, cy = checkData(source)
        thr = bestThreshold(sigmoid(logitsOf(m, cx)), cy)
        checkAp = computeAp(sigmoid(logitsOf(m, cx)), cy)
        for tName in allowed[source]:
            d = targetData(tName)
            z = logitsOf(m, d["x"])
            p = sigmoid(z)
            stayEst, newEst = regionRates(regionCache[tName], sourceRates[source])
            gate = gateOf(stayEst, newEst, sourceRates[source])
            pt = retune(z, d["today"], d["keep"], stayEst, newEst)
            cOwn = counts((p >= thr) & d["keep"], d)
            cGated = np.where(gate[:, None], counts((pt >= expectedF1Threshold(pt, d["keep"])) & d["keep"], d), cOwn)
            key = (tName, source, label)
            tileCounts.setdefault(key + ("own",), []).append(cOwn)
            tileCounts.setdefault(key + ("gated",), []).append(cGated)
            rows.append({"test set": tName, "trained on": source, "inputs": label, "seed": seed,
                         "check AP (source)": checkAp, "AP": apOf(p, d["keep"], d["fire"]),
                         "stay AP": apOf(p, d["today"], d["fire"]), "spread AP": apOf(p, d["keep"] & ~d["today"], d["fire"]),
                         "F1 (own threshold)": f1Of(cOwn), "F1 (check-then-re-tune)": f1Of(cGated)})
        del m

scoreModels(oneDay, "one day")
for tName in regionCache:
    d = targetData(tName)
    c = counts(d["today"], d)
    tileCounts[(tName, "Persistence", "-", "own")] = [c]
    rows.append({"test set": tName, "trained on": "Persistence", "inputs": "-", "seed": 0,
                 "AP": apOf(d["today"].astype(np.float32), d["keep"], d["fire"]), "F1 (own threshold)": f1Of(c)})
print(f"one-day models scored ({(time.time() - start) / 60:.0f} min)")
"""),
("markdown", "## 7. Add the past days and train the multi-day models (3 seeds each)"),
("code", r"""
wx = np.concatenate([wx, extra], axis=1)      # the model code reads wx and channelNames, so the new models get 16 inputs
channelNames = channelNames + [f"fire{k}DaysAgo" for k in range(1, extraDays + 1)]
del extra
multiDay, histories = [], []
for sourceName, arch in newRuns:
    for seed in seeds:
        if (time.time() - start) / 3600 > maxHours:
            print("Time limit: skipping", sourceName, arch, seed)
            continue
        path, h = trainOne(sourceName, arch, seed)
        multiDay.append((sourceName, arch, seed, path))
        histories += h
pd.DataFrame(histories).to_csv(f"{outDir}/training-history.csv", index=False)
scoreModels(multiDay, "multi-day")
results = pd.DataFrame(rows)
results.to_csv(f"{outDir}/results-per-seed.csv", index=False)
cols = ["check AP (source)", "AP", "stay AP", "spread AP", "F1 (own threshold)", "F1 (check-then-re-tune)"]
mainTable = results.groupby(["test set", "trained on", "inputs"], sort=False)[cols].mean().round(3)
mainTable.to_csv(f"{outDir}/main-table.csv")
display(mainTable)
"""),
("markdown", "## 8. Bootstrap over fires: multi-day minus one-day, and multi-day minus persistence"),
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
for tName in regionCache:
    d = targetData(tName)
    nG = d["group"].max() + 1
    draws = [np.bincount(rng.integers(0, nG, nG), minlength=nG).astype(float) for _ in range(bootstrapRepeats)]
    ones = np.ones(nG)
    for source in [s_ for s_, ts in allowed.items() if tName in ts]:
        A = (tName, source, "multi-day", "own")
        if A not in tileCounts:
            continue
        for b, label in [((tName, source, "one day", "own"), "multi-day vs one day"),
                         ((tName, "Persistence", "-", "own"), "multi-day vs persistence")]:
            point = f1Boot(A, d["group"], ones) - f1Boot(b, d["group"], ones)
            diffs = np.array([f1Boot(A, d["group"], w_) - f1Boot(b, d["group"], w_) for w_ in draws])
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            bootRows.append({"test set": tName, "trained on": source, "comparison": label, "F1 difference": point,
                             "95% low": lo, "95% high": hi, "solid?": "yes" if (lo > 0 or hi < 0) else "no"})
            print(f"{tName} | {source} | {label}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
bootstrap = pd.DataFrame(bootRows).round(4)
bootstrap.to_csv(f"{outDir}/bootstrap.csv", index=False)
json.dump({"extraDays": extraDays, "multiDayModels": len(multiDay), "hours": (time.time() - start) / 3600},
          open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files:", sorted(os.listdir(outDir)))
"""),
]

if __name__ == "__main__":
    makeNotebook(step21, f"{outFolder}/wildfire-step-21-multi-day-inputs.ipynb")
    print("written")
