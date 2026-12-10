"""Builds the Step 19 notebook: learn from the new region's past days (month by month).

Reuses the Step 13/14 cells. Usage: python buildStep19.py <outFolder>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from buildStep13 import step13, makeNotebook  # noqa: E402
from buildStep14 import step14  # noqa: E402

outFolder = sys.argv[1]
code = {k: text for k, (kind, text) in enumerate(step13)}
code14 = {k: text for k, (kind, text) in enumerate(step14)}

settings = code[2].replace('outDir = "/kaggle/working/step13"', 'outDir = "/kaggle/working/step19"')
settings += r"""
gateStay, gateRatio = 0.10, 1.5   # the Step 14 check, used as the fallback
adaptSteps = 200                  # short fine-tuning on past day pairs, from the trained model each month
adaptBatch = 32
adaptLearningRate = 1e-4
minPastTiles = 40                 # fewer past tiles than this: no fine-tuning, use check-then-re-tune
thresholdShare = 0.2              # the most recent 20% of past tiles choose the threshold (not used for training)
"""
scoreHelpers = code[15].split("# which models may be scored")[0]

step19 = [
("markdown", r"""
# Wildfire Step 19: learn from the new region's past days

Check-then-re-tune (Step 14) brings a moved model **up to** persistence, but not past it. Models trained inside the new region **do** beat persistence. Here we test whether a moved model can get there by learning from the region's **past days**.

The past day pairs of a region (today's fire → tomorrow's fire) are real answers we already have: by the time we predict a day, all earlier days are known. So, month by month:

1. Take every tile of the test region from the **same year** whose tomorrow is **before** the month starts.
2. Fine-tune a copy of the NDWS-trained model on them for 200 short steps (small learning rate, same augmentation as training). The most recent 20% of these past tiles are kept apart and only used to pick the threshold.
3. Predict every tile of the month with the fine-tuned model.

If a month has fewer than 40 past tiles (early in the season), we use check-then-re-tune instead. No tile of the month, and no later day, is ever used. All settings were fixed before looking at any result.

**Compared with:** persistence; the NDWS model as trained; check-then-re-tune (Step 14); a model trained in the target region (reference).

**Inputs:** `wildfire-step-3-look-at-data`, `wildfire-step-7-match-wsts-to-ndws`, `wildfire-step-10-stage2-our-models`, `wildfire-step-13-more-transfer-directions`. GPU T4.
"""),
("markdown", "## 1. Settings"),
("code", settings),
("code", code[3]),
("markdown", "## 2. Data and splits (as in Step 13)"),
("code", code[5]),
("code", code[7]),
("markdown", "## 3. Model code and the trained models"),
("code", code[9]),
("code", code14[11]),
("markdown", "## 4. Region history and check-then-re-tune (as in Steps 13 and 14)"),
("code", code[13]),
("code", scoreHelpers),
("markdown", "## 5. Month by month: fine-tune on the past, predict the month"),
("code", r"""
reference = {"WSTS 2021": "WSTS 2018-2020", "WSTS low elevation (test fires)": "WSTS low elevation",
             "WSTS high elevation (test fires)": "WSTS high elevation"}
wstsTargets = list(reference)
labelDay = pd.to_datetime(wmeta.dateToday).dt.normalize() + pd.Timedelta(days=1)
monthStart = pd.to_datetime(wmeta.dateToday).dt.to_period("M").dt.to_timestamp()

def poolFor(tName):
    # every tile (random and centered) of the target region's fires: the history the region provides
    fires = set(wmeta.fire.values[targets[tName]])
    return np.where(wmeta.fire.isin(fires).values)[0]

def gateOf(stayEst, newEst, rate):
    ratio = np.maximum(newEst / rate["new per burning pixel"], rate["new per burning pixel"] / newEst)
    return (np.abs(stayEst - rate["stay rate"]) > gateStay) | (ratio > gateRatio)

def fineTune(base, idx, seed):
    m = copy.deepcopy(base).to(device)
    m.train()
    trainX = torch.from_numpy(wx[idx].astype(np.float16)).to(device)
    trainY = torch.from_numpy(wy[idx].astype(np.int8)).to(device)
    random.seed(seed); torch.manual_seed(seed)
    optim = torch.optim.AdamW(m.parameters(), lr=adaptLearningRate, weight_decay=1e-4)
    for step in range(adaptSteps):
        xb, yb = makeBatch(trainX, trainY, torch.randint(0, len(idx), (adaptBatch,)).tolist())
        logits = m(xb).squeeze(1)                       # full precision: only 200 steps
        keep = yb != -1
        loss = F.binary_cross_entropy_with_logits(logits.float()[keep], (yb[keep] == 1).float())
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    del trainX, trainY
    return m.eval()

ndwsModels = [mm for mm in models if mm[0] == "NDWS" and mm[1] == "FireUNet-M"]
rows, monthRows, tileCounts, apRows = [], [], {}, []
for tName in wstsTargets:
    d = targetData(tName)
    idx = targets[tName]
    pool = poolFor(tName)
    months = monthStart.values[idx]
    years_ = wmeta.year.values[idx]
    c = counts(d["today"], d)
    tileCounts[(tName, "Persistence")] = [c]
    rows.append({"target": tName, "method": "Persistence", "seed": 0, "F1": f1Of(c)})
    for source, arch, seed, path in models:
        if source != reference[tName] or arch != "FireUNet-M":
            continue
        m = loadModel(source, arch, seed, path)
        p = sigmoid(logitsOf(m, d["x"]))
        del m
        cc = counts((p >= checkLogits[(source, arch, seed)]) & d["keep"], d)
        tileCounts.setdefault((tName, "Trained in the region (reference)"), []).append(cc)
        rows.append({"target": tName, "method": "Trained in the region (reference)", "seed": seed, "F1": f1Of(cc)})
    sums = regionSums(idx)
    for source, arch, seed, path in ndwsModels:
        base = loadModel(source, arch, seed, path)
        z = logitsOf(base, d["x"])
        p = sigmoid(z)
        stayEst, newEst = regionRates(sums, sourceRates[source])
        gate = gateOf(stayEst, newEst, sourceRates[source])
        pt = retune(z, d["today"], d["keep"], stayEst, newEst)
        cNever = counts((p >= checkLogits[(source, arch, seed)]) & d["keep"], d)
        cGated = np.where(gate[:, None], counts((pt >= expectedF1Threshold(pt, d["keep"])) & d["keep"], d), cNever)
        pAdapt = p.copy()
        cAdapt = cGated.copy()
        adapted = np.zeros(len(idx), bool)
        for (yr, mo) in sorted(set(zip(years_, months))):
            inMonth = (years_ == yr) & (months == mo)
            past = pool[(wmeta.year.values[pool] == yr) & (labelDay.values[pool] < mo)]
            monthRows.append({"target": tName, "seed": seed, "year": int(yr), "month": str(pd.Timestamp(mo))[:7],
                              "test tiles": int(inMonth.sum()), "past tiles": len(past), "fine-tuned": len(past) >= minPastTiles})
            if len(past) < minPastTiles:
                continue
            order = past[np.argsort(labelDay.values[past], kind="stable")]
            nThr = max(int(round(thresholdShare * len(order))), 10)
            fitIdx, thrIdx = order[:-nThr], order[-nThr:]
            tuned = fineTune(base, fitIdx, seed)
            thr = bestThreshold(sigmoid(logitsOf(tuned, wx[thrIdx])), wy[thrIdx])
            sel = np.where(inMonth)[0]
            pm = sigmoid(logitsOf(tuned, d["x"][sel]))
            del tuned
            pAdapt[sel] = pm
            dm = {k: v[sel] for k, v in d.items() if k in ("keep", "fire", "today")}
            cAdapt[sel] = counts((pm >= thr) & dm["keep"], dm)
            adapted[sel] = True
        del base
        for method, cc in [("NDWS model as trained", cNever), ("Check-then-re-tune (Step 14)", cGated),
                           ("Learn from past days", cAdapt)]:
            tileCounts.setdefault((tName, method), []).append(cc)
            rows.append({"target": tName, "method": method, "seed": seed, "F1": f1Of(cc),
                         "tiles fine-tuned": float(adapted.mean())})
        for method, pp in [("NDWS model as trained", p), ("Learn from past days", pAdapt)]:
            apRows.append({"target": tName, "method": method, "seed": seed, "AP": apOf(pp, d["keep"], d["fire"]),
                           "stay AP": apOf(pp, d["today"], d["fire"]), "spread AP": apOf(pp, d["keep"] & ~d["today"], d["fire"])})
        print(f"{tName} seed {seed}: {adapted.mean():.0%} of tiles fine-tuned ({(time.time() - start) / 60:.0f} min)")

results = pd.DataFrame(rows)
results.to_csv(f"{outDir}/results-per-seed.csv", index=False)
mainTable = results.groupby(["target", "method"], sort=False)[["F1", "tiles fine-tuned"]].mean().round(3)
mainTable.to_csv(f"{outDir}/main-table.csv")
display(mainTable)
apTable = pd.DataFrame(apRows).groupby(["target", "method"], sort=False)[["AP", "stay AP", "spread AP"]].mean().round(3)
apTable.to_csv(f"{outDir}/ap-table.csv")
display(apTable)
months = pd.DataFrame(monthRows).drop_duplicates(["target", "year", "month"]).drop(columns="seed")
months.to_csv(f"{outDir}/months.csv", index=False)
display(months)
"""),
("markdown", "## 6. Bootstrap over fires, 95% intervals"),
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
for tName in wstsTargets:
    d = targetData(tName)
    nG = d["group"].max() + 1
    draws = [np.bincount(rng.integers(0, nG, nG), minlength=nG).astype(float) for _ in range(bootstrapRepeats)]
    ones = np.ones(nG)
    L = (tName, "Learn from past days")
    for b, label in [((tName, "Persistence"), "past days vs persistence"),
                     ((tName, "Check-then-re-tune (Step 14)"), "past days vs check-then-re-tune"),
                     ((tName, "Trained in the region (reference)"), "past days vs trained in the region")]:
        point = f1Boot(L, d["group"], ones) - f1Boot(b, d["group"], ones)
        diffs = np.array([f1Boot(L, d["group"], w_) - f1Boot(b, d["group"], w_) for w_ in draws])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        bootRows.append({"target": tName, "comparison": label, "F1 difference": point, "95% low": lo, "95% high": hi,
                         "solid?": "yes" if (lo > 0 or hi < 0) else "no"})
        print(f"{tName} | {label}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
bootstrap = pd.DataFrame(bootRows).round(4)
bootstrap.to_csv(f"{outDir}/bootstrap.csv", index=False)
json.dump({"adaptSteps": adaptSteps, "minPastTiles": minPastTiles, "hours": (time.time() - start) / 3600},
          open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files:", sorted(os.listdir(outDir)))
"""),
]

if __name__ == "__main__":
    makeNotebook(step19, f"{outFolder}/wildfire-step-19-learn-from-past-days.ipynb")
    print("written")
