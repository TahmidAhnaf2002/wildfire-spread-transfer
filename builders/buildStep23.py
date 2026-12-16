"""Builds the Step 23 notebook: answers to the reviewer questions about the check.

A. A running check that only uses the past (Step 14 took the median over the whole test set).
B. Standard label-free fixes as baselines: EM prior adjustment, BBSE, one global shift, TENT.
C. Borderline cases: stricter WSTS fire rules and single years.
D. Sensitivity: prior strength kappa, gate limits, minimum history.
Plus seed spread (mean and sd) and a Holm correction over the bootstrap comparisons.

It reuses the Step 13 cells and the Step 10 / Step 13 checkpoints. No training.
Usage: python buildStep23.py <outFolder>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from buildStep13 import step13, makeNotebook  # noqa: E402

code = {k: text for k, (kind, text) in enumerate(step13)}

settings = code[2].replace('outDir = "/kaggle/working/step13"', 'outDir = "/kaggle/working/step23"')
settings += r"""
# the check (fixed in Step 14, before any results)
gateStay = 0.10          # stay-rate difference
gateRatio = 1.5          # new-fire ratio (either way)
minHistory = 20          # running check: re-tune only once at least this many tiles up to today exist
# sensitivity
kappaList = [0, 25, 100, 400, 1600]          # prior strength in burning pixels (100 = paper)
sweepStay = [0.05, 0.10, 0.15, 0.20, 0.30]
sweepRatio = [1.25, 1.5, 2.0, 3.0]
sweepHistory = [5, 20, 50]
# baselines
tentRates = [1e-3, 1e-4]  # Adam learning rates for TENT (no tuning on labels: both are reported)
tentBatch = 64
# borderline cases: a 1 km cell is "on fire" if more than this share of its 375 m VIIRS pixels burn
fireRules = {"any VIIRS pixel": 0.0, "more than 25%": 0.25, "more than 50%": 0.50}
"""

step23 = [
("markdown", r"""
# Wildfire Step 23: checking the check (answers to reviewer questions)

A self-review of the paper raised four questions about **check, then re-tune**. This notebook answers them with the trained models we already have (no training).

**A. Does the check see the future?** In Step 14 the region decision used the median rate over **all** test tiles, and the expected-F1 threshold also used all test tiles. So a June tile was decided with help from August fire maps. Here we use a **running** check: a tile on day *t* only uses tiles with day ≤ *t*. Before `minHistory` tiles exist, the model keeps its own threshold.

**B. Is it better than standard label-free fixes?** Baselines on the same models and tiles:
- **EM prior adjustment** (Saerens et al. 2002): estimates the new fire rate from the model's own outputs.
- **BBSE** (Lipton et al. 2018): estimates the new fire rate with the confusion matrix of the check set.
- **One global shift**: one logit shift per tile, matched to the total tomorrow area from past maps (our method with one group instead of two).
- **TENT** (Wang et al. 2021): updates the batch-norm weights on the test tiles (in date order) by lowering prediction entropy.

EM and BBSE see all test tiles at once (this helps them). TENT and our running check only see the past.

**C. Does the check only learn "which dataset"?** Borderline cases: stricter WSTS fire rules (>25%, >50% of a cell burning, closer to MODIS) and each WSTS year on its own.

**D. Do the fixed numbers matter?** Prior strength κ (0–1600 pixels), the two gate limits, and the minimum history.

Statistics: mean ± sd over 3 seeds, bootstrap over fires (1000 draws), Holm correction over all comparisons.

**Inputs to attach:** `wildfire-step-3-look-at-data`, `wildfire-step-7-match-wsts-to-ndws`, `wildfire-step-10-stage2-our-models`, `wildfire-step-13-more-transfer-directions`.
Settings: **GPU T4**, **Internet ON**. No training; about 1.5–2 hours.
"""),
("markdown", "## 1. Settings"),
("code", settings),
("code", code[3]),
("markdown", "## 2. Data and splits (exactly as in Step 13)"),
("code", code[5]),
("markdown", "## 3. Fire behaviour"),
("code", code[7]),
("code", r"""
# share of valid pixels that burn tomorrow in each source's training data (the prior for EM and BBSE)
def fireRateOf(y):
    y = np.asarray(y)
    return float((y == 1).sum() / max((y != -1).sum(), 1))

sourceFireRate = {"NDWS": fireRateOf(ndws["train"]["y"])}
for k, (tr, _) in sources.items():
    sourceFireRate[k] = fireRateOf(wy[tr])
print({k: round(v, 4) for k, v in sourceFireRate.items()})
"""),
("markdown", "## 4. Model code"),
("code", code[9]),
("markdown", "## 5. Load the trained models (Step 10 for NDWS, Step 13 for WSTS)"),
("code", r"""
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
"""),
("markdown", "## 6. Region history and re-tuning (same as Step 13)"),
("code", code[13]),
("markdown", "## 7. Scoring helpers (same as Step 13), plus the source threshold of every model"),
("code", code[15].split("# which models may be scored")[0]),
("markdown", r"""
## 8. New helpers

- `binsOf`: re-tuned probabilities in 0.01 bins (masked pixels = −1), so thresholds can be picked from running histograms.
- `runningThreshold`: expected-F1 threshold for each tile from the tiles with day ≤ its day.
- `runningGate`: the check for each tile from the median estimates of the tiles with day ≤ its day.
- `ratesWith`: the rate estimate with any prior strength κ.
- `globalShift`, `emPrior`, `bbsePrior`, `priorAdjust`, `tentLogits`: the baselines.
"""),
("code", r"""
def gateOf(stayEst, newEst, rate, gs, gr):
    stayGap = np.abs(stayEst - rate["stay rate"])
    ratio = np.maximum(newEst / rate["new per burning pixel"], rate["new per burning pixel"] / newEst)
    return (stayGap > gs) | (ratio > gr)

def ratesWith(sums, prior, kappa):
    b, s, n = sums[:, 0], sums[:, 1], sums[:, 2]
    den = b + kappa
    safe = np.maximum(den, 1e-9)
    stay = np.where(den > 0, (s + kappa * prior["stay rate"]) / safe, prior["stay rate"])
    new = np.where(den > 0, (n + kappa * prior["new per burning pixel"]) / safe, prior["new per burning pixel"])
    return stay, np.maximum(new, 1e-6)

def dayKeyOf(idx):
    d = pd.to_datetime(wmeta.dateToday.astype(str).str[:10].values[idx])
    return d.values.astype("datetime64[D]").astype(np.int64)

def binsOf(p, keep):
    b = np.minimum((p * 100).astype(np.int16), 100)
    b[~keep] = -1
    return b

def tileHist(b, p):
    n = len(b)
    valid = b >= 0
    ids = (np.arange(n, dtype=np.int64)[:, None, None] * 101 + b)[valid]
    cnt = np.bincount(ids, minlength=n * 101).reshape(n, 101).astype(np.float64)
    sm = np.bincount(ids, weights=p[valid].astype(np.float64), minlength=n * 101).reshape(n, 101)
    return cnt, sm

thresholdBins = np.arange(5, 96)
def thresholdFrom(cnt, sm):
    # expected F1 = 2 * sum(p >= t) / (count(p >= t) + sum(p)); the same rule as expectedF1Threshold
    cAbove = cnt[::-1].cumsum()[::-1]
    sAbove = sm[::-1].cumsum()[::-1]
    f1 = 2 * sAbove[thresholdBins] / np.maximum(cAbove[thresholdBins] + sm.sum(), 1e-9)
    return int(thresholdBins[np.argmax(f1)])

def runningThreshold(b, p, dayKey):
    cnt, sm = tileHist(b, p)
    out = np.zeros(len(b), np.int64)
    cc, ss = np.zeros(101), np.zeros(101)
    for u in np.unique(dayKey):
        m = dayKey == u
        cc += cnt[m].sum(0)
        ss += sm[m].sum(0)
        out[m] = thresholdFrom(cc, ss)
    return out, thresholdFrom(cnt.sum(0), sm.sum(0))

def runningGate(stayEst, newEst, rate, dayKey, gs, gr, minTiles):
    out = np.zeros(len(dayKey), bool)
    for u in np.unique(dayKey):
        past = dayKey <= u
        if past.sum() >= minTiles:
            out[dayKey == u] = bool(gateOf(np.median(stayEst[past]), np.median(newEst[past]), rate, gs, gr))
    return out

def globalShift(z, today, keep, stay, newPer):
    # one logit shift per tile so the expected tomorrow area = (stay + new) x burning pixels today
    out = np.zeros(z.shape, np.float32)
    for i0 in range(0, len(z), 512):
        sl = slice(i0, i0 + 512)
        zt = torch.from_numpy(z[sl]).to(device)
        k = torch.from_numpy(keep[sl]).to(device).float()
        nB = torch.from_numpy(today[sl] & keep[sl]).to(device).float().sum(dim=(1, 2))
        target = torch.from_numpy(stay[sl] + newPer[sl]).to(device).float() * nB
        d = solveShift(zt, k, target)
        out[sl] = torch.sigmoid(zt + d[:, None, None]).cpu().numpy()
    return out

def priorAdjust(p, piS, piT):
    a = (piT / piS) * p
    return a / (a + ((1 - piT) / (1 - piS)) * (1 - p))

def emPrior(p, keep, piS, iters=200):
    q = p[keep].astype(np.float32)
    pi = piS
    for _ in range(iters):
        new = float(priorAdjust(q, piS, pi).mean())
        if abs(new - pi) < 1e-7:
            break
        pi = new
    return pi

def bbsePrior(p, keep, thr, tpr, fpr):
    q = float((p[keep] >= thr).mean())
    return float(np.clip((q - fpr) / max(tpr - fpr, 1e-6), 1e-5, 0.5))

def tentLogits(model, x, keep, order, lr):
    m = copy.deepcopy(model)
    m.train()                                    # batch norm uses the statistics of each test batch
    for prm in m.parameters():
        prm.requires_grad_(False)
    bnParams = []
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            bnParams += [mod.weight, mod.bias]
    for prm in bnParams:
        prm.requires_grad_(True)
    optim = torch.optim.Adam(bnParams, lr=lr)
    out = np.zeros((len(x),) + x.shape[2:], np.float32)
    for i in range(0, len(order), tentBatch):
        sel = order[i:i + tentBatch]
        xb = torch.from_numpy(np.asarray(x[sel], dtype=np.float32)).to(device)
        kb = torch.from_numpy(keep[sel]).to(device)
        z = m(xb).squeeze(1).float().clamp(-30, 30)
        pr = torch.sigmoid(z)
        entropy = -(pr * torch.log(pr + 1e-8) + (1 - pr) * torch.log(1 - pr + 1e-8))
        if kb.any():
            loss = entropy[kb].mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        out[sel] = z.detach().cpu().numpy()      # TENT predicts with the same forward pass (online)
    del m
    return out

# true and false positive rate of every model on its own check set, at its own threshold (for BBSE)
checkRates = {}
for source, arch, seed, path in models:
    m = loadModel(source, arch, seed, path)
    cx, cy = checkData(source)
    pc = sigmoid(logitsOf(m, cx))
    del m
    keepC = cy != -1
    fireC, predC = (cy == 1) & keepC, (pc >= checkLogits[(source, arch, seed)]) & keepC
    checkRates[(source, arch, seed)] = (predC[fireC].mean(), predC[keepC & ~fireC].mean())
print("check-set rates ready")
"""),
("markdown", r"""
## 9. Parts A, B and D: the 12 cases of the paper

For each case and seed: the model's own threshold (never re-tune), always re-tune (running threshold), the check as in the paper (whole test set), the **running check**, the baselines, and the oracle (uses labels). The κ sweep and the gate sweep reuse the same model outputs.
"""),
("code", r"""
allowed = {"NDWS": {"WSTS 2021", "WSTS low elevation (test fires)", "WSTS high elevation (test fires)"},
           "WSTS 2018-2020": {"WSTS 2021"},
           "WSTS low elevation": {"WSTS low elevation (test fires)", "WSTS high elevation (test fires)"},
           "WSTS high elevation": {"WSTS low elevation (test fires)", "WSTS high elevation (test fires)"}}
wstsTargets = [t for t in targets if t != "NDWS test"]

rows, kappaRows, sweepRows, switchRows, tileCounts = [], [], [], [], {}
for tName in wstsTargets:
    idx = targets[tName]
    d = targetData(tName)
    keep, today = d["keep"], d["today"]
    dayKey = dayKeyOf(idx)
    order = np.argsort(dayKey, kind="stable")
    sums = regionSums(idx)
    c = counts(today, d)
    tileCounts[(tName, "Persistence", "-")] = [c]
    rows.append({"target": tName, "model": "Persistence", "seed": 0, "F1 (never re-tune)": f1Of(c)})
    for source, arch, seed, path in models:
        if tName not in allowed[source]:
            continue
        model = f"{arch} ({source})"
        key = (source, arch, seed)
        m = loadModel(source, arch, seed, path)
        z = logitsOf(m, d["x"])
        p = sigmoid(z)
        rate, piS, thr = sourceRates[source], sourceFireRate[source], checkLogits[key]
        never = (p >= thr) & keep
        preds = {"F1 (never re-tune)": never, "F1 (oracle, uses labels)": (p >= bestThreshold(p, d["y"])) & keep}

        # our method, default kappa
        stayEst, newEst = ratesWith(sums, rate, shrinkPixels)
        pt = retune(z, today, keep, stayEst, newEst)
        bT = binsOf(pt, keep)
        kRun, kAll = runningThreshold(bT, pt, dayKey)
        always = bT >= kRun[:, None, None]
        gRun = runningGate(stayEst, newEst, rate, dayKey, gateStay, gateRatio, minHistory)
        gOld = bool(gateOf(np.median(stayEst), np.median(newEst), rate, gateStay, gateRatio))
        preds["F1 (always re-tune, running)"] = always
        preds["F1 (check, whole test set)"] = (bT >= kAll) if gOld else never
        preds["F1 (check, running)"] = np.where(gRun[:, None, None], always, never)

        # baselines
        pg = globalShift(z, today, keep, stayEst, newEst)
        bG = binsOf(pg, keep)
        kG, _ = runningThreshold(bG, pg, dayKey)
        preds["F1 (one global shift)"] = bG >= kG[:, None, None]
        piEm = emPrior(p, keep, piS)
        pe = priorAdjust(p, piS, piEm)
        preds["F1 (EM prior)"] = (pe >= expectedF1Threshold(pe, keep)) & keep
        tpr, fpr = checkRates[key]
        piBb = bbsePrior(p, keep, thr, tpr, fpr)
        pb = priorAdjust(p, piS, piBb)
        preds["F1 (BBSE prior)"] = (pb >= expectedF1Threshold(pb, keep)) & keep
        for lr in tentRates:
            pTent = sigmoid(tentLogits(m, d["x"], keep, order, lr))
            preds[f"F1 (TENT lr {lr:g})"] = (pTent >= thr) & keep
            bTe = binsOf(pTent, keep)
            kTe, _ = runningThreshold(bTe, pTent, dayKey)
            preds[f"F1 (TENT lr {lr:g}, re-picked threshold)"] = bTe >= kTe[:, None, None]
        del m

        row = {"target": tName, "model": model, "seed": seed, "check fired (whole set)": gOld,
               "tiles re-tuned (running)": float(gRun.mean()), "EM fire rate": piEm, "BBSE fire rate": piBb,
               "true fire rate": float(d["fire"].sum() / keep.sum()), "training fire rate": piS}
        for rule, pred in preds.items():
            cc = counts(pred & keep, d)
            row[rule] = f1Of(cc)
            tileCounts.setdefault((tName, model, rule), []).append(cc)
        rows.append(row)

        # when does the running check switch on?
        days = np.unique(dayKey)
        firstOn = dayKey[gRun].min() if gRun.any() else None
        switchRows.append({"target": tName, "model": model, "seed": seed, "test days": len(days),
                           "first day": str(np.datetime64(int(days[0]), "D")),
                           "check first fires": None if firstOn is None else str(np.datetime64(int(firstOn), "D")),
                           "days before it fires": None if firstOn is None else int((days < firstOn).sum()),
                           "tiles before it fires": float((~gRun).mean()), "fires on whole set": gOld})

        # D. prior strength kappa
        for kappa in kappaList:
            if kappa == shrinkPixels:
                ptK, bK, kK, gK = pt, bT, kRun, gRun
            else:
                sK, nK = ratesWith(sums, rate, kappa)
                ptK = retune(z, today, keep, sK, nK)
                bK = binsOf(ptK, keep)
                kK, _ = runningThreshold(bK, ptK, dayKey)
                gK = runningGate(sK, nK, rate, dayKey, gateStay, gateRatio, minHistory)
            alwaysK = bK >= kK[:, None, None]
            kappaRows.append({"target": tName, "model": model, "seed": seed, "kappa": kappa,
                              "F1 (always re-tune)": f1Of(counts(alwaysK, d)),
                              "F1 (check, running)": f1Of(counts(np.where(gK[:, None, None], alwaysK, never), d)),
                              "tiles re-tuned": float(gK.mean())})
        # D. gate limits and minimum history (running check)
        cNever, cAlways = counts(never, d), counts(always, d)
        for gs in sweepStay:
            for gr in sweepRatio:
                for mh in sweepHistory:
                    g = runningGate(stayEst, newEst, rate, dayKey, gs, gr, mh)
                    sweepRows.append({"target": tName, "model": model, "seed": seed, "stay limit": gs,
                                      "ratio limit": gr, "min history": mh,
                                      "F1": f1Of(np.where(g[:, None], cAlways, cNever))})
        del z, p, pt, pg, pe, pb
    print(f"{tName}: scored ({(time.time() - start) / 60:.0f} min)")

results = pd.DataFrame(rows)
results.to_csv(f"{outDir}/results-per-seed.csv", index=False)
ruleCols = [c for c in results.columns if c.startswith("F1 (")]
mainTable = results.groupby(["target", "model"], sort=False)[ruleCols].mean().round(3)
sdTable = results.groupby(["target", "model"], sort=False)[ruleCols].std().round(3)
mainTable.to_csv(f"{outDir}/main-table.csv")
sdTable.to_csv(f"{outDir}/main-table-sd.csv")
display(mainTable.T)
priorTable = results[results.model != "Persistence"].groupby(["target", "model"], sort=False)[
    ["training fire rate", "EM fire rate", "BBSE fire rate", "true fire rate", "check fired (whole set)",
     "tiles re-tuned (running)"]].mean().round(4)
priorTable.to_csv(f"{outDir}/prior-estimates.csv")
display(priorTable)
switchTable = pd.DataFrame(switchRows)
switchTable.to_csv(f"{outDir}/running-check-switch-on.csv", index=False)
display(switchTable.groupby(["target", "model"]).first())
"""),
("markdown", "## 10. Part D summaries: prior strength, gate limits, minimum history"),
("code", r"""
kappaTable = pd.DataFrame(kappaRows).groupby(["target", "model", "kappa"])[
    ["F1 (always re-tune)", "F1 (check, running)", "tiles re-tuned"]].mean().round(3)
kappaTable.to_csv(f"{outDir}/kappa-sweep.csv")
display(kappaTable.groupby("kappa").mean().round(3))

sweep = pd.DataFrame(sweepRows).groupby(["target", "model", "stay limit", "ratio limit", "min history"]).F1.mean().reset_index()
best = results[results.model != "Persistence"].groupby(["target", "model"])[
    ["F1 (never re-tune)", "F1 (always re-tune, running)"]].mean().max(axis=1).rename("best of two")
sweep = sweep.join(best, on=["target", "model"])
sweep["loss"] = sweep.F1 - sweep["best of two"]
sweep["not worse"] = sweep.loss >= -0.005
sweep.round(4).to_csv(f"{outDir}/gate-sweep.csv", index=False)
sweepSummary = sweep.groupby(["stay limit", "ratio limit", "min history"]).agg(
    casesNotWorse=("not worse", "mean"), worstLoss=("loss", "min")).round(3)
sweepSummary.to_csv(f"{outDir}/gate-sweep-summary.csv")
display(sweepSummary)
"""),
("markdown", r"""
## 11. Part C: borderline cases (stricter fire rules, single years)

NDWS-trained models on each WSTS year under each fire rule, and WSTS 2018–2020 models on 2021 under each rule. All WSTS random tiles are rebuilt from the fires' 375 m maps with the rule (as in Step 15). First we check that the old rule gives back the stored tiles exactly.
"""),
("code", r"""
def isoDay(d):
    return str(datetime.date.fromisoformat(str(d)[:10]))

def relabel(idx, thr):
    # same window as the stored tile; outside the fire's area stays 0 (input) / -1 (label)
    x = wx[idx].copy()
    y = wy[idx].copy()
    m = wmeta.iloc[idx].reset_index(drop=True)
    for (year, fireId), part in m.groupby(["year", "fireId"]):
        npz = np.load(f"{wstsDir}/{year}/{fireId}.npz")
        frac = npz["fireFrac"].astype(np.float32)
        dates = [isoDay(dd) for dd in npz["dates"]]
        H, W = frac.shape[1:]
        for k, row in part.iterrows():
            t = dates.index(isoDay(row.dateToday))
            r0, c0 = int(row.row0), int(row.col0)
            rs, re, cs, ce = max(r0, 0), min(r0 + 64, H), max(c0, 0), min(c0 + 64, W)
            todayMap = np.zeros((64, 64), bool)
            todayMap[rs - r0:re - r0, cs - c0:ce - c0] = frac[t, rs:re, cs:ce] > thr
            label = np.full((64, 64), -1, np.int8)
            label[rs - r0:re - r0, cs - c0:ce - c0] = frac[t + 1, rs:re, cs:ce] > thr
            x[k, todayChannel] = todayMap
            y[k] = np.where(y[k] == -1, -1, label)
    return x, y

def buildPairs(thr):
    # day pairs (d-1 -> d) from each fire's own maps; ignition days (nothing burning on d-1) skipped
    pairRows = []
    for (year, fireId), _ in wmeta.groupby(["year", "fireId"]):
        npz = np.load(f"{wstsDir}/{year}/{fireId}.npz")
        burning = npz["fireFrac"].astype(np.float32) > thr
        days = [datetime.date.fromisoformat(str(dd)[:10]) for dd in npz["dates"]]
        for j in range(1, len(days)):
            if (days[j] - days[j - 1]).days != 1 or not burning[j - 1].any():
                continue
            before, after = burning[j - 1], burning[j]
            pairRows.append({"fire": f"{year}-{fireId}", "year": year, "date": days[j], "burning": int(before.sum()),
                             "stayed": int((before & after).sum()), "new": int((after & ~before).sum())})
    return pd.DataFrame(pairRows)

evalIdx = wstsPick(np.ones(len(wmeta), bool))          # all WSTS random tiles, 2018-2021
oldX, oldY = relabel(evalIdx, 0.0)
keepAll = wy[evalIdx] != -1
agreeLabel = float((oldY == wy[evalIdx])[keepAll].mean())
agreeToday = float((oldX[:, todayChannel] == np.asarray(wx[evalIdx][:, todayChannel]))[keepAll].mean())
print(f"Rebuild check (old rule): label agreement {agreeLabel:.5f}, today agreement {agreeToday:.5f}")
assert min(agreeLabel, agreeToday) >= 0.99, "Rebuilt tiles do not match the stored tiles"
del oldX, oldY, keepAll

evalYear = wmeta.year.values[evalIdx]
evalDay = dayKeyOf(evalIdx)
borderModels = [mm for mm in models if mm[0] in ("NDWS", "WSTS 2018-2020")]
borderRows = []
for ruleName, fr in fireRules.items():
    x, y = relabel(evalIdx, fr)
    pairs = buildPairs(fr)                              # regionSums reads this table
    sumsAll = regionSums(evalIdx)
    for year in years:
        sel = np.where(evalYear == year)[0]
        d = {"x": x[sel], "y": y[sel], "keep": y[sel] != -1}
        d["fire"] = (d["y"] == 1) & d["keep"]
        d["today"] = (d["x"][:, todayChannel] > 0.5) & d["keep"]
        b = behaviour(d["x"], d["y"])
        cP = counts(d["today"], d)
        borderRows.append({"fire rule": ruleName, "year": year, "model": "Persistence", "seed": 0,
                           "true stay": b["stay rate"], "true new": b["new per burning pixel"],
                           "F1 (never re-tune)": f1Of(cP), "F1 (always re-tune)": f1Of(cP),
                           "F1 (check, running)": f1Of(cP), "F1 (oracle, uses labels)": f1Of(cP)})
        for source, arch, seed, path in borderModels:
            if source == "WSTS 2018-2020" and year != 2021:
                continue                                  # never on fires a model was trained on
            m = loadModel(source, arch, seed, path)
            z = logitsOf(m, d["x"])
            del m
            p = sigmoid(z)
            rate = sourceRates[source]
            never = (p >= checkLogits[(source, arch, seed)]) & d["keep"]
            stayEst, newEst = ratesWith(sumsAll[sel], rate, shrinkPixels)
            pt = retune(z, d["today"], d["keep"], stayEst, newEst)
            bT = binsOf(pt, d["keep"])
            kRun, _ = runningThreshold(bT, pt, evalDay[sel])
            always = bT >= kRun[:, None, None]
            g = runningGate(stayEst, newEst, rate, evalDay[sel], gateStay, gateRatio, minHistory)
            borderRows.append({"fire rule": ruleName, "year": year, "model": f"{arch} ({source})", "seed": seed,
                               "training stay": rate["stay rate"], "estimated stay": float(np.median(stayEst)),
                               "true stay": b["stay rate"], "training new": rate["new per burning pixel"],
                               "estimated new": float(np.median(newEst)), "true new": b["new per burning pixel"],
                               "tiles re-tuned": float(g.mean()),
                               "F1 (never re-tune)": f1Of(counts(never, d)), "F1 (always re-tune)": f1Of(counts(always, d)),
                               "F1 (check, running)": f1Of(counts(np.where(g[:, None, None], always, never), d)),
                               "F1 (oracle, uses labels)": f1Of(counts((p >= bestThreshold(p, d["y"])) & d["keep"], d))})
        print(f"{ruleName} {year}: scored ({(time.time() - start) / 60:.0f} min)")
    del x, y
border = pd.DataFrame(borderRows)
border.to_csv(f"{outDir}/borderline-per-seed.csv", index=False)
borderCols = ["training stay", "estimated stay", "true stay", "training new", "estimated new", "true new", "tiles re-tuned",
              "F1 (never re-tune)", "F1 (always re-tune)", "F1 (check, running)", "F1 (oracle, uses labels)"]
borderTable = border.groupby(["fire rule", "year", "model"], sort=False)[borderCols].mean().round(3)
borderTable.to_csv(f"{outDir}/borderline.csv")
display(borderTable)
borderModelsOnly = border[border.model != "Persistence"].groupby(["fire rule", "year", "model"])[borderCols].mean()
bestTwo = borderModelsOnly[["F1 (never re-tune)", "F1 (always re-tune)"]].max(axis=1)
print("Borderline cases where the running check is within 0.005 F1 of the better of never / always:",
      f"{int((borderModelsOnly['F1 (check, running)'] >= bestTwo - 0.005).sum())} of {len(borderModelsOnly)}")
"""),
("markdown", r"""
## 12. Bootstrap over fires with a Holm correction

For each of the 12 cases: the running check against never re-tuning, persistence, the check on the whole test set, and every baseline. F1 is the mean over seeds in every draw. The p-value is a two-sided z test with the bootstrap standard error (with 1000 draws, counting draws cannot give p below about 0.002, which is too coarse for 132 tests; the count-based p is kept as a check); Holm's method then controls the chance of any false "solid" result over **all** comparisons together.
"""),
("code", r"""
import math

def groupSums(key, groupIdx, nG):
    return [np.stack([np.bincount(groupIdx, weights=c[:, j], minlength=nG) for j in range(3)], 1) for c in tileCounts[key]]

def f1Draws(sumsList, W):
    vals = []
    for g in sumsList:
        tp, fp, fn = (W @ g).T
        vals.append(2 * tp / np.maximum(2 * tp + fp + fn, 1))
    return np.mean(vals, 0)

rng = np.random.default_rng(0)
compareTo = ["F1 (never re-tune)", "Persistence", "F1 (check, whole test set)", "F1 (always re-tune, running)",
             "F1 (one global shift)", "F1 (EM prior)", "F1 (BBSE prior)"] + \
            [f"F1 (TENT lr {lr:g})" for lr in tentRates] + [f"F1 (TENT lr {lr:g}, re-picked threshold)" for lr in tentRates]
bootRows = []
for tName in wstsTargets:
    d = targetData(tName)
    nG = int(d["group"].max()) + 1
    W = np.stack([np.bincount(rng.integers(0, nG, nG), minlength=nG) for _ in range(bootstrapRepeats)]).astype(float)
    ones = np.ones((1, nG))
    for model in results[(results.target == tName) & (results.model != "Persistence")].model.unique():
        A = groupSums((tName, model, "F1 (check, running)"), d["group"], nG)
        for other in compareTo:
            B = groupSums((tName, "Persistence", "-") if other == "Persistence" else (tName, model, other), d["group"], nG)
            point = float(f1Draws(A, ones)[0] - f1Draws(B, ones)[0])
            diffs = f1Draws(A, W) - f1Draws(B, W)
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            # with 1000 draws a count-based p cannot go below about 0.002, too coarse for Holm over 132 tests,
            # so p comes from the bootstrap standard error (two-sided z test); the count-based p is kept as a check
            spread = float(diffs.std(ddof=1))
            pValue = float(math.erfc(abs(point) / spread / math.sqrt(2))) if spread > 0 else float(point == 0)
            pCount = min(1.0, 2 * min(((diffs <= 0).sum() + 1) / (len(diffs) + 1), ((diffs >= 0).sum() + 1) / (len(diffs) + 1)))
            bootRows.append({"target": tName, "model": model, "running check vs": other.replace("F1 (", "").rstrip(")"),
                             "F1 difference": point, "95% low": lo, "95% high": hi, "bootstrap sd": spread,
                             "p": pValue, "p (count of draws)": pCount})
bootstrap = pd.DataFrame(bootRows)
order = np.argsort(bootstrap.p.values)
m = len(order)
adjusted = np.empty(m)
running = 0.0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (m - rank) * bootstrap.p.values[i]))
    adjusted[i] = running
bootstrap["p (Holm)"] = adjusted
bootstrap["solid after Holm?"] = np.where(bootstrap["p (Holm)"] < 0.05, "yes", "no")
pCols = ["p", "p (count of draws)", "p (Holm)"]
bootstrap[pCols] = bootstrap[pCols].map(lambda v: float(f"{v:.3g}"))
bootstrap = bootstrap.round({c: 4 for c in bootstrap.columns if c not in pCols})
bootstrap.to_csv(f"{outDir}/bootstrap-holm.csv", index=False)
display(bootstrap.groupby("running check vs").agg(
    meanDifference=("F1 difference", "mean"), solidBetter=("F1 difference", lambda s: int(((s > 0) & (bootstrap.loc[s.index, "solid after Holm?"] == "yes")).sum())),
    solidWorse=("F1 difference", lambda s: int(((s < 0) & (bootstrap.loc[s.index, "solid after Holm?"] == "yes")).sum())),
    cases=("F1 difference", "size")))
json.dump({"gateStay": gateStay, "gateRatio": gateRatio, "minHistory": minHistory, "kappaList": kappaList,
           "tentRates": tentRates, "models": len(models), "comparisons": int(m), "agreeLabel": agreeLabel,
           "agreeToday": agreeToday, "hours": (time.time() - start) / 3600},
          open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files:", sorted(os.listdir(outDir)))
"""),
]

if __name__ == "__main__":
    outFolder = sys.argv[1]
    makeNotebook(step23, f"{outFolder}/wildfire-step-23-checking-the-check.ipynb")
    print("written")
