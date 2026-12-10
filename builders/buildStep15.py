"""Builds the Step 15 notebook: is the NDWS / WSTS fire-behaviour gap partly the satellite?

Reuses the Step 13 cells.
Usage: python buildStep15.py <outFolder>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from buildStep13 import step13, makeNotebook  # noqa: E402

outFolder = sys.argv[1]
code = {k: text for k, (kind, text) in enumerate(step13)}

settings = code[2].replace('outDir = "/kaggle/working/step13"', 'outDir = "/kaggle/working/step15"')
settings += r"""
# fire rules: a 1 km cell is "on fire" if more than this share of its 375 m VIIRS pixels burn
fireRules = {"any VIIRS pixel (as before)": 0.0, "more than 25%": 0.25, "more than 50%": 0.50}
gateStay, gateRatio = 0.10, 1.5
minAgreement = 0.99     # rebuilding with the old rule must give back the old tiles
"""
helpers = code[15].split("# which models may be scored")[0]

step15 = [
("markdown", r"""
# Wildfire Step 15: is the gap partly the satellite?

NDWS fire comes from **MODIS** (1 km pixels). WSTS fire comes from **VIIRS** (375 m pixels), and we called a 1 km cell "on fire" if **any** of its VIIRS pixels burned. VIIRS sees much smaller fires, so this rule may make WSTS fire look different (bigger, longer-lasting) from what MODIS would record.

Inside WSTS (same satellite) the fire behaviour hardly changed (Step 13). So we must check how much of the NDWS ↔ WSTS gap comes from **how fire is recorded**.

**Test:** rebuild the WSTS fire maps with stricter rules. A cell is on fire only if more than 25% or 50% of it burns (closer to what a 1 km MODIS pixel needs). Both today's fire (input) and tomorrow's fire (label) use the same rule. Then:
1. Fire behaviour per rule: stay rate, new fire per burning pixel, tomorrow / today area.
2. The NDWS-trained models (Step 10) and persistence under each rule: AP, stay AP, spread AP, F1 with the NDWS threshold, area-matched, region re-tuning, and check-then-re-tune.

If a stricter rule brings WSTS close to NDWS (stay rate about 0.35) and the NDWS models then do well with their own threshold, the gap is mostly the satellite and the fire rule. If not, the fires really behave differently.

First we rebuild with the old rule and check that we get back exactly the old tiles.

**Inputs:** `wildfire-step-3-look-at-data`, `wildfire-step-7-match-wsts-to-ndws`, `wildfire-step-10-stage2-our-models`. GPU T4. No training; about 30 minutes.
"""),
("markdown", "## 1. Settings"),
("code", settings),
("code", code[3]),
("markdown", "## 2. Data (as in Step 13)"),
("code", code[5]),
("code", code[7]),
("markdown", "## 3. Model code and the NDWS-trained models"),
("code", code[9]),
("code", r"""
models = []
for runName, arch in ndwsRuns:
    for seed in seeds:
        models.append(("NDWS", arch, seed, f"{step10Dir}/{runName.replace(' ', '-')}-seed{seed}-best.pt"))
assert all(os.path.exists(m[3]) for m in models), "Missing Step 10 checkpoints"
print(len(models), "models")
"""),
("markdown", "## 4. Rebuild the WSTS fire maps with each rule"),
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
        dates = [isoDay(d) for d in npz["dates"]]
        H, W = frac.shape[1:]
        for k, row in part.iterrows():
            t = dates.index(isoDay(row.dateToday))
            r0, c0 = int(row.row0), int(row.col0)
            rs, re, cs, ce = max(r0, 0), min(r0 + 64, H), max(c0, 0), min(c0 + 64, W)
            today = np.zeros((64, 64), bool)
            today[rs - r0:re - r0, cs - c0:ce - c0] = frac[t, rs:re, cs:ce] > thr
            label = np.full((64, 64), -1, np.int8)
            label[rs - r0:re - r0, cs - c0:ce - c0] = frac[t + 1, rs:re, cs:ce] > thr
            x[k, todayChannel] = today
            y[k] = np.where(y[k] == -1, -1, label)
    return x, y

evalIdx = wstsPick(np.ones(len(wmeta), bool))          # all WSTS random tiles, 2018-2021
oldX, oldY = relabel(evalIdx, 0.0)
keep = wy[evalIdx] != -1
agreeLabel = float((oldY == wy[evalIdx])[keep].mean())
agreeToday = float((oldX[:, todayChannel] == np.asarray(wx[evalIdx][:, todayChannel]))[keep].mean())
print(f"Rebuild check (old rule): label agreement {agreeLabel:.5f}, today agreement {agreeToday:.5f}")
assert min(agreeLabel, agreeToday) >= minAgreement, "Rebuilt tiles do not match the stored tiles"
del oldX, oldY
"""),
("markdown", "## 5. Region history per rule (for re-tuning; no labels)"),
("code", r"""
def buildPairs(thr):
    # day pairs (d-1 -> d) from each fire's own maps; ignition days (nothing burning on d-1) skipped
    pairRows = []
    for (year, fireId), _ in wmeta.groupby(["year", "fireId"]):
        npz = np.load(f"{wstsDir}/{year}/{fireId}.npz")
        burning = npz["fireFrac"].astype(np.float32) > thr
        days = [datetime.date.fromisoformat(str(d)[:10]) for d in npz["dates"]]
        for j in range(1, len(days)):
            if (days[j] - days[j - 1]).days != 1 or not burning[j - 1].any():
                continue
            before, after = burning[j - 1], burning[j]
            pairRows.append({"fire": f"{year}-{fireId}", "year": year, "date": days[j], "burning": int(before.sum()),
                             "stayed": int((before & after).sum()), "new": int((after & ~before).sum())})
    return pd.DataFrame(pairRows)
""" + code[13].split("pairs = pd.DataFrame(pairRows)")[1]),
("markdown", "## 6. Score under each rule"),
("code", helpers),
("code", r"""
def gateOf(stayEst, newEst, rate):
    return (abs(stayEst - rate["stay rate"]) > gateStay) or \
           (max(newEst / rate["new per burning pixel"], rate["new per burning pixel"] / newEst) > gateRatio)

group = pd.factorize(wmeta.fire.values[evalIdx])[0]
rows, behaviourRows, tileCounts = [], [], {}
for ruleName, thr in fireRules.items():
    x, y = relabel(evalIdx, thr)
    d = {"x": x, "y": y, "keep": y != -1, "group": group}
    d["fire"] = (y == 1) & d["keep"]
    d["today"] = (x[:, todayChannel] > 0.5) & d["keep"]
    b = behaviour(x, y)
    behaviourRows.append({"fire rule": ruleName, **b, "fire pixels today": int(d["today"].sum())})
    pairs = buildPairs(thr)
    sums = regionSums(evalIdx)
    c = counts(d["today"], d)
    tileCounts[(ruleName, "Persistence", "-")] = [c]
    rows.append({"fire rule": ruleName, "model": "Persistence", "seed": 0, "F1 (NDWS threshold)": f1Of(c)})
    rate = sourceRates["NDWS"]
    for source, arch, seed, path in models:
        m = loadModel(source, arch, seed, path)
        z = logitsOf(m, x)
        del m
        p = sigmoid(z)
        stayEst, newEst = regionRates(sums, rate)
        gate = gateOf(np.median(stayEst), np.median(newEst), rate)
        pt = retune(z, d["today"], d["keep"], stayEst, newEst)
        preds = {"F1 (NDWS threshold)": p >= checkLogits[(source, arch, seed)],
                 "F1 (area-matched)": p >= topThreshold(p, d["keep"], rate["tomorrow / today area"] * d["today"].sum()),
                 "F1 (region re-tuning)": pt >= expectedF1Threshold(pt, d["keep"]),
                 "F1 (oracle, uses labels)": p >= bestThreshold(p, y)}
        preds["F1 (check, then re-tune)"] = preds["F1 (region re-tuning)"] if gate else preds["F1 (NDWS threshold)"]
        row = {"fire rule": ruleName, "model": f"{arch} (NDWS)", "seed": seed, "check fired": gate,
               "AP": apOf(p, d["keep"], d["fire"]), "stay AP": apOf(p, d["keep"] & d["today"], d["fire"]),
               "spread AP": apOf(p, d["keep"] & ~d["today"], d["fire"])}
        for rule, pred in preds.items():
            cc = counts(pred & d["keep"], d)
            row[rule] = f1Of(cc)
            tileCounts.setdefault((ruleName, row["model"], rule), []).append(cc)
        rows.append(row)
    del x, y, d
    print(f"{ruleName}: scored ({(time.time() - start) / 60:.0f} min)")

behaviourByRule = pd.DataFrame(behaviourRows).set_index("fire rule")
behaviourByRule.loc["NDWS train (MODIS)"] = {**sourceRates["NDWS"], "fire pixels today": np.nan}
behaviourByRule = behaviourByRule.round(3)
behaviourByRule.to_csv(f"{outDir}/behaviour-by-rule.csv")
display(behaviourByRule)
results = pd.DataFrame(rows)
results["check fired"] = results["check fired"].astype(float)   # True/False -> 1/0 so the mean is right
results.to_csv(f"{outDir}/results-per-seed.csv", index=False)
cols = ["AP", "stay AP", "spread AP", "F1 (NDWS threshold)", "F1 (area-matched)", "F1 (region re-tuning)",
        "F1 (check, then re-tune)", "F1 (oracle, uses labels)", "check fired"]
mainTable = results.groupby(["fire rule", "model"], sort=False)[cols].mean().round(3)
mainTable.to_csv(f"{outDir}/main-table.csv")
display(mainTable)
"""),
("markdown", "## 7. Bootstrap over fires, 95% intervals (FireUNet-M)"),
("code", r"""
def f1Boot(key, weights):
    vals = []
    for c in tileCounts[key]:
        g = np.stack([np.bincount(group, weights=c[:, j], minlength=len(weights)) for j in range(3)], 1)
        tp, fp, fn = weights @ g
        vals.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(vals))

rng = np.random.default_rng(0)
nG = group.max() + 1
draws = [np.bincount(rng.integers(0, nG, nG), minlength=nG).astype(float) for _ in range(bootstrapRepeats)]
ones = np.ones(nG)
bootRows = []
for ruleName in fireRules:
    M = "FireUNet-M (NDWS)"
    P = (ruleName, "Persistence", "-")
    for a, b, label in [((ruleName, M, "F1 (NDWS threshold)"), P, "NDWS threshold vs persistence"),
                        ((ruleName, M, "F1 (check, then re-tune)"), P, "check, then re-tune vs persistence"),
                        ((ruleName, M, "F1 (check, then re-tune)"), (ruleName, M, "F1 (NDWS threshold)"),
                         "check, then re-tune vs NDWS threshold")]:
        point = f1Boot(a, ones) - f1Boot(b, ones)
        diffs = np.array([f1Boot(a, w_) - f1Boot(b, w_) for w_ in draws])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        bootRows.append({"fire rule": ruleName, "comparison": label, "F1 difference": point, "95% low": lo,
                         "95% high": hi, "solid?": "yes" if (lo > 0 or hi < 0) else "no"})
        print(f"{ruleName} | {label}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
pd.DataFrame(bootRows).round(4).to_csv(f"{outDir}/bootstrap.csv", index=False)
json.dump({"agreeLabel": agreeLabel, "agreeToday": agreeToday, "hours": (time.time() - start) / 3600},
          open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files:", sorted(os.listdir(outDir)))
"""),
]

makeNotebook(step15, f"{outFolder}/wildfire-step-15-sensor-check.ipynb")
print("written")
