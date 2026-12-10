"""Builds the Step 18 notebook: re-tuning by distance from the fire (no labels, no training).

Reuses the Step 13/14 cells. Usage: python buildStep18.py <outFolder>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from buildStep13 import step13, makeNotebook  # noqa: E402
from buildStep14 import step14  # noqa: E402

outFolder = sys.argv[1]
code = {k: text for k, (kind, text) in enumerate(step13)}
code14 = {k: text for k, (kind, text) in enumerate(step14)}

settings = code[2].replace('outDir = "/kaggle/working/step13"', 'outDir = "/kaggle/working/step18"')
settings += r"""
gateStay, gateRatio = 0.10, 1.5   # the Step 14 check, unchanged
ringWidth = 2                     # "near" = within 2 pixels (2 km) of today's fire; fixed before any result
"""
scoreHelpers = code[15].split("# which models may be scored")[0]

step18 = [
("markdown", r"""
# Wildfire Step 18: re-tuning by distance from the fire

Step 17 showed one leftover flaw of check-then-re-tune: after re-tuning, a small group of pixels **next to** the fire is still too sure of new fire. The cause: Step 14 uses **one** shift for all pixels that are not burning, near or far.

Here we use **three** shifts per tile, one for each group:
1. pixels **burning today** (does the fire stay?),
2. pixels **near** today's fire (within 2 km, does the fire spread there?),
3. pixels **farther away** (does new fire appear there?).

The target for each group comes, as before, from the region's own past fire maps (no labels, ignition days skipped, pulled toward the training rates while there is little history). The check (gate) is the same as in Step 14. The 2 km ring was fixed before looking at any result.

We compare, for every model and test set: never re-tune, Step 14 re-tuning (2 groups) and the new 3-group re-tuning, plus persistence. We also check calibration near the fire.

**Inputs:** `wildfire-step-3-look-at-data`, `wildfire-step-7-match-wsts-to-ndws`, `wildfire-step-10-stage2-our-models`, `wildfire-step-13-more-transfer-directions`. GPU T4. No training.
"""),
("markdown", "## 1. Settings"),
("code", settings),
("code", code[3]),
("markdown", "## 2. Data and splits (as in Step 13)"),
("code", code[5]),
("code", code[7]),
("markdown", "## 3. Model code and the trained models (Steps 10 and 13)"),
("code", code[9]),
("code", code14[11]),
("markdown", "## 4. Region history (as in Step 13) and the Step 14 re-tuning"),
("code", code[13]),
("code", scoreHelpers),
("markdown", r"""
## 5. Rates by distance
For tiles we count, per burning pixel: fire that stays, new fire **near** (within 2 km) and new fire **far**. For the region history we count the same from past day pairs of the test fires (same year, day ≤ today).
"""),
("code", r"""
def nearOf(burning):
    # pixels within ringWidth of a burning pixel, not burning themselves (works on 2-D or 3-D boolean arrays)
    t = torch.from_numpy(np.ascontiguousarray(burning)).float()
    t = t[None, None] if t.ndim == 2 else t[:, None]
    k = 2 * ringWidth + 1
    grown = F.max_pool2d(t, k, stride=1, padding=ringWidth)[:, 0].numpy() > 0.5
    grown = grown[0] if burning.ndim == 2 else grown
    return grown & ~burning

def behaviour3(x, y, size=512):
    sums = np.zeros(4)                      # burning, stayed, new near, new far
    for i in range(0, len(y), size):
        yy = y[i:i + size]
        keep = yy != -1
        today = (np.asarray(x[i:i + size, todayChannel], dtype=np.float32) > 0.5) & keep
        fire = (yy == 1) & keep
        near = nearOf(today) & keep
        sums += [today.sum(), (fire & today).sum(), (fire & near).sum(), (fire & keep & ~today & ~near).sum()]
    b = max(sums[0], 1)
    return {"stay rate": sums[1] / b, "new near per burning pixel": sums[2] / b, "new far per burning pixel": sums[3] / b}

sourceRates3 = {"NDWS": behaviour3(ndws["train"]["x"], ndws["train"]["y"])}
for k, (tr, _) in sources.items():
    sourceRates3[k] = behaviour3(wx[tr], wy[tr])
display(pd.DataFrame(sourceRates3).T.round(3))

pairRows3 = []
for (year, fireId), _ in wmeta.groupby(["year", "fireId"]):
    npz = np.load(f"{wstsDir}/{year}/{fireId}.npz")
    burning = npz["fireFrac"].astype(np.float32) > 0
    days = [datetime.date.fromisoformat(str(d)) for d in npz["dates"]]
    for j in range(1, len(days)):
        if (days[j] - days[j - 1]).days != 1 or not burning[j - 1].any():
            continue
        before, after = burning[j - 1], burning[j]
        near = nearOf(before)
        pairRows3.append({"fire": f"{year}-{fireId}", "year": year, "date": days[j], "burning": int(before.sum()),
                          "stayed": int((before & after).sum()), "newNear": int((after & near).sum()),
                          "newFar": int((after & ~before & ~near).sum())})
pairs3 = pd.DataFrame(pairRows3)

def regionSums3(idx):
    m = wmeta.iloc[idx]
    pool = pairs3[pairs3.fire.isin(set(m.fire))]
    out = np.zeros((len(m), 4))
    for k, row in enumerate(m.itertuples()):
        today = datetime.date.fromisoformat(str(row.dateToday))
        p = pool[(pool.year == row.year) & (pool.date <= today)]
        out[k] = [p.burning.sum(), p.stayed.sum(), p.newNear.sum(), p.newFar.sum()]
    return out

def regionRates3(sums, prior):
    b = sums[:, 0] + shrinkPixels
    return ((sums[:, 1] + shrinkPixels * prior["stay rate"]) / b,
            (sums[:, 2] + shrinkPixels * prior["new near per burning pixel"]) / b,
            (sums[:, 3] + shrinkPixels * prior["new far per burning pixel"]) / b)

def retune3(z, today, keep, stay, newNear, newFar):
    out = np.zeros(z.shape, np.float32)
    for i0 in range(0, len(z), 512):
        sl = slice(i0, i0 + 512)
        zt = torch.from_numpy(z[sl]).to(device)
        tb, kp = today[sl], keep[sl]
        nr = nearOf(tb) & kp
        groups = [tb & kp, nr, kp & ~tb & ~nr]
        nB = torch.from_numpy((tb & kp).sum(axis=(1, 2)).astype(np.float32)).to(device)
        shift = torch.zeros(zt.shape, device=device)
        for g, rate in zip(groups, [stay, newNear, newFar]):
            gm = torch.from_numpy(g).to(device)
            d = solveShift(zt, gm.float(), torch.from_numpy(rate[sl]).to(device).float() * nB)
            shift = torch.where(gm, d[:, None, None], shift)
        out[sl] = torch.sigmoid(zt + shift).cpu().numpy()
    return out
"""),
("markdown", "## 6. Score: never / Step 14 (2 groups) / by distance (3 groups)"),
("code", r"""
allowed = {"NDWS": set(targets),
           "WSTS 2018-2020": {"WSTS 2021"},
           "WSTS low elevation": {"WSTS low elevation (test fires)", "WSTS high elevation (test fires)"},
           "WSTS high elevation": {"WSTS low elevation (test fires)", "WSTS high elevation (test fires)"}}
wstsTargets = [t for t in targets if t != "NDWS test"]

def gateOf(stayEst, newEst, rate):
    ratio = np.maximum(newEst / rate["new per burning pixel"], rate["new per burning pixel"] / newEst)
    return (np.abs(stayEst - rate["stay rate"]) > gateStay) | (ratio > gateRatio)

def prfa(c):
    tp, fp, fn = c.sum(0)
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "area ratio": (tp + fp) / max(tp + fn, 1)}

def nearEce(p, d):
    # calibration error on pixels near today's fire (10 bins, weighted by pixel count)
    near = nearOf(d["today"]) & d["keep"]
    pv, fv = p[near], d["fire"][near]
    b = np.clip((pv * 10).astype(int), 0, 9)
    n = np.bincount(b, minlength=10)
    gap = np.abs(np.bincount(b, weights=pv, minlength=10) - np.bincount(b, weights=fv, minlength=10))
    return float(gap.sum() / max(n.sum(), 1))

rows, tileCounts = [], {}
for tName in wstsTargets:
    d = targetData(tName)
    sums = regionSums(targets[tName])
    sums3 = regionSums3(targets[tName])
    c = counts(d["today"], d)
    tileCounts[(tName, "Persistence", "-")] = [c]
    rows.append({"target": tName, "model": "Persistence", "seed": 0, "F1 (never re-tune)": f1Of(c), **prfa(c)})
    for source, arch, seed, path in models:
        if tName not in allowed[source]:
            continue
        m = loadModel(source, arch, seed, path)
        z = logitsOf(m, d["x"])
        del m
        p = sigmoid(z)
        stayEst, newEst = regionRates(sums, sourceRates[source])
        stay3, near3, far3 = regionRates3(sums3, sourceRates3[source])
        gate = gateOf(stayEst, newEst, sourceRates[source])
        p2 = retune(z, d["today"], d["keep"], stayEst, newEst)
        p3 = retune3(z, d["today"], d["keep"], stay3, near3, far3)
        cNever = counts((p >= checkLogits[(source, arch, seed)]) & d["keep"], d)
        c2 = np.where(gate[:, None], counts((p2 >= expectedF1Threshold(p2, d["keep"])) & d["keep"], d), cNever)
        c3 = np.where(gate[:, None], counts((p3 >= expectedF1Threshold(p3, d["keep"])) & d["keep"], d), cNever)
        model = f"{arch} ({source})"
        row = {"target": tName, "model": model, "seed": seed, "tiles re-tuned": float(gate.mean()),
               "F1 (never re-tune)": f1Of(cNever), "F1 (Step 14, 2 groups)": f1Of(c2), "F1 (by distance, 3 groups)": f1Of(c3),
               **prfa(c3),
               "near ECE (as trained)": nearEce(p, d), "near ECE (Step 14)": nearEce(np.where(gate[:, None, None], p2, p), d),
               "near ECE (by distance)": nearEce(np.where(gate[:, None, None], p3, p), d)}
        for rule, cc in [("never", cNever), ("2 groups", c2), ("3 groups", c3)]:
            tileCounts.setdefault((tName, model, rule), []).append(cc)
        rows.append(row)
        del z, p, p2, p3
    print(f"{tName}: scored ({(time.time() - start) / 60:.0f} min)")

results = pd.DataFrame(rows)
results.to_csv(f"{outDir}/results-per-seed.csv", index=False)
cols = ["F1 (never re-tune)", "F1 (Step 14, 2 groups)", "F1 (by distance, 3 groups)", "precision", "recall", "area ratio",
        "tiles re-tuned", "near ECE (as trained)", "near ECE (Step 14)", "near ECE (by distance)"]
mainTable = results.groupby(["target", "model"], sort=False)[cols].mean().round(3)
mainTable.to_csv(f"{outDir}/main-table.csv")
display(mainTable)
"""),
("markdown", "## 7. Bootstrap over fires, 95% intervals"),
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
    for model in results[(results.target == tName) & (results.model != "Persistence")].model.unique():
        tests = [((tName, model, "3 groups"), (tName, model, "2 groups"), "3 groups vs 2 groups"),
                 ((tName, model, "3 groups"), (tName, "Persistence", "-"), "3 groups vs persistence")]
        for a, b, label in tests:
            point = f1Boot(a, d["group"], ones) - f1Boot(b, d["group"], ones)
            diffs = np.array([f1Boot(a, d["group"], w_) - f1Boot(b, d["group"], w_) for w_ in draws])
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            bootRows.append({"target": tName, "model": model, "comparison": label, "F1 difference": point,
                             "95% low": lo, "95% high": hi, "solid?": "yes" if (lo > 0 or hi < 0) else "no"})
            print(f"{tName} | {model} | {label}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
bootstrap = pd.DataFrame(bootRows).round(4)
bootstrap.to_csv(f"{outDir}/bootstrap.csv", index=False)
json.dump({"ringWidth": ringWidth, "models": len(models), "hours": (time.time() - start) / 3600},
          open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files:", sorted(os.listdir(outDir)))
"""),
]

if __name__ == "__main__":
    makeNotebook(step18, f"{outFolder}/wildfire-step-18-retune-by-distance.ipynb")
    print("written")
