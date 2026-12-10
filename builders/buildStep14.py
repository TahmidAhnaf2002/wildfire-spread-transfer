"""Builds the Step 14 notebook: check first, then re-tune (a gate that needs no labels).

It reuses the Step 13 cells for data, splits, model and history, and the trained
checkpoints from Steps 10 and 13. No training.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from buildStep13 import step13, makeNotebook  # noqa: E402

outFolder = sys.argv[1]
code = {k: text for k, (kind, text) in enumerate(step13)}

settings = code[2].replace('outDir = "/kaggle/working/step13"', 'outDir = "/kaggle/working/step14"')
settings += r"""
# the gate: re-tune a tile only if its past fire maps show rates far from the training rates
gateStay = 0.10          # stay-rate difference
gateRatio = 1.5          # new-fire ratio (either way)
sweepStay = [0.05, 0.10, 0.15, 0.20, 0.30]
sweepRatio = [1.25, 1.5, 2.0, 3.0]
"""
scoreHelpers = code[15].split("# which models may be scored")[0]

step14 = [
("markdown", r"""
# Wildfire Step 14: check first, then re-tune

Step 13 showed two things:
- Region re-tuning brings NDWS-trained models up to persistence on WSTS.
- But re-tuning **hurts** models trained on WSTS itself (−0.015 to −0.035 F1), because there was nothing to fix.

So here we add a simple **check (gate)** before re-tuning. It uses no labels:

1. From the region's own past fire maps (day pairs up to today), estimate the stay rate and the new fire per burning pixel. This is the same estimate as Step 13 (ignition days skipped, pulled toward the training rates while there are few burning pixels).
2. Compare with the rates of the data the model was trained on.
3. **Re-tune only if they are far apart:** stay rate differs by more than 0.10, or new fire differs by more than 1.5× (either way). Otherwise keep the model's own threshold.

These two limits were fixed **before** looking at any results. We also show a sweep over many limits, so a reader can see the result does not depend on the exact choice.

We check the gate per tile and per region (one decision for the whole test set). Goal: **never worse** than the better of "never re-tune" and "always re-tune".

**Inputs to attach:** `wildfire-step-3-look-at-data`, `wildfire-step-7-match-wsts-to-ndws`, `wildfire-step-10-stage2-our-models`, `wildfire-step-13-more-transfer-directions`.
Settings: **GPU T4**, **Internet ON**. No training; about 30–45 minutes.
"""),
("markdown", "## 1. Settings"),
("code", settings),
("code", code[3]),
("markdown", "## 2. Data and splits (exactly as in Step 13)"),
("code", code[5]),
("markdown", "## 3. Fire behaviour"),
("code", code[7]),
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
("markdown", "## 7. Score: never / always / gated re-tuning"),
("code", scoreHelpers),
("code", r"""
allowed = {"NDWS": set(targets),
           "WSTS 2018-2020": {"WSTS 2021"},
           "WSTS low elevation": {"WSTS low elevation (test fires)", "WSTS high elevation (test fires)"},
           "WSTS high elevation": {"WSTS low elevation (test fires)", "WSTS high elevation (test fires)"}}
wstsTargets = [t for t in targets if t != "NDWS test"]   # NDWS has no fire histories, so no gate there

def gateOf(stayEst, newEst, rate, gs, gr):
    stayGap = np.abs(stayEst - rate["stay rate"])
    ratio = np.maximum(newEst / rate["new per burning pixel"], rate["new per burning pixel"] / newEst)
    return (stayGap > gs) | (ratio > gr)

rows, sweepRows, estRows, tileCounts = [], [], [], {}
for tName in wstsTargets:
    d = targetData(tName)
    sums = regionSums(targets[tName])
    trueRate = behaviour(d["x"], d["y"])
    c = counts(d["today"], d)
    tileCounts[(tName, "Persistence", "-")] = [c]
    rows.append({"target": tName, "model": "Persistence", "seed": 0, "F1 (never re-tune)": f1Of(c)})
    for source, arch, seed, path in models:
        if tName not in allowed[source]:
            continue
        m = loadModel(source, arch, seed, path)
        z = logitsOf(m, d["x"])
        del m
        p = sigmoid(z)
        rate = sourceRates[source]
        stayEst, newEst = regionRates(sums, rate)
        pt = retune(z, d["today"], d["keep"], stayEst, newEst)
        cNever = counts((p >= checkLogits[(source, arch, seed)]) & d["keep"], d)
        cAlways = counts((pt >= expectedF1Threshold(pt, d["keep"])) & d["keep"], d)
        gTile = gateOf(stayEst, newEst, rate, gateStay, gateRatio)
        gRegion = bool(gateOf(np.median(stayEst), np.median(newEst), rate, gateStay, gateRatio))
        cTile = np.where(gTile[:, None], cAlways, cNever)
        cRegion = cAlways if gRegion else cNever
        model = f"{arch} ({source})"
        rules = {"F1 (never re-tune)": cNever, "F1 (always re-tune)": cAlways,
                 "F1 (gated, per tile)": cTile, "F1 (gated, per region)": cRegion}
        row = {"target": tName, "model": model, "seed": seed,
               "tiles re-tuned": float(gTile.mean()), "region re-tuned": gRegion}
        for rule, cc in rules.items():
            row[rule] = f1Of(cc)
            tileCounts.setdefault((tName, model, rule), []).append(cc)
        rows.append(row)
        for gs in sweepStay:
            for gr in sweepRatio:
                g = gateOf(stayEst, newEst, rate, gs, gr)
                sweepRows.append({"target": tName, "model": model, "seed": seed, "stay limit": gs, "ratio limit": gr,
                                  "F1": f1Of(np.where(g[:, None], cAlways, cNever))})
        estRows.append({"target": tName, "trained on": source,
                        "training stay": rate["stay rate"], "estimated stay": float(np.median(stayEst)),
                        "true stay": trueRate["stay rate"],
                        "training new": rate["new per burning pixel"], "estimated new": float(np.median(newEst)),
                        "true new": trueRate["new per burning pixel"]})
    print(f"{tName}: scored ({(time.time() - start) / 60:.0f} min)")

results = pd.DataFrame(rows)
results.to_csv(f"{outDir}/results-per-seed.csv", index=False)
cols = ["F1 (never re-tune)", "F1 (always re-tune)", "F1 (gated, per tile)", "F1 (gated, per region)",
        "tiles re-tuned", "region re-tuned"]
mainTable = results.groupby(["target", "model"], sort=False)[cols].mean().round(3)
mainTable.to_csv(f"{outDir}/main-table.csv")
display(mainTable)
estimates = pd.DataFrame(estRows).drop_duplicates(["target", "trained on"]).round(3)
estimates.to_csv(f"{outDir}/rate-estimates.csv", index=False)
display(estimates)
"""),
("markdown", r"""
## 8. Does the result depend on the exact limits?
For every pair of limits: how often the gated rule is at least as good as the better of never / always (mean over seeds, within 0.005 F1).
"""),
("code", r"""
sweep = pd.DataFrame(sweepRows).groupby(["target", "model", "stay limit", "ratio limit"]).F1.mean().reset_index()
best = results.groupby(["target", "model"])[["F1 (never re-tune)", "F1 (always re-tune)"]].mean().max(axis=1).rename("best of two")
sweep = sweep.join(best, on=["target", "model"])
sweep["not worse"] = sweep.F1 >= sweep["best of two"] - 0.005
sweep.round(4).to_csv(f"{outDir}/gate-sweep.csv", index=False)
sweepSummary = sweep.groupby(["stay limit", "ratio limit"]).agg(
    casesNotWorse=("not worse", "mean"), worstLoss=("F1", lambda s: (s - sweep.loc[s.index, "best of two"]).min())).round(3)
sweepSummary.to_csv(f"{outDir}/gate-sweep-summary.csv")
display(sweepSummary)
"""),
("markdown", "## 9. Bootstrap over fires, 95% intervals"),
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
        G = (tName, model, "F1 (gated, per tile)")
        tests = [(G, (tName, model, "F1 (never re-tune)"), "gated vs never"),
                 (G, (tName, model, "F1 (always re-tune)"), "gated vs always"),
                 (G, (tName, "Persistence", "-"), "gated vs persistence")]
        for a, b, label in tests:
            point = f1Boot(a, d["group"], ones) - f1Boot(b, d["group"], ones)
            diffs = np.array([f1Boot(a, d["group"], w_) - f1Boot(b, d["group"], w_) for w_ in draws])
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            bootRows.append({"target": tName, "model": model, "comparison": label, "F1 difference": point,
                             "95% low": lo, "95% high": hi, "solid?": "yes" if (lo > 0 or hi < 0) else "no"})
            print(f"{tName} | {model} | {label}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
bootstrap = pd.DataFrame(bootRows).round(4)
bootstrap.to_csv(f"{outDir}/bootstrap.csv", index=False)
json.dump({"gateStay": gateStay, "gateRatio": gateRatio, "models": len(models), "hours": (time.time() - start) / 3600},
          open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files:", sorted(os.listdir(outDir)))
"""),
]

if __name__ == "__main__":
    makeNotebook(step14, f"{outFolder}/wildfire-step-14-check-then-retune.ipynb")
    print("written")
