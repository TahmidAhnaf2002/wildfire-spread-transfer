"""Builds the Step 16 notebook: results per year, example tiles for the paper, NDWS split sizes.

Reuses the Step 13 cells.
Usage: python buildStep16.py <outFolder>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from buildStep13 import step13, makeNotebook  # noqa: E402

outFolder = sys.argv[1]
code = {k: text for k, (kind, text) in enumerate(step13)}

settings = code[2].replace('outDir = "/kaggle/working/step13"', 'outDir = "/kaggle/working/step16"')
settings += r"""
gateStay, gateRatio = 0.10, 1.5   # the check's limits (fixed before Step 14)
exampleMinBurning = 40            # example tiles: at least this many burning pixels today
exampleCount = 12                 # example tiles saved (the paper shows the first 3)
exampleSeed = 0                   # random pick, fixed before looking at any tile
"""
helpers = code[15].split("# which models may be scored")[0]

step16 = [
("markdown", r"""
# Wildfire Step 16: results per year and example tiles

Three small things the paper still needs. No training.

1. **NDWS split sizes**: the number of train / eval / test tiles, printed from the data.
2. **Results per year**: models trained on NDWS (FireUNet-M and FireUNet-L, Step 10, 3 seeds) and persistence on the WSTS random tiles of each year (2018, 2019, 2020, 2021) and of all years. Scores: AP, stay AP, spread AP, and F1 with the NDWS threshold, area-matched, region re-tuning, check-then-re-tune and the oracle threshold. Each year is its own region: the check and the re-tuning threshold are worked out per year. Fire behaviour per year is shown too. Bootstrap over fires per year.
3. **Example tiles**: 12 WSTS tiles picked at random (seed 0) among tiles with at least 40 burning pixels today. For each: today's fire, tomorrow's true fire, FireUNet-M (seed 0) with the NDWS threshold, and after check-then-re-tune. The maps are saved as `examples.npz` so the paper figure can be drawn outside Kaggle.

**Inputs:** `wildfire-step-3-look-at-data`, `wildfire-step-7-match-wsts-to-ndws`, `wildfire-step-10-stage2-our-models`. GPU T4. About 20 minutes.
"""),
("markdown", "## 1. Settings"),
("code", settings),
("code", code[3] + "\nimport matplotlib.pyplot as plt\n"),
("markdown", "## 2. Data (as in Step 13)"),
("code", code[5]),
("code", r"""
ndwsSizes = {s: int(len(ndws[s]["y"])) for s in ["train", "eval", "test"]}
ndwsSizes["total"] = sum(ndwsSizes.values())
print("NDWS tiles:", ndwsSizes)
"""),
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
("markdown", "## 4. Region history (no labels, as in Step 13)"),
("code", code[13]),
("markdown", "## 5. Score per year"),
("code", helpers),
("code", r"""
def gateOf(stayEst, newEst, rate):
    return (abs(stayEst - rate["stay rate"]) > gateStay) or \
           (max(newEst / rate["new per burning pixel"], rate["new per burning pixel"] / newEst) > gateRatio)

evalIdx = wstsPick(np.ones(len(wmeta), bool))          # all WSTS random tiles, 2018-2021
x, y = wx[evalIdx], wy[evalIdx]
keep = y != -1
fire = (y == 1) & keep
today = (np.asarray(x[:, todayChannel], dtype=np.float32) > 0.5) & keep
yearOf = wmeta.year.values[evalIdx]
fireOf = wmeta.fire.values[evalIdx]
regions = {str(yr): yearOf == yr for yr in years}
regions["all years"] = np.ones(len(evalIdx), bool)

rate = sourceRates["NDWS"]
sums = regionSums(evalIdx)
stayEst, newEst = regionRates(sums, rate)

behaviourRows = []
for name, m in regions.items():
    behaviourRows.append({"year": name, "tiles": int(m.sum()), "fires": int(pd.Series(fireOf[m]).nunique()),
                          **behaviour(x[m], y[m]),
                          "estimated stay rate": float(np.median(stayEst[m])),
                          "estimated new per burning pixel": float(np.median(newEst[m]))})
behaviourByYear = pd.DataFrame(behaviourRows).set_index("year").round(3)
behaviourByYear.to_csv(f"{outDir}/behaviour-by-year.csv")
display(behaviourByYear)

rows, tileCounts = [], {}
for name, m in regions.items():
    d = {"keep": keep[m], "fire": fire[m]}
    c = counts(today[m], d)
    tileCounts[(name, "Persistence", "-")] = [c]
    rows.append({"year": name, "model": "Persistence", "seed": 0,
                 "AP": apOf(today[m].astype(np.float32), keep[m], fire[m]), "F1 (NDWS threshold)": f1Of(c)})

examples = None
for source, arch, seed, path in models:
    net = loadModel(source, arch, seed, path)
    z = logitsOf(net, x)
    del net
    p = sigmoid(z)
    pt = retune(z, today, keep, stayEst, newEst)
    del z
    for name, m in regions.items():
        d = {"keep": keep[m], "fire": fire[m]}
        pm, ptm = p[m], pt[m]
        gate = gateOf(np.median(stayEst[m]), np.median(newEst[m]), rate)
        retuneThr = expectedF1Threshold(ptm, keep[m])
        preds = {"F1 (NDWS threshold)": pm >= checkLogits[(source, arch, seed)],
                 "F1 (area-matched)": pm >= topThreshold(pm, keep[m], rate["tomorrow / today area"] * today[m].sum()),
                 "F1 (region re-tuning)": ptm >= retuneThr,
                 "F1 (oracle, uses labels)": pm >= bestThreshold(pm, y[m])}
        preds["F1 (check, then re-tune)"] = preds["F1 (region re-tuning)"] if gate else preds["F1 (NDWS threshold)"]
        row = {"year": name, "model": f"{arch} (NDWS)", "seed": seed, "check fired": float(gate),
               "AP": apOf(pm, keep[m], fire[m]), "stay AP": apOf(pm, keep[m] & today[m], fire[m]),
               "spread AP": apOf(pm, keep[m] & ~today[m], fire[m])}
        for rule, pred in preds.items():
            cc = counts(pred & keep[m], d)
            row[rule] = f1Of(cc)
            tileCounts.setdefault((name, row["model"], rule), []).append(cc)
        rows.append(row)
        if arch == "FireUNet-M" and seed == 0 and name == "all years":
            examples = {"p": p, "pt": pt, "ndwsThreshold": checkLogits[(source, arch, seed)],
                        "retuneThreshold": retuneThr, "checkFired": gate}
    del p, pt
    print(f"{arch} seed {seed}: scored ({(time.time() - start) / 60:.0f} min)")

results = pd.DataFrame(rows)
results.to_csv(f"{outDir}/results-per-seed.csv", index=False)
cols = ["AP", "stay AP", "spread AP", "F1 (NDWS threshold)", "F1 (area-matched)", "F1 (region re-tuning)",
        "F1 (check, then re-tune)", "F1 (oracle, uses labels)", "check fired"]
yearTable = results.groupby(["year", "model"], sort=False)[cols].mean().round(3)
yearTable.to_csv(f"{outDir}/per-year-table.csv")
display(yearTable)
"""),
("markdown", "## 6. Bootstrap over fires per year, 95% intervals (FireUNet-M)"),
("code", r"""
def f1Boot(key, group, weights):
    vals = []
    for c in tileCounts[key]:
        g = np.stack([np.bincount(group, weights=c[:, j], minlength=len(weights)) for j in range(3)], 1)
        tp, fp, fn = weights @ g
        vals.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(vals))

rng = np.random.default_rng(0)
bootRows = []
M = "FireUNet-M (NDWS)"
for name, m in regions.items():
    group = pd.factorize(fireOf[m])[0]
    nG = group.max() + 1
    draws = [np.bincount(rng.integers(0, nG, nG), minlength=nG).astype(float) for _ in range(bootstrapRepeats)]
    ones = np.ones(nG)
    P = (name, "Persistence", "-")
    for a, b, label in [((name, M, "F1 (NDWS threshold)"), P, "NDWS threshold vs persistence"),
                        ((name, M, "F1 (check, then re-tune)"), P, "check, then re-tune vs persistence")]:
        point = f1Boot(a, group, ones) - f1Boot(b, group, ones)
        diffs = np.array([f1Boot(a, group, w_) - f1Boot(b, group, w_) for w_ in draws])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        bootRows.append({"year": name, "comparison": label, "F1 difference": point, "95% low": lo,
                         "95% high": hi, "solid?": "yes" if (lo > 0 or hi < 0) else "no"})
        print(f"{name} | {label}: {point:+.3f} [{lo:+.3f}, {hi:+.3f}]")
pd.DataFrame(bootRows).round(4).to_csv(f"{outDir}/bootstrap-by-year.csv", index=False)
"""),
("markdown", "## 7. Example tiles (picked at random, not by result)"),
("code", r"""
big = np.where((today.sum(axis=(1, 2)) >= exampleMinBurning) & (fire.sum(axis=(1, 2)) > 0))[0]
pick = np.random.default_rng(exampleSeed).choice(big, size=min(exampleCount, len(big)), replace=False)
print(len(big), "tiles qualify; picked", list(pick))
np.savez_compressed(f"{outDir}/examples.npz",
                    today=today[pick], label=y[pick], prob=examples["p"][pick].astype(np.float16),
                    probRetuned=examples["pt"][pick].astype(np.float16),
                    ndwsThreshold=examples["ndwsThreshold"], retuneThreshold=examples["retuneThreshold"],
                    checkFired=examples["checkFired"], fire=fireOf[pick].astype(str),
                    date=wmeta.dateToday.values[evalIdx][pick].astype(str))

def tileF1(pred, i):
    k = keep[i]
    tp = (pred & fire[i]).sum(); fp = (pred & k & ~fire[i]).sum(); fn = (~pred & fire[i]).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)

fig, axes = plt.subplots(3, 4, figsize=(10, 7.8))
for r, i in enumerate(pick[:3]):
    panels = [("Today's fire", today[i]), ("Tomorrow (true)", fire[i]),
              ("NDWS threshold", (examples["p"][i] >= examples["ndwsThreshold"]) & keep[i]),
              ("Check, then re-tune", (examples["pt"][i] >= examples["retuneThreshold"]) & keep[i])]
    for c, (title, img) in enumerate(panels):
        ax = axes[r, c]
        ax.imshow(np.where(keep[i], img.astype(float), np.nan), cmap="Oranges", vmin=0, vmax=1.3)
        extra = f"\nF1 {tileF1(img, i):.2f}" if c >= 2 else ""
        ax.set_title(title + extra if r == 0 else extra.strip(), fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
plt.savefig(f"{outDir}/examples-preview.png", dpi=120)
plt.show()

json.dump({"ndwsSizes": ndwsSizes, "examplesQualifying": int(len(big)), "examplesPicked": [int(i) for i in pick],
           "hours": (time.time() - start) / 3600}, open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files:", sorted(os.listdir(outDir)))
"""),
]

makeNotebook(step16, f"{outFolder}/wildfire-step-16-years-and-examples.ipynb")
print("written")
