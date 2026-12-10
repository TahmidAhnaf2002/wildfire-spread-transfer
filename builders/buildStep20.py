"""Builds the Step 20 notebook: "how sure are we?" maps with conformal prediction (no training).

Reuses the Step 13/14 cells. Usage: python buildStep20.py <outFolder>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from buildStep13 import step13, makeNotebook  # noqa: E402
from buildStep14 import step14  # noqa: E402

outFolder = sys.argv[1]
code = {k: text for k, (kind, text) in enumerate(step13)}
code14 = {k: text for k, (kind, text) in enumerate(step14)}

settings = code[2].replace('outDir = "/kaggle/working/step13"', 'outDir = "/kaggle/working/step20"')
settings += r"""
gateStay, gateRatio = 0.10, 1.5   # the Step 14 check
alpha = 0.10                      # aim: the true answer is inside the set for at least 90% of pixels
ringWidth = 2                     # "near" = within 2 km of today's fire (as in Step 18)
minPastTiles = 40                 # months with fewer past tiles are skipped
maxCalibPixels = 200000           # per group, randomly sampled from the past tiles
exampleMinBurning, exampleCount, exampleSeed = 40, 12, 0   # same example tiles as Steps 16 and 17
"""
scoreHelpers = code[15].split("# which models may be scored")[0]

step20 = [
("markdown", r"""
# Wildfire Step 20: "how sure are we?" maps

A yes/no fire map hides how sure the model is. **Conformal prediction** turns the model's fire chances into a map with three kinds of pixels: **sure fire**, **sure no fire** and **unsure**, with a promise: the true answer is inside the set for at least 90% of pixels.

The promise needs a few past examples with known answers from the same place. We have them: the region's **past day pairs**. Month by month:

1. Take the past tiles of the test region (same year, tomorrow before the month starts), as in Step 19.
2. Score them with the NDWS-trained model after check-then-re-tune (Step 14).
3. Separately for pixels **burning today**, **near** the fire (within 2 km) and **far**, find how wrong the model can be on 90% of past pixels. Use that margin for the month's pixels.

**Compared with:** the model's own chances taken at face value ("naive": sure if the chance is above 90% or below 10%). At home (NDWS test, with the NDWS check split as the past) the naive sets should be fine; in a new region they should miss their promise, and the conformal sets should keep it.

The promise holds exactly only when the past looks like the present. Fire seasons change from month to month, so we measure how close we get.

**Inputs:** `wildfire-step-3-look-at-data`, `wildfire-step-7-match-wsts-to-ndws`, `wildfire-step-10-stage2-our-models`, `wildfire-step-13-more-transfer-directions`. GPU T4. No training.
"""),
("markdown", "## 1. Settings"),
("code", settings),
("code", code[3] + "\nimport matplotlib.pyplot as plt\nfrom matplotlib.colors import ListedColormap\nfrom matplotlib.patches import Patch\n"),
("markdown", "## 2. Data and splits (as in Step 13)"),
("code", code[5]),
("code", code[7]),
("markdown", "## 3. Model code and the trained models"),
("code", code[9]),
("code", code14[11]),
("markdown", "## 4. Region history and check-then-re-tune (as in Steps 13 and 14)"),
("code", code[13]),
("code", scoreHelpers),
("markdown", "## 5. Conformal sets"),
("code", r"""
def nearOf(burning):
    t = torch.from_numpy(np.ascontiguousarray(burning)).float()[:, None]
    k = 2 * ringWidth + 1
    return (F.max_pool2d(t, k, stride=1, padding=ringWidth)[:, 0].numpy() > 0.5) & ~burning

def gateOf(stayEst, newEst, rate):
    ratio = np.maximum(newEst / rate["new per burning pixel"], rate["new per burning pixel"] / newEst)
    return (np.abs(stayEst - rate["stay rate"]) > gateStay) | (ratio > gateRatio)

groupNames = ["burning today", "near (2 km)", "far"]
def groupsOf(today, keep):
    near = nearOf(today) & keep
    return [today & keep, near, keep & ~today & ~near]

def margin(p, fire, mask, rng):
    # conformal margin: score = 1 - chance given to the true answer
    s = np.where(fire[mask], 1 - p[mask], p[mask])
    if len(s) > maxCalibPixels:
        s = rng.choice(s, maxCalibPixels, replace=False)
    n = len(s)
    if n == 0:
        return 1.0
    return float(np.quantile(s, min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0), method="higher"))

def setsOf(p, q):
    # 2 = sure fire, 0 = sure no fire, 1 = unsure (both), -1 = empty (neither)
    fireIn, noIn = p >= 1 - q, p <= q
    return np.where(fireIn & noIn, 1, np.where(fireIn, 2, np.where(noIn, 0, -1))).astype(np.int8)

def naiveSets(p):
    return np.where(p >= 1 - alpha, 2, np.where(p <= alpha, 0, 1)).astype(np.int8)

def scoreSets(sets, fire, mask):
    s, f = sets[mask], fire[mask]
    covered = np.where(s == 1, True, np.where(s == 2, f, np.where(s == 0, ~f, False)))
    return {"pixels": int(mask.sum()), "coverage": float(covered.mean()) if len(s) else np.nan,
            "unsure share": float((s == 1).mean()) if len(s) else np.nan,
            "sure fire share": float((s == 2).mean()) if len(s) else np.nan,
            "sure-fire correct": float(f[s == 2].mean()) if (s == 2).any() else np.nan}

def probsFor(source, arch, seed, path, idx):
    # NDWS model + check-then-re-tune, for any WSTS tiles (each tile uses its own past only)
    m = loadModel(source, arch, seed, path)
    x, y = wx[idx], wy[idx]
    z = logitsOf(m, x)
    del m
    keep = y != -1
    today = (np.asarray(x[:, todayChannel], dtype=np.float32) > 0.5) & keep
    stayEst, newEst = regionRates(regionSums(idx), sourceRates[source])
    gate = gateOf(stayEst, newEst, sourceRates[source])
    pt = retune(z, today, keep, stayEst, newEst)
    return np.where(gate[:, None, None], pt, sigmoid(z)).astype(np.float32)
"""),
("markdown", "## 6. Home check: NDWS test, with the NDWS check split as the past"),
("code", r"""
rng = np.random.default_rng(0)
rows = []
ndwsModels = [mm for mm in models if mm[0] == "NDWS" and mm[1] == "FireUNet-M"]
for source, arch, seed, path in ndwsModels:
    m = loadModel(source, arch, seed, path)
    pc = sigmoid(logitsOf(m, ndws["eval"]["x"]))
    pt = sigmoid(logitsOf(m, ndws["test"]["x"]))
    del m
    dc, dt = [], []
    for x, y, store in [(ndws["eval"]["x"], ndws["eval"]["y"], dc), (ndws["test"]["x"], ndws["test"]["y"], dt)]:
        keep = y != -1
        today = (np.asarray(x[:, todayChannel], dtype=np.float32) > 0.5) & keep
        store += [(y == 1) & keep, groupsOf(today, keep)]
    for g, name in enumerate(groupNames):
        q = margin(pc, dc[0], dc[1][g], rng)
        for kind, sets in [("conformal", setsOf(pt, q)), ("naive", naiveSets(pt))]:
            rows.append({"test set": "NDWS test (home)", "seed": seed, "pixels group": name, "sets": kind,
                         **scoreSets(sets, dt[0], dt[1][g])})
print("home done")
"""),
("markdown", "## 7. New regions: month by month, past tiles as the calibration set"),
("code", r"""
wstsTargets = ["WSTS 2021", "WSTS low elevation (test fires)", "WSTS high elevation (test fires)"]
labelDay = pd.to_datetime(wmeta.dateToday).dt.normalize() + pd.Timedelta(days=1)
monthStart = pd.to_datetime(wmeta.dateToday).dt.to_period("M").dt.to_timestamp()
exampleSets = {}
for tName in wstsTargets:
    idx = targets[tName]
    fires = set(wmeta.fire.values[idx])
    pool = np.where(wmeta.fire.isin(fires).values)[0]
    allIdx = np.union1d(pool, idx)
    pos = {k: i for i, k in enumerate(allIdx)}
    yAll = wy[allIdx]
    keepAll = yAll != -1
    fireAll = (yAll == 1) & keepAll
    todayAll = (np.asarray(wx[allIdx][:, todayChannel], dtype=np.float32) > 0.5) & keepAll
    groupsAll = groupsOf(todayAll, keepAll)
    for source, arch, seed, path in ndwsModels:
        pAll = probsFor(source, arch, seed, path, allIdx)
        conf = np.full(pAll.shape, -9, np.int8)
        for yr, mo in sorted(set(zip(wmeta.year.values[idx], monthStart.values[idx]))):
            sel = np.array([pos[i] for i in idx[(wmeta.year.values[idx] == yr) & (monthStart.values[idx] == mo)]])
            past = pool[(wmeta.year.values[pool] == yr) & (labelDay.values[pool] < mo)]
            if len(past) < minPastTiles:
                continue
            pp = np.array([pos[i] for i in past])
            for g in range(3):
                q = margin(pAll[pp], fireAll[pp], groupsAll[g][pp], rng)
                s = setsOf(pAll[sel], q)
                conf[sel] = np.where(groupsAll[g][sel], s, conf[sel])
        tsel = np.array([pos[i] for i in idx])
        done = (conf[tsel] != -9).any(axis=(1, 2))
        for g, name in enumerate(groupNames):
            mask = groupsAll[g][tsel] & done[:, None, None]
            for kind, sets in [("conformal", conf[tsel]), ("naive", naiveSets(pAll[tsel]))]:
                rows.append({"test set": tName, "seed": seed, "pixels group": name, "sets": kind,
                             "tiles with a past": float(done.mean()), **scoreSets(sets, fireAll[tsel], mask)})
        if tName == "WSTS 2021" and seed == 0:
            exampleSets = {"conf": conf[tsel], "naive": naiveSets(pAll[tsel]), "fire": fireAll[tsel],
                           "today": todayAll[tsel], "keep": keepAll[tsel], "done": done}
        del pAll, conf
    print(f"{tName}: done ({(time.time() - start) / 60:.0f} min)")

results = pd.DataFrame(rows)
results.to_csv(f"{outDir}/results-per-seed.csv", index=False)
mainTable = results.groupby(["test set", "pixels group", "sets"], sort=False)[
    ["coverage", "unsure share", "sure fire share", "sure-fire correct"]].mean().round(3)
mainTable.to_csv(f"{outDir}/main-table.csv")
display(mainTable)
"""),
("markdown", "## 8. Picture: three WSTS 2021 tiles (NDWS model, seed 0)"),
("code", r"""
e = exampleSets
big = np.where((e["today"].sum(axis=(1, 2)) >= exampleMinBurning) & e["fire"].any(axis=(1, 2)) & e["done"])[0]
pick = np.random.default_rng(exampleSeed).choice(big, size=min(exampleCount, len(big)), replace=False)[:3]
print("example tiles (positions in WSTS 2021):", list(pick))
setColours = ListedColormap(["#ffffff", "#d9d9d9", "#f3f3f3", "#f2c94c", "#d1495b"])   # outside, empty, no, unsure, fire
def toImage(sets, keep):
    return np.where(~keep, 0, np.where(sets == -1, 1, np.where(sets == 0, 2, np.where(sets == 1, 3, 4))))
fig, axs = plt.subplots(len(pick), 3, figsize=(8, 2.8 * len(pick)))
axs = np.atleast_2d(axs)
for r, i in enumerate(pick):
    k = e["keep"][i]
    axs[r, 0].imshow(np.where(k, 2 + 2 * e["fire"][i], 0), cmap=setColours, vmin=0, vmax=4, interpolation="nearest")
    axs[r, 1].imshow(toImage(e["naive"][i], k), cmap=setColours, vmin=0, vmax=4, interpolation="nearest")
    axs[r, 2].imshow(toImage(e["conf"][i], k), cmap=setColours, vmin=0, vmax=4, interpolation="nearest")
    for c, title in enumerate(["Tomorrow (true)", "Naive (model's own chances)", "Conformal (past days)"]):
        axs[r, c].set_title(title if r == 0 else "", fontsize=10)
        axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
fig.legend(handles=[Patch(color="#d1495b", label="fire / sure fire"), Patch(color="#f2c94c", label="unsure"),
                    Patch(color="#f3f3f3", label="no fire / sure no fire")], loc="lower center", ncol=3, fontsize=9)
plt.tight_layout(rect=(0, 0.05, 1, 1)); plt.savefig(f"{outDir}/confidence-maps.png", dpi=200); plt.show()
json.dump({"alpha": alpha, "exampleTiles": [int(i) for i in pick], "hours": (time.time() - start) / 3600},
          open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files:", sorted(os.listdir(outDir)))
"""),
]

if __name__ == "__main__":
    makeNotebook(step20, f"{outFolder}/wildfire-step-20-confidence-maps.ipynb")
    print("written")
