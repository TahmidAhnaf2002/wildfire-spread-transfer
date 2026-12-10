"""Builds the Step 17 notebook: what do the models look at? (explainability, no training)

Reuses the Step 13 cells. Usage: python buildStep17.py <outFolder>
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from buildStep13 import step13, makeNotebook  # noqa: E402

outFolder = sys.argv[1]
code = {k: text for k, (kind, text) in enumerate(step13)}

settings = code[2].replace('outDir = "/kaggle/working/step13"', 'outDir = "/kaggle/working/step17"')
settings += r"""
shuffleRepeats = 3                # each input is scrambled this many times (different random orders)
reliabilityBins = 10              # bins of predicted fire chance for the calibration check
gateStay, gateRatio = 0.10, 1.5   # the check's limits (fixed before Step 14)
exampleMinBurning = 40            # example tiles: same rule and seed as Step 16
exampleCount = 12
exampleSeed = 0
"""
helpers = code[15].split("# which models may be scored")[0]

step17 = [
("markdown", r"""
# Wildfire Step 17: what do the models look at?

Explainability, with **no training**. We use FireUNet-M trained on **NDWS** (Step 10) and FireUNet-M trained on **WSTS 2018–2020** (Step 13), 3 seeds each, and test both on the **NDWS test set** and on **WSTS 2021** (random tiles). Neither model saw these tiles in training.

1. **Which inputs matter?** (permutation importance) Scramble one input between tiles (for example, give every tile the wind of another tile) and see how much AP drops. A big drop means the model relies on that input. We report it for all pixels, for burning pixels (does the fire stay?) and for other pixels (does new fire appear?). Wind direction (sin and cos) is scrambled as one input.
2. **The built-in persistence prior**: the learned weights a, b, c in z = net + a·today + b·near(today) + c.
3. **Why the yes/no map fails** (calibration): for pixels with a predicted fire chance of, say, 30–40%, how often is there really fire? Done separately for burning and other pixels, for the NDWS model on WSTS (all years) before and after check-then-re-tune, and at home on NDWS.
4. **Heat maps** (gradient × input) for the 3 example tiles of Step 16: which inputs push the NDWS model to draw new fire around today's fire.

**Inputs:** `wildfire-step-3-look-at-data`, `wildfire-step-7-match-wsts-to-ndws`, `wildfire-step-10-stage2-our-models`, `wildfire-step-13-more-transfer-directions`. GPU T4. About 30 minutes.
"""),
("markdown", "## 1. Settings"),
("code", settings),
("code", code[3] + "\nimport matplotlib.pyplot as plt\n"),
("markdown", "## 2. Data (as in Step 13)"),
("code", code[5]),
("code", code[7]),
("markdown", "## 3. Model code and the trained models"),
("code", code[9]),
("code", r"""
step13Dir = os.path.dirname(findOne("step13/checkpoints/WSTS-2018-2020-FireUNet-M-seed0-best.pt",
                                    "Attach wildfire-step-13-more-transfer-directions"))
models = []
for seed in seeds:
    models.append(("NDWS", "FireUNet-M", seed, f"{step10Dir}/FireUNet-M-all-fixes-seed{seed}-best.pt"))
for seed in seeds:
    models.append(("WSTS 2018-2020", "FireUNet-M", seed, f"{step13Dir}/WSTS-2018-2020-FireUNet-M-seed{seed}-best.pt"))
missing = [m[3] for m in models if not os.path.exists(m[3])]
assert not missing, f"Missing checkpoints: {missing[:3]}"
print(len(models), "models")

# inputs in plain words; wind direction is two channels and is scrambled as one input
plainNames = {"elevation": "elevation", "vs": "wind speed", "tmmn": "min temperature",
              "tmmx": "max temperature", "sph": "humidity", "pr": "rain", "pdsi": "drought index",
              "NDVI": "vegetation", "population": "population", "erc": "fire danger (ERC)",
              "fireToday": "today's fire", "noDataToday": "no-data mask"}
inputGroups = {}
for i, c in enumerate(channelNames):
    if c in ("windSin", "windCos"):
        inputGroups.setdefault("wind direction", []).append(i)
    else:
        inputGroups[plainNames.get(c, c)] = [i]
print(inputGroups)
"""),
("markdown", "## 4. Region history (for re-tuning in the calibration check; no labels)"),
("code", code[13]),
("code", helpers),
("markdown", "## 5. Which inputs matter? (permutation importance)"),
("code", r"""
testSets = {"NDWS test": (np.array(ndws["test"]["x"]), ndws["test"]["y"]),
            "WSTS 2021": (wx[targets["WSTS 2021"]], wy[targets["WSTS 2021"]])}

def threeAps(p, y, x):
    keep = y != -1
    fire = (y == 1) & keep
    today = (np.asarray(x[:, todayChannel], dtype=np.float32) > 0.5) & keep
    return (apOf(p, keep, fire), apOf(p, keep & today, fire), apOf(p, keep & ~today, fire))

rng = np.random.default_rng(0)
rows = []
for source, arch, seed, path in models:
    net = loadModel(source, arch, seed, path)
    for tName, (x, y) in testSets.items():
        base = threeAps(sigmoid(logitsOf(net, x)), y, x)
        for group, chans in inputGroups.items():
            drops = []
            for r in range(shuffleRepeats):
                order = rng.permutation(len(x))
                xs = x.copy()
                xs[:, chans] = x[:, chans][order]
                ps = sigmoid(logitsOf(net, xs))
                del xs
                # the stay / new split always uses the true today's fire
                drops.append(np.subtract(base, threeAps(ps, y, x)))
            d = np.mean(drops, 0)
            rows.append({"trained on": source, "seed": seed, "test set": tName, "input": group,
                         "AP drop": d[0], "stay AP drop": d[1], "spread AP drop": d[2]})
    del net
    print(f"{source} seed {seed}: done ({(time.time() - start) / 60:.0f} min)")

importance = pd.DataFrame(rows)
importance.to_csv(f"{outDir}/importance-per-seed.csv", index=False)
importanceTable = importance.groupby(["trained on", "test set", "input"], sort=False)[
    ["AP drop", "stay AP drop", "spread AP drop"]].agg(["mean", "std"]).round(4)
importanceTable.to_csv(f"{outDir}/importance.csv")
for (src, tName), part in importance.groupby(["trained on", "test set"], sort=False):
    t = part.groupby("input")[["AP drop", "stay AP drop", "spread AP drop"]].mean().sort_values("AP drop", ascending=False)
    print(f"\nTrained on {src}, tested on {tName}")
    display(t.round(4))
"""),
("markdown", "## 6. The learned persistence prior (a, b, c)"),
("code", r"""
priorRows = []
for source, arch, seed, path in models:
    sd = torch.load(path, map_location="cpu")
    priorRows.append({"trained on": source, "seed": seed, "a (today)": float(sd["a"]),
                      "b (next to today)": float(sd["b"]), "c (offset)": float(sd["c"])})
priorTable = pd.DataFrame(priorRows)
priorTable.to_csv(f"{outDir}/prior-weights.csv", index=False)
display(priorTable.groupby("trained on")[["a (today)", "b (next to today)", "c (offset)"]].agg(["mean", "std"]).round(3))
"""),
("markdown", "## 7. Why the yes/no map fails: predicted chance vs real fire (calibration)"),
("code", r"""
def gateOf(stayEst, newEst, rate):
    return (abs(stayEst - rate["stay rate"]) > gateStay) or \
           (max(newEst / rate["new per burning pixel"], rate["new per burning pixel"] / newEst) > gateRatio)

evalIdx = wstsPick(np.ones(len(wmeta), bool))          # all WSTS random tiles, 2018-2021
ex, ey = wx[evalIdx], wy[evalIdx]
ekeep = ey != -1
efire = (ey == 1) & ekeep
etoday = (np.asarray(ex[:, todayChannel], dtype=np.float32) > 0.5) & ekeep
rate = sourceRates["NDWS"]
stayEst, newEst = regionRates(regionSums(evalIdx), rate)
gate = gateOf(np.median(stayEst), np.median(newEst), rate)
print("check fired on WSTS:", gate)

edges = np.linspace(0, 1, reliabilityBins + 1)
def reliability(p, fire, mask, label):
    out = []
    pv, fv = p[mask], fire[mask]
    b = np.clip(np.digitize(pv, edges) - 1, 0, reliabilityBins - 1)
    for k in range(reliabilityBins):
        m = b == k
        out.append({"case": label, "bin": f"{edges[k]:.1f}-{edges[k + 1]:.1f}", "pixels": int(m.sum()),
                    "mean predicted": float(pv[m].mean()) if m.any() else np.nan,
                    "real fire rate": float(fv[m].mean()) if m.any() else np.nan})
    return out

relRows = []
nx, ny = testSets["NDWS test"]
nkeep = ny != -1
nfire = (ny == 1) & nkeep
ntoday = (nx[:, todayChannel] > 0.5) & nkeep
for source, arch, seed, path in models:
    if source != "NDWS":
        continue
    net = loadModel(source, arch, seed, path)
    z = logitsOf(net, ex)
    p = sigmoid(z)
    pt = retune(z, etoday, ekeep, stayEst, newEst) if gate else p
    pn = sigmoid(logitsOf(net, nx))
    del net, z
    for part, mask_w, mask_n in [("burning today", etoday, ntoday), ("not burning today", ekeep & ~etoday, nkeep & ~ntoday)]:
        for r in reliability(pn, nfire, mask_n, f"home: NDWS test | {part}"):
            relRows.append({**r, "seed": seed})
        for r in reliability(p, efire, mask_w, f"WSTS, as trained | {part}"):
            relRows.append({**r, "seed": seed})
        for r in reliability(pt, efire, mask_w, f"WSTS, after check-then-re-tune | {part}"):
            relRows.append({**r, "seed": seed})
    del p, pt, pn

rel = pd.DataFrame(relRows)
rel.to_csv(f"{outDir}/reliability-per-seed.csv", index=False)
relTable = rel.groupby(["case", "bin"], sort=False)[["pixels", "mean predicted", "real fire rate"]].mean().round(3)
relTable.to_csv(f"{outDir}/reliability.csv")
display(relTable)

fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, part in zip(axs, ["burning today", "not burning today"]):
    for case, style in [("home: NDWS test", "k:"), ("WSTS, as trained", "o-"), ("WSTS, after check-then-re-tune", "s-")]:
        t = rel[rel.case == f"{case} | {part}"].groupby("bin", sort=False)[["mean predicted", "real fire rate", "pixels"]].mean()
        t = t[t.pixels >= 50]
        ax.plot(t["mean predicted"], t["real fire rate"], style, label=case)
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1)
    ax.set_title(f"Pixels {part}")
    ax.set_xlabel("predicted chance of fire"); ax.set_ylabel("real fire rate")
axs[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{outDir}/reliability.png", dpi=120); plt.show()
"""),
("markdown", "## 8. Heat maps for the Step 16 example tiles (gradient × input, NDWS model, seed 0)"),
("code", r"""
big = np.where((etoday.sum(axis=(1, 2)) >= exampleMinBurning) & (efire.sum(axis=(1, 2)) > 0))[0]
pick = np.random.default_rng(exampleSeed).choice(big, size=min(exampleCount, len(big)), replace=False)[:3]
assert len(pick) > 0, "No tile has enough burning pixels for the examples"
print("example tiles (same as Step 16):", list(pick))

source, arch, seed, path = models[0]                    # NDWS-trained FireUNet-M, seed 0
net = loadModel(source, arch, seed, path).eval()
thr = checkLogits[(source, arch, seed)]
attrMaps, shareRows = [], []
for i in pick:
    xb = torch.from_numpy(np.asarray(ex[i:i + 1], dtype=np.float32)).to(device).requires_grad_(True)
    z = net(xb)[0, 0]
    with torch.no_grad():
        ring = (torch.sigmoid(z) >= thr) & ~torch.from_numpy(etoday[i]).to(device) & torch.from_numpy(ekeep[i]).to(device)
    if ring.sum() == 0:
        ring = torch.from_numpy(ekeep[i]).to(device)
    z[ring].mean().backward()                            # what pushes up the predicted new fire around today's fire
    gx = (xb.grad * xb).detach()[0].abs().cpu().numpy()  # |gradient x input| per channel and pixel
    attrMaps.append(gx.astype(np.float16))
    total = gx.sum()
    for group, chans in inputGroups.items():
        shareRows.append({"tile": int(i), "input": group, "share of attribution": float(gx[chans].sum() / max(total, 1e-12))})
del net
attrShare = pd.DataFrame(shareRows)
attrShare.to_csv(f"{outDir}/attribution-share.csv", index=False)
display(attrShare.groupby("input")["share of attribution"].mean().sort_values(ascending=False).round(3))
np.savez_compressed(f"{outDir}/attribution-maps.npz", maps=np.stack(attrMaps), tiles=np.array(pick),
                    channels=np.array(channelNames), today=etoday[pick], label=ey[pick])

top = attrShare.groupby("input")["share of attribution"].mean().sort_values(ascending=False).index[:3]
fig, axs = plt.subplots(len(pick), 1 + len(top), figsize=(3 * (1 + len(top)), 3 * len(pick)))
for r, i in enumerate(pick):
    axs[r, 0].imshow(np.where(ekeep[i], etoday[i].astype(float) + efire[i], np.nan), cmap="Oranges")
    axs[r, 0].set_title("today (light) / tomorrow" if r == 0 else "")
    for c, group in enumerate(top, start=1):
        axs[r, c].imshow(attrMaps[r][inputGroups[group]].astype(np.float32).sum(0), cmap="magma")
        axs[r, c].set_title(group if r == 0 else "")
for ax in axs.ravel():
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.savefig(f"{outDir}/attribution-preview.png", dpi=110); plt.show()

json.dump({"checkFired": bool(gate), "exampleTiles": [int(i) for i in pick], "hours": (time.time() - start) / 3600},
          open(f"{outDir}/summary.json", "w"), indent=1)
print("Done. Files:", sorted(os.listdir(outDir)))
"""),
]

if __name__ == "__main__":
    makeNotebook(step17, f"{outFolder}/wildfire-step-17-what-models-look-at.ipynb")
    print("written")
