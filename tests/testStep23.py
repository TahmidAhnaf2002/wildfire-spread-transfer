"""Runs the Step 23 notebook on small fake data whose tiles really come from the fake fire maps (2 seeds)."""
import json, os, sys, shutil
import numpy as np
import pandas as pd
import torch

nbPath, work = sys.argv[1], sys.argv[2]
shutil.rmtree(work, ignore_errors=True)
inp = f"{work}/input"
channels = ["elevation", "vs", "tmmn", "tmmx", "sph", "pr", "pdsi", "NDVI", "population", "erc",
            "windSin", "windCos", "fireToday", "noDataToday"]
rng = np.random.default_rng(0)

def cut(a, r0, c0, fill):
    out = np.full((64, 64), fill, a.dtype)
    H, W = a.shape
    rs, re, cs, ce = max(r0, 0), min(r0 + 64, H), max(c0, 0), min(c0 + 64, W)
    out[rs - r0:re - r0, cs - c0:ce - c0] = a[rs:re, cs:ce]
    return out

os.makedirs(f"{inp}/step3/clean")
json.dump({"channels": channels, "stats": {}}, open(f"{inp}/step3/clean/stats.json", "w"))
for split, n in [("train", 30), ("eval", 12), ("test", 12)]:
    x = rng.standard_normal((n, 14, 64, 64)).astype(np.float16)
    fire = rng.random((n, 64, 64)) < 0.05
    x[:, 12] = fire
    y = (np.roll(fire, 1, axis=2) | (rng.random((n, 64, 64)) < 0.03)).astype(np.int8)
    np.save(f"{inp}/step3/clean/{split}-x.npy", x)
    np.save(f"{inp}/step3/clean/{split}-y.npy", y)

for year in [2018, 2019, 2020, 2021]:
    d = f"{inp}/step7/wsts1km/{year}"
    os.makedirs(d)
    xs, ys, meta = [], [], []
    for f in range(10):
        fid = f"fire{f}"
        frac = rng.choice([0, 0, 0, 0, 0.1, 0.3, 0.6, 0.9], size=(6, 40, 40)).astype(np.float16)
        frac[0] = 0
        dates = [f"{year}-07-{k + 1:02d}" for k in range(6)]
        np.savez(f"{d}/{fid}.npz", fireFrac=frac, dates=np.array(dates))
        for j in range(1, 5):
            r0, c0 = int(rng.integers(-20, 1)), int(rng.integers(-20, 1))
            x = np.zeros((14, 64, 64), np.float16)
            x[:12] = rng.standard_normal((12, 64, 64))
            x[0] += 2.0 if f % 2 else -2.0
            x[12] = cut(frac[j].astype(np.float32) > 0, r0, c0, False)
            y = cut((frac[j + 1].astype(np.float32) > 0).astype(np.int8), r0, c0, -1)
            xs.append(x); ys.append(y)
            meta.append({"fireId": fid, "dateToday": dates[j], "row0": r0, "col0": c0})
    for name in ["random", "centered"]:
        np.save(f"{d}/tiles-{name}-x.npy", np.stack(xs))
        np.save(f"{d}/tiles-{name}-y.npy", np.stack(ys))
        pd.DataFrame(meta).to_csv(f"{d}/tiles-{name}-meta.csv", index=False)

nb = json.load(open(nbPath, encoding="utf-8"))
codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
modelCell = next(c for c in codes if "class FireUNet" in c)
ns = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "np": np, "channelNames": channels, "todayChannel": 12}
exec(modelCell.split("shiftIndex =")[0], ns)
ck = f"{inp}/step10/stage2/checkpoints"
os.makedirs(ck)
for run, arch in [("FireUNet-M all fixes", "FireUNet-M"), ("FireUNet-L all fixes", "FireUNet-L")]:
    for s in range(3):
        torch.manual_seed(s)
        torch.save(ns["buildModel"](arch).state_dict(), f"{ck}/{run.replace(' ', '-')}-seed{s}-best.pt")

ck13 = f"{inp}/step13out/step13/checkpoints"
os.makedirs(ck13)
for src_, arch in [("WSTS 2018-2020", "FireUNet-M"), ("WSTS 2018-2020", "FireUNet-L"),
                   ("WSTS low elevation", "FireUNet-M"), ("WSTS high elevation", "FireUNet-M")]:
    for s_ in range(3):
        torch.manual_seed(s_)
        torch.save(ns["buildModel"](arch).state_dict(), f"{ck13}/{src_.replace(' ', '-')}-{arch}-seed{s_}-best.pt")

scope = {"display": print}
for code in codes:
    code = code.replace('inputRoot = "/kaggle/input"', f'inputRoot = r"{inp}"')
    code = code.replace('outDir = "/kaggle/working/step23"', f'outDir = r"{work}/out"')
    code = code.replace("seeds = [0, 1, 2]", "seeds = [0, 1]")
    code = code.replace("bootstrapRepeats = 1000", "bootstrapRepeats = 30")
    code = code.replace("minHistory = 20 ", "minHistory = 5 ")
    code = code.replace("sweepHistory = [5, 20, 50]", "sweepHistory = [2, 5]")
    exec(code, scope)


s = scope
res, out = s["results"], f"{work}/out"
m = res[res.model != "Persistence"]
print("\nCHECK rebuild agreement is exact:", s["agreeLabel"] == 1.0 and s["agreeToday"] == 1.0)
print("CHECK 12 cases x 2 seeds:", len(m) == 24, "| cases:", m.groupby(["target", "model"]).ngroups == 12)
print("CHECK WSTS 2018-2020 models only on 2021:", set(m[m.model.str.contains("2018-2020")].target) == {"WSTS 2021"})
eq = lambda a, b: (m[a] - m[b]).abs().lt(1e-12)
print("CHECK running check is never or always when all or no tiles are re-tuned:",
      bool((eq("F1 (check, running)", "F1 (never re-tune)") | m["tiles re-tuned (running)"].gt(0)).all()))
fine = m["F1 (always re-tune, running)"].notna() & m["F1 (EM prior)"].between(0, 1) & m["F1 (BBSE prior)"].between(0, 1)
print("CHECK baselines scored:", bool(fine.all()), "| TENT columns:", sum(c.startswith("F1 (TENT") for c in m.columns) == 4)
print("CHECK EM / BBSE priors in (0, 1):", bool(m["EM fire rate"].between(0, 1).all() and m["BBSE fire rate"].between(0, 1).all()))
k = pd.read_csv(f"{out}/kappa-sweep.csv")
print("CHECK kappa rows:", len(k) == 12 * 5)
print("CHECK gate sweep rows:", len(pd.read_csv(f"{out}/gate-sweep-summary.csv")) == 5 * 4 * 2)
b = s["border"]
print("CHECK borderline: rules x years:", b.groupby(["fire rule", "year"]).ngroups == 12,
      "| 2018-2020 models only on 2021:", set(b[b.model.str.contains("2018-2020")].year) == {2021})
pp = b[b.model == "Persistence"].set_index(["fire rule", "year"])["true stay"]
print("CHECK stricter rule changes the fire maps:", not np.allclose(pp.xs("any VIIRS pixel").values, pp.xs("more than 50%").values))
bs = pd.read_csv(f"{out}/bootstrap-holm.csv")
print("CHECK bootstrap rows:", len(bs) == 12 * 11, "| Holm >= raw p:", bool((bs["p (Holm)"] >= bs.p - 1e-9).all()))
print("CHECK no NaN in main table:", not s["mainTable"].drop(index="Persistence", level=1).isna().any().any())
print("CHECK files:", sorted(os.listdir(out)))
# running threshold equals the whole-set threshold on the last day
import numpy as np_
pr = np_.random.default_rng(1).random((6, 8, 8)).astype(np_.float32); kp = np_.ones((6, 8, 8), bool)
bb = s["binsOf"](pr, kp); kr, ka = s["runningThreshold"](bb, pr, np_.array([1, 1, 2, 2, 3, 3]))
print("CHECK running threshold on last day = whole set:", kr[-1] == ka, "| matches expectedF1Threshold:",
      abs(ka / 100 - s["expectedF1Threshold"](pr, kp)) < 0.011)
