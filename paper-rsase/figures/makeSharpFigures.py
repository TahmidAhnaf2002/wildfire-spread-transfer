"""Redraws three figures as vector PDFs from the result files saved in the repository.

The Kaggle pictures of these figures are only 1200-1320 pixels wide, below the 300 dpi the
journal asks for. The data are the same; nothing is smoothed or changed.
Run: python makeSharpFigures.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

here = Path(__file__).resolve().parent
results = here.parent.parent / "results"
blue, orange, ink = "#257de0", "#f47230", "#191919"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.labelcolor": ink,
                     "pdf.fonttype": 42, "savefig.dpi": 600})


def save(fig, name):
    fig.savefig(here / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def f1Of(pred, true):
    return 2 * (pred & true).sum() / (pred.sum() + true.sum())


def showMap(ax, image, cmap, vmin, vmax):
    ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])


# ---------- Example tiles (Step 16) ----------
ex = np.load(results / "step16" / "examples.npz")
maps = np.load(results / "step17" / "attribution-maps.npz")
fireMap = ListedColormap(["#fff4e8", "#d04400"])
# the three tiles of the paper are the ones that also have gradient maps
picks = [next(i for i in range(12) if (ex["today"][i] == t).all()) for t in maps["today"]]
fig, axs = plt.subplots(3, 4, figsize=(7.2, 6.2))
for row, i in enumerate(picks):
    true = ex["label"][i] == 1
    own = ex["prob"][i] >= ex["ndwsThreshold"]
    tuned = ex["probRetuned"][i] >= ex["retuneThreshold"]
    heads = ["Today's fire", "Tomorrow (true)", "NDWS threshold", "Check, then re-tune"]
    for col, image in enumerate([ex["today"][i], true, own, tuned]):
        showMap(axs[row, col], image, fireMap, 0, 1)
        score = f"F1 {f1Of(image, true):.2f}" if col > 1 else ""
        title = "\n".join(x for x in [heads[col] if row == 0 else "", score] if x)
        axs[row, col].set_title(title, fontsize=8.5)
        if col > 1:
            print(ex["fire"][i], ex["date"][i], heads[col], score)
fig.tight_layout(pad=0.6, h_pad=1.2)
save(fig, "fig8-example-tiles-sharp")

# ---------- Calibration (Step 17) ----------
with open(results / "step17" / "reliability.csv", encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if float(r["meanPixels"]) >= 50]
styles = {"home NDWS test": dict(color="black", ls=":", label="NDWS test (home)"),
          "WSTS as trained": dict(color=blue, marker="o", ms=5, label="WSTS, as trained"),
          "WSTS re-tuned": dict(color=orange, marker="s", ms=5, label="WSTS, after check-then-re-tune")}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
for ax, kind, title in zip(axs, ["burning", "not burning"],
                           ["(a) Pixels burning today", "(b) Pixels not burning today"]):
    ax.plot([0, 1], [0, 1], color="#b8b8b8", lw=1)
    for case, style in styles.items():
        part = [r for r in rows if r["case"] == case and r["pixels"] == kind]
        ax.plot([float(r["meanPredicted"]) for r in part], [float(r["realFireRate"]) for r in part],
                lw=1.5, **style)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlabel("Predicted probability of fire")
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("Observed fire rate")
axs[1].legend(fontsize=7.5, frameon=False, loc="upper left")
fig.tight_layout()
save(fig, "fig10-calibration-sharp")

# ---------- Gradient maps (Step 17) ----------
channels = list(maps["channels"])
inputs = [("Today's fire", "fireToday"), ("Elevation", "elevation"), ("Drought index", "pdsi")]
bothMap = ListedColormap(["#fff4e8", "#ff8f3c", "#7f2600"])
fig, axs = plt.subplots(3, 4, figsize=(7.2, 5.5))
for row in range(3):
    both = maps["today"][row].astype(int) + (maps["label"][row] == 1)
    showMap(axs[row, 0], both, bothMap, 0, 2)
    for col, (name, key) in enumerate(inputs, start=1):
        image = maps["maps"][row][channels.index(key)].astype(float)
        showMap(axs[row, col], image, "magma", 0, image.max())
    if row == 0:
        for col, name in enumerate(["Fire today and tomorrow"] + [n for n, _ in inputs]):
            axs[0, col].set_title(name, fontsize=8.5)
fig.tight_layout(pad=0.6)
save(fig, "fig11-heat-maps-sharp")
