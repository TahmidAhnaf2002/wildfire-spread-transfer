"""Graphical abstract for the EMS submission (one wide image, three panels).

Numbers come from the paper: Table "behaviour" (NDWS train vs WSTS 2021) and Table "gate"
(FireUNet-M trained on NDWS, tested on WSTS 2021, running check).
Run: python makeGraphicalAbstract.py  ->  graphical-abstract.pdf / .png in this folder.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

here = Path(__file__).parent
blue, orange, gray = "#257de0", "#f47230", "#9a9a9a"
ink, ink2, line = "#191919", "#666666", "#bdbdbd"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": line,
                     "axes.linewidth": 0.8, "xtick.color": ink2, "ytick.color": ink2,
                     "axes.spines.top": False, "axes.spines.right": False})

fig = plt.figure(figsize=(13.3, 5.0))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.1, 0.95], wspace=0.42,
                      left=0.045, right=0.985, top=0.80, bottom=0.12)

# (1) The two datasets record different fire behaviour
ax = fig.add_subplot(gs[0])
groups = ["Burning pixels\nthat keep burning", "New burning pixels\nper burning pixel"]
ndws, wsts = [0.346, 0.972], [0.662, 0.301]
w = 0.36
for i, (a, b) in enumerate(zip(ndws, wsts)):
    for x, v, c in [(i - w / 2 - 0.01, a, blue), (i + w / 2 + 0.01, b, orange)]:
        ax.bar(x, v, width=w, color=c, zorder=3)
        ax.text(x, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=11, color=ink)
ax.set_xticks([0, 1], groups, fontsize=10.5, color=ink)
ax.set_ylim(0, 1.12)
ax.set_yticks([0, 0.5, 1.0])
ax.grid(axis="y", color="#ececec", lw=0.6, zorder=0)
ax.legend(handles=[Patch(color=blue, label="NDWS (MODIS)"), Patch(color=orange, label="WSTS (VIIRS)")],
          loc="upper left", frameon=False, fontsize=10.5)
ax.set_title("1. Two datasets, different fire", loc="left", fontsize=13, color=ink,
             fontweight="bold", pad=14)

# (2) The method: check, then re-tune
ax = fig.add_subplot(gs[1])
ax.set_xlim(-0.5, 10.5)
ax.set_ylim(0, 10)
ax.axis("off")
ax.set_title("2. Check, then re-tune (no labels)", loc="left", fontsize=13, color=ink,
             fontweight="bold", pad=14)


def box(x, y, wd, ht, text, face="#f3f7fd", edge=blue, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), wd, ht, boxstyle="round,pad=0.02,rounding_size=0.35",
                                facecolor=face, edgecolor=edge, linewidth=1.3))
    ax.text(x + wd / 2, y + ht / 2, text, ha="center", va="center", fontsize=10.5, color=ink,
            fontweight=weight)


def arrow(x0, y0, x1, y1, label=None):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=ink2, lw=1.3, shrinkA=2, shrinkB=2))
    if label:
        ax.text((x0 + x1) / 2 + 0.25, (y0 + y1) / 2, label, fontsize=10, color=ink2, va="center")


box(1.0, 8.2, 8.0, 1.4, "Fire maps of past days\nin the new domain")
box(1.0, 5.6, 8.0, 1.4, "Estimate: how much fire stays?\nhow much new fire appears?")
box(1.0, 3.0, 8.0, 1.4, "Clearly different from\nthe training data?", face="#fff4ee", edge=orange)
box(-0.3, 0.2, 4.9, 1.5, "Re-tune staying and\nnew fire separately")
box(5.4, 0.2, 4.9, 1.5, "Keep the model\nas it is", face="#f4f4f4", edge=gray)
arrow(5, 8.2, 5, 7.0)
arrow(5, 5.6, 5, 4.4)
arrow(3.6, 3.0, 2.25, 1.7, "yes")
arrow(6.4, 3.0, 7.75, 1.7, "no")

# (3) Result on WSTS 2021 for a model trained on NDWS
ax = fig.add_subplot(gs[2])
names = ["As trained", "Check, then\nre-tune", "Persistence"]
vals = [0.526, 0.673, 0.674]
cols = [blue, blue, gray]
y = [2, 1, 0]
ax.barh(y, vals, height=0.55, color=cols, zorder=3)
for yi, v in zip(y, vals):
    ax.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=11, color=ink)
ax.set_yticks(y, names, fontsize=10.5, color=ink)
ax.set_xlim(0, 0.8)
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
ax.set_xlabel("F1 of tomorrow's fire map", color=ink, fontsize=10.5)
ax.grid(axis="x", color="#ececec", lw=0.6, zorder=0)
ax.set_title("3. NDWS model on WSTS 2021", loc="left", fontsize=13, color=ink,
             fontweight="bold", pad=14)

fig.suptitle("Next-day wildfire spread models do not transfer between datasets "
             "until staying and new fire are re-tuned", x=0.045, ha="left", y=0.965,
             fontsize=14.5, color=ink)

fig.savefig(here / "graphical-abstract.pdf")
fig.savefig(here / "graphical-abstract.png", dpi=200)
print("saved", here / "graphical-abstract.png")
