"""Draws Fig1-Fig3 of the PLOS ONE version straight to TIFF: 300 dpi, RGB, LZW, 16.5 cm wide.
Fig4 and Fig5 come from makePlosFigures.ps1.

Fig3 uses FireUNet-M only, with the values of Table S3 in the supplement. The older
paper/figures/fig4 averaged FireUNet-M and -L, although its caption says FireUNet-M.
Run: python paper-plos/makePlosCharts.py
"""
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

out = Path(__file__).resolve().parent / "figures"
out.mkdir(exist_ok=True)
blue, orange, darkGray, ink = "#257de0", "#f47230", "#6a6a6a", "#191919"
width = 6.5  # inches
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.8,
                     "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False})


def save(fig, name):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=300, facecolor="white")
    plt.close(fig)
    image = Image.open(buffer).convert("RGB")
    image.save(out / f"{name}.tif", compression="tiff_lzw", dpi=(300, 300))
    print(name, image.size)


# ---------------- Fig 1: the method ----------------
fig = plt.figure(figsize=(width, 2.5))
ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
ax.set_xlim(0, 100)
ax.set_ylim(0, 34)
ax.axis("off")


def box(x, y, w, h, text, fill="#eef4fc", edge=blue):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=fill, ec=edge, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, color=ink)


def arrow(start, end, text=None, at=None):
    ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", color=darkGray, lw=1))
    if text:
        ax.text(*at, text, ha="center", fontsize=8, color=ink)


box(1, 22, 19, 9, "Trained model\n(any source data)", "#f3f3f3", darkGray)
box(1, 3, 19, 12, "New domain:\nfire maps up to\ntoday", "#f3f3f3", darkGray)
box(25, 3, 20, 12, "Estimate stay rate\nand new fire per\nburning pixel")
box(50, 3, 17, 12, "Far from the\ntraining rates?", "#fff3ec", orange)
box(74, 18, 25, 13, "Yes: re-tune each tile\nto the new rates;\nthreshold by\nexpected F1")
box(74, 2, 25, 10, "No: keep the model's\nown threshold")
arrow((20.5, 9), (24.6, 9))
arrow((45.5, 9), (49.6, 9))
arrow((20.5, 26.5), (58, 15.4), "training rates", (44, 21.5))
arrow((67.5, 11), (73.6, 22), "yes", (68.6, 18))
arrow((67.5, 7.5), (73.6, 7), "no", (70.5, 4))
save(fig, "Fig1")

# ---------------- Fig 2: fire behaviour (Table S1) ----------------
groups = [("NDWS train", 0.346, 0.972, blue, "o", (12, 4)), ("NDWS test", 0.357, 0.952, blue, "o", (12, -12)),
          ("WSTS 2018–2020", 0.577, 0.357, orange, "s", (-92, 6)), ("WSTS high elev.", 0.602, 0.352, orange, "s", (2, 16)),
          ("WSTS low elev.", 0.606, 0.330, orange, "s", (-24, -20)), ("WSTS 2021", 0.662, 0.301, orange, "s", (12, -3))]
fig, ax = plt.subplots(figsize=(width, 3.4))
for name, stay, new, color, marker, shift in groups:
    ax.scatter(stay, new, s=42, color=color, marker=marker, edgecolor="white", linewidth=0.8, zorder=3)
    ax.annotate(name, (stay, new), xytext=shift, textcoords="offset points", fontsize=9, color=ink)
ax.scatter([], [], color=blue, marker="o", label="NDWS (MODIS)")
ax.scatter([], [], color=orange, marker="s", label="WSTS (VIIRS)")
ax.legend(loc="upper right")
ax.set_xlim(0.25, 0.80)
ax.set_ylim(0, 1.1)
ax.set_xlabel("Stay rate (share of burning pixels still burning tomorrow)")
ax.set_ylabel("New fire per burning pixel")
fig.tight_layout()
save(fig, "Fig2")

# ---------------- Fig 3: transfer loss (FireUNet-M, Table S3) ----------------
# (stay rate of training data minus test data, AP loss, F1 loss)
series = [("NDWS → WSTS", orange, "s", [(-0.316, 0.063, 0.162), (-0.260, 0.059, 0.158), (-0.256, 0.067, 0.134)]),
          ("WSTS → NDWS", blue, "o", [(0.220, -0.005, 0.021), (0.240, -0.001, 0.026), (0.258, 0.002, 0.028)]),
          ("Between elevations", darkGray, "^", [(0.009, 0.025, 0.012), (-0.004, 0.014, 0.000)])]
fig, axs = plt.subplots(1, 2, figsize=(width, 2.8))
for ax, k, label, title in [(axs[0], 1, "AP loss against home model", "(a) Ranking"),
                            (axs[1], 2, "F1 loss against home model", "(b) Binary map")]:
    for name, color, marker, points in series:
        ax.scatter([p[0] for p in points], [p[k] for p in points], s=38, color=color, marker=marker,
                   edgecolor="white", linewidth=0.8, zorder=3, label=name)
    ax.axhline(0, color="#9a9a9a", lw=0.8)
    ax.axvline(0, color="#9a9a9a", lw=0.8)
    ax.set_xlim(-0.4, 0.4)
    ax.set_xlabel("Stay rate: training data − test data")
    ax.set_ylabel(label)
    ax.set_title(title, fontsize=9, loc="left")
axs[1].legend(loc="upper right", fontsize=8, handletextpad=0.2, borderaxespad=0)
fig.tight_layout()
save(fig, "Fig3")
