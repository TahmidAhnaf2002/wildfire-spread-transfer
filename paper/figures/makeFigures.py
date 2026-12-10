"""Paper figures. All numbers are copied from the Kaggle results (Steps 9-17, mean of 3 seeds).
Run: python makeFigures.py  -> writes figN-*.pdf and .png next to this file."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

here = os.path.dirname(os.path.abspath(__file__))
blue, orange, aqua = "#257de0", "#f47230", "#00b894"
lightBlue, gray, darkGray, ink, ink2 = "#9cc3ef", "#b8b8b8", "#7a7a7a", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
                     "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300,
                     "font.family": "DejaVu Sans"})


def save(fig, name):
    fig.savefig(f"{here}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{here}/{name}.png", bbox_inches="tight")
    plt.close(fig)


def barEnds(ax, bars):
    for b in bars:
        b.set_linewidth(0)


# ---------------- Fig 1: fire behaviour differs between datasets ----------------
groups = [("NDWS train", 0.346, 0.972, blue, (0.40, 1.03)), ("NDWS test", 0.357, 0.952, blue, (0.42, 0.88)),
          ("WSTS 2018–2020", 0.577, 0.357, orange, (0.40, 0.50)), ("WSTS high elev.", 0.602, 0.352, orange, (0.56, 0.58)),
          ("WSTS low elev.", 0.606, 0.330, orange, (0.66, 0.48)), ("WSTS 2021", 0.662, 0.301, orange, (0.68, 0.18))]
fig, ax = plt.subplots(figsize=(3.6, 3.0))
for name, x, y, c, off in groups:
    ax.scatter(x, y, s=46, color=c, edgecolor="white", linewidth=1.5, zorder=3)
    ax.annotate(name, (x, y), xytext=off, textcoords="data", fontsize=7.5, color=ink, va="center",
                arrowprops=dict(arrowstyle="-", color="#a0a0a0", lw=0.6, shrinkA=0, shrinkB=4))
ax.set_xlim(0.25, 0.85)
ax.set_ylim(0, 1.1)
ax.set_xlabel("Stay rate\n(share of burning pixels still burning tomorrow)")
ax.set_ylabel("New fire per burning pixel")
ax.scatter([], [], color=blue, label="NDWS (MODIS)")
ax.scatter([], [], color=orange, label="WSTS (VIIRS)")
ax.legend(loc="upper right", fontsize=7.5, bbox_to_anchor=(1.0, 0.82))
save(fig, "fig1-fire-behaviour")

# ---------------- Fig 2: Stage 1 - better AP, worse F1 ----------------
models = ["Res18-UNet", "EffB0-UNet++", "DeepLabV3+", "SegFormer"]
ap = [0.571, 0.552, 0.456, 0.453]
f1Ndws = [0.502, 0.469, 0.449, 0.435]
f1Best = [0.594, 0.567, 0.509, 0.508]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
y = range(len(models))
ax = axs[0]
bars = ax.barh(y, ap, height=0.55, color=blue)
barEnds(ax, bars)
ax.axvline(0.399, color=orange, lw=2)
ax.text(0.399, -0.85, "persistence 0.399", color=ink, fontsize=7.5, ha="center")
for i, v in enumerate(ap):
    ax.text(v + 0.008, i, f"{v:.3f}", va="center", fontsize=7.5, color=ink)
ax.set_yticks(list(y), models)
ax.invert_yaxis()
ax.set_xlim(0, 0.7)
ax.set_xlabel("AP on WSTS (higher is better)")
ax.set_ylim(3.5, -1.1)
ax.set_title("(a) AP: every model beats persistence", fontsize=9, loc="left")
ax = axs[1]
h = 0.36
b1 = ax.barh([i - h / 2 for i in y], f1Ndws, height=h, color=blue, label="NDWS threshold")
b2 = ax.barh([i + h / 2 for i in y], f1Best, height=h, color=lightBlue, label="Best WSTS threshold (uses labels)")
barEnds(ax, b1); barEnds(ax, b2)
ax.axvline(0.628, color=orange, lw=2)
ax.text(0.628, -0.85, "persistence 0.628", color=ink, fontsize=7.5, ha="center")
ax.set_yticks(list(y), [""] * 4)
ax.invert_yaxis()
ax.set_xlim(0, 0.75)
ax.set_xlabel("F1 on WSTS")
ax.set_ylim(3.6, -1.1)
ax.set_title("(b) F1: no model beats persistence", fontsize=9, loc="left")
ax.legend(loc="lower left", fontsize=7, bbox_to_anchor=(0, -0.42), ncol=2)
fig.tight_layout()
save(fig, "fig2-stage1-ap-vs-f1")

# ---------------- Fig 3: two skills (stay / spread) ----------------
meth = ["Persistence", "Distance\nbaseline", "FireUNet\nM", "FireUNet\nL", "Res18\nUNet"]
stay = [0.611, 0.611, 0.746, 0.750, 0.728]
spread = [0.005, 0.123, 0.174, 0.172, 0.156]
cols = [orange, gray, blue, blue, darkGray]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
for ax, vals, title, top in [(axs[0], stay, "(a) Stay AP: which burning pixels keep burning", 0.85),
                            (axs[1], spread, "(b) Spread AP: where new fire starts", 0.2)]:
    bars = ax.bar(range(5), vals, width=0.6, color=cols)
    barEnds(ax, bars)
    for i, v in enumerate(vals):
        ax.text(i, v + top * 0.015, f"{v:.3f}", ha="center", fontsize=7.5, color=ink)
    ax.set_xticks(range(5), meth, fontsize=7.5)
    ax.set_ylim(0, top)
    ax.set_title(title, fontsize=9, loc="left")
axs[0].set_ylabel("AP on WSTS")
fig.tight_layout()
save(fig, "fig3-stay-and-spread")

# ---------------- Fig 4: behaviour change vs drop ----------------
# (source -> target, stay-rate change = source - target, AP drop, F1 drop at source threshold)
pairs = [("WSTS→NDWS", 0.220, -0.001, 0.019, blue), ("low→NDWS", 0.240, 0.002, 0.025, blue),
         ("high→NDWS", 0.258, 0.005, 0.027, blue),
         ("NDWS→2021", -0.316, 0.061, 0.166, orange), ("NDWS→low", -0.260, 0.058, 0.165, orange),
         ("NDWS→high", -0.255, 0.063, 0.140, orange),
         ("high→low", 0.009, 0.025, 0.012, darkGray), ("low→high", -0.004, 0.013, 0.001, darkGray)]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
for ax, k, lab in [(axs[0], 2, "AP drop vs home model"), (axs[1], 3, "F1 drop vs home model")]:
    for p in pairs:
        ax.scatter(p[1], p[k], s=46, color=p[4], edgecolor="white", linewidth=1.5, zorder=3)
        if p[4] == darkGray:
            ax.annotate(p[0], (p[1], p[k]), xytext=(6, 2), textcoords="offset points", fontsize=7, color=ink)
    top = max(p[k] for p in pairs)
    ax.text(-0.285, top * 0.80, "NDWS → WSTS\n(3 test sets)", ha="center", va="top", fontsize=7, color=ink)
    ax.text(0.37, top * (0.18 if k == 2 else 0.30), "WSTS → NDWS\n(3 training sets)", ha="right", va="bottom", fontsize=7, color=ink)
    ax.axhline(0, color="#9a9a9a", lw=0.8)
    ax.axvline(0, color="#9a9a9a", lw=0.8)
    ax.set_xlim(-0.4, 0.38)
    ax.set_xlabel("Stay rate of training data − stay rate of test data")
    ax.set_ylabel(lab)
axs[0].set_title("(a) Ranking loss", fontsize=9, loc="left")
axs[1].set_title("(b) Yes/no map loss", fontsize=9, loc="left")
for c, n in [(orange, "NDWS → WSTS"), (blue, "WSTS → NDWS"), (darkGray, "within WSTS")]:
    axs[1].scatter([], [], color=c, label=n)
axs[1].legend(loc="upper right", fontsize=7)
fig.tight_layout()
save(fig, "fig4-behaviour-change-vs-drop")

# ---------------- Fig 5: threshold rules (FireUNet-M all fixes, NDWS -> WSTS) ----------------
rules = [("NDWS threshold", 0.495, False), ("Area-matched (NDWS r)", 0.600, False),
         ("Check, then re-tune (ours)", 0.625, False),
         ("Best single threshold*", 0.613, True), ("Re-tuning with true rates*", 0.627, True)]
fig, ax = plt.subplots(figsize=(4.6, 2.5))
for i, (n, v, oracle) in enumerate(rules):
    b = ax.barh(i, v, height=0.55, color="white" if oracle else (blue if "ours" in n else lightBlue),
                edgecolor=blue if oracle else "none", hatch="////" if oracle else None, linewidth=0.8)
    ax.text(v - 0.003, i, f"{v:.3f}", va="center", ha="right", fontsize=7.5, color=ink,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
ax.axvline(0.628, color=orange, lw=2)
ax.text(0.628, -0.75, "persistence 0.628", color=ink, fontsize=7.5, ha="center")
ax.set_yticks(range(len(rules)), [r[0] for r in rules])
ax.invert_yaxis()
ax.set_xlim(0.45, 0.66)
ax.set_xlabel("F1 on WSTS  (* uses WSTS labels, reference only)")
save(fig, "fig5-threshold-rules")

# ---------------- Fig 6: check, then re-tune ----------------
cases = [("2021\nWSTS-trained", 0.688, 0.673, 0.688, 0.674), ("2021\nNDWS-trained", 0.526, 0.675, 0.675, 0.674),
         ("Low elev.\nlow-trained", 0.654, 0.620, 0.654, 0.626), ("Low elev.\nNDWS-trained", 0.496, 0.624, 0.624, 0.626),
         ("High elev.\nhigh-trained", 0.629, 0.614, 0.629, 0.616), ("High elev.\nNDWS-trained", 0.495, 0.617, 0.617, 0.616)]
fig, ax = plt.subplots(figsize=(7.0, 2.8))
w = 0.24
for i, (n, never, always, check, pers) in enumerate(cases):
    for j, (v, c, lab) in enumerate([(never, gray, "Never re-tune"), (always, lightBlue, "Always re-tune"),
                                     (check, blue, "Check, then re-tune (ours)")]):
        b = ax.bar(i + (j - 1) * (w + 0.02), v, width=w, color=c, label=lab if i == 0 else None)
        barEnds(ax, b)
    ax.plot([i - 0.42, i + 0.42], [pers, pers], color=orange, lw=2, label="Persistence" if i == 0 else None)
ax.set_xticks(range(len(cases)), [c[0] for c in cases], fontsize=7.5)
ax.set_ylim(0.45, 0.72)
ax.set_ylabel("F1 on WSTS test fires")
ax.legend(loc="upper center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 1.16))
save(fig, "fig6-check-then-retune")

# ---------------- Fig 7: method diagram ----------------
fig, ax = plt.subplots(figsize=(7.0, 2.4))
ax.axis("off")
ax.set_xlim(0, 100)
ax.set_ylim(0, 34)


def box(x, y, w, h, text, fill="#eef4fc", edge=blue):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                facecolor=fill, edgecolor=edge, linewidth=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7, color=ink)


def arrow(x1, y1, x2, y2, text=None):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=darkGray, lw=1))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.2, text, ha="center", fontsize=7, color=ink2)


box(1, 22, 18, 9, "Trained model\n(any source data)", "#f3f3f3", darkGray)
box(1, 4, 18, 10, "New region:\npast fire maps\n(no labels)", "#f3f3f3", darkGray)
box(25, 4, 18, 10, "Estimate stay rate\nand new fire per\nburning pixel")
box(49, 4, 16, 10, "Far from the\ntraining rates?", "#fff3ec", orange)
box(71, 17, 28, 11, "Yes: re-tune each tile\nto the region's rates;\nthreshold by expected F1")
box(71, 1, 28, 9, "No: keep the model's\nown threshold")
arrow(19.5, 9, 24.5, 9)
arrow(43.5, 9, 48.5, 9)
arrow(19.5, 26.5, 57, 14.5, "training rates")
arrow(65.5, 11, 70.5, 21, "yes")
arrow(65.5, 7, 70.5, 5.5, "no")
save(fig, "fig7-method")
print("figures written to", here)



# ---- fig8: example tiles (Step 16; first 3 of 12 tiles picked at random, seed 0) ----
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

exPath = os.path.join(here, "..", "..", "results", "step16", "examples.npz")   # Step 16 Kaggle output, not in git
if os.path.exists(exPath):
    ex = np.load(exPath)
    bg, out = "#f3f3f3", "#ffffff"
    fireMap = ListedColormap([out, bg, orange])                 # outside, no fire, fire
    predMap = ListedColormap([out, bg, blue, orange, gray])     # outside, no, hit, false alarm, missed

    def tileF1(pred, fire):
        tp = (pred & fire).sum(); fp = (pred & ~fire).sum(); fn = (~pred & fire).sum()
        return 2 * tp / max(2 * tp + fp + fn, 1)

    fig, axs = plt.subplots(3, 4, figsize=(7.2, 5.6))
    for r in range(3):
        keep = ex["label"][r] != -1
        fire = (ex["label"][r] == 1) & keep
        today = ex["today"][r] & keep
        predA = (ex["prob"][r].astype(np.float32) >= float(ex["ndwsThreshold"])) & keep
        predB = (ex["probRetuned"][r].astype(np.float32) >= float(ex["retuneThreshold"])) & keep
        panels = [("Today's fire", np.where(keep, 1 + today, 0), fireMap, None),
                  ("Tomorrow (true)", np.where(keep, 1 + fire, 0), fireMap, None)]
        for title, pred in [("NDWS threshold", predA), ("Check, then re-tune", predB)]:
            img = np.where(~keep, 0, np.where(pred & fire, 2, np.where(pred, 3, np.where(fire, 4, 1))))
            panels.append((title, img, predMap, tileF1(predA if title.startswith("NDWS") else predB, fire)))
        for c, (title, img, cmap, f1) in enumerate(panels):
            ax = axs[r, c]
            ax.imshow(img, cmap=cmap, vmin=0, vmax=cmap.N - 1, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(True); s.set_color("#d0d0d0")
            head = title if r == 0 else ""
            sub = f"F1 {f1:.2f}" if f1 is not None else ""
            ax.set_title("\n".join(t for t in [head, sub] if t), fontsize=8.5, color=ink)
        year = str(ex["date"][r])[:4]
        axs[r, 0].set_ylabel(f"{year}\n{int(today.sum())} px burning", fontsize=8, color=ink2)
    fig.legend(handles=[Patch(color=orange, label="fire (left) / false alarm (right)"),
                        Patch(color=blue, label="correct fire"), Patch(color=gray, label="missed fire"),
                        Patch(color=bg, label="no fire")],
               loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig8-example-tiles")

# ---------------- Fig 9: which inputs matter (Step 17, permutation importance) ----------------
# AP drop when one input is scrambled between tiles; today's fire is left out (drop 0.22-0.68, see text)
inputs = ["vegetation", "elevation", "fire danger (ERC)", "rain", "wind speed", "humidity", "max temperature", "wind direction"]
drops = {  # (trained on, tested on): AP drop per input, same order as `inputs`
    ("NDWS", "NDWS test"): [0.0247, 0.0093, 0.0117, 0.0012, 0.0025, 0.0031, 0.0010, 0.0001],
    ("NDWS", "WSTS 2021"): [0.0320, 0.0090, 0.0057, 0.0085, 0.0050, 0.0015, 0.0007, -0.0004],
    ("WSTS 2018-2020", "NDWS test"): [0.0257, 0.0131, 0.0073, 0.0037, 0.0045, 0.0040, 0.0034, 0.0008],
    ("WSTS 2018-2020", "WSTS 2021"): [0.0303, 0.0063, 0.0056, 0.0202, 0.0026, 0.0041, 0.0029, 0.0021],
}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
yy = list(range(len(inputs)))[::-1]
for ax, src in zip(axs, ["NDWS", "WSTS 2018-2020"]):
    for k, (tgt, col) in enumerate([("NDWS test", blue), ("WSTS 2021", orange)]):
        bars = ax.barh([v + (0.2 if k == 0 else -0.2) for v in yy], drops[(src, tgt)], height=0.38, color=col, label=f"tested on {tgt}")
        barEnds(ax, bars)
    ax.set_title(f"Trained on {src}", fontsize=9, color=ink)
    ax.set_xlabel("AP drop when the input is scrambled")
    ax.axvline(0, color="#bdbdbd", lw=0.8)
    ax.set_xlim(-0.004, 0.036)
axs[0].set_yticks(yy)
axs[0].set_yticklabels(inputs)
axs[0].legend(loc="lower right", fontsize=8)
fig.tight_layout()
save(fig, "fig9-input-importance")

# ---------------- Fig 10: predicted chance vs real fire rate (Step 17, NDWS-trained FireUNet-M) ----------------
# bins with at least 50 pixels (mean of 3 seeds); WSTS = all random tiles 2018-2021
calib = {
    ("burning", "home"): [(0.090, 0.045), (0.162, 0.096), (0.253, 0.217), (0.355, 0.350), (0.448, 0.421), (0.535, 0.503), (0.621, 0.535)],
    ("burning", "asIs"): [(0.086, 0.154), (0.159, 0.216), (0.257, 0.385), (0.356, 0.546), (0.451, 0.664), (0.537, 0.783), (0.623, 0.850), (0.718, 0.855)],
    ("burning", "retuned"): [(0.175, 0.228), (0.259, 0.314), (0.360, 0.406), (0.455, 0.513), (0.554, 0.611), (0.646, 0.704), (0.731, 0.765), (0.822, 0.713)],
    ("other", "home"): [(0.009, 0.005), (0.141, 0.110), (0.244, 0.200), (0.337, 0.307), (0.426, 0.357), (0.521, 0.473)],
    ("other", "asIs"): [(0.011, 0.001), (0.142, 0.050), (0.244, 0.137), (0.337, 0.253), (0.428, 0.387), (0.521, 0.504)],
    ("other", "retuned"): [(0.004, 0.003), (0.139, 0.132), (0.238, 0.218), (0.340, 0.261), (0.443, 0.279), (0.545, 0.280), (0.645, 0.282), (0.743, 0.324), (0.831, 0.389)],
}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3))
for ax, part, title in zip(axs, ["burning", "other"], ["Pixels burning today (does fire stay?)", "Other pixels (does new fire appear?)"]):
    ax.plot([0, 1], [0, 1], color="#cfcfcf", lw=1, zorder=0)
    for case, col, mk, ls, lab in [("home", darkGray, "", ":", "NDWS test (home)"), ("asIs", orange, "o", "-", "WSTS, as trained"),
                                   ("retuned", blue, "s", "-", "WSTS, after check-then-re-tune")]:
        xs, ys = zip(*calib[(part, case)])
        ax.plot(xs, ys, color=col, marker=mk, ms=3.5, ls=ls, lw=1.4, label=lab)
    ax.set_xlim(0, 0.9); ax.set_ylim(0, 0.9)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9, color=ink)
    ax.set_xlabel("predicted chance of fire")
axs[0].set_ylabel("real fire rate")
fig.tight_layout()
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 0.0))
save(fig, "fig10-calibration")

# ---------------- Fig 11: heat maps (Step 17, |gradient x input|, NDWS-trained FireUNet-M seed 0) ----------------
# same 3 tiles as fig8; each panel has its own colour scale (square-root, top 1% saturated) so weak inputs stay visible;
# the % above each panel gives how much that input contributes
atPath = os.path.join(here, "..", "..", "results", "step17", "attribution-maps.npz")   # Step 17 Kaggle output, not in git
if os.path.exists(atPath):
    at = np.load(atPath)
    chans = list(at["channels"])
    groups = [("Today's fire", ["fireToday"]), ("Elevation", ["elevation"]), ("Drought index", ["pdsi"]),
              ("All other inputs", [c for c in chans if c not in ("fireToday", "elevation", "pdsi")])]
    from matplotlib.colors import PowerNorm
    heat = ListedColormap(plt.get_cmap("magma_r")(np.linspace(0.0, 0.92, 256)))
    heat.set_bad("#ffffff")
    bg, out = "#f3f3f3", "#ffffff"
    fireMap = ListedColormap([out, bg, orange])
    fig, axs = plt.subplots(3, 5, figsize=(7.2, 4.6))
    for r in range(3):
        keep = at["label"][r] != -1
        today = at["today"][r] & keep
        maps = at["maps"][r].astype(np.float32)
        total = maps.sum()
        parts = [maps[[chans.index(c) for c in cs]].sum(0) for _, cs in groups]
        top = max(float(np.percentile(m[keep], 99)) for m in parts) if keep.any() else 1.0
        ax = axs[r, 0]
        ax.imshow(np.where(keep, 1 + today, 0), cmap=fireMap, vmin=0, vmax=2, interpolation="nearest")
        ax.set_title("Today's fire\n(map)" if r == 0 else "", fontsize=8.5, color=ink)
        for c, ((title, _), m) in enumerate(zip(groups, parts), start=1):
            ax = axs[r, c]
            vmax = max(float(np.percentile(m[keep], 99)), 1e-12) if keep.any() else 1.0
            ax.imshow(np.ma.masked_where(~keep, m), cmap=heat, norm=PowerNorm(0.5, vmin=0, vmax=vmax), interpolation="nearest")
            share = m.sum() / max(total, 1e-12)
            ax.set_title((title + "\n" if r == 0 else "") + f"{100 * share:.0f}%", fontsize=8.5, color=ink)
        for ax in axs[r]:
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(True); s.set_color("#d0d0d0")
        axs[r, 0].set_ylabel(f"{int(today.sum())} px burning", fontsize=8, color=ink2)
    fig.tight_layout()
    save(fig, "fig11-heat-maps")
