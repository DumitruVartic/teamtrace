"""Figurile pentru analiza tipurilor de echipă (8 proiecte)."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tt_analysis import TYPES, load

plt.rcParams.update(
    {
        "font.family": "Liberation Serif",
        "font.size": 10.5,
        "figure.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8a8a85",
        "axes.labelcolor": "#2b2b2b",
        "xtick.color": "#52514e",
        "ytick.color": "#52514e",
    }
)
INK, MUTED, GRID = "#1f1f1d", "#52514e", "#e6e5e0"
TCOL = {"responsabil unic": "#2a78d6", "nucleu mic": "#eda100", "echipă dispersată": "#eb6834"}
TLAB = {
    "responsabil unic": "responsabil unic",
    "nucleu mic": "nucleu mic (2–3 persoane)",
    "echipă dispersată": "echipă dispersată",
}
df = load()
res = json.load(open("out/tt_results.json"))
rng = np.random.default_rng(5)


def boot_rate(col, B=2000):
    from fe import boot_cluster

    cl = df.groupby(["cluster", "type"]).agg(c=(col, "sum"), e=("churn", "sum")).reset_index()
    out = boot_cluster(cl, "c", "e", "type", TYPES, B, rng, scale=1e4)
    return {t: np.percentile(v, [2.5, 97.5]) for t, v in out.items()}


# ---- Figura 5.5: tipurile de echipă în cele 8 proiecte
order = list(df.groupby("project").apply(lambda q: (q.type == "responsabil unic").mean()).sort_values().index)
cnt = df.groupby(["project", "type"]).size().unstack().reindex(order)[TYPES].fillna(0)
sh = cnt.div(cnt.sum(1), axis=0)
fig, ax = plt.subplots(figsize=(8.4, 0.9 + 0.3 * len(order)))
left = np.zeros(len(order))
for t in TYPES:
    ax.barh(
        order[::-1],
        sh[t].values[::-1],
        left=left[::-1],
        color=TCOL[t],
        label=TLAB[t],
        height=0.62,
        edgecolor="white",
        linewidth=1.5,
    )
    for i, (l, v) in enumerate(zip(left[::-1], sh[t].values[::-1])):
        if v > 0.07:
            ax.text(
                l + v / 2,
                i,
                f"{v:.0%}",
                ha="center",
                va="center",
                fontsize=8.6,
                color="white" if t != "nucleu mic" else INK,
            )
    left += sh[t].values
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel("ponderea perechilor subsistem–semestru", fontsize=9.5)
ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.16))
plt.tight_layout()
plt.savefig("out/fig5_5_types.png", bbox_inches="tight")
plt.close()

# ---- Figura 5.6: rezultatul principal (rate + raporturi în același subsistem)
fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.6), gridspec_kw={"width_ratios": [1.05, 1]})
ax = axs[0]
rates = pd.DataFrame(res["rates"]).set_index("type").reindex(TYPES)
ci = boot_rate("cross")
x = np.arange(3)
vals = rates.cross_per10k.values
ax.bar(x, vals, color=[TCOL[t] for t in TYPES], width=0.62)
for i, t in enumerate(TYPES):
    lo, hi = ci[t]
    ax.plot([i, i], [lo, hi], color=INK, lw=1.2)
    ax.plot([i - 0.08, i + 0.08], [lo, lo], color=INK, lw=1.2)
    ax.plot([i - 0.08, i + 0.08], [hi, hi], color=INK, lw=1.2)
    ax.text(i + 0.12, vals[i] + 0.8, f"{vals[i]:.1f}", fontsize=9.5, color=INK, ha="left")
ax.set_xticks(x)
ax.set_xticklabels(["responsabil\nunic", "nucleu mic", "echipă\ndispersată"], fontsize=9.3)
ax.set_ylabel("legături noi către alte subsisteme\nla 10 000 de linii modificate", fontsize=9.3)
ax.set_title("a) Toate subsistemele (8 proiecte)", fontsize=10.5, loc="left", color=INK)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax = axs[1]
rows = [
    ("legături către alte subsisteme", res["poisson_cross"]),
    ("importuri care închid un ciclu", res["poisson_cyc"]),
    ("dependență de un subsistem nou", res["poisson_newdep"]),
]
y = 0
yt, yl = [], []
for lab, r in rows:
    for t, off in [("nucleu mic", 0.17), ("echipă dispersată", -0.17)]:
        e = r[t]
        ax.plot([e["lo"], e["hi"]], [y + off, y + off], color=TCOL[t], lw=2.2)
        ax.plot(
            e["irr"],
            y + off,
            "o" if t == "nucleu mic" else "s",
            color=TCOL[t],
            ms=6.5,
            markeredgecolor="white",
        )
        ax.text(
            min(e["hi"], 3.2) + 0.06,
            y + off,
            f"×{e['irr']:.2f}" + ("*" if e["p"] < 0.05 else ""),
            va="center",
            fontsize=8.8,
            color=INK,
        )
    yt.append(y)
    yl.append(lab)
    y -= 1
ax.axvline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.set_yticks(yt)
ax.set_yticklabels(yl, fontsize=9)
ax.set_xlim(0.4, 3.6)
ax.set_xlabel("de câte ori mai mult decât cu responsabil unic", fontsize=9.3)
ax.set_title("b) Același subsistem, perioade diferite", fontsize=10.5, loc="left", color=INK)

from matplotlib.lines import Line2D

ax.legend(
    handles=[
        Line2D([], [], color=TCOL["nucleu mic"], marker="o", lw=2, label="nucleu mic"),
        Line2D([], [], color=TCOL["echipă dispersată"], marker="s", lw=2, label="echipă dispersată"),
    ],
    frameon=False,
    fontsize=8.6,
    loc="lower right",
)
ax.grid(axis="x", color=GRID, lw=0.8)
plt.tight_layout()
plt.savefig("out/fig5_6_result.png", bbox_inches="tight")
plt.close()

# ---- Figura 5.7: exemplu concret – astropy, subsistemul de modelare
d = df[(df.project == "astropy") & (df.subsystem == "modeling")].sort_values("w")
fig, ax = plt.subplots(figsize=(8.6, 3.2))
xs = np.arange(len(d))
ax.bar(xs, d.cross, color=[TCOL[t] for t in d.type], width=0.72, edgecolor="white")
for i, (c, t1) in enumerate(zip(d.cross, d.top1)):
    ax.text(i, -2.6, f"{t1:.0%}", ha="center", fontsize=7.4, color=MUTED)
ax.text(-1.0, -2.6, "cota\nprimului:", ha="right", va="center", fontsize=7.4, color=MUTED)
ax.set_xticks(xs)
ax.set_xticklabels(d.window.str.replace("-S", "/"), rotation=60, fontsize=7.8)
ax.set_ylim(-4, max(d.cross) + 3)
ax.axhline(0, color=GRID, lw=0.8)
ax.set_ylabel("legături noi către\nalte subsisteme", fontsize=9.3)
i17 = list(d.window).index("2017-S1")
i18 = list(d.window).index("2018-S1")
ax.annotate(
    "2017: suportul pentru unități de măsură,\n11 persoane, fără responsabil clar",
    (i17, d.cross.iloc[i17]),
    xytext=(i17 + 2.0, d.cross.iloc[i17] + 0.5),
    fontsize=8.6,
    color=INK,
    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8),
)
ax.annotate(
    "2018–2019: o persoană scrie 72–86%,\nnicio legătură nouă",
    (i18 + 1, 0.3),
    xytext=(i18 + 2.4, 9),
    fontsize=8.6,
    color=INK,
    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8),
)
from matplotlib.patches import Patch

ax.legend(
    handles=[Patch(color=TCOL[t], label=TLAB[t]) for t in TYPES],
    frameon=False,
    fontsize=8.6,
    loc="upper right",
    ncol=3,
    bbox_to_anchor=(1, 1.16),
)
plt.tight_layout()
plt.savefig("out/fig5_7_example.png", bbox_inches="tight")
plt.close()
json.dump({t: list(v) for t, v in ci.items()}, open("out/tt_rate_ci.json", "w"))
print("ok", {t: np.round(v, 1).tolist() for t, v in ci.items()})
