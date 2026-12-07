import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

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
COL = {"django": "#2a78d6", "scikit-learn": "#eb6834", "sphinx": "#1baf7a", "scrapy": "#eda100"}
MARK = {"django": "o", "scikit-learn": "s", "sphinx": "^", "scrapy": "D"}
ORDER = ["django", "scikit-learn", "sphinx", "scrapy"]

df = pd.read_csv("out/panel_all.csv")
df = df[df.devs >= 5].copy()
df["t"] = df["w"] / 2.0 + 0.25


def lines(ax, col, title, ylabel, fmt=None):
    ends = []
    for p in ORDER:
        d = df[df.project == p]
        ax.plot(d["t"], d[col], color=COL[p], lw=1.8, marker=MARK[p], ms=3.2, markevery=4, label=p)
        ends.append((d[col].iloc[-1], p, d["t"].iloc[-1]))
    # etichete directe la capătul liniilor, fără suprapuneri
    ends.sort()
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.065
    placed = []
    for y, p, x in ends:
        yy = max([y] + [q + gap for q in placed]) if placed else y
        placed.append(yy)
        ax.annotate(
            p,
            (x, y),
            xytext=(x + 0.35, yy),
            fontsize=8.8,
            color=INK,
            va="center",
            arrowprops=dict(arrowstyle="-", color=COL[p], lw=0.8) if abs(yy - y) > gap * 0.3 else None,
        )
    ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    ax.set_ylabel(ylabel, fontsize=9.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_xlim(2011.8, 2028.6)
    ax.set_xticks(range(2012, 2027, 2))
    if fmt:
        ax.yaxis.set_major_formatter(fmt)


pct = matplotlib.ticker.PercentFormatter(1.0, decimals=0)

# ---- Figura 5.1: evoluția arhitecturii
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.4))
lines(axs[0], "cyc", "a) Fișiere implicate în cicluri de import", "pondere din fișiere", pct)
lines(axs[1], "deps_per_file", "b) Dependențe (importuri) pe fișier", "importuri / fișier")
axs[0].legend(frameon=False, fontsize=8.5, loc="upper left")
plt.tight_layout()
plt.savefig("out/fig5_1_arch.png", bbox_inches="tight")
plt.close()

# ---- Figura 5.2: evoluția colaborării
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.4))
lines(axs[0], "neff", "a) Număr efectiv de contribuitori pe fișier", "persoane (medie ponderată)")
lines(axs[1], "spec", "b) Specializarea pe subsisteme", "muncă în subsistemul principal", pct)
axs[0].legend(frameon=False, fontsize=8.5, loc="upper left")
plt.tight_layout()
plt.savefig("out/fig5_2_collab.png", bbox_inches="tight")
plt.close()

# ---- Figura 5.3: este o echipă? (model nul + echipe declarate)
tc = pd.read_csv("out/team_check.csv")
tc = tc[tc.months == 6]
val = json.load(open("out/validation.json"))
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axs[0]
pos, data, cols = [], [], []
for i, p in enumerate(ORDER):
    for j, (wt, c) in enumerate([("min_churn", "#9aa3ad"), ("specialization", COL[p])]):
        z = tc[(tc.project == p) & (tc.weighting == wt)]["z"].dropna().values
        data.append(z)
        pos.append(i * 3 + j)
        cols.append(c)
bp = ax.boxplot(
    data,
    positions=pos,
    widths=0.7,
    patch_artist=True,
    showfliers=False,
    medianprops=dict(color=INK, lw=1.4),
    whiskerprops=dict(color=MUTED),
    capprops=dict(color=MUTED),
)
for b, c in zip(bp["boxes"], cols):
    b.set_facecolor(c)
    b.set_edgecolor("white")
    b.set_alpha(0.9)
ax.axhline(1.96, color="#b03a2e", lw=1, ls=(0, (4, 3)))
ax.text(-0.6, 2.25, "prag z = 1,96", fontsize=8.5, color="#b03a2e", ha="left")
ax.axhline(0, color=GRID, lw=0.8)
ax.set_xticks([i * 3 + 0.5 for i in range(4)])
ax.set_xticklabels(ORDER, fontsize=9)
ax.set_ylabel("scor z față de modelul nul", fontsize=9.5)
ax.set_title("a) Grupuri de coeditare (gri) vs specializare (color)", fontsize=10.5, loc="left", color=INK)
ax.grid(axis="y", color=GRID, lw=0.8)
ax = axs[1]
a, s = val["airflow"], val["scikit-learn"]
labels = [
    "Airflow: proprietari declarați\nregăsiți în top-k din Git",
    "scikit-learn: maintainerii –\npondere din contribuitori",
    "scikit-learn: maintainerii –\npondere din modificările codului",
]
obs = [
    a["mean_recall_topk"],
    s["maintainers"]["active_24m"] / s["_contributors_24m"],
    s["maintainers"]["share_of_all_source_churn"],
]
ref = [a["mean_random_topk"], None, None]
y = np.arange(3)[::-1]
ax.barh(y, obs, color=["#2a78d6", "#9aa3ad", "#eb6834"], height=0.55)
for yi, o, r in zip(y, obs, ref):
    ax.text(o + 0.015, yi, f"{o:.0%}", va="center", fontsize=9, color=INK)
    if r is not None:
        ax.plot([r, r], [yi - 0.36, yi + 0.36], color=INK, lw=1.4)
        ax.text(r, yi - 0.48, f"la întâmplare: {r:.0%}", fontsize=8, color=MUTED, ha="left", va="top")
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=8.6)
ax.set_xlim(0, 0.75)
ax.xaxis.set_major_formatter(pct)
ax.set_title("b) Comparația cu echipele declarate", fontsize=10.5, loc="left", color=INK)
ax.grid(axis="x", color=GRID, lw=0.8)
plt.tight_layout()
plt.savefig("out/fig5_3_teams.png", bbox_inches="tight")
plt.close()

# ---- Figura 5.4: ipotezele (valori centrate în cadrul proiectului)
res = {r["code"]: r for r in json.load(open("out/results.json"))["results"]}
d0 = pd.read_csv("out/panel_all.csv")
d0 = d0[(d0.devs >= 5) & (d0.next_devs >= 5)]
panels = [
    ("IP1", "neff", "next_d_density", "nr. efectiv de contribuitori (w)", "Δ densitate (w+1)"),
    ("IP2", "oc", "next_d_cyc", "volatilitatea proprietății (w)", "Δ fișiere în cicluri (w+1)"),
    ("IP3", "do", "next_cmc", "suprapunerea zonelor de lucru (w)", "modificări între subsisteme (w+1)"),
    ("IP4b", "nonspec", "next_d_q_arch", "lipsa specializării (w)", "Δ modularitate Q (w+1)"),
]
fig, axs = plt.subplots(2, 2, figsize=(8.4, 6.2))
for ax, (code, x, yv, xl, yl) in zip(axs.flat, panels):
    d = d0.dropna(subset=[x, yv])
    for p in ORDER:
        g = d[d.project == p]
        ax.scatter(
            g[x] - d[d.project == p][x].mean(),
            g[yv] - d[d.project == p][yv].mean(),
            s=16,
            color=COL[p],
            marker=MARK[p],
            edgecolor="white",
            linewidth=0.5,
            label=p,
            alpha=0.95,
        )
    r = res[code]
    ax.set_title(f"{code}: ρ = {r['rho']:+.2f}, p = {r['p_rho']:.2f}", fontsize=10, loc="left", color=INK)
    ax.set_xlabel(xl + " – centrat", fontsize=8.8)
    ax.set_ylabel(yl + " – centrat", fontsize=8.8)
    ax.axhline(0, color=GRID, lw=0.8)
    ax.axvline(0, color=GRID, lw=0.8)
    ax.tick_params(labelsize=8)
axs[0, 0].legend(frameon=False, fontsize=8, loc="upper right")
plt.tight_layout()
plt.savefig("out/fig5_4_hyp.png", bbox_inches="tight")
plt.close()


# ---- Figura 4.4: arhitectura instrumentului de analiză
def box(ax, x, y, w, h, title, sub, fc="#EAF0F7", ec="#2F5D8A"):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2)
    )
    ax.text(
        x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=INK
    )
    ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=8.3, color=MUTED)


def arr(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color="#444", lw=1.1))


fig, ax = plt.subplots(figsize=(8.4, 4.4))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis("off")
box(ax, 0.1, 2.4, 1.7, 1.2, "Depozite Git", "istoric complet\n(git clone)", fc="#F2F2F2", ec="#8A8A8A")
box(ax, 2.3, 2.4, 1.9, 1.2, "gitdata.py", "commit-uri, identități,\nboți, instantanee")
box(ax, 4.8, 4.1, 2.1, 1.2, "pilot.py", "matrice dezvoltator–fișier,\nindicatori, graful importurilor")
box(ax, 4.8, 2.4, 2.1, 1.2, "team_check.py", "verificarea echipelor\n(model nul, specializare)")
box(ax, 4.8, 0.7, 2.1, 1.2, "validate.py", "comparația cu echipele\ndeclarate (CODEOWNERS)")
box(
    ax,
    7.5,
    2.4,
    2.3,
    1.2,
    "analysis.py",
    "teste statistice,\ncorecție BH, robustețe",
    fc="#FBE7C8",
    ec="#D98B2B",
)
arr(ax, (1.8, 3.0), (2.3, 3.0))
for yy in (4.7, 3.0, 1.3):
    arr(ax, (4.2, 3.0), (4.8, yy))
    arr(ax, (6.9, yy), (7.5, 3.0))
ax.text(
    8.65,
    1.75,
    "panou CSV, rezultate JSON,\nfiguri și tabele",
    ha="center",
    fontsize=8.3,
    color=MUTED,
    style="italic",
)
plt.tight_layout()
plt.savefig("out/fig4_4_tool.png", bbox_inches="tight")
plt.close()
print("ok")
