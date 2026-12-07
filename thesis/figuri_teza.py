"""Figurile capitolului 5 (rezultatele pe 100 de proiecte), cu numerotarea din teza finală.
Se rulează din analiza/rezultate, după statistica.sh și predictie.py:   python code/figuri_teza.py
Scrie în figuri_teza/: fig5_5 … fig5_14 (PNG, 200 dpi)."""

import glob
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "code")
from fe import boot_cluster, fe_poisson

os.makedirs("figuri_teza", exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "Liberation Serif",
        "font.size": 10.5,
        "figure.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8a8a85",
    }
)
INK, MUTED, GRID = "#1f1f1d", "#52514e", "#e6e5e0"
T = ["responsabil unic", "nucleu mic", "echipă dispersată"]
C = {"responsabil unic": "#2a78d6", "nucleu mic": "#eda100", "echipă dispersată": "#eb6834"}
TL = ["responsabil\nunic", "nucleu mic", "echipă\ndispersată"]
EV2 = [
    "django",
    "scikit-learn",
    "sphinx",
    "scrapy",
    "networkx",
    "astropy",
    "sympy",
    "pandas",
    "scipy",
    "statsmodels",
    "sqlalchemy",
    "ipython",
    "matplotlib",
    "celery",
    "dask",
    "xarray",
    "numpy",
    "pylint",
]
rc = lambda x, d=2: f"{x:.{d}f}".replace(".", ",")
from matplotlib.ticker import FuncFormatter

VIRG = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ","))  # zecimale cu virgulă pe axe


def save(name):
    plt.tight_layout()
    plt.savefig(f"figuri_teza/{name}.png", bbox_inches="tight")
    plt.close()


tt = pd.concat([pd.read_csv(f) for f in glob.glob("out/tt_*.csv") if "edges" not in f], ignore_index=True)
tt["cluster"] = tt.project + "/" + tt.subsystem
tt["year"] = tt.w // 2
tt["fara"] = (tt.type != "responsabil unic").astype(float)
ns = {}
exec(open("code/szz_fixes.py").read().split("def pois")[0], ns)
a = ns["a"]
a = a.merge(tt[["project", "subsystem", "w", "top1", "devs"]], on=["project", "subsystem", "w"])
a["fara"] = (a.type != "responsabil unic").astype(float)
rng = np.random.default_rng(5)

# ---------- 5.5: distribuția tipurilor de echipă
cnt = tt.groupby(["project", "type"]).size().unstack().reindex(columns=T).fillna(0)
sh = cnt.div(cnt.sum(1), axis=0).sort_values("responsabil unic", ascending=False)
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.6), gridspec_kw={"width_ratios": [1, 3.2]})
tot = cnt.sum() / cnt.sum().sum()
ax = axs[0]
for i, t in enumerate(T):
    ax.bar(i, tot[t] * 100, color=C[t], width=0.62)
    ax.text(i, tot[t] * 100 + 1, f"{tot[t] * 100:.0f}%", ha="center", fontsize=10)
ax.set_xticks(range(3))
ax.set_xticklabels(TL, fontsize=9)
ax.set_ylabel("% din perechile modul–semestru")
ax.set_title("a) Toate proiectele", fontsize=10.3, loc="left")
ax.set_ylim(0, 65)
ax = axs[1]
bottom = np.zeros(len(sh))
for t in T:
    ax.bar(range(len(sh)), sh[t] * 100, bottom=bottom, color=C[t], width=1.0, edgecolor="white", lw=0.2)
    bottom += sh[t].values * 100
ax.set_xlim(-0.5, len(sh) - 0.5)
ax.set_ylim(0, 100)
ax.set_xticks([])
ax.set_xlabel(f"cele {len(sh)} de proiecte, ordonate după ponderea semestrelor cu responsabil unic")
ax.set_title("b) Pe proiecte", fontsize=10.3, loc="left")
ax.legend(
    handles=[plt.Rectangle((0, 0), 1, 1, color=C[t]) for t in T],
    labels=T,
    frameon=False,
    fontsize=8.6,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=3,
)
save("fig5_5_tipuri")

# ---------- 5.6: legături noi către alte module
cl = tt.groupby(["cluster", "type"]).agg(c=("cross", "sum"), e=("churn", "sum")).reset_index()
bs = boot_cluster(cl, "c", "e", "type", T, 2000, rng, scale=1e4)
g = tt.groupby("type").agg(c=("cross", "sum"), e=("churn", "sum"))
v = (g.c / g.e * 1e4).reindex(T)
churn = tt.groupby("project").churn.sum()
ter = pd.qcut(churn, 3, labels=["mici", "medii", "mari"])
rows = [
    ("toate cele 100 de proiecte", tt),
    ("cele 18 proiecte din etapa anterioară", tt[tt.project.isin(EV2)]),
    ("cele 82 de proiecte noi", tt[~tt.project.isin(EV2)]),
]
rows += [(f"proiecte {k} (33–34)", tt[tt.project.map(ter) == k]) for k in ["mici", "medii", "mari"]]
est = [(n, fe_poisson(d, "cross", ["fara"], "churn", year="year")["fara"]) for n, d in rows]
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.7), gridspec_kw={"width_ratios": [1, 1.6]})
ax = axs[0]
for i, t in enumerate(T):
    ax.bar(i, v[t], color=C[t], width=0.62)
    lo, hi = np.nanpercentile(bs[t], [2.5, 97.5])
    ax.plot([i, i], [lo, hi], color=INK, lw=1.1)
    ax.text(i + 0.1, v[t] + 1, rc(v[t], 1), fontsize=9.6)
ax.set_xticks(range(3))
ax.set_xticklabels(TL, fontsize=9)
ax.set_ylabel("legături noi spre alte module\nla 10 000 de linii modificate")
ax.set_title("a) Rate brute (IC 95%)", fontsize=10.3, loc="left")
ax = axs[1]
for j, (n, e) in enumerate(est):
    y = -j - (0.4 if j >= 3 else 0)
    sig = e["p"] < 0.05
    ax.plot([e["lo"], e["hi"]], [y, y], color=C["echipă dispersată"], lw=2.2, alpha=1 if sig else 0.45)
    ax.plot(e["rr"], y, "s", color=C["echipă dispersată"], ms=7, mec="white", alpha=1 if sig else 0.55)
    ax.text(2.12, y, f"×{rc(e['rr'])}" + ("*" if sig else ""), va="center", fontsize=9.2)
ax.axvline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.set_yticks([-j - (0.4 if j >= 3 else 0) for j in range(len(est))])
ax.set_yticklabels([n for n, _ in est], fontsize=9)
ax.xaxis.set_major_formatter(VIRG)
ax.set_xlim(0.75, 2.35)
ax.set_xlabel("fără responsabil unic, față de cu responsabil (același modul)")
ax.set_title("b) Raportul ratelor, efecte fixe pe modul și an", fontsize=10.3, loc="left")
ax.text(2.33, 0.55, "* p < 0,05", ha="right", fontsize=8.4, color=MUTED)
ax.grid(axis="x", color=GRID)
save("fig5_6_legaturi")
json.dump({n: e for n, e in est}, open("figuri_teza/fig5_6_estimari.json", "w"), ensure_ascii=False, indent=1)

# ---------- 5.7: exemplul Astropy (modelare)
d = tt[
    (tt.project == "astropy")
    & (tt.subsystem == "modeling")
    & (tt.window >= "2015-S1")
    & (tt.window <= "2021-S2")
].sort_values("w")
fig, ax = plt.subplots(figsize=(9.0, 3.4))
cols = [C[t] for t in d.type]
ax.bar(range(len(d)), d.cross, color=cols, width=0.7)
for i, (c, t1) in enumerate(zip(d.cross, d.top1)):
    ax.text(i, c + 0.3, f"{c}", ha="center", fontsize=9)
    ax.text(i, -2.4, f"{t1 * 100:.0f}%", ha="center", fontsize=8.2, color=MUTED)
ax.set_xticks(range(len(d)))
ax.set_xticklabels(d.window, fontsize=8.4, rotation=45)
ax.set_ylabel("legături noi spre\nalte module")
ax.set_ylim(-3.2, d.cross.max() + 3)
ax.text(-0.55, -2.4, "cota celui\nmai activ:", fontsize=7.8, color=MUTED, ha="right", va="center")
ax.set_xlim(-1.6, len(d) - 0.4)
ax.legend(
    handles=[plt.Rectangle((0, 0), 1, 1, color=C[t]) for t in T],
    labels=T,
    frameon=False,
    fontsize=8.6,
    loc="upper right",
)
ax.axhline(0, color="#8a8a85", lw=0.8)
save("fig5_7_astropy")

# ---------- 5.8: bug-uri pe tip de echipă și pe proiecte
clb = a.groupby(["cluster", "type"]).agg(f=("fixes", "sum"), e=("added", "sum")).reset_index()
bsb = boot_cluster(clb, "f", "e", "type", T, 2000, rng, scale=1e4)
gb = a.groupby("type").agg(f=("fixes", "sum"), e=("added", "sum"))
vb = (gb.f / gb.e * 1e4).reindex(T)
pp = (
    a.assign(own=a.type == "responsabil unic")
    .groupby(["project", "own"])
    .apply(lambda q: q.fixes.sum() / q.added.sum() * 1e4)
    .unstack()
    .dropna()
)
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.9), gridspec_kw={"width_ratios": [1, 1.15]})
ax = axs[0]
for i, t in enumerate(T):
    ax.bar(i, vb[t], color=C[t], width=0.62)
    lo, hi = np.nanpercentile(bsb[t], [2.5, 97.5])
    ax.plot([i, i], [lo, hi], color=INK, lw=1.1)
    ax.text(i + 0.1, vb[t] + 2, f"{vb[t]:.0f}", fontsize=9.8)
ax.set_xticks(range(3))
ax.set_xticklabels(TL, fontsize=9)
ax.set_ylabel("bug-uri reparate ulterior\nla 10 000 de linii scrise")
ax.set_title("a) Rate brute (IC 95%)", fontsize=10.3, loc="left")
ax = axs[1]
m = float(np.nanmax(pp.values)) * 1.05
ab = pp[False] > pp[True]
ax.plot([0, m], [0, m], color=MUTED, lw=1, ls=(0, (4, 3)))
ax.scatter(pp[True][ab], pp[False][ab], s=20, color=C["echipă dispersată"], ec="white", lw=0.5, zorder=3)
ax.scatter(pp[True][~ab], pp[False][~ab], s=20, color=C["responsabil unic"], ec="white", lw=0.5, zorder=3)
ax.set_xlim(0, m)
ax.set_ylim(0, m)
ax.set_xlabel("bug-uri la 10 000 de linii, cu responsabil unic")
ax.set_ylabel("bug-uri la 10 000 de linii,\nfără responsabil unic")
ax.set_title(
    f"b) Fiecare punct e un proiect: {int(ab.sum())} din {len(pp)}\n    peste diagonală",
    fontsize=10.3,
    loc="left",
)
save("fig5_8_buguri")

# ---------- 5.9: evoluția pe ani
y = (
    a.assign(own=a.type == "responsabil unic")
    .groupby(["year", "own"])
    .apply(lambda q: q.fixes.sum() / q.added.sum() * 1e4)
    .unstack()
)
fig, ax = plt.subplots(figsize=(9.0, 3.5))
ax.plot(
    y.index, y[True], "-o", color=C["responsabil unic"], lw=2, ms=5, label="cod scris cu responsabil unic"
)
ax.plot(
    y.index, y[False], "-s", color=C["echipă dispersată"], lw=2, ms=5, label="cod scris fără responsabil unic"
)
ax.fill_between(
    y.index,
    y[True],
    y[False],
    where=y[False] > y[True],
    color=C["echipă dispersată"],
    alpha=0.12,
    interpolate=True,
)
ax.set_xticks(range(2012, 2027, 2))
ax.set_ylabel("bug-uri reparate ulterior\nla 10 000 de linii scrise")
ax.set_xlabel("anul în care a fost scris codul")
ax.grid(axis="y", color=GRID)
ax.legend(frameon=False, fontsize=9)
ax.set_ylim(0, y.values.max() * 1.12)
save("fig5_9_ani")

# ---------- 5.10: gradientul, în același modul
labels = ["sub 30%", "30–45%", "45–60%", "60–75%", "75% și peste"]
a["bin"] = pd.cut(a.top1, [0, 0.3, 0.45, 0.6, 0.75, 1.01], labels=labels)
for l in labels[:-1]:
    a["b_" + l] = (a.bin == l).astype(float)
r = fe_poisson(a, "fixes", ["b_" + l for l in labels[:-1]], "added", year="year")
gr = [r["b_" + l] for l in labels[:-1]] + [{"rr": 1.0, "lo": 1.0, "hi": 1.0, "p": 1.0}]
dose = json.load(open("out/dose.json"))
a["own"] = a.type == "responsabil unic"
pq = a.groupby(["cluster", "own"]).agg(f=("fixes", "sum"), e=("added", "sum")).reset_index()
pq = pq[pq.e >= 3000]
pq["r"] = pq.f / pq.e * 1e4
q = pq.pivot(index="cluster", columns="own", values="r").dropna()
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axs[0]
cols = ["#eb6834", "#e9906a", "#b9a9a2", "#7fa5d8", "#2a78d6"]
for i, e in enumerate(gr):
    if i < 4:
        ax.plot([i, i], [e["lo"], e["hi"]], color=cols[i], lw=2.4)
    ax.plot(i, e["rr"], "o", color=cols[i], ms=9, mec="white", zorder=3)
    ax.text(i + 0.14, e["rr"] + (0.025 if i == 4 else 0), "×" + rc(e["rr"]), va="center", fontsize=9.6)
ax.set_ylim(0.9, 1.5)
ax.axhline(1, color=MUTED, lw=0.8, ls=(0, (4, 3)))
ax.yaxis.set_major_formatter(VIRG)
ax.set_xlim(-0.4, 4.6)
ax.set_xticks(range(5))
ax.set_xticklabels(labels, fontsize=8.8)
ax.set_xlabel("cât a scris persoana cea mai activă din modul în semestru", fontsize=9.2)
ax.set_ylabel("bug-uri ulterioare, față de\n„75% și peste” (același modul)", fontsize=9.3)
ax.set_title(
    "a) Cu cât responsabilitatea e mai clară,\n    cu atât mai puține bug-uri", fontsize=10.3, loc="left"
)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
ax = axs[1]
mm = float(np.nanpercentile(q.values, 98)) * 1.1
abv = q[False] > q[True]
ax.plot([0, mm], [0, mm], color=MUTED, lw=1, ls=(0, (4, 3)))
ax.scatter(q[True][abv], q[False][abv], s=12, color=C["echipă dispersată"], ec="white", lw=0.4, zorder=3)
ax.scatter(q[True][~abv], q[False][~abv], s=12, color=C["responsabil unic"], ec="white", lw=0.4, zorder=3)
ax.set_xlim(0, mm)
ax.set_ylim(0, mm)
ax.set_xlabel("bug-uri la 10 000 de linii, cu responsabil", fontsize=9.2)
ax.set_ylabel("bug-uri la 10 000 de linii,\nfără responsabil", fontsize=9.2)
ax.set_title(
    f"b) Același modul, comparat cu el însuși:\n    {int(abv.sum())} din {len(q)} module peste diagonală",
    fontsize=10.3,
    loc="left",
)
save("fig5_10_gradient")
json.dump(
    {"gradient_fe": dict(zip(labels, gr))},
    open("figuri_teza/fig5_10_estimari.json", "w"),
    ensure_ascii=False,
    indent=1,
)

# ---------- 5.13 și 5.14: predicția
pr = json.load(open("out/predictie.json"))
vv = [x * 100 for x in pr["pe_grupe_de_risc"]]
fig, ax = plt.subplots(figsize=(8.6, 3.5))
ax.axhline(pr["rata_de_baza"] * 100, color=INK, lw=1.1, ls=(0, (4, 3)), zorder=1)
ax.bar(range(1, 11), vv, color=["#2a78d6"] * 2 + ["#9aa6b4"] * 6 + ["#eb6834"] * 2, width=0.72, zorder=2)
for i, x in enumerate(vv):
    ax.text(i + 1, x + 0.6, f"{x:.0f}%", ha="center", fontsize=9.5)
ax.text(0.5, pr["rata_de_baza"] * 100 + 0.8, f"media: {pr['rata_de_baza'] * 100:.0f}%", fontsize=9.3)
ax.set_xticks(range(1, 11))
ax.set_xlabel("grupa de risc estimată de model pe proiecte nevăzute (1 = cel mai mic, 10 = cel mai mare)")
ax.set_ylabel("module–semestre cu\nmulte defecte ulterior")
ax.set_ylim(0, max(vv) * 1.2)
save("fig5_13_grupe_risc")
tp = pd.DataFrame(pr["tipare"]).set_index("tipar")
lab = {
    "responsabil clar": "responsabil clar (≥ 75%)",
    "responsabil, dar munca se suprapune": "responsabil, munca se suprapune (60–75%)",
    "2–3 oameni fără lider": "2–3 oameni fără lider",
    "muncă împărțită între mulți": "muncă împărțită între mulți (30–60%)",
    "muncă împrăștiată": "muncă împrăștiată (< 30%, peste 20 de oameni)",
    "suprapunere fără coordonare": "6–20 de oameni, nimeni peste 30%",
}
fig, ax = plt.subplots(figsize=(8.6, 3.3))
yy = list(range(len(tp)))[::-1]
colp = ["#2a78d6", "#8fa6c4", "#eda100", "#eb6834", "#c98a6c", "#b5441a"]
ax.barh(yy, tp.sansa * 100, color=colp[: len(tp)], height=0.62)
for y0, x, n in zip(yy, tp.sansa * 100, tp.n):
    ax.text(x + 0.4, y0, rc(x / 100), va="center", fontsize=10, fontweight="bold")
    ax.text(x + 3.6, y0, f"({int(n)} module–semestre)", va="center", fontsize=8.4, color=MUTED)
ax.set_yticks(yy)
ax.set_yticklabels([lab[t] for t in tp.index], fontsize=9.3)
ax.set_xlabel("șansa ca semestrul să aibă ulterior multe defecte (%)")
ax.set_xlim(0, tp.sansa.max() * 100 * 1.45)
save("fig5_14_tipare")
print("figuri:", sorted(os.listdir("figuri_teza")))
