"""Figurile suplimentare: 5.6 (legături noi, pe proiecte), 5.9 (evoluția în timp), 5.10 (rezumatul efectelor)."""

import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

exec(open("code/szz_fixes.py").read().split("def pois")[0])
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
OWN, NOT = C["responsabil unic"], C["echipă dispersată"]
tt = pd.concat([pd.read_csv(f) for f in glob.glob("out/tt_*.csv") if "edges" not in f])
res = json.load(open("out/tt_results.json"))
ci = json.load(open("out/tt_rate_ci.json"))
leg = [
    Line2D([], [], marker="o", ls="", color=OWN, label="cu responsabil unic"),
    Line2D([], [], marker="s", ls="", color=NOT, label="fără responsabil unic"),
]


def dumbbell(ax, per, xlabel):
    per = per.sort_values(False)
    for i, (p, r) in enumerate(per.iterrows()):
        ax.plot([r[True], r[False]], [i, i], color="#c9c7c0", lw=2)
        ax.plot(r[True], i, "o", color=OWN, ms=7, markeredgecolor="white")
        ax.plot(r[False], i, "s", color=NOT, ms=7, markeredgecolor="white")
    ax.set_yticks(range(len(per)))
    ax.set_yticklabels(per.index, fontsize=9.3)
    ax.set_xlabel(xlabel, fontsize=9.3)
    ax.grid(axis="x", color=GRID)
    ax.legend(handles=leg, frameon=False, fontsize=8.6, loc="lower right")


# ---- 5.6: legături noi către alte subsisteme
fig, axs = plt.subplots(1, 2, figsize=(8.8, 5.0), gridspec_kw={"width_ratios": [1, 1.1]})
ax = axs[0]
r = pd.DataFrame(res["rates"]).set_index("type").reindex(T).cross_per10k
for i, t in enumerate(T):
    ax.bar(i, r[t], color=C[t], width=0.62)
    ax.plot([i, i], ci[t], color=INK, lw=1.2)
    ax.text(i + 0.12, r[t] + 1, f"{r[t]:.1f}".replace(".", ","), fontsize=10, color=INK)
ax.set_xticks(range(3))
ax.set_xticklabels(["responsabil\nunic", "nucleu mic", "echipă\ndispersată"], fontsize=9.3)
ax.set_ylabel("legături noi către alte subsisteme\nla 10 000 de linii modificate", fontsize=9.3)
ax.set_title("a) Toate proiectele", fontsize=10.5, loc="left", color=INK)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
tt["own"] = tt.type == "responsabil unic"
per = tt.groupby(["project", "own"]).apply(lambda q: q.cross.sum() / q.churn.sum() * 1e4).unstack()
dumbbell(axs[1], per, "legături noi la 10 000 de linii")
axs[1].set_title("b) Pe proiecte", fontsize=10.5, loc="left", color=INK)
plt.tight_layout()
plt.savefig("out/fig5_6_result.png", bbox_inches="tight")
plt.close()

# ---- 5.9: evoluția în timp a bug-urilor
a["own"] = a.type == "responsabil unic"
y = a.groupby(["year", "own"]).agg(f=("fixes", "sum"), e=("added", "sum"))
y["r"] = y.f / y.e * 1e4
y = y.r.unstack()
fig, ax = plt.subplots(figsize=(8.6, 3.5))
ax.fill_between(y.index, y[True], y[False], where=y[False] >= y[True], color=NOT, alpha=0.12, lw=0)
ax.plot(y.index, y[True], "-o", color=OWN, lw=2, ms=5, label="cod scris cu responsabil unic")
ax.plot(y.index, y[False], "-s", color=NOT, lw=2, ms=5, label="cod scris fără responsabil unic")
ax.set_xticks(range(2012, 2027, 2))
ax.set_ylabel("bug-uri reparate ulterior\nla 10 000 de linii scrise", fontsize=9.3)
ax.set_xlabel("anul în care a fost scris codul", fontsize=9.3)
ax.grid(axis="y", color=GRID)
ax.legend(frameon=False, fontsize=9, loc="upper right")
n = int((y[False] > y[True]).sum())
ax.text(
    2012.2,
    18,
    f"fără responsabil: mai multe bug-uri în {n} din {len(y)} ani\n"
    "scăderea spre prezent: codul recent a avut mai puțin timp să-și arate defectele",
    fontsize=8.6,
    color=MUTED,
)
plt.tight_layout()
plt.savefig("out/fig5_9_evolution.png", bbox_inches="tight")
plt.close()

# ---- 5.10: rezumatul efectelor (raportul ratelor în același subsistem)
fx = json.load(open("out/szz_fixes.json"))
rows = [
    ("Legături noi către alte subsisteme", res["poisson_cross"]),
    ("Importuri noi care închid un ciclu", res["poisson_cyc"]),
    ("Dependență de un subsistem nou", res["poisson_newdep"]),
    (
        "Bug-uri reparate ulterior",
        {k: {"irr": v["rr"], "lo": v["lo"], "hi": v["hi"], "p": v["p"]} for k, v in fx["fixes"].items()},
    ),
    (
        "Linii de cod reparate",
        {k: {"irr": v["rr"], "lo": v["lo"], "hi": v["hi"], "p": v["p"]} for k, v in fx["lines"].items()},
    ),
]
fig, ax = plt.subplots(figsize=(8.6, 4.2))
yy, lab = [], []
for j, (name, r) in enumerate(rows):
    y0 = -j
    for t, off, mk in [("nucleu mic", 0.17, "o"), ("echipă dispersată", -0.17, "s")]:
        e = r[t]
        sig = e["p"] < 0.05
        ax.plot([e["lo"], e["hi"]], [y0 + off] * 2, color=C[t], lw=2.4, alpha=1 if sig else 0.45)
        ax.plot(e["irr"], y0 + off, mk, color=C[t], ms=7, markeredgecolor="white", alpha=1 if sig else 0.55)
        ax.text(
            min(e["hi"], 3.05) + 0.05,
            y0 + off,
            f"×{e['irr']:.2f}".replace(".", ",") + (" *" if sig else ""),
            va="center",
            fontsize=8.8,
            color=INK,
        )
    yy.append(y0)
    lab.append(name)
ax.axvline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.set_yticks(yy)
ax.set_yticklabels(lab, fontsize=9.3)
ax.set_xlim(0.6, 3.4)
ax.set_xlabel(
    "raportul ratelor față de semestrele cu responsabil unic (același subsistem), IC 95%", fontsize=9.3
)
ax.legend(
    handles=[
        Line2D([], [], color=C["nucleu mic"], marker="o", lw=2, label="nucleu mic"),
        Line2D([], [], color=C["echipă dispersată"], marker="s", lw=2, label="echipă dispersată"),
    ],
    frameon=False,
    fontsize=8.8,
    loc="lower right",
)
ax.text(3.35, 0.55, "* p < 0,05", fontsize=8.5, color=MUTED, ha="right")
ax.grid(axis="x", color=GRID)
plt.tight_layout()
plt.savefig("out/fig5_10_summary.png", bbox_inches="tight")
plt.close()
print("ok", n, len(y))
print(per.round(1))
