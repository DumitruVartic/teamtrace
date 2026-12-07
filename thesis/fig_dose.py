"""Figura 5.11: cu cât responsabilitatea e mai concentrată, cu atât mai puține bug-uri (gradient + comparație pereche)."""

import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

exec(open("code/szz_fixes.py").read().split("def pois")[0])
tt = pd.concat([pd.read_csv(f) for f in glob.glob("out/tt_*.csv") if "edges" not in f])
a = a.merge(tt[["project", "subsystem", "w", "top1", "devs"]], on=["project", "subsystem", "w"])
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
OWN, NOT = "#2a78d6", "#eb6834"
labels = ["sub 30%", "30–45%", "45–60%", "60–75%", "75% și peste"]
a["bin"] = pd.cut(a.top1, [0, 0.3, 0.45, 0.6, 0.75, 1.01], labels=labels)
rng = np.random.default_rng(9)
g = a.groupby("bin", observed=False).agg(f=("fixes", "sum"), e=("added", "sum"))
r = g.f / g.e * 1e4
cl = a.groupby(["cluster", "bin"], observed=False).agg(f=("fixes", "sum"), e=("added", "sum")).reset_index()
from fe import boot_cluster

bs = boot_cluster(cl, "f", "e", "bin", labels, 1500, rng, scale=1e4)

# panta în același subsistem: Poisson cu efecte fixe pe subsistem și an, cota primului ca variabilă continuă
from fe import fe_poisson

slope = fe_poisson(a.assign(top10=a.top1 * 10), "fixes", ["top10"], "added", year="year")["top10"]
slope = {"rr_per_10pp": slope["rr"], "lo": slope["lo"], "hi": slope["hi"], "p": slope["p"]}

# comparația pereche pe subsisteme (cel puțin 3000 de linii scrise în fiecare situație)
a["own"] = a.type == "responsabil unic"
p = a.groupby(["cluster", "own"]).agg(f=("fixes", "sum"), e=("added", "sum")).reset_index()
p = p[p.e >= 3000]
p["r"] = p.f / p.e * 1e4
q = p.pivot(index="cluster", columns="own", values="r").dropna()
above = int((q[False] > q[True]).sum())
n = len(q)
sign_p = float(stats.binomtest(above, n, 0.5).pvalue)

fig, axs = plt.subplots(1, 2, figsize=(8.9, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axs[0]
cols = ["#eb6834", "#e9906a", "#b9a9a2", "#7fa5d8", "#2a78d6"]
for i, lab in enumerate(labels):
    ax.bar(i, r[lab], color=cols[i], width=0.66)
    lo, hi = np.percentile(bs[lab], [2.5, 97.5])
    ax.plot([i, i], [lo, hi], color=INK, lw=1.1)
    ax.text(i + 0.1, r[lab] + 2, f"{r[lab]:.0f}", fontsize=9.6, color=INK)
ax.set_xticks(range(5))
ax.set_xticklabels(labels, fontsize=8.8)
ax.set_xlabel("cât din modificările modulului a scris persoana cea mai activă", fontsize=9.2)
ax.set_ylabel("bug-uri reparate ulterior\nla 10 000 de linii scrise", fontsize=9.3)
ax.set_title(
    "a) Cu cât responsabilitatea e mai clară,\n    cu atât mai puține bug-uri",
    fontsize=10.3,
    loc="left",
    color=INK,
)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
ax = axs[1]
m = max(q.max()) * 1.08
ax.plot([0, m], [0, m], color=MUTED, lw=1, ls=(0, (4, 3)))
ab = q[False] > q[True]
ax.scatter(q[True][ab], q[False][ab], s=26, color=NOT, edgecolor="white", lw=0.6, zorder=3)
ax.scatter(q[True][~ab], q[False][~ab], s=26, color=OWN, edgecolor="white", lw=0.6, zorder=3)
ax.set_xlim(0, m)
ax.set_ylim(0, m)
ax.set_xlabel("bug-uri la 10 000 de linii — cu responsabil", fontsize=9.2)
ax.set_ylabel("bug-uri la 10 000 de linii — fără responsabil", fontsize=9.2)
ax.set_title(
    f"b) Același modul, comparat cu el însuși:\n    {above} din {n} module peste diagonală",
    fontsize=10.3,
    loc="left",
    color=INK,
)
ax.text(m * 0.55, m * 0.12, "sub diagonală:\nmai bine fără responsabil", fontsize=8.4, color=OWN)
ax.text(m * 0.05, m * 0.85, "peste diagonală:\nmai rău fără responsabil", fontsize=8.4, color=NOT)
ax.grid(color=GRID)
plt.tight_layout()
plt.savefig("out/fig5_11_dose.png", bbox_inches="tight")
plt.close()
res = {
    "bins": {k: float(v) for k, v in r.items()},
    "ci": {k: list(np.percentile(v, [2.5, 97.5])) for k, v in bs.items()},
    "slope": slope,
    "paired": {"above": above, "n": n, "p": sign_p},
    "projects": sorted(a.project.unique()),
}
json.dump(res, open("out/dose.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, ensure_ascii=False, indent=1))
