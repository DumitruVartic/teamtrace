import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

exec(open("code/szz_fixes.py").read().split("def pois")[0])  # reconstruiește tabelul `a`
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
rng = np.random.default_rng(3)
cl = a.groupby(["cluster", "type"]).agg(f=("fixes", "sum"), e=("added", "sum")).reset_index()
from fe import boot_cluster

bs = boot_cluster(cl, "f", "e", "type", T, 2000, rng, scale=1e4)
g = a.groupby("type").agg(f=("fixes", "sum"), e=("added", "sum"))
v = (g.f / g.e * 1e4).reindex(T)
fig, axs = plt.subplots(1, 2, figsize=(8.8, 5.0), gridspec_kw={"width_ratios": [1, 1.1]})
ax = axs[0]
for i, t in enumerate(T):
    ax.bar(i, v[t], color=C[t], width=0.62)
    lo, hi = np.percentile(bs[t], [2.5, 97.5])
    ax.plot([i, i], [lo, hi], color=INK, lw=1.2)
    ax.text(i + 0.12, v[t] + 2, f"{v[t]:.0f}", fontsize=10, color=INK)
ax.set_xticks(range(3))
ax.set_xticklabels(["responsabil\nunic", "nucleu mic", "echipă\ndispersată"], fontsize=9.3)
ax.set_ylabel("bug-uri reparate ulterior\nla 10 000 de linii scrise", fontsize=9.3)
ax.set_title("a) Toate proiectele", fontsize=10.5, loc="left", color=INK)
ax.grid(axis="y", color=GRID)
ax.set_axisbelow(True)
ax = axs[1]
per = (
    a.assign(own=a.type == "responsabil unic")
    .groupby(["project", "own"])
    .apply(lambda q: q.fixes.sum() / q.added.sum() * 1e4)
    .unstack()
)
per = per.sort_values(False)
for i, (p, r) in enumerate(per.iterrows()):
    ax.plot([r[True], r[False]], [i, i], color="#c9c7c0", lw=2)
    ax.plot(r[True], i, "o", color=C["responsabil unic"], ms=7, markeredgecolor="white")
    ax.plot(r[False], i, "s", color=C["echipă dispersată"], ms=7, markeredgecolor="white")
ax.set_yticks(range(len(per)))
ax.set_yticklabels(per.index, fontsize=9.3)
ax.set_xlabel("bug-uri reparate la 10 000 de linii", fontsize=9.3)
ax.set_title("b) Pe proiecte", fontsize=10.5, loc="left", color=INK)
ax.grid(axis="x", color=GRID)
from matplotlib.lines import Line2D

ax.legend(
    handles=[
        Line2D([], [], marker="o", ls="", color=C["responsabil unic"], label="cu responsabil unic"),
        Line2D([], [], marker="s", ls="", color=C["echipă dispersată"], label="fără responsabil unic"),
    ],
    frameon=False,
    fontsize=8.6,
    loc="lower right",
)
plt.tight_layout()
plt.savefig("out/fig5_8_bugs.png", bbox_inches="tight")
plt.close()
print({t: [round(x, 1) for x in np.percentile(bs[t], [2.5, 97.5])] for t in T})
print(v.round(1))
print(per.round(1))
