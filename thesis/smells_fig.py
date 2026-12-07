"""Figura cu mirosurile de cod: rata funcțiilor noi prea complexe sau prea lungi pe tip de echipă și efectul pe
fiecare tip de miros (echipă dispersată față de responsabil unic, în același modul)."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("out/matrix.json"))
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 10.5, "figure.dpi": 200})
fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
order = ["responsabil unic", "nucleu mic", "echipă dispersată"]
v = [d["smell_rates"][k] for k in order]
a.bar(range(3), v, color=["#2a78d6", "#8fa6c4", "#eb6834"], width=0.62)
for i, x in enumerate(v):
    a.text(i, x + 0.4, f"{x:.0f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
a.set_xticks(range(3))
a.set_xticklabels(["responsabil\nunic", "nucleu\nmic", "echipă\ndispersată"])
a.set_ylabel("la 10 000 de linii scrise")
a.set_ylim(0, max(v) * 1.2)
a.set_title("Funcții noi prea complexe sau prea lungi", fontsize=10.5)
kinds = [
    ("cl", "complexe sau lungi\n(total)"),
    ("complex", "complexitate > 10"),
    ("long", "peste 60 de linii"),
    ("nesting", "imbricare > 4"),
    ("params", "peste 5 parametri"),
    ("bigclass", "clasă > 25 de metode"),
]
for i, (k, lab) in enumerate(kinds):
    e = d["smell_kinds"][k]
    sig = e["p"] < 0.05
    col = "#eb6834" if sig else "#9a9a94"
    b.plot([e["lo"], e["hi"]], [i, i], color=col, lw=2)
    b.plot(e["rr"], i, "o", color=col, ms=7)
    b.text(
        e["hi"] + 0.04,
        i,
        f"×{e['rr']:.2f}".replace(".", ",") + ("" if sig else "  nesemnif."),
        va="center",
        fontsize=9.5,
        fontweight="bold" if sig else "normal",
        color="#1f1f1d" if sig else "#6a6a66",
    )
b.axvline(1, color="#1f1f1d", lw=0.8)
b.set_yticks(range(len(kinds)))
b.set_yticklabels([l for _, l in kinds])
b.invert_yaxis()
b.set_xlim(0.4, 2.05)
b.set_xlabel("de câte ori mai des la echipă dispersată (același modul)")
b.set_title("Pe tipuri de miros (IC 95%)", fontsize=10.5)
for ax in (a, b):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig("out/fig5_12_smells.png", bbox_inches="tight")
plt.close()
print("ok")
