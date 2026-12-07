"""Sumarul tuturor cifrelor din teză (capitolul 5), pe eșantionul din out/. Se rulează din analiza/rezultate:
    python code/sumar_statistica.py > sumar_statistica.txt
Folosește rezultatele scrise de statistica.sh (tt_results.json, szz_fixes.json, dose.json, matrix.json)."""

import glob
import json
import sys

import pandas as pd

sys.path.insert(0, "code")
from fe import fe_poisson

TT = json.load(open("out/tt_results.json"))
FX = json.load(open("out/szz_fixes.json"))
DS = json.load(open("out/dose.json"))
MX = json.load(open("out/matrix.json"))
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


def fmt(v, k="rr"):
    return "×%.2f (IC %.2f–%.2f, p=%.2g)" % (v[k], v["lo"], v["hi"], v["p"])


ns = {}
exec(open("code/szz_fixes.py").read().split("def pois")[0], ns)  # tabelul `a` (cod scris + bug-uri) și `sz`
A, SZ = ns["a"], ns["sz"]

print("DATE:", TT["n"], "module–semestre,", TT["clusters"], "module,", len(TT["projects"]), "proiecte")
for r in TT["rates"]:
    print("  ", r["type"], r["n"])
print("   legături bug→origine (după filtrul de zgomot):", len(SZ))

print("\nLEGĂTURI NOI (efecte fixe pe modul și an):")
tt = pd.concat([pd.read_csv(x) for x in glob.glob("out/tt_*.csv") if "edges" not in x])
tt["cluster"] = tt.project + "/" + tt.subsystem
tt["year"] = tt.w // 2
tt["fara"] = (tt.type != "responsabil unic").astype(float)
print("   fără responsabil:", fmt(fe_poisson(tt, "cross", ["fara"], "churn", year="year")["fara"]))
print("   nucleu mic:", fmt(MX["cells"]["core|cross"]), "  dispersată:", fmt(MX["cells"]["disp|cross"]))
print(
    "   doar cele 18 din Ev2:",
    fmt(fe_poisson(tt[tt.project.isin(EV2)], "cross", ["fara"], "churn", year="year")["fara"]),
)
print(
    "   doar proiectele noi:",
    fmt(fe_poisson(tt[~tt.project.isin(EV2)], "cross", ["fara"], "churn", year="year")["fara"]),
)
print(
    "   cicluri, dispersată:",
    fmt(MX["cells"]["disp|cyc"]),
    "  dependență nouă:",
    fmt(MX["cells"]["disp|newdep"]),
)

print("\nBUG-URI:")
for r in sorted(FX["by_type"], key=lambda r: r["fixes_per10k"]):
    print("   rata", r["type"], "%.0f la 10 000 de linii" % r["fixes_per10k"])
print(
    "   dispersată:", fmt(FX["fixes"]["echipă dispersată"]), "  nucleu mic:", fmt(FX["fixes"]["nucleu mic"])
)
a2 = A.assign(nm=(A.type == "nucleu mic").astype(float), ed=(A.type == "echipă dispersată").astype(float))
ev = a2[a2.project.isin(EV2) & (a2.project != "numpy")]
nou = a2[~a2.project.isin(EV2)]
print(
    "   doar Ev2 (17):",
    fmt(fe_poisson(ev, "fixes", ["nm", "ed"], "added", year="year")["ed"]),
    "  doar proiectele noi:",
    fmt(fe_poisson(nou, "fixes", ["nm", "ed"], "added", year="year")["ed"]),
)
own = A.assign(own=A.type == "responsabil unic")
pp = own.groupby(["project", "own"]).apply(lambda q: q.fixes.sum() / q.added.sum() * 1e4).unstack().dropna()
print("   proiecte cu mai multe bug-uri fără responsabil:", int((pp[False] > pp[True]).sum()), "din", len(pp))
y = own.groupby(["year", "own"]).apply(lambda q: q.fixes.sum() / q.added.sum() * 1e4).unstack()
print("   ani:", int((y[False] > y[True]).sum()), "din", len(y))
g = A.groupby(A.type != "responsabil unic").agg(f=("fixes", "sum"), e=("added", "sum"))
g = g / g.sum()
print("   fără responsabil: %.0f%% din cod, %.0f%% din bug-uri" % (g.e[True] * 100, g.f[True] * 100))
print("   gradient (rate pe cota celui mai activ):", {k: round(v) for k, v in DS["bins"].items()})
print(
    "   pantă la +10 unități de cotă:",
    fmt(DS["slope"], "rr_per_10pp"),
    "  module pereche:",
    DS["paired"]["above"],
    "din",
    DS["paired"]["n"],
    "(p=%.2g)" % DS["paired"]["p"],
)

print("\nMIROSURI:")
print(
    "   complexe sau lungi, dispersată:",
    fmt(MX["smell_kinds"]["cl"]),
    "  nucleu mic:",
    fmt(MX["cells"]["core|smells_cl"]),
)
print(
    "   rate:",
    MX["smell_rates"],
    "  proiecte:",
    MX["smell_proj"],
    "din",
    len(MX["smell_projects"]),
    "  module:",
    MX["smell_pairs"][0],
    "din",
    MX["smell_pairs"][1],
)
for k in ["complex", "long", "nesting", "params", "bigclass", "all"]:
    print("   ", k, fmt(MX["smell_kinds"][k]))

print("\nALTE VARIABILE:")
for r in ["dbl", "change"]:
    for c in ["cross", "cyc", "newdep", "smells_cl", "bugs"]:
        print("   ", r, c, fmt(MX["cells"][f"{r}|{c}"]))
print(
    "   decalaj (tipul acum → legături în semestrul următor):",
    fmt(MX["lag"]),
    "; cu control:",
    fmt(MX["lag_ctrl"]),
)

cells = {k: v for k, v in MX["cells"].items() if not k.startswith("ref")}
ks = sorted(cells, key=lambda k: cells[k]["p"])
n = len(ks)
adj = {}
prev = 1.0
for i, k in reversed(list(enumerate(ks, 1))):
    prev = min(prev, cells[k]["p"] * n / i)
    adj[k] = prev
print("\nBenjamini–Hochberg pe cele", n, "teste ale matricei:")
for k in ks:
    print("   %-16s p=%.2g  q=%.2g %s" % (k, cells[k]["p"], adj[k], "semnificativ" if adj[k] < 0.05 else ""))
