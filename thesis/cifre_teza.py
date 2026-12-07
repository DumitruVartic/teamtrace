"""Cifrele suplimentare folosite în textul tezei (capitolul 5 și anexa F). Se rulează din analiza/rezultate:
python code/cifre_teza.py        → cifre_teza.json și anexa_proiecte.csv"""

import glob
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "code")
sys.path.insert(0, "..")
from fe import fe_poisson
from predictie import tipar

out = {}
done = {json.load(open(f))["name"]: json.load(open(f)) for f in glob.glob("out/done_*.json")}
out["commits_total"] = sum(d["commits"] for d in done.values())
out["fixes_total"] = sum(d["fixes_total"] for d in done.values())
out["fixes_used"] = sum(d["fixes_used"] for d in done.values())
out["plafonate"] = sorted(n for n, d in done.items() if d["fixes_used"] < d["fixes_total"])

tr = json.load(open("out/tt_results.json"))
rob = pd.DataFrame(tr["robust"])
loo = rob[rob.variant.str.startswith("fără")]
out["loo_cross_disp"] = {
    "min": loo.irr_cross.min(),
    "max": loo.irr_cross.max(),
    "semnif": int((loo.p_cross < 0.05).sum()),
    "n": len(loo),
}
out["praguri_cross_disp"] = rob[rob.variant.str.startswith("praguri")][
    ["variant", "irr_cross", "p_cross"]
].to_dict("records")

tt = pd.concat([pd.read_csv(x) for x in glob.glob("out/tt_*.csv") if "edges" not in x], ignore_index=True)
tt["cluster"] = tt.project + "/" + tt.subsystem
tt["own"] = tt.type == "responsabil unic"
tt["year"] = tt.w // 2
out["n_rows"] = len(tt)
out["n_mod"] = int(tt.cluster.nunique())
out["sem"] = [tt.window.min(), tt.window.max()]
out["tipuri"] = tt.type.value_counts().to_dict()
p = tt.groupby(["cluster", "own"]).agg(c=("cross", "sum"), e=("churn", "sum"), n=("w", "size")).reset_index()
q = p[p.n >= 5].assign(r=lambda z: z.c / z.e).pivot(index="cluster", columns="own", values="r").dropna()
q = q[q[False] != q[True]]
k = int((q[False] > q[True]).sum())
out["legaturi_module_5sem"] = {"peste": k, "n": len(q), "p": float(stats.binomtest(k, len(q)).pvalue)}
# robustețe pentru legături (efecte fixe pe modul și an): excluderea pe rând a fiecărui proiect
tt["fara"] = (~tt.own).astype(float)
loo2 = [
    fe_poisson(tt[tt.project != pr], "cross", ["fara"], "churn", year="year")["fara"]
    for pr in sorted(tt.project.unique())
]
out["loo_cross_fara_an"] = {
    "min": min(r["rr"] for r in loo2),
    "max": max(r["rr"] for r in loo2),
    "semnif": sum(r["p"] < 0.05 for r in loo2),
    "n": len(loo2),
}
m = json.load(open("out/matrix.json"))
out["smell_total"] = m["smell_total"]
fx = json.load(open("out/szz_fixes.json"))
out["linii_reparate"] = fx["lines"]
# bug-uri: excluderea pe rând a fiecărui proiect
ns = {}
exec(open("code/szz_fixes.py").read().split("def pois")[0], ns)
a = ns["a"]
a["nm"] = (a.type == "nucleu mic").astype(float)
a["ed"] = (a.type == "echipă dispersată").astype(float)
lb = [
    fe_poisson(a[a.project != pr], "fixes", ["nm", "ed"], "added", year="year")["ed"]
    for pr in sorted(a.project.unique())
]
out["loo_bug_disp"] = {
    "min": min(r["rr"] for r in lb),
    "max": max(r["rr"] for r in lb),
    "semnif": sum(r["p"] < 0.05 for r in lb),
    "n": len(lb),
}
# praguri alternative pentru tipuri, la bug-uri
tt3 = pd.concat([pd.read_csv(x) for x in glob.glob("out/tt_*.csv") if "edges" not in x])[
    ["project", "subsystem", "w", "top1", "top3"]
]
b = a.drop(columns=["type"]).merge(tt3, on=["project", "subsystem", "w"])
pr_b = []
for t1, t3 in [(0.5, 0.7), (0.6, 0.8), (0.7, 0.9)]:
    ty = np.where(b.top1 >= t1, "u", np.where(b.top3 >= t3, "n", "d"))
    r = fe_poisson(
        b.assign(nm=(ty == "n").astype(float), ed=(ty == "d").astype(float)),
        "fixes",
        ["nm", "ed"],
        "added",
        year="year",
    )["ed"]
    pr_b.append({"praguri": f"{t1}/{t3}", **r})
out["praguri_bug_disp"] = pr_b
# raportul instrumentului pentru Django, ultimul semestru complet
risc = {t: v["sansa"] for t, v in json.load(open("out/model_risc.json"))["tipare"].items()}
dj = tt[(tt.project == "django")]
last = dj.w.max()
cur = dj[dj.w == last].copy()
cur["tipar"] = [tipar(x, y, z) for x, y, z in zip(cur.top1, cur.top3, cur.devs)]
cur["risc"] = cur.tipar.map(risc)
out["django_raport"] = {
    "semestru": cur.window.iloc[0],
    "randuri": cur.sort_values(["risc", "churn"], ascending=[False, False])[
        ["subsystem", "type", "devs", "top1", "churn", "risc", "tipar"]
    ].to_dict("records"),
}
json.dump(out, open("cifre_teza.json", "w"), ensure_ascii=False, indent=1, default=float)

# anexa F: lista proiectelor
P = {r["name"]: r for r in pd.read_csv("../proiecte.csv", keep_default_na=False).to_dict("records")}
rows = []
for n, d in sorted(done.items(), key=lambda x: x[0].lower()):
    s = tt[tt.project == n]
    rows.append(
        {
            "proiect": n,
            "depozit": d["repo"],
            "pachet": d["pkg"],
            "semestre": d["semesters"],
            "module": d["subsystems"],
            "module_semestre": d["rows"],
            "commituri": d["commits"],
            "reparatii": d["fixes_total"],
            "folosite": d["fixes_used"],
        }
    )
pd.DataFrame(rows).to_csv("anexa_proiecte.csv", index=False)
print(
    json.dumps(
        {k: v for k, v in out.items() if k != "django_raport"}, ensure_ascii=False, indent=1, default=float
    )[:3500]
)
print(pd.DataFrame(out["django_raport"]["randuri"]).head(12).round(2).to_string())
