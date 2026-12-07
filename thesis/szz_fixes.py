"""Câte reparații de defecte distincte (issue-uri reparate) au fost necesare pentru codul scris de fiecare tip de echipă."""

import glob
import json
import re

import pandas as pd

NOISE = re.compile(
    r"(pre-commit|\bruff\b|pylint|mypy|\b[DEWF]\d{3}\b|codespell|numpy-dev|\bwarnings?\b|deprecat|"
    r"pytest|\bci\b|py2|py3|python ?[23]\b|unused|\bimports?\b|undefined variable|broken links?)",
    re.I,
)
PROJ = sorted(f[8:-4] for f in glob.glob("out/szz_*.csv") if "contrib" not in f and "add" not in f)
tt = pd.concat([pd.read_csv(f) for f in glob.glob("out/tt_*.csv") if "edges" not in f])
sz = pd.concat([pd.read_csv(f"out/szz_{p}.csv") for p in PROJ])
sz = sz[~sz.fix_subject.fillna("").str.contains(NOISE)]
add = pd.concat([pd.read_csv(f"out/szzadd_{p}.csv") for p in PROJ])
k = ["project", "subsystem", "w"]
a = add.merge(tt[k + ["type"]], on=k)
f = (
    sz.groupby(["project", "subsystem", "origin_w"])
    .agg(fixes=("fix", "nunique"), lines=("lines", "sum"))
    .reset_index()
)
a = a.merge(f.rename(columns={"origin_w": "w"}), on=k, how="left").fillna({"fixes": 0, "lines": 0})
a = a[a.added > 0]
a["cluster"] = a.project + "/" + a.subsystem
a["year"] = a.w // 2


def pois(a, y):
    from fe import fe_poisson

    a = a.assign(nm=(a.type == "nucleu mic").astype(float), ed=(a.type == "echipă dispersată").astype(float))
    r = fe_poisson(a, y, ["nm", "ed"], "added", year="year")
    return {
        n: {k: r[c][k] for k in ["rr", "lo", "hi", "p"]}
        for c, n in [("nm", "nucleu mic"), ("ed", "echipă dispersată")]
    }


g = a.groupby("type").agg(fixes=("fixes", "sum"), lines=("lines", "sum"), added=("added", "sum"))
g["fixes_per10k"] = g.fixes / g.added * 1e4
g["lines_per1k"] = g.lines / g.added * 1000
out = {
    "projects": PROJ,
    "by_type": g.reset_index().to_dict("records"),
    "fixes": pois(a, "fixes"),
    "lines": pois(a, "lines"),
}
per = (
    a.assign(own=a.type == "responsabil unic")
    .groupby(["project", "own"])
    .apply(lambda q: q.fixes.sum() / q.added.sum() * 1e4)
    .unstack()
)
out["per_project"] = per.to_dict("index")
print(g.round(2))
print(json.dumps({k: out[k] for k in ["fixes", "lines"]}, indent=1, ensure_ascii=False))
print(per.round(1))
json.dump(out, open("out/szz_fixes.json", "w"), indent=1, ensure_ascii=False, default=float)
