"""Verifică că fe_poisson (rapid) dă aceleași rezultate ca fe_poisson_dense (varianta Ev2), pe cele 18 proiecte Ev2.
Se rulează din analiza/rezultate:  python code/validare_fe.py"""

import glob
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
from fe import fe_poisson, fe_poisson_dense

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
tt = pd.concat([pd.read_csv(f) for f in glob.glob("out/tt_*.csv") if "edges" not in f], ignore_index=True)
tt = tt[tt.project.isin(EV2)].copy()
tt["cluster"] = tt.project + "/" + tt.subsystem
tt["year"] = tt.w // 2
tt["core"] = (tt.type == "nucleu mic").astype(float)
tt["disp"] = (tt.type == "echipă dispersată").astype(float)
tt["log_fisiere"] = np.log(tt.files)
add = pd.concat([pd.read_csv(f"out/szzadd_{p}.csv") for p in EV2 if p != "numpy"])
sz = pd.concat([pd.read_csv(f"out/szz_{p}.csv") for p in EV2 if p != "numpy"])
fx = (
    sz.groupby(["project", "subsystem", "origin_w"])
    .fix.nunique()
    .rename("bugs")
    .reset_index()
    .rename(columns={"origin_w": "w"})
)
b = (
    tt.merge(add, on=["project", "subsystem", "w"])
    .merge(fx, on=["project", "subsystem", "w"], how="left")
    .fillna({"bugs": 0})
)
b = b[b.added > 0]

cazuri = [
    ("newdep fără an", tt, "newdep", ["core", "disp", "log_fisiere"], "churn", None),
    ("cross cu an", tt, "cross", ["core", "disp"], "churn", "year"),
    ("bugs cu an", b, "bugs", ["core", "disp"], "added", "year"),
]
maxdif = 0
for nume, d, y, x, e, yr in cazuri:
    t0 = time.time()
    r1 = fe_poisson(d, y, x, e, year=yr)
    t1 = time.time()
    r2 = fe_poisson_dense(d, y, x, e, year=yr)
    t2 = time.time()
    print(f"{nume}: rapid {t1 - t0:.2f}s, vechi {t2 - t1:.1f}s, {r1['_clusters']} module")
    for c in x:
        dif = max(abs(r1[c][k] - r2[c][k]) / max(abs(r2[c][k]), 1e-12) for k in ["rr", "lo", "hi"])
        maxdif = max(maxdif, dif)
        print(
            f"   {c:<12} rapid RR {r1[c]['rr']:.4f} [{r1[c]['lo']:.4f}, {r1[c]['hi']:.4f}] p={r1[c]['p']:.4g}"
            f" | vechi RR {r2[c]['rr']:.4f} [{r2[c]['lo']:.4f}, {r2[c]['hi']:.4f}] p={r2[c]['p']:.4g}"
        )
print(f"diferența relativă maximă: {maxdif:.2e}", "OK" if maxdif < 1e-4 else "DIFERĂ")
