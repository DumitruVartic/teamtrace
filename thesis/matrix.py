"""Matricea „ce fel de colaborare → ce fel de problemă” și testul „înainte → după”.

Pentru fiecare pereche (indicator de colaborare, problemă) se estimează o regresie Poisson cu efecte fixe pe
subsistem și pe an, cu volumul de muncă drept expunere; celula conține raportul ratelor (RR)."""

import glob
import json
import re

import matplotlib
import numpy as np
import pandas as pd
from fe import fe_poisson

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

NOISE = re.compile(
    r"(pre-commit|\bruff\b|pylint|mypy|\b[DEWF]\d{3}\b|codespell|numpy-dev|\bwarnings?\b|deprecat|"
    r"pytest|\bci\b|py2|py3|python ?[23]\b|unused|\bimports?\b|undefined variable|broken links?)",
    re.I,
)

tt = pd.concat([pd.read_csv(f) for f in glob.glob("out/tt_*.csv") if "edges" not in f], ignore_index=True)
tt = tt.sort_values(["project", "subsystem", "w"])
tt["cluster"] = tt.project + "/" + tt.subsystem
tt["year"] = tt.w // 2
tt["fara"] = (tt.type != "responsabil unic").astype(float)
tt["disp"] = (tt.type == "echipă dispersată").astype(float)
tt["core"] = (tt.type == "nucleu mic").astype(float)
tt["dbl"] = np.log2(tt.devs)
prev = tt.groupby("cluster").top_dev.shift(1)
prevw = tt.groupby("cluster").w.shift(1)
tt["change"] = np.where(prevw == tt.w - 1, (prev != tt.top_dev).astype(float), np.nan)

# bug-uri: reparații ulterioare ale codului scris în (subsistem, semestru)
P = sorted(f[8:-4] for f in glob.glob("out/szz_*.csv") if "contrib" not in f and "add" not in f)
sz = pd.concat([pd.read_csv(f"out/szz_{p}.csv") for p in P])
sz = sz[~sz.fix_subject.fillna("").str.contains(NOISE)]
fx = (
    sz.groupby(["project", "subsystem", "origin_w"])
    .fix.nunique()
    .rename("bugs")
    .reset_index()
    .rename(columns={"origin_w": "w"})
)
add = pd.concat([pd.read_csv(f"out/szzadd_{p}.csv") for p in P])
tt = tt.merge(add, on=["project", "subsystem", "w"], how="left").merge(
    fx, on=["project", "subsystem", "w"], how="left"
)
tt.loc[tt.project.isin(P), "bugs"] = tt.loc[tt.project.isin(P), "bugs"].fillna(0)
# mirosuri de cod noi (smells.py)
SP = sorted(f[11:-4] for f in glob.glob("out/smells_*.csv"))
sm = pd.concat([pd.read_csv(f"out/smells_{p}.csv") for p in SP])
tt = tt.merge(sm, on=["project", "subsystem", "w"], how="left")
for c in [c for c in sm.columns if c.startswith("smells")]:
    tt.loc[tt.project.isin(SP), c] = tt.loc[tt.project.isin(SP), c].fillna(0)
tt["smells_cl"] = tt.smells_complex + tt.smells_long  # funcții prea complexe sau prea lungi


def pois(d, y, x, expo, extra=()):
    r = fe_poisson(d, y, [x, *extra], expo, year="year")
    return {**r[x], "n": r["_n"]}


# rândurile 1–2: cele trei tipuri de echipă, comparate cu „responsabil unic” (referința, ×1,00) în același model
ROWS = [
    ("ref", "responsabil unic\n(referința)"),
    ("core", "nucleu mic\n(2–3 persoane)"),
    ("disp", "echipă dispersată"),
    ("dbl", "de 2 ori mai mulți\noameni în modul"),
    ("change", "persoana principală\ns-a schimbat"),
]
EXTRA_X = {"core": ("disp",), "disp": ("core",)}
COLS = [
    ("cross", "churn", "legături noi\nspre alte module"),
    ("cyc", "churn", "importuri care\nînchid un ciclu"),
    ("newdep", "churn", "dependență de\nun modul nou"),
    ("smells_cl", "churn", "funcții noi prea\ncomplexe sau lungi"),
    ("bugs", "added", "bug-uri reparate\nulterior"),
]
res = {}
for r, _ in ROWS[1:]:
    for c, e, _ in COLS:
        res[(r, c)] = pois(tt, c, r, e, extra=EXTRA_X.get(r, ()))
        print(r, c, {k: round(v, 3) for k, v in res[(r, c)].items()}, flush=True)

res.update({("ref", c): {"rr": 1.0, "lo": 1.0, "hi": 1.0, "p": 1.0, "n": 0} for c, _, _ in COLS})
smell_kinds = {}
for k in ["cl", "complex", "long", "nesting", "params", "bigclass"]:
    smell_kinds[k] = pois(tt, f"smells_{k}", "disp", "churn", extra=("core",))
tt["smells_"] = tt.smells
smell_kinds["all"] = pois(tt, "smells", "disp", "churn", extra=("core",))
smell_rates = (
    (tt.groupby("type")[["smells_cl", "churn"]].sum().eval("smells_cl / churn * 10000")).round(1).to_dict()
)
gp = tt.groupby(["project", "type"])[["smells_cl", "churn"]].sum()
gp = (gp.smells_cl / gp.churn).unstack()
smell_proj = int((gp["echipă dispersată"] > gp["responsabil unic"]).sum())
mm = tt.groupby(["cluster", "type"])[["smells_cl", "churn"]].sum().unstack().dropna()
mm = mm[(mm.churn["responsabil unic"] > 2000) & (mm.churn["echipă dispersată"] > 2000)]
ro = mm.smells_cl["responsabil unic"] / mm.churn["responsabil unic"]
rd = mm.smells_cl["echipă dispersată"] / mm.churn["echipă dispersată"]
smell_pairs = [int((rd > ro).sum()), int((rd != ro).sum())]
smell_total = {k: int(tt[f"smells_{k}"].sum()) for k in ["complex", "long", "nesting", "params", "bigclass"]}
print("smells by kind:", smell_kinds, "\nrates:", smell_rates)
# testul „înainte → după”: tipul echipei în semestrul w și ce apare în semestrul următor
tt["next_cross"] = tt.groupby("cluster").cross.shift(-1)
tt["next_churn"] = tt.groupby("cluster").churn.shift(-1)
tt["next_fara"] = tt.groupby("cluster").fara.shift(-1)
nw = tt.groupby("cluster").w.shift(-1)
lag = tt[nw == tt.w + 1].copy()
lag_simple = pois(lag, "next_cross", "fara", "next_churn")
lag_ctrl = pois(lag, "next_cross", "fara", "next_churn", extra=("next_fara",))
print("înainte→după:", lag_simple, lag_ctrl)
json.dump(
    {
        "cells": {f"{r}|{c}": v for (r, c), v in res.items()},
        "smell_kinds": smell_kinds,
        "smell_rates": smell_rates,
        "smell_projects": SP,
        "smell_total": smell_total,
        "smell_proj": smell_proj,
        "smell_pairs": smell_pairs,
        "lag": lag_simple,
        "lag_ctrl": lag_ctrl,
        "projects": sorted(tt.project.unique()),
        "bug_projects": P,
    },
    open("out/matrix.json", "w"),
    indent=1,
)

# ---- figura: matricea
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 10.5, "figure.dpi": 200})
cmap = LinearSegmentedColormap.from_list("bo", ["#2a78d6", "#f4f3ef", "#eb6834"])
# doar asocierile semnificative sunt colorate; celelalte rămân neutre
M = np.array(
    [[np.log(res[(r, c)]["rr"]) if res[(r, c)]["p"] < 0.05 else 0.0 for c, _, _ in COLS] for r, _ in ROWS]
)
fig, ax = plt.subplots(figsize=(9.6, 5.2))
ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -0.7, 0.7), aspect="auto")
for i, (r, _) in enumerate(ROWS):
    for j, (c, _, _) in enumerate(COLS):
        e = res[(r, c)]
        sig = e["p"] < 0.05
        if r == "ref":
            ax.text(j, i, "×1,00", ha="center", va="center", fontsize=10, color="#6a6a66")
            continue
        txt = f"×{e['rr']:.2f}".replace(".", ",") if sig else "fără diferență"
        ax.text(
            j,
            i,
            txt,
            ha="center",
            va="center",
            fontsize=12 if sig else 9,
            fontweight="bold" if sig else "normal",
            color="#1f1f1d" if sig else "#6a6a66",
        )
ax.set_xticks(range(len(COLS)))
ax.set_xticklabels([l for *_, l in COLS], fontsize=9.5)
ax.set_yticks(range(len(ROWS)))
ax.set_yticklabels([l for _, l in ROWS], fontsize=9.5)
ax.xaxis.tick_top()
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-0.5, len(COLS)), minor=True)
ax.set_yticks(np.arange(-0.5, len(ROWS)), minor=True)
ax.grid(which="minor", color="white", lw=3)
ax.tick_params(which="minor", length=0)
ax.tick_params(length=0)
ax.axhline(2.5, color="#1f1f1d", lw=1.2)
plt.tight_layout()
plt.savefig("out/fig_matrix.png", bbox_inches="tight")
plt.close()
print("ok")
