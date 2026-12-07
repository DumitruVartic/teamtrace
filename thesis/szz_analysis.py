"""Analiza defectelor: codul scris în semestre fără responsabil unic ajunge mai des să fie reparat ulterior?

Unitatea: contribuția unui commit la un subsistem (commit × subsistem, cu linii adăugate în cod sursă).
Rezultat: contribuția a fost ulterior identificată ca origine a unui defect (liniile ei au fost modificate de un
commit de reparație). Variabile: tipul echipei din subsistem în acel semestru, rolul autorului (responsabilul
subsistemului sau altcineva), dimensiunea contribuției; efecte fixe pe subsistem și pe an (codul recent a avut
mai puțin timp să-și „arate” defectele).
"""

import glob
import json
import sys

import numpy as np
import pandas as pd
from gitdata import BOT, Identities, window_of
from scipy import stats
from szz import read_log_subjects
from team_types import ALL

TYPES = ["responsabil unic", "nucleu mic", "echipă dispersată"]


def contributions(name):
    p = ALL[name]
    cs = read_log_subjects(p.repo)
    ids = Identities()
    kept = [c for c in cs if not (BOT.search(c["name"]) or BOT.search(c["email"]))]
    for c in kept:
        ids.add(c["name"], c["email"])
    rows = []
    for c in kept:
        if len(c["files"]) > 100:
            continue
        w = window_of(c["ts"])
        if w < 2012 * 2:
            continue
        per = {}
        for f, a, d in c["files"]:
            if p.is_source(f) and a > 0:
                s = p.subsystem(f)
                per[s] = per.get(s, 0) + a
        for s, a in per.items():
            rows.append(
                {
                    "project": name,
                    "hash": c["hash"][:10],
                    "w": w,
                    "subsystem": s,
                    "added": a,
                    "dev": ids.id_of(c["name"], c["email"]),
                    "subject": c["subject"][:120],
                }
            )
    return pd.DataFrame(rows)


def logit_fe(d, y, xs, fe):
    X = pd.concat(
        [d[xs].astype(float)]
        + [pd.get_dummies(d[f], prefix=f, drop_first=(i > 0), dtype=float) for i, f in enumerate(fe)],
        axis=1,
    )
    Xv, yv = X.values, d[y].values.astype(float)
    b = np.zeros(Xv.shape[1])
    for _ in range(60):
        eta = np.clip(Xv @ b, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        W = np.maximum(mu * (1 - mu), 1e-9)
        z = eta + (yv - mu) / W
        nb = np.linalg.lstsq((Xv.T * W) @ Xv + 1e-6 * np.eye(len(b)), (Xv.T * W) @ z, rcond=None)[0]
        if np.max(np.abs(nb - b)) < 1e-7:
            b = nb
            break
        b = nb
    mu = 1 / (1 + np.exp(-(Xv @ b)))
    bread = np.linalg.pinv((Xv.T * (mu * (1 - mu))) @ Xv)
    meat = np.zeros_like(bread)
    for _, idx in d.reset_index(drop=True).groupby("cluster").groups.items():
        sc = Xv[idx].T @ (yv[idx] - mu[idx])
        meat += np.outer(sc, sc)
    G = d.cluster.nunique()
    se = np.sqrt(np.diag(bread @ meat @ bread * G / (G - 1)))
    return {
        x: {
            "or": float(np.exp(b[i])),
            "lo": float(np.exp(b[i] - 1.96 * se[i])),
            "hi": float(np.exp(b[i] + 1.96 * se[i])),
            "p": float(2 * stats.norm.sf(abs(b[i] / se[i]))),
        }
        for i, x in enumerate(xs)
    }


if __name__ == "__main__":
    names = sorted({f.split("szz_")[1][:-4] for f in glob.glob("out/szz_*.csv")} - {"contrib"})
    allc = []
    for n in names:
        c = contributions(n)
        szz = pd.read_csv(f"out/szz_{n}.csv")
        bug = szz.groupby(["origin", "subsystem"]).lines.sum().rename("buggy_lines").reset_index()
        c = c.merge(bug, left_on=["hash", "subsystem"], right_on=["origin", "subsystem"], how="left").drop(
            columns="origin"
        )
        c["buggy_lines"] = c.buggy_lines.fillna(0)
        c["buggy"] = (c.buggy_lines > 0).astype(int)
        tt = pd.read_csv(f"out/tt_{n}.csv")[["subsystem", "w", "type", "top_dev", "devs", "top1"]]
        c = c.merge(tt, on=["subsystem", "w"], how="inner")
        c["by_owner"] = (c.dev == c.top_dev).astype(int)
        allc.append(c)
        print(
            n,
            len(c),
            "contribuții;",
            round(c.buggy.mean(), 3),
            "ulterior reparate",
            file=sys.stderr,
            flush=True,
        )
    d = pd.concat(allc, ignore_index=True)
    d["cluster"] = d.project + "/" + d.subsystem
    d["year"] = d.w // 2
    d["log_added"] = np.log(d.added)
    d["nucleu mic"] = (d.type == "nucleu mic").astype(int)
    d["echipă dispersată"] = (d.type == "echipă dispersată").astype(int)
    d["fără responsabil"] = (d.type != "responsabil unic").astype(int)
    d.to_csv("out/szz_contrib.csv", index=False)
    out = {"n": len(d), "buggy_rate": float(d.buggy.mean())}
    desc = (
        d.groupby("type")
        .agg(n=("buggy", "size"), rate=("buggy", "mean"), added=("added", "sum"), bl=("buggy_lines", "sum"))
        .reindex(TYPES)
    )
    desc["lines_per_1000"] = desc.bl / desc.added * 1000
    print(desc.round(4))
    out["by_type"] = desc.reset_index().to_dict("records")
    role = d.groupby(["type", "by_owner"]).buggy.agg(["size", "mean"]).round(4)
    print(role)
    out["by_role"] = d.groupby("by_owner").buggy.mean().to_dict()
    m1 = logit_fe(d, "buggy", ["nucleu mic", "echipă dispersată", "log_added"], ["cluster", "year"])
    m2 = logit_fe(d, "buggy", ["fără responsabil", "log_added"], ["cluster", "year"])
    m3 = logit_fe(d, "buggy", ["by_owner", "fără responsabil", "log_added"], ["cluster", "year"])
    for k, m in [("tipuri", m1), ("două grupuri", m2), ("cu rolul autorului", m3)]:
        print(
            k,
            json.dumps({a: {x: round(y, 3) for x, y in v.items()} for a, v in m.items()}, ensure_ascii=False),
        )
    out.update(m_types=m1, m_two=m2, m_role=m3)
    per = {}
    for n, g in d.groupby("project"):
        r = g.groupby(d["fără responsabil"]).buggy.mean()
        per[n] = {"cu_responsabil": float(r.get(0, np.nan)), "fara": float(r.get(1, np.nan))}
    print(pd.DataFrame(per).T.round(3))
    out["per_project"] = per
    json.dump(out, open("out/szz_results.json", "w"), indent=1, ensure_ascii=False, default=float)
