"""Analiza statistică a tipurilor de echipă la nivel de subsistem."""

import glob
import json

import numpy as np
import pandas as pd
from fe import boot_cluster, fe_poisson
from scipy import stats

TYPES = ["responsabil unic", "nucleu mic", "echipă dispersată"]


def load():
    df = pd.concat(
        [pd.read_csv(f) for f in sorted(glob.glob("out/tt_*.csv")) if "edges" not in f], ignore_index=True
    )
    df["cluster"] = df["project"] + "/" + df["subsystem"]
    return df


def rates(d):
    g = d.groupby("type").agg(
        n=("cyc", "size"),
        churn=("churn", "sum"),
        cyc=("cyc", "sum"),
        cross=("cross", "sum"),
        new=("new", "sum"),
        newdep=("newdep", "sum"),
    )
    g["cyc_per10k"] = g.cyc / g.churn * 1e4
    g["cross_per10k"] = g.cross / g.churn * 1e4
    g["new_per10k"] = g.new / g.churn * 1e4
    g["newdep_per10k"] = g.newdep / g.churn * 1e4
    return g.reindex(TYPES)


def boot_ratio(d, a, b, col="cyc", B=2000, seed=1):
    """IC bootstrap pe clustere (subsisteme) pentru raportul ratelor b / a."""
    rng = np.random.default_rng(seed)
    cl = d.groupby(["cluster", "type"]).agg(c=(col, "sum"), e=("churn", "sum")).reset_index()
    bs = boot_cluster(cl, "c", "e", "type", [a, b], B, rng)
    ra, rb = np.array(bs[a]), np.array(bs[b])
    ok = ra > 0
    return np.percentile(rb[ok] / ra[ok], [2.5, 97.5])


def poisson_fe(d, y="cyc"):
    """Regresie Poisson cu efecte fixe pe subsistem, expunere = linii modificate, erori robuste pe clustere."""
    d = d.assign(
        nm=(d.type == "nucleu mic").astype(float),
        ed=(d.type == "echipă dispersată").astype(float),
        lf=np.log(d.files),
    )
    r = fe_poisson(d, y, ["nm", "ed", "lf"], "churn")
    res = {
        name: {"irr": r[k]["rr"], "lo": r[k]["lo"], "hi": r[k]["hi"], "p": r[k]["p"]}
        for k, name in [("nm", "nucleu mic"), ("ed", "echipă dispersată"), ("lf", "log_fisiere")]
    }
    res["_n"] = r["_n"]
    res["_clusters"] = r["_clusters"]
    return res


if __name__ == "__main__":
    df = load()
    out = {"n": len(df), "projects": sorted(df.project.unique()), "clusters": int(df.cluster.nunique())}
    print(df.groupby(["project", "type"]).size().unstack().fillna(0).astype(int))
    r = rates(df)
    print(r.round(2))
    out["rates"] = r.reset_index().to_dict("records")
    out["ci_dispersed_vs_owner"] = list(boot_ratio(df, "responsabil unic", "echipă dispersată"))
    out["ci_core_vs_owner"] = list(boot_ratio(df, "responsabil unic", "nucleu mic"))
    out["ci_cross_dispersed_vs_owner"] = list(
        boot_ratio(df, "responsabil unic", "echipă dispersată", col="cross")
    )
    print("IC raport dispersat/unic:", out["ci_dispersed_vs_owner"], " nucleu/unic:", out["ci_core_vs_owner"])
    per = {}
    for p, g in df.groupby("project"):
        rr = rates(g)
        out.setdefault("per_project_newdep", {})[p] = {
            t: (float(rr.loc[t, "newdep_per10k"]) if t in rr.index and rr.loc[t, "churn"] > 0 else None)
            for t in TYPES
        }
        per[p] = {
            t: (float(rr.loc[t, "cyc_per10k"]) if t in rr.index and rr.loc[t, "churn"] > 0 else None)
            for t in TYPES
        }
    out["per_project"] = per
    print(pd.DataFrame(per).T.round(2))
    higher = sum(
        1
        for v in per.values()
        if v["echipă dispersată"] is not None
        and v["responsabil unic"] is not None
        and v["echipă dispersată"] > v["responsabil unic"]
    )
    valid = sum(
        1 for v in per.values() if v["echipă dispersată"] is not None and v["responsabil unic"] is not None
    )
    out["sign_test"] = {
        "higher": higher,
        "valid": valid,
        "p": float(stats.binomtest(higher, valid, 0.5).pvalue) if valid else None,
    }
    print("proiecte cu rata mai mare la echipa dispersată:", higher, "/", valid, out["sign_test"])
    out["poisson_cyc"] = poisson_fe(df, "cyc")
    print("Poisson cicluri:", json.dumps(out["poisson_cyc"], ensure_ascii=False))
    out["poisson_newdep"] = poisson_fe(df, "newdep")
    print("Poisson dependențe noi între subsisteme:", json.dumps(out["poisson_newdep"], ensure_ascii=False))
    out["ci_newdep_dispersed_vs_owner"] = list(
        boot_ratio(df, "responsabil unic", "echipă dispersată", col="newdep")
    )
    out["ci_newdep_core_vs_owner"] = list(boot_ratio(df, "responsabil unic", "nucleu mic", col="newdep"))
    out["poisson_cross"] = poisson_fe(df, "cross")
    print("Poisson între subsisteme:", json.dumps(out["poisson_cross"], ensure_ascii=False))
    # robustețe: alte praguri pentru tipuri și excluderea pe rând a fiecărui proiect
    rob = []
    for t1, t3 in [(0.5, 0.7), (0.6, 0.8), (0.7, 0.9)]:
        d2 = df.copy()
        d2["type"] = np.where(
            d2.top1 >= t1, "responsabil unic", np.where(d2.top3 >= t3, "nucleu mic", "echipă dispersată")
        )
        r2 = poisson_fe(d2, "cyc")["echipă dispersată"]
        r3 = poisson_fe(d2, "cross")["echipă dispersată"]
        r4 = poisson_fe(d2, "newdep")
        rob.append(
            {
                "variant": f"praguri {t1}/{t3}",
                "irr_cyc": r2["irr"],
                "p_cyc": r2["p"],
                "irr_cross": r3["irr"],
                "p_cross": r3["p"],
                "irr_newdep_disp": r4["echipă dispersată"]["irr"],
                "p_newdep_disp": r4["echipă dispersată"]["p"],
                "irr_newdep_core": r4["nucleu mic"]["irr"],
                "p_newdep_core": r4["nucleu mic"]["p"],
            }
        )
    for p in sorted(df.project.unique()):
        d2 = df[df.project != p]
        r2 = poisson_fe(d2, "cyc")["echipă dispersată"]
        r3 = poisson_fe(d2, "cross")["echipă dispersată"]
        r4 = poisson_fe(d2, "newdep")
        rob.append(
            {
                "variant": f"fără {p}",
                "irr_cyc": r2["irr"],
                "p_cyc": r2["p"],
                "irr_cross": r3["irr"],
                "p_cross": r3["p"],
                "irr_newdep_disp": r4["echipă dispersată"]["irr"],
                "p_newdep_disp": r4["echipă dispersată"]["p"],
                "irr_newdep_core": r4["nucleu mic"]["irr"],
                "p_newdep_core": r4["nucleu mic"]["p"],
            }
        )
    out["robust"] = rob
    print(pd.DataFrame(rob).round(3).to_string())
    # periferia vs nucleu
    import os

    ed = pd.concat(
        [
            pd.read_csv(f)
            for f in glob.glob("out/ttedges_*.csv")
            if os.path.getsize(f) > 1 and pd.read_csv(f).shape[0]
        ],
        ignore_index=True,
    )
    pp = {}
    for p, g in ed.groupby("project"):
        cw = float(open(f"out/ttcore_{p}.txt").read())
        pp[p] = {"work": 1 - cw, "cyclic": float(g[~g.is_core].weight.sum() / g.weight.sum())}
    out["periphery"] = pp
    print(pd.DataFrame(pp).T.round(3))
    json.dump(out, open("out/tt_results.json", "w"), indent=1, ensure_ascii=False, default=float)
