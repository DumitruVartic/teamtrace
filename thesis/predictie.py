"""Predicția defectelor din structura echipei și „motivul” probabil (tiparul de organizare).

Intrare (în out/, produse de ruleaza_tot.py): tt_<p>.csv, szz_<p>.csv, szzadd_<p>.csv.
Unitatea: un modul (subsistem) într-un semestru. Ținta: semestrul are ULTERIOR „multe defecte” =
rata bug-urilor reparate ulterior în codul scris atunci (la 10 000 de linii adăugate) e în primele 25% din proiect
și semestru, cu cel puțin 2 bug-uri. Se păstrează doar semestrele cu cel puțin 2 ani de urmărire (codul recent
nu a avut timp să-și arate defectele).

Model: regresie logistică pe caracteristicile organizării (cota persoanei principale, primele trei, numărul de
persoane, tipul echipei, cota din semestrul anterior) plus volumul muncii. Validare: modelul învață pe o parte a
proiectelor și estimează pe celelalte (GroupKFold pe proiecte; cu ≤ 20 de proiecte: câte unul lăsat deoparte).

Ieșiri: out/predictie.json (metrici, grupe de risc, tipare, tipuri de defecte), out/model_risc.json (tabelul de
risc pe tipar, folosit de raportul instrumentului), out/predictie_panel.csv, figurile fig_predictie_*.png.
"""

import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
NOISE = re.compile(
    r"(pre-commit|\bruff\b|pylint|mypy|\b[DEWF]\d{3}\b|codespell|\bwarnings?\b|deprecat|pytest|\bci\b|"
    r"py2|py3|python ?[23]\b|unused|\bimports?\b|undefined variable|broken links?)",
    re.I,
)
SEC = re.compile(
    r"(?i)\bcve-|security|\bxss\b|csrf|sql injection|vulnerab|denial.of.service|information leak|\bredos\b"
)
CRASH = re.compile(r"(?i)crash|exception|error|traceback|segfault|raise")


def tipar(top1, top3, devs):
    """Tiparul de organizare al unui modul într-un semestru (motivul indicat de instrument)."""
    if top1 >= 0.75:
        return "responsabil clar"
    if top1 >= 0.60:
        return "responsabil, dar munca se suprapune"
    if top3 >= 0.80:
        return "2–3 oameni fără lider"
    if top1 < 0.30 and 6 <= devs <= 20:
        return "suprapunere fără coordonare"
    if top1 < 0.30:
        return "muncă împrăștiată"
    return "muncă împărțită între mulți"


ORDER = [
    "responsabil clar",
    "responsabil, dar munca se suprapune",
    "2–3 oameni fără lider",
    "muncă împărțită între mulți",
    "muncă împrăștiată",
    "suprapunere fără coordonare",
]


def load():
    P = sorted(
        os.path.basename(f)[4:-4]
        for f in glob.glob(f"{OUT}/szz_*.csv")
        if "add" not in f and "contrib" not in f
    )
    P = [p for p in P if os.path.exists(f"{OUT}/tt_{p}.csv") and os.path.exists(f"{OUT}/szzadd_{p}.csv")]
    tt = pd.concat([pd.read_csv(f"{OUT}/tt_{p}.csv") for p in P], ignore_index=True)
    sz = pd.concat(
        [pd.read_csv(f"{OUT}/szz_{p}.csv") for p in P if os.path.getsize(f"{OUT}/szz_{p}.csv") > 5],
        ignore_index=True,
    )
    ad = pd.concat(
        [pd.read_csv(f"{OUT}/szzadd_{p}.csv") for p in P if os.path.getsize(f"{OUT}/szzadd_{p}.csv") > 5],
        ignore_index=True,
    )
    sz = sz[~sz.fix_subject.fillna("").str.contains(NOISE)]
    return P, tt, sz, ad


def main():
    P, tt, sz, ad = load()
    k = ["project", "subsystem", "w"]
    fx = (
        sz.groupby(["project", "subsystem", "origin_w"])
        .fix.nunique()
        .rename("bugs")
        .reset_index()
        .rename(columns={"origin_w": "w"})
    )
    d = tt.merge(ad, on=k, how="inner").merge(fx, on=k, how="left").fillna({"bugs": 0})
    d = d[d.added > 0].copy()
    last = d.groupby("project").w.transform("max")
    d = d[d.w <= last - 4].copy()  # cel puțin 2 ani de urmărire
    d["rate"] = d.bugs / d.added * 1e4
    d["thr"] = d.groupby(["project", "w"]).rate.transform(lambda s: s.quantile(0.75))
    d["y"] = ((d.rate > d.thr) & (d.bugs >= 2)).astype(int)
    d = d.sort_values(k)
    d["top1_prev"] = d.groupby(["project", "subsystem"]).top1.shift(1).fillna(d.top1)
    d["disp"] = (d.type == "echipă dispersată").astype(int)
    d["core"] = (d.type == "nucleu mic").astype(int)
    d["ldevs"] = np.log1p(d.devs)
    d["lch"] = np.log1p(d.churn)
    d["tipar"] = [tipar(a, b, c) for a, b, c in zip(d.top1, d.top3, d.devs)]
    X = ["top1", "top3", "disp", "core", "top1_prev", "ldevs", "lch"]
    Xteam = ["top1", "top3", "disp", "core", "top1_prev", "ldevs"]
    groups = d.project.values
    nfold = min(10, d.project.nunique())

    def cv(cols):
        p = np.zeros(len(d))
        for tr, te in GroupKFold(n_splits=nfold).split(d, d.y, groups):
            m = LogisticRegression(max_iter=2000).fit(d.iloc[tr][cols], d.iloc[tr].y)
            p[te] = m.predict_proba(d.iloc[te][cols])[:, 1]
        return p

    d["p"] = cv(X)
    p_team = cv(Xteam)
    d["grupa"] = pd.qcut(d.p.rank(method="first"), 10, labels=False) + 1
    dec = d.groupby("grupa").y.mean().round(3).tolist()
    top = d.p >= d.p.quantile(0.9)
    res = {
        "proiecte": len(P),
        "module_semestre": len(d),
        "rata_de_baza": round(d.y.mean(), 3),
        "auc": round(roc_auc_score(d.y, d.p), 3),
        "auc_doar_echipa": round(roc_auc_score(d.y, p_team), 3),
        "precizie_top10": round(d.y[top].mean(), 3),
        "recall_top10": round(d.y[top].sum() / d.y.sum(), 3),
        "precizie_top10_doar_echipa": round(d.y[p_team >= np.quantile(p_team, 0.9)].mean(), 3),
        "pe_grupe_de_risc": dec,
        "validare": f"GroupKFold pe proiecte, {nfold} pliuri",
    }
    full = LogisticRegression(max_iter=2000).fit(d[X], d.y)
    res["coeficienti"] = dict(zip(X, np.round(full.coef_[0], 3).tolist()))
    # tiparele: șansa de multe defecte, partea din cod și din bug-uri, fracția atribuibilă față de „responsabil clar”
    g = (
        d.groupby("tipar")
        .agg(n=("y", "size"), sansa=("y", "mean"), bugs=("bugs", "sum"), added=("added", "sum"))
        .reindex(ORDER)
        .dropna()
    )
    g["rata"] = g.bugs / g.added * 1e4
    g["parte_cod"] = g.added / g.added.sum()
    g["parte_buguri"] = g.bugs / g.bugs.sum()
    ref = g.loc["responsabil clar", "rata"]
    g["fractie_atribuibila"] = (1 - ref / g.rata).clip(lower=0)
    res["tipare"] = g.round(3).reset_index().to_dict("records")
    disp = d.type != "responsabil unic"
    res["neresponsabil_parte_cod"] = round(d.added[disp].sum() / d.added.sum(), 3)
    res["neresponsabil_parte_buguri"] = round(d.bugs[disp].sum() / d.bugs.sum(), 3)
    # tipul defectului după mesajul reparației, rată pe tip de echipă (la 10 000 de linii)
    sz2 = sz.drop_duplicates(["project", "fix", "subsystem", "origin_w"]).merge(
        tt[k + ["type"]].rename(columns={"w": "origin_w"}), on=["project", "subsystem", "origin_w"]
    )
    addt = ad.merge(tt[k + ["type"]], on=k).groupby("type").added.sum()
    kinds = {}
    for name, rx in (("cădere", CRASH), ("securitate", SEC)):
        c = sz2[sz2.fix_subject.fillna("").str.contains(rx)].groupby("type").fix.nunique()
        r = c / addt * 1e4
        kinds[name] = {
            "numar": c.astype(int).to_dict(),
            "raport_dispersata_vs_responsabil": round(
                float(r.get("echipă dispersată", np.nan) / r.get("responsabil unic", np.nan)), 2
            ),
        }
    res["tipuri_defecte"] = kinds
    json.dump(res, open(f"{OUT}/predictie.json", "w"), ensure_ascii=False, indent=1)
    json.dump(
        {
            "descriere": "șansa ca un modul–semestru să aibă ulterior multe defecte, pe tipar de organizare",
            "proiecte": len(P),
            "module_semestre": len(d),
            "tipare": {
                t: {
                    "sansa": round(float(r.sansa), 3),
                    "fractie_atribuibila": round(float(r.fractie_atribuibila), 3),
                }
                for t, r in g.iterrows()
            },
        },
        open(f"{OUT}/model_risc.json", "w"),
        ensure_ascii=False,
        indent=1,
    )
    d.drop(columns=["newdep_list"], errors="ignore").to_csv(f"{OUT}/predictie_panel.csv", index=False)
    figures(res, g)
    print(json.dumps({k: v for k, v in res.items() if k not in ("tipare",)}, ensure_ascii=False, indent=1))
    print(g.round(3))


def figures(res, g):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    v = [x * 100 for x in res["pe_grupe_de_risc"]]
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
    cols = ["#2a78d6"] * 2 + ["#9aa6b4"] * 6 + ["#eb6834"] * 2
    ax.axhline(res["rata_de_baza"] * 100, color="#14213D", lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.bar(range(1, 11), v, color=cols, width=0.72, zorder=2)
    for i, x in enumerate(v):
        ax.text(
            i + 1,
            x + 0.8,
            f"{x:.0f}%",
            ha="center",
            fontsize=9.5,
            bbox=dict(fc="white", ec="none", pad=0.5),
            zorder=3,
        )
    ax.text(0.6, res["rata_de_baza"] * 100 + 1.2, f"media: {res['rata_de_baza'] * 100:.0f}%", fontsize=9.5)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("grupa de risc estimată de model (1 = cel mai mic, 10 = cel mai mare)")
    ax.set_ylabel("module–semestre cu\nmulte defecte ulterior")
    ax.set_ylim(0, max(v) * 1.2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig_predictie_grupe.png")
    plt.close()
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=200)
    y = range(len(g))[::-1]
    ax.barh(
        list(y),
        g.sansa * 100,
        color=["#2a78d6", "#8fa6c4", "#eda100", "#eb6834", "#d1572a", "#b5441a"][: len(g)],
        height=0.62,
    )
    for yy, x in zip(y, g.sansa * 100):
        ax.text(x + 0.5, yy, f"{x / 100:.2f}".replace(".", ","), va="center", fontsize=10, fontweight="bold")
    ax.set_yticks(list(y))
    ax.set_yticklabels(g.index)
    ax.set_xlabel("șansa de multe defecte ulterior")
    ax.set_xlim(0, g.sansa.max() * 130)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig_predictie_tipare.png")
    plt.close()


if __name__ == "__main__":
    main()
