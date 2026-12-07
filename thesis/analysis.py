"""Analiza statistică a studiului pilot: indicatorii de colaborare din fereastra w și variația arhitecturii în w+1."""

import glob
import json

import numpy as np
import pandas as pd
from scipy import stats

MIN_DEVS = 5


def load():
    df = pd.concat(
        [pd.read_csv(f) for f in sorted(glob.glob("out/panel_*.csv")) if "panel_all" not in f],
        ignore_index=True,
    )
    tc = pd.read_csv("out/team_check.csv")
    spec = tc[(tc.weighting == "specialization") & (tc.months == 6)][["project", "w", "q", "z"]]
    spec = spec.rename(columns={"q": "spec", "z": "spec_z"})
    df = df.merge(spec, on=["project", "w"], how="left")
    df["nonalign"] = 1 - df["al"]
    df["nonspec"] = 1 - df["spec"]
    df = df.sort_values(["project", "w"]).reset_index(drop=True)
    for y in ["density", "deps_per_file", "cyc", "q_arch", "cross_dep_share", "cmc", "inst"]:
        df["d_" + y] = df.groupby("project")[y].diff()
    # variabila rezultat a ferestrei următoare
    for y in ["d_density", "d_deps_per_file", "d_cyc", "d_q_arch", "d_cross_dep_share", "cmc"]:
        df["next_" + y] = df.groupby("project")[y].shift(-1)
    df["next_devs"] = df.groupby("project")["devs"].shift(-1)
    for x in ["neff", "oc", "do", "nonalign", "nonspec", "turnover"]:
        df["next_" + x] = df.groupby("project")[x].shift(-1)
    df["log_files"] = np.log(df["files"])
    df["log_devs"] = np.log(df["devs"].clip(lower=1))
    return df


def within(s, g):
    return s - s.groupby(g).transform("mean")


def fe_ols(d, y, x, extra=("log_files", "log_devs"), interaction=None):
    """MCO cu efecte fixe pe proiect și erori standard robuste (HC1)."""
    cols = [x, *extra]
    X = d[cols].copy()
    if interaction:
        X["inter"] = (d[x] - d[x].mean()) * (d[interaction] - d[interaction].mean())
    X = pd.concat([X, pd.get_dummies(d["project"], drop_first=True, dtype=float)], axis=1)
    X.insert(0, "const", 1.0)
    Xv, yv = X.values.astype(float), d[y].values.astype(float)
    n, k = Xv.shape
    beta, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
    resid = yv - Xv @ beta
    XtX_inv = np.linalg.pinv(Xv.T @ Xv)
    meat = Xv.T @ (Xv * (resid**2)[:, None])
    cov = XtX_inv @ meat @ XtX_inv * n / (n - k)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), n - k)
    names = list(X.columns)
    i = names.index(x)
    out = {"b": beta[i], "se": se[i], "p": p[i], "n": n, "b_std": beta[i] * d[x].std() / d[y].std()}
    if interaction:
        j = names.index("inter")
        out.update(b_inter=beta[j], p_inter=p[j])
    return out


def bh(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    prev = 1.0
    for rank, idx in reversed(list(enumerate(order, 1))):
        prev = min(prev, p[idx] * m / rank)
        adj[idx] = prev
    return adj


HYP = [
    ("IP1", "neff", "next_d_density", "+", "nr. efectiv de contribuitori → Δ densitate"),
    ("IP1b", "neff", "next_d_deps_per_file", "+", "nr. efectiv de contribuitori → Δ dependențe/fișier"),
    ("IP2", "oc", "next_d_cyc", "+", "volatilitatea proprietății → Δ module în cicluri"),
    ("IP3", "do", "next_cmc", "+", "suprapunerea zonelor → modificări între subsisteme"),
    ("IP4", "nonalign", "next_d_q_arch", "−", "nealinierea echipă–subsistem → Δ modularitate"),
    ("IP4b", "nonspec", "next_d_q_arch", "−", "lipsa specializării → Δ modularitate"),
]


def run():
    df = load()
    d0 = df[(df.devs >= MIN_DEVS) & (df.next_devs >= MIN_DEVS)]
    res = []
    for code, x, y, sign, label in HYP:
        d = d0.dropna(subset=[x, y, "log_files", "log_devs"])
        rho, p_rho = stats.spearmanr(within(d[x], d["project"]), within(d[y], d["project"]))
        per = {pr: stats.spearmanr(g[x], g[y])[0] for pr, g in d.groupby("project")}
        fe = fe_ols(d, y, x)
        h5 = fe_ols(d, y, x, interaction="log_files")
        # direcția inversă: variația arhitecturii în w → indicatorul de colaborare în w+1
        yr = y.replace("next_", "")
        dr = d0.dropna(subset=[yr, "next_" + x])
        rho_rev, p_rev = stats.spearmanr(
            within(dr[yr], dr["project"]), within(dr["next_" + x], dr["project"])
        )
        res.append(
            {
                "code": code,
                "label": label,
                "expected": sign,
                "n": len(d),
                "rho": rho,
                "p_rho": p_rho,
                "rho_per_project": per,
                "b": fe["b"],
                "b_std": fe["b_std"],
                "p_fe": fe["p"],
                "b_inter": h5["b_inter"],
                "p_inter": h5["p_inter"],
                "rho_reverse": rho_rev,
                "p_reverse": p_rev,
            }
        )
    main = [r for r in res]
    adj = bh([r["p_fe"] for r in main])
    adj_rho = bh([r["p_rho"] for r in main])
    for r, a, ar in zip(main, adj, adj_rho):
        r["p_fe_bh"], r["p_rho_bh"] = a, ar
    # analiza de robustețe: fără ferestrele cu foarte puțini dezvoltatori și fără primul an
    rob = []
    for code, x, y, sign, label in HYP:
        for name, sub in [
            ("devs>=10", d0[d0.devs >= 10]),
            ("din 2014", d0[d0.w >= 2014 * 2]),
            ("fără scikit-learn", d0[d0.project != "scikit-learn"]),
            ("fără django", d0[d0.project != "django"]),
        ]:
            s = sub.dropna(subset=[x, y])
            r, p = stats.spearmanr(within(s[x], s["project"]), within(s[y], s["project"]))
            rob.append({"code": code, "variant": name, "n": len(s), "rho": r, "p": p})
    return df, d0, res, rob


if __name__ == "__main__":
    df, d0, res, rob = run()
    df.to_csv("out/panel_all.csv", index=False)
    pd.set_option("display.width", 250)
    t = pd.DataFrame(res).drop(columns=["rho_per_project"])
    print(t.round(3).to_string())
    print(
        pd.DataFrame(
            [
                {**{"code": r["code"]}, **{k: round(v, 2) for k, v in r["rho_per_project"].items()}}
                for r in res
            ]
        ).to_string()
    )
    print(pd.DataFrame(rob).pivot(index="code", columns="variant", values="rho").round(2))
    print("n windows analysed:", len(d0))
    json.dump(
        {"results": res, "robust": rob, "n": len(d0)}, open("out/results.json", "w"), indent=1, default=float
    )
