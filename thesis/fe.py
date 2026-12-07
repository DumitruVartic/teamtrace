"""Regresie Poisson cu efecte fixe pe modul (cluster), expunere ca offset și erori robuste grupate pe modul.

Efectele fixe pe modul nu se mai pun ca mii de coloane-dummy: se elimină analitic (profilare). Pentru coeficienții
β, estimatorul este identic cu cel cu dummy-uri (Poisson cu efecte fixe nu are problema parametrilor incidentali),
iar eroarea robustă grupată pe modul este aceeași. La 104 proiecte (~2 000 de module) un model durează sub o secundă,
în loc de zeci de secunde. `fe_poisson_dense` păstrează varianta veche, folosită la validare (validare_fe.py).
"""

import numpy as np
import pandas as pd
from scipy import stats


def _prep(d, y, xcols, expo, cluster="cluster", year=None):
    d = d.dropna(subset=[y, expo, *xcols])
    d = d[d[expo] > 0]
    d = d[d.groupby(cluster)[y].transform("sum") > 0].reset_index(drop=True)
    X = d[list(xcols)].astype(float)
    if year is not None:
        X = pd.concat([X, pd.get_dummies(d[year], drop_first=True, dtype=float)], axis=1)
    return d, X.values, d[y].values.astype(float), np.log(d[expo].values.astype(float)), d[cluster].values


def fe_poisson(d, y, xcols, expo, cluster="cluster", year=None, tol=1e-10, maxit=200):
    """Returnează {nume: {rr, lo, hi, p}} pentru fiecare coloană din xcols, plus _n și _clusters."""
    d, X, yv, off, cl = _prep(d, y, xcols, expo, cluster, year)
    codes, uniq = pd.factorize(cl)
    G, k = len(uniq), X.shape[1]
    ysum = np.bincount(codes, yv, G)
    b = np.zeros(k)

    def profile(b):
        eta = X @ b + off
        m = eta.max()
        e = np.exp(eta - m)
        esum = np.bincount(codes, e, G)
        alpha = np.log(ysum) - np.log(esum) - m  # efectul fix al fiecărui modul, la β dat
        mu = np.exp(eta + alpha[codes])
        return mu

    for _ in range(maxit):
        mu = profile(b)
        r = yv - mu
        g = X.T @ r  # scorul pentru β (scorurile modulelor sunt 0)
        musum = np.bincount(codes, mu, G)
        Xbar = np.vstack([np.bincount(codes, mu * X[:, j], G) for j in range(k)]).T / musum[:, None]
        Xc = X - Xbar[codes]  # X centrat în interiorul modulului, ponderat cu μ
        H = (Xc.T * mu) @ Xc
        step = np.linalg.solve(H + 1e-12 * np.eye(k), g)
        b = b + step
        if np.abs(step).max() < tol:
            break
    mu = profile(b)
    musum = np.bincount(codes, mu, G)
    Xbar = np.vstack([np.bincount(codes, mu * X[:, j], G) for j in range(k)]).T / musum[:, None]
    Xc = X - Xbar[codes]
    Hinv = np.linalg.inv((Xc.T * mu) @ Xc)
    S = np.zeros((G, k))
    np.add.at(S, codes, X * (yv - mu)[:, None])
    cov = Hinv @ (S.T @ S) @ Hinv * G / (G - 1)
    se = np.sqrt(np.diag(cov))
    res = {}
    for i, name in enumerate(xcols):
        res[name] = {
            "rr": float(np.exp(b[i])),
            "lo": float(np.exp(b[i] - 1.96 * se[i])),
            "hi": float(np.exp(b[i] + 1.96 * se[i])),
            "p": float(2 * stats.norm.sf(abs(b[i] / se[i]))),
        }
    res["_n"] = int(len(d))
    res["_clusters"] = int(G)
    return res


def fe_poisson_dense(d, y, xcols, expo, cluster="cluster", year=None):
    """Varianta veche, cu dummy-uri pentru fiecare modul (aceeași ca în scripturile Ev2). Doar pentru validare."""
    d, X, yv, off, cl = _prep(d, y, xcols, expo, cluster, year)
    k = len(xcols)
    Xv = np.hstack([X[:, :k], pd.get_dummies(pd.Series(cl), dtype=float).values, X[:, k:]])
    b = np.zeros(Xv.shape[1])
    for _ in range(200):
        mu = np.exp(np.clip(Xv @ b + off, -30, 30))
        z = Xv @ b + (yv - mu) / mu
        nb = np.linalg.lstsq((Xv.T * mu) @ Xv + 1e-8 * np.eye(len(b)), (Xv.T * mu) @ z, rcond=None)[0]
        if np.abs(nb - b).max() < 1e-8:
            b = nb
            break
        b = nb
    mu = np.exp(Xv @ b + off)
    br = np.linalg.pinv((Xv.T * mu) @ Xv)
    M = np.zeros_like(br)
    for _, ix in pd.Series(cl).groupby(cl).groups.items():
        s = Xv[ix].T @ (yv[ix] - mu[ix])
        M += np.outer(s, s)
    G = len(set(cl))
    se = np.sqrt(np.diag(br @ M @ br * G / (G - 1)))
    return {
        n: {
            "rr": float(np.exp(b[i])),
            "lo": float(np.exp(b[i] - 1.96 * se[i])),
            "hi": float(np.exp(b[i] + 1.96 * se[i])),
            "p": float(2 * stats.norm.sf(abs(b[i] / se[i]))),
        }
        for i, n in enumerate(xcols)
    }


def boot_cluster(cl, val, expo, group, groups, B, rng, scale=1.0):
    """Bootstrap pe module (clustere) pentru ratele sum(val)/sum(expo) pe grupe. Folosește aceleași extrageri ca
    bucla veche `pd.concat([idx[k] for k in rng.choice(ids, len(ids))])`, dar vectorizat.
    `cl` are coloanele: cluster, group, val, expo (deja agregate pe cluster × grupă). Returnează {grupă: listă de rate}."""
    ids = cl.cluster.unique()
    pos = {k: i for i, k in enumerate(ids)}
    G = len(ids)
    V = np.zeros((G, len(groups)))
    E = np.zeros((G, len(groups)))
    gi = {g: j for j, g in enumerate(groups)}
    for c, g, v, e in zip(cl.cluster, cl[group], cl[val], cl[expo]):
        if g in gi:
            V[pos[c], gi[g]] += v
            E[pos[c], gi[g]] += e
    out = {g: [] for g in groups}
    for _ in range(B):
        cnt = np.bincount(rng.choice(G, G), minlength=G)
        v, e = cnt @ V, cnt @ E
        for g, j in gi.items():
            out[g].append(v[j] / e[j] * scale if e[j] > 0 else np.nan)
    return out
