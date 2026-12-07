"""Verificarea constructului „echipă”: sunt grupurile de colaborare detectate diferite de întâmplare?

Comparăm modularitatea comunităților de dezvoltatori cu un model nul (legăturile dezvoltator–fișier amestecate
aleatoriu, cu păstrarea gradelor), pentru mai multe variante de construire a grafului și lungimi ale ferestrei.
"""

import random
import sys
from collections import defaultdict
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from gitdata import PROJECTS, clean_commits, read_log, window_of

SEED = 11


def project_graph(B, weighting):
    """B: dev -> {file: churn}. Variante de pondere pentru proiecția dezvoltator–dezvoltator."""
    F = defaultdict(dict)
    for d, row in B.items():
        for f, n in row.items():
            F[f][d] = n
    G = nx.Graph()
    G.add_nodes_from(B)
    for f, col in F.items():
        k = len(col)
        if k < 2:
            continue
        for (d, a), (e, b) in combinations(col.items(), 2):
            if weighting == "min_churn":
                w = min(a, b)
            elif weighting == "shared_files":
                w = 1.0
            else:  # "newman": fișierele cu mulți autori contează mai puțin
                w = 1.0 / (k - 1)
            G.add_edge(d, e, weight=G[d][e]["weight"] + w if G.has_edge(d, e) else w)
    return G


def louvain_q(G, seed):
    if G.number_of_edges() == 0:
        return float("nan")
    com = nx.community.louvain_communities(G, weight="weight", seed=seed)
    return nx.community.modularity(G, com, weight="weight")


def z_score(A, weighting, runs=20):
    q = louvain_q(project_graph(A, weighting), SEED)
    rng = random.Random(SEED)
    edges = [(d, f, n) for d, row in A.items() for f, n in row.items()]
    files = [f for _, f, _ in edges]
    qs = []
    for r in range(runs):
        rng.shuffle(files)
        B = defaultdict(lambda: defaultdict(int))
        for (d, _, n), f in zip(edges, files):
            B[d][f] += n
        qs.append(louvain_q(project_graph(B, weighting), SEED + r))
    qs = [x for x in qs if x == x]
    sd = np.std(qs)
    return q, float(np.mean(qs)), (q - np.mean(qs)) / sd if sd > 0 else float("nan")


def specialization(A, project, runs=50):
    """Specializarea: ce parte din munca unui dezvoltator cade în subsistemul lui principal,
    comparată cu aceeași măsură după amestecarea aleatorie a fișierelor (păstrând volumele)."""

    def spec(B):
        vals, wts = [], []
        for d, row in B.items():
            tot = sum(row.values())
            if tot == 0 or len(row) < 2:
                continue
            per = defaultdict(int)
            for f, n in row.items():
                per[project.subsystem(f)] += n
            vals.append(max(per.values()) / tot)
            wts.append(tot)
        return float(np.average(vals, weights=wts)) if vals else float("nan")

    obs = spec(A)
    rng = random.Random(SEED)
    edges = [(d, f, n) for d, row in A.items() for f, n in row.items()]
    files = [f for _, f, _ in edges]
    sims = []
    for _ in range(runs):
        rng.shuffle(files)
        B = defaultdict(lambda: defaultdict(int))
        for (d, _, n), f in zip(edges, files):
            B[d][f] += n
        sims.append(spec(B))
    sd = np.std(sims)
    return obs, float(np.mean(sims)), (obs - np.mean(sims)) / sd if sd > 0 else float("nan")


def matrices(commits, project, months):
    per = 12 // months
    A = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for c in commits:
        if c["big"]:
            continue
        w = c["w"] // (2 if months == 12 else 1) if months in (6, 12) else c["w"]
        for p, n in c["files"]:
            if project.is_source(p) and n > 0:
                A[w][c["dev"]][p] += n
    return A


if __name__ == "__main__":
    rows = []
    for project in PROJECTS:
        commits, _ = clean_commits(read_log(project.repo))
        for c in commits:
            c["w"] = window_of(c["ts"])
        for months in (6, 12):
            M = matrices(commits, project, months)
            lo, hi = (2012 * 2, 2026 * 2) if months == 6 else (2012, 2025)
            for w in range(lo, hi + 1):
                A = M.get(w)
                if not A or len(A) < 5:
                    continue
                for weighting in ("min_churn", "shared_files", "newman"):
                    q, qn, z = z_score(A, weighting)
                    rows.append(
                        {
                            "project": project.name,
                            "months": months,
                            "w": w,
                            "weighting": weighting,
                            "devs": len(A),
                            "q": q,
                            "q_null": qn,
                            "z": z,
                        }
                    )
                s, sn, sz = specialization(A, project)
                rows.append(
                    {
                        "project": project.name,
                        "months": months,
                        "w": w,
                        "weighting": "specialization",
                        "devs": len(A),
                        "q": s,
                        "q_null": sn,
                        "z": sz,
                    }
                )
            print(project.name, months, file=sys.stderr, flush=True)
    pd.DataFrame(rows).to_csv("out/team_check.csv", index=False)
