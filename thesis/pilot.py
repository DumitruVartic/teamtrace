"""Studiul pilot: calculul indicatorilor de colaborare și al metricilor arhitecturale pe ferestre de 6 luni."""

import random
import sys
from collections import defaultdict
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from gitdata import (
    PROJECTS,
    clean_commits,
    read_log,
    snapshot_commit,
    snapshot_graph,
    window_label,
    window_of,
)
from sklearn.metrics import normalized_mutual_info_score as nmi

FIRST_W, LAST_W = 2012 * 2, 2026 * 2  # ferestrele 2012-S1 ... 2026-S1 (ultima fereastră completă)
TAU = 0.2  # pragul pentru „proprietar” al unui fișier
NULL_RUNS = 20  # rulări ale modelului nul pentru validarea echipelor
SEED = 7


# ------------------------------------------------------------------ indicatori de colaborare
def contribution_matrix(commits, project, w):
    """A[dev][file] = linii modificate în fereastra w (fără commit-uri foarte mari)."""
    A = defaultdict(lambda: defaultdict(int))
    n_commits, cross = 0, 0
    for c in commits:
        if c["w"] != w or c["big"]:
            continue
        touched = [(p, n) for p, n in c["files"] if project.is_source(p)]
        if not touched:
            continue
        n_commits += 1
        if len({project.subsystem(p) for p, _ in touched}) >= 2:
            cross += 1
        for p, n in touched:
            if n > 0:
                A[c["dev"]][p] += n
    return A, n_commits, cross


def by_file(A):
    F = defaultdict(dict)
    for d, row in A.items():
        for f, n in row.items():
            F[f][d] = n
    return F


def n_eff(shares):
    p = np.array(shares, dtype=float)
    p = p / p.sum()
    h = -(p * np.log2(p)).sum()
    return 2**h


def owners(col):
    tot = sum(col.values())
    own = {d for d, n in col.items() if n / tot >= TAU}
    return own or {max(col, key=col.get)}  # dacă nimeni nu atinge pragul: cel mai mare contribuitor


def dev_graph(A, F):
    """Proiecția dezvoltator–dezvoltator: ponderea = suma minimelor contribuțiilor pe fișierele comune."""
    G = nx.Graph()
    G.add_nodes_from(A)
    for f, col in F.items():
        ds = list(col.items())
        for (d, a), (e, b) in combinations(ds, 2):
            w = min(a, b)
            if G.has_edge(d, e):
                G[d][e]["weight"] += w
            else:
                G.add_edge(d, e, weight=w)
    return G


def communities(G, seed=SEED):
    if G.number_of_edges() == 0:
        return [{n} for n in G]
    return nx.community.louvain_communities(G, weight="weight", seed=seed)


def null_modularity(A, runs=NULL_RUNS, seed=SEED):
    """Model nul: păstrăm câte fișiere a modificat fiecare dezvoltator și câți dezvoltatori are fiecare fișier,
    dar amestecăm aleatoriu legăturile dezvoltator–fișier (model de configurație bipartit)."""
    rng = random.Random(seed)
    edges = [(d, f, n) for d, row in A.items() for f, n in row.items()]
    files = [f for _, f, _ in edges]
    qs = []
    for r in range(runs):
        rng.shuffle(files)
        B = defaultdict(lambda: defaultdict(int))
        for (d, _, n), f in zip(edges, files):
            B[d][f] += n
        G = dev_graph(B, by_file(B))
        if G.number_of_edges() == 0:
            continue
        com = communities(G, seed=seed + r)
        qs.append(nx.community.modularity(G, com, weight="weight"))
    return (float(np.mean(qs)), float(np.std(qs))) if qs else (float("nan"), float("nan"))


def collaboration(A, A_prev, project, with_null=True):
    F = by_file(A)
    if not F:
        return None
    churn = {f: sum(col.values()) for f, col in F.items()}
    tot = sum(churn.values())
    # număr efectiv de contribuitori, mediat ponderat cu volumul modificărilor
    neff = sum(n_eff(list(col.values())) * churn[f] for f, col in F.items()) / tot
    minor = sum(sum(1 for v in col.values() if v / churn[f] < 0.05) * churn[f] for f, col in F.items()) / tot
    # volatilitatea proprietății: fișierele active în ambele ferestre
    oc_vals, oc_w = [], []
    if A_prev:
        Fp = by_file(A_prev)
        for f, col in F.items():
            if f in Fp:
                o1, o2 = owners(Fp[f]), owners(col)
                u = o1 | o2
                oc_vals.append(1 - len(o1 & o2) / len(u))
                oc_w.append(churn[f])
    oc = float(np.average(oc_vals, weights=oc_w)) if oc_vals else float("nan")
    # suprapunerea zonelor de lucru (Jaccard mediu între perechile de dezvoltatori)
    sets = {d: set(row) for d, row in A.items()}
    devs = list(sets)
    jac = [len(sets[a] & sets[b]) / len(sets[a] | sets[b]) for a, b in combinations(devs, 2)]
    do = float(np.mean(jac)) if jac else float("nan")
    # amploarea intervențiilor: numărul mediu de subsisteme atinse de un dezvoltator
    cmb = float(np.mean([len({project.subsystem(f) for f in row}) for row in A.values()]))
    # alinierea echipă–subsistem
    G = dev_graph(A, F)
    com = communities(G)
    comm_of = {d: i for i, c in enumerate(com) for d in c}
    files = list(F)
    social = []
    for f in files:
        score = defaultdict(int)
        for d, n in F[f].items():
            score[comm_of[d]] += n
        social.append(max(score, key=score.get))
    arch = [project.subsystem(f) for f in files]
    al = float(nmi(arch, social)) if len(set(arch)) > 1 and len(set(social)) > 1 else float("nan")
    q_dev = nx.community.modularity(G, com, weight="weight") if G.number_of_edges() else float("nan")
    res = {
        "devs": len(A),
        "files_active": len(F),
        "churn": tot,
        "neff": neff,
        "minor": minor,
        "oc": oc,
        "do": do,
        "cmb": cmb,
        "al": al,
        "n_comm": len(com),
        "n_comm_big": sum(1 for c in com if len(c) >= 2),
        "q_dev": q_dev,
    }
    if with_null:
        mu, sd = null_modularity(A)
        res.update(q_null=mu, q_null_sd=sd, q_z=(q_dev - mu) / sd if sd and sd > 0 else float("nan"))
    res["_comm_of"] = comm_of
    return res


# ------------------------------------------------------------------ metrici arhitecturale
def architecture(project, files, edges):
    G = nx.DiGraph()
    G.add_nodes_from(files)
    G.add_edges_from(edges)
    n, e = G.number_of_nodes(), G.number_of_edges()
    sccs = [c for c in nx.strongly_connected_components(G) if len(c) > 1]
    groups = defaultdict(set)
    for f in files:
        groups[project.subsystem(f)].add(f)
    U = nx.Graph(G)
    q = nx.community.modularity(U, list(groups.values())) if U.number_of_edges() else float("nan")
    inst = [G.out_degree(v) / (G.in_degree(v) + G.out_degree(v)) for v in G if G.degree(v) > 0]
    cross_edges = sum(1 for a, b in edges if project.subsystem(a) != project.subsystem(b))
    return {
        "files": n,
        "deps": e,
        "density": e / (n * (n - 1)) if n > 1 else float("nan"),
        "deps_per_file": e / n if n else float("nan"),
        "cyc": sum(len(c) for c in sccs) / n if n else float("nan"),
        "largest_scc": max((len(c) for c in sccs), default=0),
        "q_arch": q,
        "inst": float(np.mean(inst)) if inst else float("nan"),
        "cross_dep_share": cross_edges / e if e else float("nan"),
        "subsystems": len(groups),
    }


# ------------------------------------------------------------------ rularea pe un proiect
def run_project(project):
    commits, ids = clean_commits(read_log(project.repo))
    for c in commits:
        c["w"] = window_of(c["ts"])
    rows, prevA, prev_comm = [], None, None
    for w in range(FIRST_W - 1, LAST_W + 1):
        A, n_commits, cross = contribution_matrix(commits, project, w)
        if w < FIRST_W:  # fereastra anterioară, doar pentru volatilitate
            prevA = A
            continue
        col = collaboration(A, prevA, project)
        sha = snapshot_commit(project.repo, w)
        files, edges, loc = snapshot_graph(project, sha)
        arch = architecture(project, files, edges)
        comm_of = col.pop("_comm_of")
        stab = float("nan")
        if prev_comm:
            common = [d for d in comm_of if d in prev_comm]
            if len(common) >= 5:
                stab = nmi([prev_comm[d] for d in common], [comm_of[d] for d in common])
        devs_prev = set(prevA) if prevA else set()
        turnover = 1 - len(devs_prev & set(A)) / len(devs_prev | set(A)) if (devs_prev or A) else float("nan")
        rows.append(
            {
                "project": project.name,
                "w": w,
                "window": window_label(w),
                "sha": sha,
                "commits": n_commits,
                "cmc": cross / n_commits if n_commits else float("nan"),
                "turnover": turnover,
                "comm_stability": stab,
                "loc": loc,
                **col,
                **arch,
            }
        )
        prevA, prev_comm = A, comm_of
        print(
            project.name,
            window_label(w),
            f"devs={col['devs']} files={arch['files']} deps={arch['deps']} "
            f"cyc={arch['cyc']:.2f} Q={arch['q_arch']:.2f} AL={col['al']:.2f} z={col.get('q_z', float('nan')):.1f}",
            file=sys.stderr,
            flush=True,
        )
    return pd.DataFrame(rows), commits


if __name__ == "__main__":
    names = sys.argv[1:] or [p.name for p in PROJECTS]
    for p in PROJECTS:
        if p.name in names:
            df, _ = run_project(p)
            df.to_csv(f"out/panel_{p.name}.csv", index=False)
