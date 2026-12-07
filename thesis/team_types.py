"""Analiza la nivel de subsistem: tipul echipei care a lucrat într-un subsistem într-o fereastră
și „problemele” structurale introduse în același subsistem în aceeași fereastră.

Tipuri de echipă (după cotele de linii modificate în subsistem, în fereastră):
  - responsabil unic : o persoană a scris cel puțin 60% din modificări;
  - nucleu mic       : altfel, cel mult 3 persoane au scris împreună cel puțin 80%;
  - echipă dispersată: restul (munca e împărțită între mulți).
Rezultate (pe subsistem și fereastră):
  - importuri noi care închid sau extind un ciclu (ambele fișiere în același ciclu la sfârșitul ferestrei);
  - importuri noi către alte subsisteme;
  - volumul muncii (linii modificate), folosit ca expunere.
"""

import os
import pickle
import sys
from collections import defaultdict

import networkx as nx
import pandas as pd
from gitdata import (
    PROJECTS,
    Project,
    clean_commits,
    parent_init,
    read_log,
    renames,
    snapshot_commit,
    snapshot_graph,
    window_label,
    window_of,
)

FIRST_W, LAST_W = 2012 * 2, 2026 * 2
EXTRA = [
    Project("networkx", "repos/networkx", "networkx"),
    Project("astropy", "repos/astropy", "astropy", exclude=("/extern/",)),
    Project("sympy", "repos/sympy", "sympy"),
    Project("pandas", "repos/pandas", "pandas"),
    Project("scipy", "repos/scipy", "scipy"),
    Project("statsmodels", "repos/statsmodels", "statsmodels"),
    Project("sqlalchemy", "repos/sqlalchemy", "lib/sqlalchemy", containers=("dialects", "ext")),
    Project("ipython", "repos/ipython", "IPython"),
    Project("matplotlib", "repos/matplotlib", "lib/matplotlib"),
    Project("celery", "repos/celery", "celery"),
    Project("dask", "repos/dask", "dask"),
    Project("xarray", "repos/xarray", "xarray"),
    Project("numpy", "repos/numpy", "numpy"),
    Project("pylint", "repos/pylint", "pylint"),
]
ALL = {p.name: p for p in PROJECTS + EXTRA}


def team_type(shares):
    s = sorted(shares, reverse=True)
    if s[0] >= 0.6:
        return "responsabil unic"
    if sum(s[:3]) >= 0.8:
        return "nucleu mic"
    return "echipă dispersată"


def snapshots(project):
    cache = f"out/snap_{project.name}.pkl"
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    snaps = {}
    for w in range(FIRST_W - 1, LAST_W + 1):
        sha = snapshot_commit(project.repo, w)
        if not sha:
            continue
        files, edges, loc = snapshot_graph(project, sha)
        snaps[w] = (sha, files, edges)
        print(project.name, window_label(w), len(files), len(edges), file=sys.stderr, flush=True)
    pickle.dump(snaps, open(cache, "wb"))
    return snaps


def run(project):
    commits, _ = clean_commits(read_log(project.repo))
    # rolul fiecărei persoane în proiect, pe fereastră: nucleu = cei care fac împreună 80% din munca ferestrei
    work = defaultdict(lambda: defaultdict(int))  # w -> dev -> linii
    A = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))  # w -> subsistem -> dev -> linii
    F = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))  # w -> fișier -> dev -> linii
    for c in commits:
        if c["big"]:
            continue
        w = window_of(c["ts"])
        for p, n in c["files"]:
            if project.is_source(p) and n > 0:
                A[w][project.subsystem(p)][c["dev"]] += n
                F[w][p][c["dev"]] += n
                work[w][c["dev"]] += n
    core = {}
    for w, d in work.items():
        tot, acc, cs = sum(d.values()), 0, set()
        for dev, n in sorted(d.items(), key=lambda x: -x[1]):
            if acc >= 0.8 * tot:
                break
            cs.add(dev)
            acc += n
        core[w] = cs
    snaps = snapshots(project)
    rows, edges_out = [], []
    for w in range(FIRST_W, LAST_W + 1):
        if w not in snaps or w - 1 not in snaps:
            continue
        sha, files, edges = snaps[w]
        sha_prev, _, prev_edges = snaps[w - 1]
        edges = [e for e in edges if not parent_init(*e)]  # instantaneele din cache pot fi nefiltrate
        ren = renames(project.repo, sha_prev, sha, project.pkg)
        prev_edges = {(ren.get(a, a), ren.get(b, b)) for a, b in prev_edges if not parent_init(a, b)}
        G = nx.DiGraph()
        G.add_nodes_from(files)
        G.add_edges_from(edges)
        comp = {}
        for i, c in enumerate(nx.strongly_connected_components(G)):
            if len(c) > 1:
                for f in c:
                    comp[f] = i
        new = set(edges) - set(prev_edges)
        per = defaultdict(lambda: {"new": 0, "cyc": 0, "cross": 0})
        for u, v in new:
            s = project.subsystem(u)
            cyc = u in comp and comp.get(v) == comp[u]
            cross = project.subsystem(v) != s
            per[s]["new"] += 1
            per[s]["cyc"] += cyc
            per[s]["cross"] += cross
            if cyc:
                # cine a lucrat în fișierul-sursă al importului în fereastră
                devs = F[w].get(u, {})
                tot = sum(devs.values())
                for dev, n in devs.items():
                    edges_out.append(
                        {
                            "project": project.name,
                            "w": w,
                            "subsystem": s,
                            "u": u,
                            "v": v,
                            "dev": dev,
                            "weight": n / tot,
                            "is_core": dev in core.get(w, set()),
                        }
                    )
        # dependențe noi între subsisteme: subsistemul s începe să depindă de un subsistem t de care nu depindea
        sp = {(project.subsystem(a), project.subsystem(b)) for a, b in prev_edges}
        sn = {(project.subsystem(a), project.subsystem(b)) for a, b in edges}
        newdep = defaultdict(list)
        for a, b in sn - sp:
            if a != b:
                newdep[a].append(b)
        nfiles = defaultdict(int)
        for f in files:
            nfiles[project.subsystem(f)] += 1
        for s, devs in A[w].items():
            churn = sum(devs.values())
            if churn < 100 or nfiles[s] < 3:
                continue
            shares = [n / churn for n in devs.values()]
            rows.append(
                {
                    "project": project.name,
                    "w": w,
                    "window": window_label(w),
                    "subsystem": s,
                    "devs": len(devs),
                    "top1": max(shares),
                    "top3": sum(sorted(shares, reverse=True)[:3]),
                    "type": team_type(shares),
                    "top_dev": max(devs, key=devs.get),
                    "core_share": sum(n for d, n in devs.items() if d in core.get(w, set())) / churn,
                    "churn": churn,
                    "files": nfiles[s],
                    "newdep": len(newdep.get(s, [])),
                    "newdep_list": ";".join(sorted(newdep.get(s, []))),
                    **per.get(s, {"new": 0, "cyc": 0, "cross": 0}),
                }
            )
    # contribuția nucleului vs a periferiei la toată munca (pentru comparație cu importurile ciclice)
    tot_core = sum(
        n for w, d in work.items() if FIRST_W <= w <= LAST_W for dev, n in d.items() if dev in core[w]
    )
    tot_all = sum(n for w, d in work.items() if FIRST_W <= w <= LAST_W for n in d.values())
    return pd.DataFrame(rows), pd.DataFrame(edges_out), tot_core / tot_all


if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    for n in names:
        df, ed, core_work = run(ALL[n])
        df.to_csv(f"out/tt_{n}.csv", index=False)
        ed.to_csv(f"out/ttedges_{n}.csv", index=False)
        print(
            n,
            len(df),
            "rânduri;",
            int(df.cyc.sum()),
            "importuri ciclice noi; munca nucleului",
            round(core_work, 3),
            flush=True,
        )
        open(f"out/ttcore_{n}.txt", "w").write(str(core_work))
