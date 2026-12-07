"""Mirosuri de cod (code smells) apărute în fiecare subsistem și semestru.

Pentru fiecare instantaneu semestrial (același ca în team_types.py) se analizează fiecare fișier sursă cu `ast`
și se marchează funcțiile și clasele care depășesc praguri uzuale:
  - funcție complexă: complexitate ciclomatică McCabe > 10;
  - funcție lungă: peste 60 de linii;
  - listă lungă de parametri: peste 5 parametri (fără self/cls);
  - imbricare adâncă: peste 4 niveluri de blocuri de control unul în altul;
  - clasă mare: peste 25 de metode.
Un miros este „nou” în semestrul w dacă apare la sfârșitul lui w și nu exista la sfârșitul lui w-1 (după
corectarea redenumirilor de fișiere). Fișierele care nu pot fi analizate (de ex. cod Python 2) sunt ignorate în
ambele instantanee, ca să nu apară mirosuri „noi” doar pentru că fișierul a devenit analizabil.
Rezultatul: out/smells_<proiect>.csv cu (project, w, subsystem, smells, smells_<tip>)."""

import ast
import os
import pickle
import subprocess
import sys
from collections import defaultdict

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from gitdata import git, renames
from team_types import ALL

LIMITS = {"complex": 10, "long": 60, "params": 5, "nesting": 4, "bigclass": 25}
BRANCH = (
    ast.If,
    ast.For,
    ast.While,
    ast.IfExp,
    ast.ExceptHandler,
    ast.With,
    ast.Assert,
    ast.comprehension,
    getattr(ast, "AsyncFor", ast.For),
    getattr(ast, "AsyncWith", ast.With),
    getattr(ast, "match_case", ast.If),
)
BLOCK = (
    ast.If,
    ast.For,
    ast.While,
    ast.With,
    ast.Try,
    getattr(ast, "AsyncFor", ast.For),
    getattr(ast, "AsyncWith", ast.With),
    getattr(ast, "TryStar", ast.Try),
    getattr(ast, "Match", ast.If),
)
FUNC = (ast.FunctionDef, ast.AsyncFunctionDef)


def complexity(fn):
    c = 1
    for n in ast.walk(fn):
        if n is not fn and isinstance(n, FUNC + (ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(n, BRANCH):
            c += 1
        elif isinstance(n, ast.BoolOp):
            c += len(n.values) - 1
    return c


def nesting(node, d=0):
    best = d
    for ch in ast.iter_child_nodes(node):
        if isinstance(ch, FUNC + (ast.ClassDef,)):
            continue
        best = max(best, nesting(ch, d + 1 if isinstance(ch, BLOCK) else d))
    return best


def file_smells(src):
    """Mulțimea de mirosuri (tip, nume calificat) dintr-un fișier, sau None dacă fișierul nu se poate analiza."""
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    out = set()

    def visit(node, prefix):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                q = prefix + ch.name
                if sum(isinstance(x, FUNC) for x in ch.body) > LIMITS["bigclass"]:
                    out.add(("bigclass", q))
                visit(ch, q + ".")
            elif isinstance(ch, FUNC):
                q = prefix + ch.name
                a = ch.args
                params = [
                    x.arg for x in a.posonlyargs + a.args + a.kwonlyargs if x.arg not in ("self", "cls")
                ]
                if len(params) > LIMITS["params"]:
                    out.add(("params", q))
                if complexity(ch) > LIMITS["complex"]:
                    out.add(("complex", q))
                if (ch.end_lineno or ch.lineno) - ch.lineno + 1 > LIMITS["long"]:
                    out.add(("long", q))
                if nesting(ch) > LIMITS["nesting"]:
                    out.add(("nesting", q))
                visit(ch, q + ".")
            else:
                visit(ch, prefix)

    visit(tree, "")
    return frozenset(out)


def blob_ids(repo, sha, pkg, is_source):
    out = {}
    for line in git(repo, "ls-tree", "-r", sha, "--", pkg + "/").splitlines():
        meta, path = line.split("\t", 1)
        if is_source(path):
            out[path] = meta.split()[2]
    return out


def read_blobs(repo, ids):
    ids = list(ids)
    res = {}
    for i in range(0, len(ids), 2000):
        chunk = ids[i : i + 2000]
        raw = subprocess.run(
            ["git", "-C", repo, "cat-file", "--batch"],
            input="".join(b + "\n" for b in chunk).encode(),
            capture_output=True,
            check=True,
        ).stdout
        pos = 0
        for b in chunk:
            nl = raw.index(b"\n", pos)
            h = raw[pos:nl].split()
            if len(h) < 3 or h[1] == b"missing":
                pos = nl + 1
                continue
            size = int(h[2])
            res[b] = raw[nl + 1 : nl + 1 + size].decode("utf-8", "replace")
            pos = nl + 1 + size + 1
    return res


def run(name):
    pr = ALL[name]
    snaps = pickle.load(open(f"out/snap_{name}.pkl", "rb"))
    cache_f = f"out/smellcache_{name}.pkl"
    cache = pickle.load(open(cache_f, "rb")) if os.path.exists(cache_f) else {}
    state = {}
    for w in sorted(snaps):
        files = blob_ids(pr.repo, snaps[w][0], pr.pkg, pr.is_source)
        todo = {b for b in files.values() if b not in cache}
        for b, txt in read_blobs(pr.repo, todo).items():
            cache[b] = file_smells(txt)
        state[w] = {p: cache.get(b) for p, b in files.items()}
        print(name, w, len(files), len(todo), file=sys.stderr, flush=True)
    pickle.dump(cache, open(cache_f, "wb"))
    rows = []
    for w in sorted(snaps):
        if w - 1 not in state:
            continue
        ren = renames(pr.repo, snaps[w - 1][0], snaps[w][0], pr.pkg)
        prev = {ren.get(p, p): s for p, s in state[w - 1].items()}
        per = defaultdict(lambda: defaultdict(int))
        for p, s in state[w].items():
            if s is None:
                continue
            old = prev.get(p, frozenset()) if p in prev else frozenset()
            if p in prev and old is None:
                continue  # fișier neanalizabil anterior (Python 2): nu se compară
            sub = pr.subsystem(p)
            for kind, q in s - old:
                per[sub][kind] += 1
        for sub, d in per.items():
            rows.append(
                {
                    "project": name,
                    "w": w,
                    "subsystem": sub,
                    "smells": sum(d.values()),
                    **{f"smells_{k}": d.get(k, 0) for k in LIMITS},
                }
            )
    pd.DataFrame(rows).to_csv(f"out/smells_{name}.csv", index=False)
    print("done", name, len(rows), file=sys.stderr, flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
