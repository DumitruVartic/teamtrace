"""De la defect la cauză (algoritm de tip SZZ): pentru fiecare commit care repară un defect, liniile șterse sau
modificate de reparație sunt urmărite înapoi, cu `git blame`, până la commit-ul care le-a scris. Astfel se află
în ce subsistem și în ce semestru a fost scris codul defect, deci și ce tip de echipă lucra atunci acolo."""

import re
import subprocess
import sys
from collections import defaultdict

import pandas as pd
from gitdata import BOT, SEP, Identities, git, window_of
from team_types import ALL

FIX = re.compile(
    r"\b(fix(e[sd])?|fixing|bug(s|fix)?|regression|crash(es|ed)?|incorrect(ly)?|wrong(ly)?|broken|"
    r"error|exception|fail(s|ed|ure)?|segfault|leak)\b",
    re.I,
)
NOT_FIX = re.compile(
    r"(\btypos?\b|\bdocs?\b|doc'd|documentation|docstring|\blint|flake8|pep ?8|isort|\bblack\b|"
    r"\bstyle\b|codestyle|code style|\btests\b|test import|whitespace|spelling|\bcomments?\b|release note|changelog|^(DOC|MNT|MAINT|CI|TST|BLD)\b)",
    re.I,
)
PREFIX = re.compile(r"^(Fixed|Refs|Fixes|Fix)\s+#\d+\s*(--|-|:)\s*", re.I)


def is_fix(subject):
    rest = PREFIX.sub("", subject.strip())
    return bool(FIX.search(rest)) and not NOT_FIX.search(subject)


def read_log_subjects(repo):
    out = git(
        repo,
        "log",
        "--no-merges",
        "-M",
        "--numstat",
        "--format=" + SEP + "%H\x1f%an\x1f%ae\x1f%at\x1f%s",
        "HEAD",
    )
    commits = []
    for block in out.split(SEP)[1:]:
        lines = block.strip("\n").splitlines()
        h, name, email, ts, subj = (lines[0].split("\x1f", 4) + [""])[:5]
        files = []
        for ln in lines[1:]:
            p = ln.split("\t")
            if len(p) != 3 or p[0] == "-":
                continue
            path = p[2]
            if "=>" in path:
                path = re.sub(r"\{[^}]*=> ([^}]*)\}", r"\1", path).replace("//", "/").split(" => ")[-1]
            files.append((path, int(p[0]), int(p[1])))
        commits.append(
            {
                "hash": h,
                "name": name.strip(),
                "email": email.strip().lower(),
                "ts": int(ts),
                "subject": subj,
                "files": files,
            }
        )
    return commits


HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", re.M)


def blame_origins(repo, sha, path):
    """Pentru un commit de reparație: commit-urile care au scris liniile șterse/modificate în `path`."""
    diff = git(repo, "diff", "-U0", "--no-color", sha + "^", sha, "--", path)
    origins = defaultdict(int)
    for m in HUNK.finditer(diff):
        start, n = int(m.group(1)), int(m.group(2) or 1)
        if n == 0:
            continue
        try:
            out = git(repo, "blame", "-w", "--porcelain", "-L", f"{start},+{n}", sha + "^", "--", path)
        except subprocess.CalledProcessError:
            continue
        for ln in out.splitlines():
            m2 = re.match(r"^([0-9a-f]{40}) \d+ \d+", ln)
            if m2:
                origins[m2.group(1)] += 1
    return origins


def run(name, first_w=2012 * 2, last_fix_ts=None, max_fixes=None):
    project = ALL[name]
    commits = read_log_subjects(project.repo)
    ids = Identities()
    kept = [c for c in commits if not (BOT.search(c["name"]) or BOT.search(c["email"]))]
    for c in kept:
        ids.add(c["name"], c["email"])
    by_hash = {}
    for c in kept:
        c["dev"] = ids.id_of(c["name"], c["email"])
        c["w"] = window_of(c["ts"])
        c["big"] = len(c["files"]) > 100
        by_hash[c["hash"]] = c
    fixes = [
        c
        for c in kept
        if c["w"] >= first_w
        and not c["big"]
        and is_fix(c["subject"])
        and any(project.is_source(p) for p, _, _ in c["files"])
    ]
    total_fixes = len(fixes)
    if max_fixes and len(fixes) > max_fixes:  # eșantion uniform, reproductibil, pentru proiectele foarte mari
        import random

        keep = set(random.Random(42).sample(range(len(fixes)), max_fixes))
        fixes = [f for i, f in enumerate(fixes) if i in keep]
    print(
        name,
        "commit-uri:",
        len(kept),
        "reparații:",
        total_fixes,
        "folosite:",
        len(fixes),
        file=sys.stderr,
        flush=True,
    )
    run.stats = {"commits": len(kept), "fixes_total": total_fixes, "fixes_used": len(fixes)}
    rows = []
    for i, f in enumerate(fixes):
        for p, a, d in f["files"]:
            if not project.is_source(p) or d == 0:
                continue
            for h, n in blame_origins(project.repo, f["hash"], p).items():
                o = by_hash.get(h)
                if o is None or o["w"] < first_w:
                    continue
                rows.append(
                    {
                        "project": name,
                        "fix": f["hash"][:10],
                        "fix_w": f["w"],
                        "fix_subject": f["subject"][:120],
                        "origin": h[:10],
                        "origin_w": o["w"],
                        "origin_dev": o["dev"],
                        "path": p,
                        "subsystem": project.subsystem(p),
                        "lines": n,
                    }
                )
        if i % 500 == 0:
            print(name, i, "/", len(fixes), file=sys.stderr, flush=True)
    # liniile adăugate pe subsistem și semestru (expunerea: cât cod nou a fost scris)
    add = defaultdict(int)
    for c in kept:
        if c["big"] or c["w"] < first_w:
            continue
        for p, a, d in c["files"]:
            if project.is_source(p):
                add[(project.subsystem(p), c["w"])] += a
    pd.DataFrame(rows).to_csv(f"out/szz_{name}.csv", index=False)
    pd.DataFrame([{"project": name, "subsystem": s, "w": w, "added": n} for (s, w), n in add.items()]).to_csv(
        f"out/szzadd_{name}.csv", index=False
    )
    print(name, "gata:", len(rows), "legături defect→origine", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
