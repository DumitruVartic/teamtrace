"""Running the extraction for one project or for the whole list, in parallel and resumable."""

import json
import shutil
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from teamtrace import complexity, features, gitlog, szz
from teamtrace.config import DAY, FOLLOW_UP_DAYS, OUT, Project, load_projects
from teamtrace.modules import ModuleMap


def log(msg: str, project: Project | None = None):
    line = time.strftime("%H:%M:%S ") + (f"[{project.name}] " if project else "") + msg
    print(line, flush=True)


def extract(project: Project, with_complexity: bool = True, keep_clone: bool = False) -> dict:
    t0 = time.time()
    out = project.out_dir
    out.mkdir(parents=True, exist_ok=True)
    log("cloning", project)
    gitlog.clone(project)
    repo = project.clone_dir
    modules = ModuleMap(project)

    log("reading history", project)
    commits = gitlog.canonical_authors(gitlog.read_log(repo))
    names = Counter((c.author, c.name) for c in commits)
    emails: dict[str, set] = {}
    for c in commits:
        emails.setdefault(c.author, set()).add(c.email)
    authors = {}
    for (a, n), _k in names.most_common():
        authors.setdefault(a, n)

    log("tracing fixes (SZZ)", project)
    links = pd.DataFrame(
        szz.trace(repo, commits, modules), columns=["fix", "fix_ts", "origin", "path", "lines"]
    )
    links.to_parquet(out / "szz.parquet", index=False)

    metrics = {}
    if with_complexity:
        log("code metrics (radon)", project)
        metrics = complexity.commit_metrics(repo, commits, modules)

    log("commit features", project)
    rows, windows, last_active = features.build(commits, modules, metrics)
    df = pd.DataFrame(rows)
    head_ts = commits[-1].ts if commits else 0
    if len(df):
        fixes = links.groupby("origin").agg(n_fixes=("fix", "nunique"), first_fix_ts=("fix_ts", "min"))
        df = df.join(fixes, on="sha")
        df["n_fixes"] = df.n_fixes.fillna(0).astype(int)
        df["buggy"] = df.n_fixes > 0
        df["labelled"] = df.ts <= head_ts - FOLLOW_UP_DAYS * DAY
        df.insert(0, "project", project.name)
    df.to_parquet(out / "commits.parquet", index=False)

    orph = features.orphans(windows, last_active, head_ts)
    for o in orph:
        o["main_name"] = authors.get(o["main_author"], o["main_author"])
        for c in o["candidates"]:
            c["name"] = authors.get(c["author"], c["author"])
    (out / "orphans.json").write_text(json.dumps(orph, indent=1, ensure_ascii=False))
    (out / "authors.json").write_text(json.dumps(authors, ensure_ascii=False))
    (out / "emails.json").write_text(json.dumps({a: sorted(e) for a, e in emails.items()}))
    head = gitlog.git(repo, "rev-parse", "HEAD").strip()
    meta = {
        "project": project.name,
        "repo": project.repo,
        "package": project.package,
        "head": head,
        "head_ts": head_ts,
        "commits": len(commits),
        "source_commits": len(df),
        "fixes_traced": int(links.fix.nunique()) if len(links) else 0,
        "buggy": int(df.buggy.sum()) if len(df) else 0,
        "complexity": with_complexity,
        "seconds": round(time.time() - t0),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    if not keep_clone:
        shutil.rmtree(repo, ignore_errors=True)
    log(
        f"done: {meta['source_commits']} commits, {meta['buggy']} bug-introducing, {meta['seconds']} s",
        project,
    )
    return meta


def _run(project: Project, with_complexity: bool, keep: bool) -> tuple[str, bool, str]:
    try:
        extract(project, with_complexity, keep)
        return project.name, True, ""
    except Exception:
        return project.name, False, traceback.format_exc(limit=3)


def extract_all(names: list[str] | None, jobs: int, with_complexity: bool, keep: list[str]) -> None:
    projects = [p for p in load_projects() if not names or p.name in names]
    todo = [p for p in projects if not (p.out_dir / "meta.json").exists()]
    log(f"{len(projects) - len(todo)} already done, {len(todo)} to go, {jobs} in parallel")
    with ProcessPoolExecutor(jobs) as ex:
        futs = [ex.submit(_run, p, with_complexity, p.name in keep) for p in todo]
        for f in as_completed(futs):
            name, ok, err = f.result()
            if ok:
                log(f"ok {name}")
            else:
                (OUT / name).mkdir(parents=True, exist_ok=True)
                (OUT / name / "error.txt").write_text(err)
                log(f"FAILED {name}: {err.strip().splitlines()[-1]}")


def load_all() -> pd.DataFrame:
    parts = [pd.read_parquet(p) for p in sorted(OUT.glob("*/commits.parquet"))]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
