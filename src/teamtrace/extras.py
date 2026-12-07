"""Second pass over each project, after `extract`: data that needs the full commit messages and file lists.

  - which commits also changed tests;
  - fixes whose message names the commit that caused the bug ("Regression in 1a2b3c4"), used as ground truth
    to check the SZZ labels;
  - missed co-changes: files that usually change together with the changed ones but were left out;
  - each size and experience feature as a percentile of the project's earlier commits.

Only commit metadata and trees are needed, so a blobless clone is enough (a fraction of a full clone).
"""

import bisect
import re
import shutil
import subprocess
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from teamtrace.config import CLONES, OUT, Project, load_projects
from teamtrace.gitlog import GIT_ENV, REC, SEP, git

META = CLONES.parent / "meta"
TEST_PATH = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_tests?\.py$|(^|/)conftest\.py$")
CAUSE = re.compile(
    r"\b(?:regression|regressed|introduced|caused|broken|broke|bug)\s+(?:in|by|since|from)\s+"
    r"(?:commit\s+|changeset\s+|\[)?([0-9a-f]{7,40})\b",
    re.I,
)
PERCENTILE_COLS = [
    "la",
    "ld",
    "nf",
    "nuc",
    "ndev_files",
    "exp",
    "mod_exp",
    "mod_devs",
    "recent_fixes",
    "cc_max",
]
COCHANGE_MIN, COCHANGE_SHARE, COCHANGE_MAX_FILES = 3, 0.5, 30


def light_clone(project: Project):
    """A full clone from `extract --keep` if there is one, otherwise a bare blobless clone."""
    if (project.clone_dir / ".git").exists():
        return project.clone_dir, False
    path = META / f"{project.name}.git"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "-q", "--bare", "--filter=blob:none", "--no-tags", "--single-branch",
             f"https://github.com/{project.repo}.git", str(path)],
            check=True, env=GIT_ENV,
        )  # fmt: skip
    return path, True


def read_messages(repo) -> dict[str, tuple[str, list[str]]]:
    """sha -> (full message, changed paths) for all non-merge commits."""
    out = git(repo, "log", "--no-merges", "--no-renames", "--name-only", f"--format={REC}%H{SEP}%B{SEP}")
    res = {}
    for block in out.split(REC)[1:]:
        parts = block.split(SEP)
        if len(parts) < 3:  # a message that itself contains the record separator
            continue
        sha, msg, files = parts[0], SEP.join(parts[1:-1]), parts[-1]
        res[sha] = (msg, [f for f in files.splitlines() if f])
    return res


def count_test_files(files: list[str]) -> int:
    return sum(bool(TEST_PATH.search(f)) for f in files)


def stated_causes(messages: dict[str, tuple[str, list[str]]], shas: list[str]) -> list[dict]:
    """(fix, origin) pairs where the fix message names the commit that introduced the bug."""
    by_prefix = sorted(shas)
    pairs = []
    for fix, (msg, _files) in messages.items():
        for ref in {m.lower() for m in CAUSE.findall(msg)}:
            i = bisect.bisect_left(by_prefix, ref)
            if i < len(by_prefix) and by_prefix[i].startswith(ref) and by_prefix[i] != fix:
                pairs.append({"fix": fix, "origin": by_prefix[i]})
    return pairs


def missed_cochanges(paths: list[list[str]]) -> list[int]:
    """For each commit, the number of files left out that changed together with one of its files in at least
    half of that file's earlier changes (and at least 3 times). Uses only earlier commits."""
    changes, pairs = Counter(), defaultdict(Counter)
    out = []
    for ps in paths:
        inside = set(ps)
        missed = set()
        for p in ps:
            n = changes[p]
            if n >= COCHANGE_MIN:
                missed.update(
                    q
                    for q, k in pairs[p].items()
                    if k >= COCHANGE_MIN and k / n >= COCHANGE_SHARE and q not in inside
                )
        out.append(len(missed))
        for p in ps:
            changes[p] += 1
        if len(ps) <= COCHANGE_MAX_FILES:
            for p in ps:
                for q in ps:
                    if q != p:
                        pairs[p][q] += 1
    return out


def past_percentiles(values: np.ndarray) -> np.ndarray:
    """Percentile (0-1) of each value among the values of earlier commits; 0.5 for the first one."""
    seen, out = [], np.empty(len(values))
    for i, v in enumerate(values):
        if seen:
            lo, hi = bisect.bisect_left(seen, v), bisect.bisect_right(seen, v)
            out[i] = (lo + hi) / 2 / len(seen)
        else:
            out[i] = 0.5
        bisect.insort(seen, v)
    return out


def enrich(project: Project) -> dict:
    t0 = time.time()
    df = pd.read_parquet(project.out_dir / "commits.parquet", columns=["sha", "paths", *PERCENTILE_COLS])
    repo, temporary = light_clone(project)
    messages = read_messages(repo)
    all_shas = list(messages)
    extra = pd.DataFrame({"sha": df.sha})
    extra["tests_changed"] = [count_test_files(messages.get(s, ("", []))[1]) for s in df.sha]
    extra["missed_cochange"] = missed_cochanges([p.split(";") if p else [] for p in df.paths])
    for c in PERCENTILE_COLS:
        extra[f"{c}_pct"] = past_percentiles(df[c].astype(float).values)
    extra.to_parquet(project.out_dir / "extra.parquet", index=False)
    pairs = pd.DataFrame(stated_causes(messages, all_shas), columns=["fix", "origin"])
    pairs.to_parquet(project.out_dir / "stated_causes.parquet", index=False)
    if temporary:
        shutil.rmtree(repo, ignore_errors=True)
    return {"project": project.name, "pairs": len(pairs), "seconds": round(time.time() - t0)}


def _run(project: Project):
    try:
        return enrich(project), ""
    except Exception:
        return {"project": project.name}, traceback.format_exc(limit=3)


def enrich_all(names: list[str] | None, jobs: int) -> None:
    projects = [p for p in load_projects() if not names or p.name in names]
    todo = [p for p in projects if not (p.out_dir / "stated_causes.parquet").exists()]
    print(f"{len(projects) - len(todo)} already done, {len(todo)} to go", flush=True)
    with ProcessPoolExecutor(jobs) as ex:
        for f in as_completed([ex.submit(_run, p) for p in todo]):
            res, err = f.result()
            stamp = time.strftime("%H:%M:%S")
            if err:
                print(f"{stamp} FAILED {res['project']}: {err.strip().splitlines()[-1]}", flush=True)
            else:
                print(
                    f"{stamp} {res['project']}: {res['pairs']} stated causes, {res['seconds']} s", flush=True
                )


def check_szz() -> dict:
    """How well SZZ finds the commit a fix message names as the cause of the bug."""
    rows = []
    for d in sorted(OUT.iterdir()):
        sc = d / "stated_causes.parquet"
        if not sc.exists():
            continue
        pairs = pd.read_parquet(sc)
        if pairs.empty:
            continue
        links = pd.read_parquet(d / "szz.parquet")
        commits = pd.read_parquet(d / "commits.parquet", columns=["sha", "is_fix"])
        source = set(commits.sha)
        pairs = pairs[pairs.fix.isin(source) & pairs.origin.isin(source)]
        traced = links.groupby("fix").origin.apply(set).to_dict()
        is_fix = dict(zip(commits.sha, commits.is_fix, strict=True))
        for fix, g in pairs.groupby("fix"):
            found = traced.get(fix, set())
            stated = set(g.origin)
            rows.append(
                {
                    "project": d.name,
                    "fix": fix,
                    "recognised_as_fix": bool(is_fix.get(fix)),
                    "traced": bool(found),
                    "hit": bool(found & stated),
                    "szz_origins": len(found),
                    "stated_found_share": len(found & stated) / len(stated),
                }
            )
    r = pd.DataFrame(rows)
    traced = r[r.traced]
    return {
        "fixes_with_stated_cause": len(r),
        "projects": int(r.project.nunique()),
        "recognised_as_fix": round(float(r.recognised_as_fix.mean()), 3),
        "traced_by_szz": round(float(r.traced.mean()), 3),
        "stated_cause_among_szz_origins": round(float(traced.hit.mean()), 3),
        "szz_origins_per_fix_median": float(traced.szz_origins.median()),
        "szz_only_stated_cause": round(float((traced.hit & (traced.szz_origins == 1)).mean()), 3),
        "by_project": r.groupby("project").size().sort_values(ascending=False).head(10).to_dict(),
    }
