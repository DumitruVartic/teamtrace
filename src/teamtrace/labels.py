"""A second, stricter version of the bug labels (v2), next to the original ones from `extract`.

Differences from v1:
  - more fixes are recognised: besides the subject rule, a commit is a fix if its message thanks someone for
    a bug report, names the commit that caused the bug, references an issue with a bug label, or belongs to
    a pull request that closes such an issue;
  - an origin found by SZZ is dropped when it was committed after the linked bug report was opened, when it
    wrote less than a quarter of the blamed lines of that fix (unless no origin wrote more), or when it is a
    mass change.

The history is read at the same HEAD as in `extract`, so both label versions describe the same commits.
"""

import json
import re
import shutil
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from teamtrace import gitlog, szz
from teamtrace.config import MAX_FILES, OUT, Project, load_projects
from teamtrace.extras import CAUSE
from teamtrace.github import commit_to_pr, load_bug_issues, load_prs
from teamtrace.gitlog import NOT_FIX, REC, SEP, TICKET, is_fix
from teamtrace.modules import ModuleMap

REPORT = re.compile(r"for (the )?(bug )?report(ing)?\b|reported by|\bbug report", re.I)
MIN_SHARE = 0.25


def full_messages(repo, rev: str) -> dict[str, str]:
    out = gitlog.git(repo, "log", rev, "--no-merges", f"--format={REC}%H{SEP}%B")
    return {b.split(SEP, 1)[0]: b.split(SEP, 1)[1] for b in out.split(REC)[1:] if SEP in b}


def fix_reasons(
    c: gitlog.Commit, msg: str, bug_issues: dict, pr_info: dict | None
) -> tuple[list[str], float]:
    """Why a commit counts as a fix, and when the bug was reported (inf when unknown)."""
    reasons, reported = [], float("inf")
    if is_fix(c.subject):
        reasons.append("message")
    if REPORT.search(msg) and not NOT_FIX.search(c.subject):
        reasons.append("report")
    if CAUSE.search(msg):
        reasons.append("stated")
    issues = {int(n) for n in TICKET.findall(msg)}
    if pr_info:
        issues |= set(pr_info["issues"])
    linked = [bug_issues[n] for n in issues if n in bug_issues]
    if linked:
        reasons.append("issue")
        reported = min(linked)
    return reasons, reported


def relabel(project: Project) -> dict:
    t0 = time.time()
    meta = json.loads((project.out_dir / "meta.json").read_text())
    had_clone = (project.clone_dir / ".git").exists()
    gitlog.clone(project)
    repo, head = project.clone_dir, meta["head"]  # same history as in `extract`
    commits = gitlog.canonical_authors(gitlog.read_log(repo, head))
    modules = ModuleMap(project)
    messages = full_messages(repo, head)
    bug_issues = load_bug_issues(project.name)
    by_sha, _ = commit_to_pr(load_prs(project.name))
    ts = {c.sha: c.ts for c in commits}
    large = {c.sha for c in commits if len(c.files) > MAX_FILES}

    rows, fixes = [], []
    for c in commits:
        reasons, reported = fix_reasons(c, messages.get(c.sha, c.subject), bug_issues, by_sha.get(c.sha))
        if not reasons:
            continue
        fixes.append({"fix": c.sha, "reasons": ";".join(reasons), "reported": reported})
        for path, _old, _a, deleted in c.files:
            if deleted == 0 or not modules.is_source(path):
                continue
            for origin, n in szz.blame(repo, c.sha, path, szz.removed_lines(repo, c.sha, path)).items():
                if origin in ts and origin != c.sha:
                    rows.append([c.sha, c.ts, ";".join(reasons), reported, origin, path, n])
    links = pd.DataFrame(rows, columns=["fix", "fix_ts", "reasons", "reported", "origin", "path", "lines"])
    links["origin_ts"] = links.origin.map(ts)
    per = links.groupby(["fix", "origin"], as_index=False).agg(
        fix_ts=("fix_ts", "first"),
        reasons=("reasons", "first"),
        reported=("reported", "first"),
        origin_ts=("origin_ts", "first"),
        lines=("lines", "sum"),
    )
    per["share"] = per.lines / per.groupby("fix").lines.transform("sum")
    main = per.lines == per.groupby("fix").lines.transform("max")
    per["kept"] = (per.origin_ts < per.reported) & ((per.share >= MIN_SHARE) | main) & ~per.origin.isin(large)
    per.to_parquet(project.out_dir / "szz_v2.parquet", index=False)
    pd.DataFrame(fixes, columns=["fix", "reasons", "reported"]).to_parquet(
        project.out_dir / "fixes_v2.parquet", index=False
    )

    kept = per[per.kept]
    lab = kept.groupby("origin").agg(n_fixes_v2=("fix", "nunique"), first_fix_ts_v2=("fix_ts", "min"))
    df = pd.read_parquet(project.out_dir / "commits.parquet", columns=["sha"]).join(lab, on="sha")
    df["n_fixes_v2"] = df.n_fixes_v2.fillna(0).astype(int)
    df["buggy_v2"] = df.n_fixes_v2 > 0
    df.to_parquet(project.out_dir / "labels_v2.parquet", index=False)
    if not had_clone:
        shutil.rmtree(repo, ignore_errors=True)
    return {
        "project": project.name,
        "fixes": len(fixes),
        "links_kept": f"{len(kept)}/{len(per)}",
        "seconds": round(time.time() - t0),
    }


def _run(project: Project):
    try:
        return relabel(project), ""
    except Exception:
        return {"project": project.name}, traceback.format_exc(limit=3)


def relabel_all(names: list[str] | None, jobs: int) -> None:
    projects = [p for p in load_projects() if not names or p.name in names]
    todo = [p for p in projects if not (p.out_dir / "labels_v2.parquet").exists()]
    print(f"{len(projects) - len(todo)} already done, {len(todo)} to go", flush=True)
    with ProcessPoolExecutor(jobs) as ex:
        for f in as_completed([ex.submit(_run, p) for p in todo]):
            res, err = f.result()
            stamp = time.strftime("%H:%M:%S")
            if err:
                print(f"{stamp} FAILED {res['project']}: {err.strip().splitlines()[-1]}", flush=True)
            else:
                print(
                    f"{stamp} {res['project']}: {res['fixes']} fixes, links kept {res['links_kept']},"
                    f" {res['seconds']} s",
                    flush=True,
                )


def compare() -> dict:
    """Old and new labels against the fixes whose message names the commit that caused the bug."""
    recall, precision = defaultdict(list), defaultdict(list)
    n = defaultdict(int)
    for d in sorted(OUT.iterdir()):
        if not (d / "labels_v2.parquet").exists():
            continue
        c = pd.read_parquet(d / "commits.parquet", columns=["sha", "buggy", "labelled", "is_fix"])
        c = c.merge(pd.read_parquet(d / "labels_v2.parquet")[["sha", "buggy_v2"]], on="sha").set_index("sha")
        lab = c[c.labelled]
        n["commits"] += len(lab)
        n["buggy_v1"] += int(lab.buggy.sum())
        n["buggy_v2"] += int(lab.buggy_v2.sum())
        n["both"] += int((lab.buggy & lab.buggy_v2).sum())
        pairs = pd.read_parquet(d / "stated_causes.parquet")
        pairs = pairs[pairs.fix.isin(c.index)]
        if pairs.empty:
            continue
        v1 = pd.read_parquet(d / "szz.parquet").groupby("fix").origin.apply(set).to_dict()
        links = pd.read_parquet(d / "szz_v2.parquet")
        v2 = links[links.kept].groupby("fix").origin.apply(set).to_dict()
        reasons = pd.read_parquet(d / "fixes_v2.parquet").set_index("fix").reasons.to_dict()
        for fix, g in pairs.groupby("fix"):
            for o in set(g.origin) & set(lab.index):
                recall["v1"].append(bool(lab.buggy[o]))
                recall["v2"].append(bool(lab.buggy_v2[o]))
            for name, traced in (("v1", v1), ("v2", v2)):
                if fix in traced:
                    precision[name].append(len(traced[fix] & set(g.origin)) / len(traced[fix]))
            n["gt_fixes"] += 1
            n["gt_v1"] += bool(c.is_fix.get(fix, False))
            n["gt_v2"] += bool(set(reasons.get(fix, "").split(";")) - {"stated", ""})

    def mean(x):
        return round(sum(x) / len(x), 3) if x else None

    return {
        "labelled_commits": n["commits"],
        "buggy_rate": {
            "v1": round(n["buggy_v1"] / n["commits"], 3),
            "v2": round(n["buggy_v2"] / n["commits"], 3),
        },
        "buggy_in_both": n["both"],
        "stated_cause_labelled_buggy": {
            "v1": mean(recall["v1"]),
            "v2": mean(recall["v2"]),
            "n": len(recall["v1"]),
        },
        "precision_of_szz_origins": {
            "v1": mean(precision["v1"]),
            "v2": mean(precision["v2"]),
            "fixes_v1": len(precision["v1"]),
            "fixes_v2": len(precision["v2"]),
        },
        # the v2 count leaves out the rule that uses the stated cause itself
        "fix_recognised": {
            "v1": round(n["gt_v1"] / max(n["gt_fixes"], 1), 3),
            "v2": round(n["gt_v2"] / max(n["gt_fixes"], 1), 3),
        },
    }
