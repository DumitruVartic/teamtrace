"""SZZ: from a fixing commit back to the commits that wrote the lines it changed.

Compared with the plain algorithm, lines that are blank or comments are skipped, whitespace changes are
ignored (`blame -w`), and all hunks of a file are blamed in one `git blame` call.
"""

import re
from collections import defaultdict

from teamtrace.gitlog import Commit, git, is_fix
from teamtrace.modules import ModuleMap

HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@")
PORCELAIN = re.compile(r"^([0-9a-f]{40}) \d+ (\d+)")


def _meaningful(line: str) -> bool:
    s = line.strip()
    return bool(s) and not s.startswith("#") and s not in ('"""', "'''")


def removed_lines(repo, sha: str, path: str) -> list[int]:
    """Line numbers (in the parent revision) that the commit deleted or modified, without trivial lines."""
    diff = git(repo, "diff", "-U0", "-w", "--no-color", f"{sha}^", sha, "--", path, check=False)
    lines, cur = [], None
    for ln in diff.splitlines():
        m = HUNK.match(ln)
        if m:
            cur = int(m.group(1))
            continue
        if cur is None or ln.startswith("---"):
            continue
        if ln.startswith("-"):
            if _meaningful(ln[1:]):
                lines.append(cur)
            cur += 1
    return lines


def blame(repo, sha: str, path: str, lines: list[int]) -> dict[str, int]:
    """Commits that last touched the given lines of `path` in the parent of `sha`."""
    if not lines:
        return {}
    ranges = []
    for n in sorted(set(lines)):
        if ranges and n == ranges[-1][1] + 1:
            ranges[-1][1] = n
        else:
            ranges.append([n, n])
    args = [x for a, b in ranges for x in ("-L", f"{a},{b}")]
    out = git(repo, "blame", "-w", "--porcelain", *args, f"{sha}^", "--", path, check=False)
    found = defaultdict(int)
    for ln in out.splitlines():
        m = PORCELAIN.match(ln)
        if m:
            found[m.group(1)] += 1
    return found


def trace(repo, commits: list[Commit], modules: ModuleMap) -> list[dict]:
    """One row per (fix, origin commit, file) with the number of blamed lines."""
    known = {c.sha for c in commits}
    rows = []
    for c in commits:
        if not is_fix(c.subject):
            continue
        for path, _old, _a, deleted in c.files:
            if deleted == 0 or not modules.is_source(path):
                continue
            for origin, n in blame(repo, c.sha, path, removed_lines(repo, c.sha, path)).items():
                if origin in known and origin != c.sha:
                    rows.append({"fix": c.sha, "fix_ts": c.ts, "origin": origin, "path": path, "lines": n})
    return rows
