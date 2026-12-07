"""Commit-level features with team context taken from the months before each commit.

The history is replayed in chronological order. For every commit that touches source code we first read the
state accumulated so far (who worked on the files and modules, how experienced the author is, recent fixes),
then add the commit to that state. Nothing from the future leaks into a commit's features.
"""

import math
from collections import Counter, defaultdict, deque

from teamtrace.config import CONTEXT_DAYS, CORE_SHARE, DAY, MAX_FILES, ORPHAN_IDLE_DAYS, OWNER_SHARE
from teamtrace.gitlog import Commit, is_fix
from teamtrace.modules import ModuleMap

W0, W1, W2 = CONTEXT_DAYS * DAY, 2 * CONTEXT_DAYS * DAY, 4 * CONTEXT_DAYS * DAY  # 6, 12 and 24 months


class ModuleWindow:
    """Lines written per author in a module, split into the last 6 months, 6-12 months ago and 12-24 months ago."""

    def __init__(self):
        self.q = [deque(), deque(), deque()]
        self.c = [Counter(), Counter(), Counter()]

    def advance(self, now: int):
        for i, limit in enumerate((W0, W1, W2)):
            q = self.q[i]
            while q and now - q[0][0] > limit:
                ts, author, lines = q.popleft()
                self.c[i][author] -= lines
                if self.c[i][author] <= 0:
                    del self.c[i][author]
                if i < 2:
                    self.q[i + 1].append((ts, author, lines))
                    self.c[i + 1][author] += lines

    def add(self, ts: int, author: str, lines: int):
        self.q[0].append((ts, author, lines))
        self.c[0][author] += lines

    def recent(self) -> Counter:
        return self.c[0]

    def long(self) -> Counter:
        return self.c[0] + self.c[1] + self.c[2]


def team_type(top1: float, top3: float) -> str:
    if top1 >= OWNER_SHARE:
        return "owner"
    if top3 >= CORE_SHARE:
        return "core"
    return "dispersed"


def module_context(win: ModuleWindow, author: str, last_active: dict, now: int) -> dict:
    rec = win.recent()
    total = sum(rec.values())
    top = rec.most_common(3)
    prev_top = win.c[1].most_common(1)
    long_top = win.long().most_common(1)
    long_total = sum(win.long().values())
    ctx = {
        "mod_devs": len(rec),
        "mod_lines": total,
        "mod_top_share": top[0][1] / total if total else 0.0,
        "mod_top3_share": sum(n for _a, n in top) / total if total else 0.0,
        "author_share": rec.get(author, 0) / total if total else 0.0,
        "mod_main": top[0][0] if top else None,
        "author_is_main": bool(top) and top[0][0] == author,
        "owner_changed": bool(top and prev_top) and top[0][0] != prev_top[0][0],
        "mod_orphan": False,
    }
    ctx["team_type"] = team_type(ctx["mod_top_share"], ctx["mod_top3_share"]) if total else "new"
    if long_top and long_total and long_top[0][1] / long_total >= 0.4:
        main = long_top[0][0]
        ctx["mod_orphan"] = main != author and now - last_active.get(main, 0) > ORPHAN_IDLE_DAYS * DAY
    return ctx


def entropy(lines: list[int]) -> float:
    tot = sum(lines)
    if tot == 0 or len(lines) < 2:
        return 0.0
    h = -sum(n / tot * math.log2(n / tot) for n in lines if n)
    return h / math.log2(len(lines))


def build(commits: list[Commit], modules: ModuleMap, metrics: dict[str, dict] | None = None):
    """Returns (rows, windows, last_active): one feature row per source commit plus the final module state."""
    metrics = metrics or {}
    author_n, author_mod = Counter(), Counter()
    author_files: dict[str, set] = defaultdict(set)
    last_active: dict[str, int] = {}
    file_first: dict[str, int] = {}
    file_authors: dict[str, set] = defaultdict(set)
    file_changes = Counter()
    file_fixes: dict[str, deque] = defaultdict(deque)
    windows: dict[str, ModuleWindow] = defaultdict(ModuleWindow)
    rows = []

    for c in commits:
        src = [(p, o, a, d, modules.module(p)) for p, o, a, d in c.files]
        src = [x for x in src if x[4] is not None]
        if not src:
            last_active[c.author] = c.ts
            continue
        for p, o, *_ in src:  # carry file history across renames
            if o and o in file_first and p not in file_first:
                file_first[p] = file_first.pop(o)
                file_authors[p] = file_authors.pop(o)
                file_changes[p] = file_changes.pop(o)
                file_fixes[p] = file_fixes.pop(o, deque())
                for fs in author_files.values():
                    if o in fs:
                        fs.add(p)

        lines_by_mod = Counter()
        for _p, _o, a, d, m in src:
            lines_by_mod[m] += a + d
        main = lines_by_mod.most_common(1)[0][0]
        for m in lines_by_mod:
            windows[m].advance(c.ts)
        fix = is_fix(c.subject)
        paths = [p for p, *_ in src]
        for p in paths:
            q = file_fixes[p]
            while q and c.ts - q[0] > W0:
                q.popleft()

        prior_authors = set().union(*(file_authors[p] for p in paths)) - {c.author}
        known = [p for p in paths if p in file_first]
        row = {
            "sha": c.sha,
            "ts": c.ts,
            "author": c.author,
            "subject": c.subject[:200],
            "main_module": main,
            "modules": ";".join(sorted(lines_by_mod)),
            "paths": ";".join(paths[:50]),
            "la": sum(a for _p, _o, a, _d, _m in src),
            "ld": sum(d for _p, _o, _a, d, _m in src),
            "nf": len(src),
            "nm": len(lines_by_mod),
            "entropy": entropy([a + d for _p, _o, a, d, _m in src]),
            "is_fix": fix,
            "large": len(c.files) > MAX_FILES,
            "new_files": sum(p not in file_first for p in paths) / len(paths),
            "file_age_days": (sum(c.ts - file_first[p] for p in known) / len(known) / DAY) if known else 0.0,
            "nuc": sum(file_changes[p] for p in paths),
            "ndev_files": len(prior_authors),
            "exp": author_n[c.author],
            "mod_exp": author_mod[(c.author, main)],
            "file_exp": sum(p in author_files[c.author] for p in paths) / len(paths),
            "newcomer": author_n[c.author] < 10,
            "recent_fix_files": sum(bool(file_fixes[p]) for p in paths) / len(paths),
            "recent_fixes": sum(len(file_fixes[p]) for p in paths),
        }
        row.update(module_context(windows[main], c.author, last_active, c.ts))
        row.update(metrics.get(c.sha, {}))
        rows.append(row)

        # update the state with this commit
        author_n[c.author] += 1
        last_active[c.author] = c.ts
        for m, n in lines_by_mod.items():
            author_mod[(c.author, m)] += 1
            windows[m].add(c.ts, c.author, n)
        for p in paths:
            file_first.setdefault(p, c.ts)
            file_authors[p].add(c.author)
            file_changes[p] += 1
            author_files[c.author].add(p)
            if fix:
                file_fixes[p].append(c.ts)
    return rows, windows, last_active


def orphans(windows: dict[str, ModuleWindow], last_active: dict, now: int) -> list[dict]:
    """Modules whose main contributor of the last two years has been inactive for six months or more,
    with the active people who know the module best as candidates."""
    out = []
    for m, win in windows.items():
        win.advance(now)
        long = win.long()
        total = sum(long.values())
        if not total:
            continue
        main, n = long.most_common(1)[0]
        idle = (now - last_active.get(main, 0)) / DAY
        if n / total < 0.4 or idle < ORPHAN_IDLE_DAYS:
            continue
        active = [
            (a, k)
            for a, k in long.most_common()
            if a != main and now - last_active.get(a, 0) <= ORPHAN_IDLE_DAYS * DAY
        ]
        out.append(
            {
                "module": m,
                "main_author": main,
                "main_share": n / total,
                "idle_days": int(idle),
                "lines_2y": total,
                "candidates": [{"author": a, "share": k / total} for a, k in active[:3]],
            }
        )
    return sorted(out, key=lambda r: -r["lines_2y"])
