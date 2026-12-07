"""Code metrics of the files a commit changes, computed with radon on the file content after the commit.

Each changed file is parsed once. The value "before" a commit is the value after the previous commit that
touched the same path, which is exact on a linear history and a close approximation with merges.
"""

import subprocess
import warnings

from radon.complexity import cc_visit

from teamtrace.gitlog import GIT_ENV, Commit
from teamtrace.modules import ModuleMap

MAX_BYTES = 400_000
LONG_FUNCTION = 60
COMPLEX_FUNCTION = 10


def file_metrics(src: str) -> dict | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # old code is full of invalid escape sequences
            blocks = cc_visit(src)
    except Exception:  # Python 2 code, syntax errors, odd encodings
        return None
    funcs = [b for b in blocks if b.letter in ("F", "M")]
    return {
        "cc": sum(b.complexity for b in funcs),
        "cc_max": max((b.complexity for b in funcs), default=0),
        "complex": sum(b.complexity > COMPLEX_FUNCTION for b in funcs),
        "long": sum(b.endline - b.lineno + 1 > LONG_FUNCTION for b in funcs),
    }


def _cat_blobs(repo, specs: list[str]) -> list[str | None]:
    """Contents of `rev:path` objects through one `git cat-file --batch` process."""
    proc = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "--batch"],
        input=("\n".join(specs) + "\n").encode(),
        capture_output=True,
        env=GIT_ENV,
    )
    data, pos, out = proc.stdout, 0, []
    for _ in specs:
        nl = data.index(b"\n", pos)
        header = data[pos:nl].decode(errors="replace").split()
        pos = nl + 1
        if len(header) < 3 or header[-1] == "missing":
            out.append(None)
            continue
        size = int(header[2])
        out.append(data[pos : pos + size].decode("utf-8", errors="replace") if size <= MAX_BYTES else None)
        pos += size + 1
    return out


def commit_metrics(repo, commits: list[Commit], modules: ModuleMap, chunk: int = 2000) -> dict[str, dict]:
    """sha -> summed deltas of complexity over the commit's source files."""
    todo = [(c.sha, path, old) for c in commits for path, old, _a, _d in c.files if modules.is_source(path)]
    last: dict[str, dict] = {}
    result: dict[str, dict] = {}
    for i in range(0, len(todo), chunk):
        part = todo[i : i + chunk]
        for (sha, path, old), src in zip(
            part, _cat_blobs(repo, [f"{s}:{p}" for s, p, _o in part]), strict=True
        ):
            after = file_metrics(src) if src is not None else None
            before = last.pop(old, None) if old else last.get(path)
            if after is not None:
                last[path] = after
            agg = result.setdefault(
                sha, {"cc_delta": 0, "cc_max": 0, "complex_added": 0, "long_added": 0, "parsed": 0}
            )
            if after is None:
                continue
            base = before or {"cc": 0, "complex": 0, "long": 0}
            agg["cc_delta"] += after["cc"] - base["cc"]
            agg["cc_max"] = max(agg["cc_max"], after["cc_max"])
            agg["complex_added"] += max(after["complex"] - base["complex"], 0)
            agg["long_added"] += max(after["long"] - base["long"], 0)
            agg["parsed"] += 1
    return result
