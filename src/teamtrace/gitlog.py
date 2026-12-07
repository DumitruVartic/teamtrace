"""Reading the Git history: clone, commit log with per-file line counts, author identities."""

import os
import re
import subprocess
from dataclasses import dataclass, field

from teamtrace.config import Project

# `git clone` fails on repositories that use Git LFS when git-lfs is not installed;
# LFS only holds images and data, so the smudge filter is disabled for our clones.
GIT_ENV = dict(
    os.environ,
    GIT_CONFIG_COUNT="3",
    GIT_CONFIG_KEY_0="filter.lfs.process",
    GIT_CONFIG_VALUE_0="",
    GIT_CONFIG_KEY_1="filter.lfs.smudge",
    GIT_CONFIG_VALUE_1="cat",
    GIT_CONFIG_KEY_2="filter.lfs.required",
    GIT_CONFIG_VALUE_2="false",
)

BOT = re.compile(
    r"(\[bot\]|-bot\b|\bbot@|dependabot|renovate|pre-commit-ci|github-actions|allcontributors)", re.I
)
SEP, REC = "\x1f", "\x1e"


def git(repo, *args, check=True) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, env=GIT_ENV)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])}: {r.stderr.decode(errors='replace')[:300]}")
    return r.stdout.decode("utf-8", errors="replace")


def clone(project: Project) -> None:
    if (project.clone_dir / ".git").exists():
        return
    project.clone_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "git",
            "clone",
            "-q",
            "--no-tags",
            "--single-branch",
            f"https://github.com/{project.repo}.git",
            str(project.clone_dir),
        ],
        check=True,
        env=GIT_ENV,
    )


@dataclass
class Commit:
    sha: str
    author: str  # canonical identity, filled in by Identities
    name: str
    email: str
    ts: int
    subject: str
    files: list[tuple[str, str | None, int, int]] = field(
        default_factory=list
    )  # (path, old path, added, deleted)


def _split_rename(path: str) -> tuple[str, str | None]:
    """numstat writes renames as `dir/{old => new}/f.py` or `old.py => new.py`."""
    if " => " not in path:
        return path, None
    m = re.match(r"(.*)\{(.*) => (.*)\}(.*)", path)
    if m:
        pre, old, new, post = m.groups()
        join = lambda mid: re.sub("/+", "/", f"{pre}{mid}{post}")  # noqa: E731
        return join(new), join(old)
    old, new = path.split(" => ")
    return new, old


def read_log(repo, rev: str = "HEAD") -> list[Commit]:
    """All non-merge commits reachable from `rev`, oldest first."""
    out = git(
        repo,
        "log",
        rev,
        "--no-merges",
        "--reverse",
        "-M",
        "--numstat",
        f"--format={REC}%H{SEP}%an{SEP}%ae{SEP}%at{SEP}%s",
    )
    commits = []
    for block in out.split(REC)[1:]:
        head, _, body = block.partition("\n")
        sha, name, email, ts, subject = head.split(SEP, 4)
        c = Commit(sha, "", name, email.lower(), int(ts), subject)
        for line in body.splitlines():
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            a, d, p = parts
            new, old = _split_rename(p)
            c.files.append((new, old, int(a) if a != "-" else 0, int(d) if d != "-" else 0))
        commits.append(c)
    return commits


class Identities:
    """Merges author aliases that share an e-mail or a full (multi-word) name."""

    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, k):
        self.parent.setdefault(k, k)
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    @staticmethod
    def norm_name(n: str) -> str:
        return " ".join(re.sub(r"[^\w\s]", " ", n.lower()).split())

    def add(self, name, email):
        e = f"e:{email}"
        self.find(e)
        n = self.norm_name(name)
        if len(n.split()) >= 2:
            self.union(e, f"n:{n}")
        local = email.split("@")[0]
        if email.endswith("users.noreply.github.com"):  # 12345+login@users.noreply.github.com
            self.union(e, f"gh:{local.split('+')[-1].lower()}")


def canonical_authors(commits: list[Commit]) -> list[Commit]:
    """Drops bot commits and replaces the author field with a stable identity."""
    ids = Identities()
    kept = [c for c in commits if not BOT.search(c.name) and not BOT.search(c.email)]
    for c in kept:
        ids.add(c.name, c.email)
    for c in kept:
        c.author = ids.find(f"e:{c.email}")
    return kept


def is_fix(subject: str) -> bool:
    """Same rule as in the thesis: a fix keyword, after dropping the `Fixed #123 --` ticket prefix,
    and no sign of a documentation, style or test-only change."""
    rest = TICKET_PREFIX.sub("", subject.strip())
    return bool(FIX.search(rest)) and not NOT_FIX.search(subject)


FIX = re.compile(
    r"\b(fix(e[sd])?|fixing|bug(s|fix)?|regression|crash(es|ed)?|incorrect(ly)?|wrong(ly)?|broken|"
    r"error|exception|fail(s|ed|ure)?|segfault|leak)\b",
    re.I,
)
NOT_FIX = re.compile(
    r"(\btypos?\b|\bdocs?\b|doc'd|documentation|docstring|\blint|flake8|pep ?8|isort|\bblack\b|\bruff\b|mypy|"
    r"\bstyle\b|codestyle|code style|\btests\b|test import|whitespace|spelling|\bcomments?\b|release note|"
    r"changelog|pre-commit|\bwarnings?\b|deprecat|^(DOC|MNT|MAINT|CI|TST|BLD)\b)",
    re.I,
)
TICKET_PREFIX = re.compile(r"^(Fixed|Refs|Fixes|Fix)\s+#\d+\s*(--|-|:)\s*", re.I)
TICKET = re.compile(r"(?:#|\bgh-|\bissue\s+)(\d{1,6})\b", re.I)
