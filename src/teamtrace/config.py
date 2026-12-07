"""Paths and analysis constants shared by all steps."""

import csv
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(os.environ.get("TEAMTRACE_HOME", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
CLONES = ROOT / "work" / "clones"
OUT = ROOT / "work" / "out"
PROJECTS_CSV = DATA / "projects.csv"

DAY = 86400
CONTEXT_DAYS = 180  # window used for team context before each commit
OWNER_SHARE = 0.60  # same thresholds as in the thesis
CORE_SHARE = 0.80
ORPHAN_IDLE_DAYS = 180  # main contributor inactive for this long -> module is orphaned
FOLLOW_UP_DAYS = 365  # commits younger than this at HEAD are not labelled
MAX_FILES = 100  # larger commits are treated as mass changes


@dataclass
class Project:
    name: str
    repo: str  # owner/name on GitHub
    package: str  # path of the main package inside the repository
    containers: list[str] = field(default_factory=list)  # dirs whose children are separate modules
    exclude: list[str] = field(default_factory=list)  # path fragments that are not source code

    @property
    def clone_dir(self) -> Path:
        return CLONES / self.name

    @property
    def out_dir(self) -> Path:
        return OUT / self.name


def load_projects(path: Path = PROJECTS_CSV) -> list[Project]:
    with open(path, newline="") as f:
        return [
            Project(
                name=r["name"],
                repo=r["repo"],
                package=r["package"].rstrip("/"),
                containers=[x for x in r.get("containers", "").split(";") if x],
                exclude=[x for x in r.get("exclude", "").split(";") if x],
            )
            for r in csv.DictReader(f)
        ]


def get_project(name: str) -> Project:
    for p in load_projects():
        if p.name == name:
            return p
    raise SystemExit(f"unknown project: {name} (see {PROJECTS_CSV})")
