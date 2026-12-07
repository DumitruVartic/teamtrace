"""Explanations: which risk factors were present when a commit was written, compared with the project's norm.

This does not prove why a bug happened. It lists the ways in which the commit was unusual for its project
(and the model's view of how much each factor raises the risk), so a person can check them.
"""

import json
import os
import re

import pandas as pd

from teamtrace.config import OUT
from teamtrace.model import MODEL_DIR, load_model, matrix, read_commits

# feature -> (how to describe a high value, unit); only factors a maintainer can act on or check
FACTORS = {
    "mod_devs": ("people changed this module in the previous 6 months", "{:.0f}"),
    "mod_top_share": ("share of the module's recent changes written by its main contributor", "{:.0%}"),
    "author_share": ("share of the module's recent changes written by this author", "{:.0%}"),
    "mod_exp": ("earlier commits of the author in this module", "{:.0f}"),
    "exp": ("earlier commits of the author in the project", "{:.0f}"),
    "file_exp": ("share of the changed files the author had touched before", "{:.0%}"),
    "nf": ("file(s) changed", "{:.0f}"),
    "nm": ("module(s) changed", "{:.0f}"),
    "la": ("lines added", "{:.0f}"),
    "ndev_files": ("people who had changed these files before", "{:.0f}"),
    "recent_fixes": ("bug fixes in these files during the previous 6 months", "{:.0f}"),
    "complex_added": ("new function(s) with cyclomatic complexity above 10", "{:.0f}"),
    "long_added": ("new function(s) longer than 60 lines", "{:.0f}"),
    "missed_cochange": ("file(s) that usually change with these ones were left out", "{:.0f}"),
}
LOW_IS_RISKY = {"mod_top_share", "author_share", "mod_exp", "exp", "file_exp"}


class Explainer:
    def __init__(self, project: str):
        self.project = project
        self.df = read_commits(OUT / project)
        self.links = pd.read_parquet(OUT / project / "szz.parquet")
        self.authors = json.loads((OUT / project / "authors.json").read_text())
        self.orphans = json.loads((OUT / project / "orphans.json").read_text())
        if os.environ.get("TEAMTRACE_PSEUDONYMS"):
            self._use_pseudonyms()
        self.norm = self.df[~self.df.large]
        self.model = load_model("logistic")
        scores = MODEL_DIR / "oof_scores.parquet"
        self.scores = (
            pd.read_parquet(scores).query("project == @project").set_index("sha") if scores.exists() else None
        )

    def _use_pseudonyms(self):
        """P1, P2, ... in order of the first commit, for screenshots and reports that leave the team."""
        order = self.df.drop_duplicates("author").author
        self.authors = {a: f"P{i}" for i, a in enumerate(order, 1)}
        for o in self.orphans:
            o["main_name"] = self.authors.get(o["main_author"], "P?")
            for c in o["candidates"]:
                c["name"] = self.authors.get(c["author"], "P?")

    def commit(self, sha: str) -> pd.Series:
        hit = self.df[self.df.sha.str.startswith(sha)]
        if hit.empty:
            raise KeyError(f"commit {sha} is not a source commit of {self.project}")
        return hit.iloc[0]

    def percentile(self, col: str, value: float) -> float:
        return float((self.norm[col] < value).mean() * 100 + (self.norm[col] == value).mean() * 50)

    def risk(self, row: pd.Series) -> float | None:
        if self.scores is not None and row.sha in self.scores.index:
            return float(self.scores.loc[row.sha, "risk"])
        if self.model:
            X = matrix(
                row.to_frame().T.assign(
                    team_core=row.team_type == "core", team_dispersed=row.team_type == "dispersed"
                ),
                self.model["cols"],
            )
            return float(self.model["model"].predict_proba(X)[0, 1])
        return None

    def contributions(self, row: pd.Series) -> dict[str, float]:
        """Logistic model: coefficient times the standardized value, i.e. the push of each feature on the log-odds."""
        if not self.model:
            return {}
        frame = row.to_frame().T.assign(
            team_core=row.team_type == "core", team_dispersed=row.team_type == "dispersed"
        )
        pipe, cols = self.model["model"], self.model["cols"]
        z = pipe[0].transform(matrix(frame, cols))[0]
        return dict(zip(cols, z * pipe[-1].coef_[0], strict=True))

    def factors(self, row: pd.Series) -> list[dict]:
        out = []
        for col, (label, fmt) in FACTORS.items():
            if col not in row:
                continue
            v = float(row[col]) if pd.notna(row[col]) else 0.0
            pct = self.percentile(col, v)
            unusual = pct <= 10 if col in LOW_IS_RISKY else pct >= 90
            if unusual:
                med = float(self.norm[col].median())
                out.append(
                    {
                        "feature": col,
                        "text": f"{fmt.format(v)} {label} (project median {fmt.format(med)})",
                        "percentile": round(pct),
                    }
                )
        if row.mod_orphan:
            out.append(
                {
                    "feature": "mod_orphan",
                    "text": "the module's long-time main contributor had been inactive for 6+ months",
                    "percentile": None,
                }
            )
        if row.owner_changed:
            out.append(
                {
                    "feature": "owner_changed",
                    "text": "the module's main contributor changed in the last half-year",
                    "percentile": None,
                }
            )
        if row.newcomer:
            out.append(
                {
                    "feature": "newcomer",
                    "text": "the author had fewer than 10 earlier commits in the project",
                    "percentile": None,
                }
            )
        if row.team_type == "dispersed":
            out.append(
                {
                    "feature": "team_dispersed",
                    "text": "no person or small core wrote most of the module's recent changes",
                    "percentile": None,
                }
            )
        contrib = self.contributions(row)
        for f in out:
            key = {"team_dispersed": "team_dispersed"}.get(f["feature"], f["feature"])
            f["push"] = round(float(contrib.get(key, 0.0)), 2)
        return sorted(out, key=lambda f: -f["push"])

    def describe(self, sha: str) -> dict:
        row = self.commit(sha)
        fixes = self.links[self.links.origin == row.sha].drop_duplicates("fix")
        return {
            "sha": row.sha,
            "subject": row.subject,
            "author": self.authors.get(row.author, row.author),
            "date": pd.Timestamp(row.ts, unit="s").strftime("%Y-%m-%d"),
            "module": row.main_module,
            "team_type": row.team_type,
            "risk": self.risk(row),
            "buggy": bool(row.buggy),
            "fixed_by": [{"sha": f, "subject": self._subject(f)} for f in fixes.fix],
            "factors": self.factors(row),
        }

    def _subject(self, sha: str) -> str:
        hit = self.df[self.df.sha == sha]
        return hit.subject.iloc[0] if len(hit) else ""

    def find_fixes(self, ref: str) -> list[str]:
        """A ticket number (e.g. 33902) or a sha prefix of a fixing commit."""
        if re.fullmatch(r"#?\d{1,6}", ref):
            n = ref.lstrip("#")
            hit = self.df[self.df.subject.str.contains(rf"#{n}\b", regex=True)]
            return [s for s in hit.sha if s in set(self.links.fix)]
        return [s for s in set(self.links.fix) if s.startswith(ref)]

    def bug(self, ref: str) -> list[dict]:
        """For a fix: the commits that wrote the lines it changed, each with its risk factors."""
        out = []
        for fix in self.find_fixes(ref):
            origins = (
                self.links[self.links.fix == fix]
                .groupby("origin")
                .agg(lines=("lines", "sum"), paths=("path", lambda p: sorted(set(p))))
            )
            out.append(
                {
                    "fix": fix,
                    "subject": self._subject(fix),
                    "origins": [
                        dict(self.describe(o), lines=int(r.lines), paths=r.paths)
                        for o, r in origins.iterrows()
                        if (self.df.sha == o).any()
                    ],
                }
            )
        return out


def print_explanation(project: str, ref: str) -> None:
    ex = Explainer(project)
    bugs = ex.bug(ref)
    items = [o for b in bugs for o in b["origins"]] if bugs else [ex.describe(ref)]
    for b in bugs:
        print(f"fix {b['fix'][:10]}  {b['subject']}")
    for o in items:
        risk = f"{o['risk']:.2f}" if o["risk"] is not None else "n/a"
        print(
            f"\n  {o['sha'][:10]}  {o['date']}  {o['author']}  [{o['module']}, {o['team_type']}]  risk {risk}"
        )
        print(f"  {o['subject']}")
        for f in o["factors"]:
            print(f"    - {f['text']}" + (f"  (+{f['push']:.2f})" if f["push"] > 0 else ""))
        if not o["factors"]:
            print("    - nothing unusual for this project")


def print_orphans(project: str) -> None:
    for o in json.loads((OUT / project / "orphans.json").read_text()):
        cands = ", ".join(f"{c['name']} ({c['share']:.0%})" for c in o["candidates"]) or "nobody active"
        print(
            f"{o['module']:<28} main: {o['main_name']} ({o['main_share']:.0%}), idle {o['idle_days']} days -> {cands}"
        )
