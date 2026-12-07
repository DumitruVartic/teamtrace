"""Small local web interface over the extracted data: projects, risky commits, orphaned modules, explanations."""

import json
from functools import lru_cache

import pandas as pd
from flask import Flask, abort, redirect, render_template, request, url_for
from markupsafe import Markup
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import DiffLexer

from teamtrace.config import OUT, get_project
from teamtrace.explain import Explainer
from teamtrace.gitlog import git
from teamtrace.model import MODEL_DIR, load_model, matrix


@lru_cache(maxsize=8)
def explainer(project: str) -> Explainer:
    return Explainer(project)


@lru_cache(maxsize=8)
def scored(project: str) -> pd.DataFrame:
    """Every source commit of the project with the boosting model's risk, including recent unlabelled ones."""
    df = explainer(project).df.copy()
    m = load_model("boosting")
    if m:
        frame = df.assign(team_core=df.team_type == "core", team_dispersed=df.team_type == "dispersed")
        df["risk"] = m["model"].predict_proba(matrix(frame, m["cols"]))[:, 1]
    else:
        df["risk"] = float("nan")
    df["date"] = pd.to_datetime(df.ts, unit="s").dt.strftime("%Y-%m-%d")
    return df


def projects() -> list[dict]:
    out = []
    for meta in sorted(OUT.glob("*/meta.json")):
        m = json.loads(meta.read_text())
        m["has_clone"] = get_project(m["project"]).clone_dir.exists()
        out.append(m)
    return out


def diff_html(project: str, sha: str) -> Markup | None:
    repo = get_project(project).clone_dir
    if not repo.exists():
        return None
    text = git(repo, "show", "--no-color", "--format=", "-U3", sha, check=False)
    if len(text) > 300_000:
        text = text[:300_000] + "\n... (diff truncated)\n"
    return Markup(highlight(text, DiffLexer(), HtmlFormatter(nowrap=False, cssclass="code")))


def create_app() -> Flask:
    app = Flask(__name__)

    @app.template_filter("pct")
    def pct(v):
        return "" if v is None or pd.isna(v) else f"{v:.0%}"

    @app.route("/")
    def index():
        res = MODEL_DIR / "results.json"
        return render_template(
            "index.html", projects=projects(), results=json.loads(res.read_text()) if res.exists() else None
        )

    @app.route("/p/<project>")
    def project(project):
        if not (OUT / project / "commits.parquet").exists():
            abort(404)
        df = scored(project)
        ex = explainer(project)
        recent = df[df.ts >= df.ts.max() - 365 * 86400].sort_values("risk", ascending=False).head(25)
        teams = (
            df[df.ts >= df.ts.max() - 180 * 86400]
            .groupby("main_module")
            .agg(
                commits=("sha", "size"),
                people=("author", "nunique"),
                risk=("risk", "mean"),
                team=("team_type", "last"),
            )
            .sort_values("risk", ascending=False)
            .head(20)
        )
        return render_template(
            "project.html",
            project=project,
            meta=json.loads((OUT / project / "meta.json").read_text()),
            recent=recent.to_dict("records"),
            teams=teams.reset_index().to_dict("records"),
            orphans=ex.orphans[:15],
            authors=ex.authors,
        )

    @app.route("/p/<project>/c/<sha>")
    def commit(project, sha):
        ex = explainer(project)
        try:
            info = ex.describe(sha)
        except KeyError:
            abort(404)
        row = scored(project).set_index("sha").loc[info["sha"]]
        info["risk"] = float(row.risk)
        return render_template(
            "commit.html",
            project=project,
            c=info,
            row=row,
            diff=diff_html(project, info["sha"]),
            css=HtmlFormatter(cssclass="code").get_style_defs(".code"),
        )

    @app.route("/p/<project>/search")
    def search(project):
        q = request.args.get("q", "").strip()
        if not q:
            return redirect(url_for("project", project=project))
        bugs = explainer(project).bug(q)
        if not bugs and len(q) >= 6:
            return redirect(url_for("commit", project=project, sha=q))
        return render_template("bug.html", project=project, q=q, bugs=bugs)

    return app
