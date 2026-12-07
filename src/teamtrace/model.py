"""Just-in-time defect prediction: is this commit going to need a bug fix later?

Two validation schemes are reported:
  - cross-project: projects are split into 10 groups; each group is scored by a model that never saw it;
  - time-wise: a model trained on commits before 2021 scores commits from 2021 on.
Feature groups are also compared on their own (code, history, team, review) to see what the team adds.
"""

import json
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from teamtrace.config import OUT, ROOT
from teamtrace.extras import PERCENTILE_COLS, check_szz
from teamtrace.github import review_features

MODEL_DIR = ROOT / "work" / "model"

GROUPS = {
    "code": [
        "la",
        "ld",
        "nf",
        "nm",
        "entropy",
        "new_files",
        "cc_delta",
        "cc_max",
        "complex_added",
        "long_added",
        "is_fix",
    ],
    "history": ["file_age_days", "nuc", "ndev_files", "recent_fix_files", "recent_fixes"],
    "author": ["exp", "mod_exp", "file_exp", "newcomer"],
    "team": [
        "mod_devs",
        "mod_top_share",
        "mod_top3_share",
        "author_share",
        "author_is_main",
        "owner_changed",
        "mod_orphan",
        "team_core",
        "team_dispersed",
    ],
    "review": ["in_pr", "n_reviewers", "approved", "main_reviewed"],
    # from `teamtrace extras`
    "change": ["tests_changed", "missed_cochange"],
    "relative": [f"{c}_pct" for c in PERCENTILE_COLS],
}
LOG = {
    "la",
    "ld",
    "nf",
    "nuc",
    "ndev_files",
    "exp",
    "mod_exp",
    "recent_fixes",
    "mod_devs",
    "file_age_days",
    "cc_max",
    "tests_changed",
    "missed_cochange",
}


def read_commits(project_dir) -> pd.DataFrame:
    """A project's commit table, with the columns from `teamtrace extras` when they exist."""
    df = pd.read_parquet(project_dir / "commits.parquet")
    for name in ("extra.parquet", "labels_v2.parquet"):
        if (project_dir / name).exists():
            df = df.merge(pd.read_parquet(project_dir / name), on="sha", how="left")
    stated = project_dir / "stated_causes.parquet"
    df["stated_origin"] = df.sha.isin(set(pd.read_parquet(stated).origin)) if stated.exists() else False
    return df


def load_dataset(with_reviews: bool = True) -> pd.DataFrame:
    parts = []
    for path in sorted(OUT.glob("*/commits.parquet")):
        df = read_commits(path.parent)
        if df.empty:
            continue
        if with_reviews:
            emails = (
                json.loads((path.parent / "emails.json").read_text())
                if (path.parent / "emails.json").exists()
                else {}
            )
            df = review_features(df, path.parent.name, emails)
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    for c in ("gh", "pr_era", "in_pr", "approved", "main_reviewed"):
        df[c] = df[c].fillna(False).astype(bool) if c in df else False
    for c in ("n_reviews", "n_reviewers"):
        df[c] = df[c].fillna(0).astype(int) if c in df else 0
    df["team_core"] = df.team_type == "core"
    df["team_dispersed"] = df.team_type == "dispersed"
    for c in sum(GROUPS.values(), []):
        if c not in df:
            df[c] = 0
    return df


def matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    X = df[cols].astype(float).fillna(0.0).copy()
    for c in cols:
        if c in LOG:
            X[c] = np.log1p(X[c].clip(lower=0))
        if c == "cc_delta":
            X[c] = np.sign(X[c]) * np.log1p(X[c].abs())
    return X.values


def save_model(model, cols: list[str], name: str) -> None:
    (MODEL_DIR / f"{name}.pkl").write_bytes(pickle.dumps({"model": model, "cols": cols}))


def load_model(name: str) -> dict | None:
    path = MODEL_DIR / f"{name}.pkl"
    return pickle.loads(path.read_bytes()) if path.exists() else None


def recall_at_effort(y, score, effort, share=0.2) -> float:
    """Share of buggy commits found when reviewing commits in order of risk per changed line,
    until `share` of all changed lines has been read (the usual effort-aware measure)."""
    order = np.argsort(-score / effort)
    cum = np.cumsum(effort[order]) / effort.sum()
    return float(y[order][cum <= share].sum() / max(y.sum(), 1))


def scores(y, p, effort) -> dict:
    top = p >= np.quantile(p, 0.9)
    return {
        "auc": round(roc_auc_score(y, p), 3),
        "pr_auc": round(average_precision_score(y, p), 3),
        "base_rate": round(float(y.mean()), 3),
        "precision_top10": round(float(y[top].mean()), 3),
        "recall_20pct_effort": round(recall_at_effort(y, p, effort), 3),
        "brier": round(brier_score_loss(y, p), 4),
    }


def make_model(kind: str):
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0
    )


def cross_project(df, cols, kind, y=None) -> np.ndarray:
    p = np.zeros(len(df))
    X, g = matrix(df, cols), df.project.values
    y = df.buggy.values.astype(int) if y is None else y
    for tr, te in GroupKFold(n_splits=min(10, df.project.nunique())).split(X, y, g):
        p[te] = make_model(kind).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def per_project_auc(df, p) -> dict:
    auc = [roc_auc_score(g.buggy, p[g.index]) for _n, g in df.groupby("project") if 0 < g.buggy.mean() < 1]
    q = np.quantile(auc, [0.1, 0.25, 0.5, 0.75, 0.9]).round(3)
    return dict(zip(["p10", "p25", "median", "p75", "p90"], q.tolist(), strict=True))


def training_set(min_year: int, labels: str = "v1") -> pd.DataFrame:
    df = load_dataset()
    df = df[df.labelled & ~df.large & (df.ts >= pd.Timestamp(f"{min_year}-01-01").timestamp())]
    if labels == "v2":
        if "buggy_v2" not in df or df.buggy_v2.isna().any():
            raise SystemExit("labels v2 are missing for some projects; run `teamtrace relabel` first")
        df = df.assign(buggy=df.buggy_v2.fillna(False).astype(bool), first_fix_ts=df.first_fix_ts_v2)
    return df.reset_index(drop=True)


def label_check(min_year: int = 2012) -> dict:
    """Trains the same model on both label versions and scores each on a target neither of them defines:
    the commits that a later fix message names as the cause of the bug."""
    df = training_set(min_year)
    base = sum((GROUPS[k] for k in ("code", "history", "author", "team", "change", "relative")), [])
    gt_projects = df.groupby("project").stated_origin.transform("any")
    sub = df[gt_projects].index.values
    labels = {"v1": df.buggy.values.astype(int), "v2": df.buggy_v2.fillna(False).values.astype(int)}
    res = {
        "commits": len(df),
        "buggy_rate": {k: round(float(v.mean()), 3) for k, v in labels.items()},
        "stated_origins": int(df.stated_origin.sum()),
        "stated_projects": int(df[gt_projects].project.nunique()),
    }
    for name, y in labels.items():
        p = cross_project(df, base, "boosting", y)
        res[f"trained_on_{name}"] = {
            "auc_v1_labels": round(roc_auc_score(labels["v1"], p), 3),
            "auc_v2_labels": round(roc_auc_score(labels["v2"], p), 3),
            "auc_stated_origins": round(roc_auc_score(df.stated_origin.values[sub], p[sub]), 3),
            "stated_origins_in_top10": round(
                float(df.stated_origin.values[sub][p[sub] >= np.quantile(p[sub], 0.9)].sum())
                / df.stated_origin.values[sub].sum(),
                3,
            ),
        }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / "label_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


def train_and_evaluate(min_year: int = 2012, labels: str = "v2") -> dict:
    df = training_set(min_year, labels)
    y, effort = df.buggy.values.astype(int), (df.la + df.ld).clip(lower=1).values
    old = sum((GROUPS[k] for k in ("code", "history", "author", "team")), [])
    base = old + GROUPS["change"] + GROUPS["relative"]
    res = {
        "labels": labels,
        "commits": len(df),
        "projects": int(df.project.nunique()),
        "buggy_rate": round(float(y.mean()), 3),
    }

    # 1. cross-project validation, both models, all non-review features
    oof = {}
    for kind in ("logistic", "boosting"):
        oof[kind] = cross_project(df, base, kind)
        res[f"cross_project_{kind}"] = scores(y, oof[kind], effort)
    res["per_project_auc"] = per_project_auc(df, oof["boosting"])
    # the usual effort-aware baseline: smallest commits first, no model
    res["smallest_first_recall_20pct_effort"] = round(recall_at_effort(y, np.ones(len(y)), effort), 3)

    # 2. feature groups on their own and without some groups (boosting, cross-project)
    res["groups"] = {}
    for name, cols in [
        ("code", GROUPS["code"]),
        ("history+author", GROUPS["history"] + GROUPS["author"]),
        ("team", GROUPS["team"]),
        ("tests+co-change", GROUPS["change"]),
        ("without new features", old),
        ("without percentiles", old + GROUPS["change"]),
        ("all but team", [c for c in base if c not in GROUPS["team"]]),
    ]:
        res["groups"][name] = scores(y, cross_project(df, cols, "boosting"), effort)

    # 3. time-wise validation. "known labels" only counts fixes made before the cut-off as bugs in the
    # training data, which is what a model built on that date would have had.
    cut = pd.Timestamp("2021-01-01").timestamp()
    tr, te = (df.ts < cut).values, (df.ts >= cut).values
    known = (df.buggy & (df.first_fix_ts < cut)).values.astype(int)
    for name, labels in [("time_split", y), ("time_split_known_labels", known)]:
        m = make_model("boosting").fit(matrix(df[tr], base), labels[tr])
        res[name] = scores(y[te], m.predict_proba(matrix(df[te], base))[:, 1], effort[te])
    res["time_split_known_labels"]["train_buggy_rate_known"] = round(float(known[tr].mean()), 3)
    res["time_split_known_labels"]["train_buggy_rate_final"] = round(float(y[tr].mean()), 3)

    # 4. reviews: only commits from the pull-request era of projects with GitHub data
    rv = df[df.gh & df.pr_era].reset_index(drop=True)
    if len(rv) > 1000 and rv.project.nunique() >= 5:
        yr, er = rv.buggy.values.astype(int), (rv.la + rv.ld).clip(lower=1).values
        res["review_subset"] = {
            "commits": len(rv),
            "projects": int(rv.project.nunique()),
            "without_review": scores(yr, cross_project(rv, base, "boosting"), er),
            "with_review": scores(yr, cross_project(rv, base + GROUPS["review"], "boosting"), er),
            "bug_rate": {
                "not in a PR": round(float(rv[~rv.in_pr].buggy.mean()), 3),
                "PR, no review": round(float(rv[rv.in_pr & (rv.n_reviewers == 0)].buggy.mean()), 3),
                "PR, reviewed": round(float(rv[rv.n_reviewers > 0].buggy.mean()), 3),
                "reviewed by module's main contributor": round(float(rv[rv.main_reviewed].buggy.mean()), 3),
            },
        }

    # 5. plain rates for the team signals (same story as the thesis, now per commit)
    res["bug_rate"] = {
        "team_type": df.groupby("team_type").buggy.mean().round(3).to_dict(),
        "author_is_main": df.groupby("author_is_main").buggy.mean().round(3).to_dict(),
        "mod_orphan": df.groupby("mod_orphan").buggy.mean().round(3).to_dict(),
        "newcomer": df.groupby("newcomer").buggy.mean().round(3).to_dict(),
        "tests_changed": df.groupby(df.tests_changed > 0).buggy.mean().round(3).to_dict(),
        "missed_cochange": df.groupby(df.missed_cochange.clip(upper=2)).buggy.mean().round(3).to_dict(),
    }

    res["szz_check"] = check_szz()

    # final explainable model on everything, used for explanations and the web UI
    final = make_model("logistic").fit(matrix(df, base), y)
    coef = final[-1].coef_[0]
    res["logistic_coefficients"] = dict(
        sorted(zip(base, np.round(coef, 3), strict=True), key=lambda kv: -abs(kv[1]))
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_model(final, base, "logistic")
    booster = make_model("boosting").fit(matrix(df, base), y)
    save_model(booster, base, "boosting")
    df.assign(risk=oof["boosting"], risk_logistic=oof["logistic"])[
        ["project", "sha", "risk", "risk_logistic"]
    ].to_parquet(MODEL_DIR / "oof_scores.parquet", index=False)
    (MODEL_DIR / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    return res
