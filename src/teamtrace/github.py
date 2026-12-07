"""Pull requests, reviews and linked issues from the GitHub GraphQL API (through the `gh` CLI).

Pages are appended to work/github/<project>/prs.jsonl together with the cursor, so an interrupted download
resumes where it stopped. The join with commits happens in `review_features`.
"""

import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from teamtrace.config import ROOT, Project, load_projects

GH_DIR = ROOT / "work" / "github"
QUERY = """
query($owner:String!, $name:String!, $cursor:String) {
  rateLimit { cost remaining resetAt }
  repository(owner:$owner, name:$name) {
    pullRequests(states:MERGED, first:50, after:$cursor, orderBy:{field:CREATED_AT, direction:ASC}) {
      totalCount
      pageInfo { hasNextPage endCursor }
      nodes {
        number createdAt mergedAt additions deletions
        author { login }
        mergedBy { login }
        mergeCommit { oid }
        commits(first:10) { nodes { commit { oid author { email user { login } } } } }
        reviews(first:20) { nodes { author { login } state } }
        closingIssuesReferences(first:3) { nodes { number labels(first:5) { nodes { name } } } }
      }
    }
  }
}
"""


_TOKEN = None


def _token() -> str:
    """The token of the logged-in `gh` user, read once per process."""
    global _TOKEN
    if _TOKEN is None:
        _TOKEN = subprocess.run(
            ["gh", "auth", "token"], capture_output=True, text=True, check=True
        ).stdout.strip()
    return _TOKEN


LABELS_QUERY = """
query($owner:String!, $name:String!) {
  repository(owner:$owner, name:$name) { labels(first:100) { nodes { name } } }
}
"""
ISSUES_QUERY = """
query($owner:String!, $name:String!, $cursor:String, $labels:[String!]) {
  rateLimit { cost remaining resetAt }
  repository(owner:$owner, name:$name) {
    issues(first:100, after:$cursor, labels:$labels, orderBy:{field:CREATED_AT, direction:ASC}) {
      totalCount
      pageInfo { hasNextPage endCursor }
      nodes { number createdAt closedAt state stateReason labels(first:10) { nodes { name } } }
    }
  }
}
"""
# labels that mark an issue as a bug report; names differ from project to project
BUG_LABEL_RE = re.compile(r"bug|defect|regression|crash|broken", re.I)
NOT_BUG_LABEL_RE = re.compile(r"not.?a.?bug|invalid|wontfix|won't fix|bugfix release|feature", re.I)


def _graphql(owner: str, name: str, cursor: str | None, query: str = QUERY, **extra) -> dict:
    body = json.dumps(
        {"query": query, "variables": {"owner": owner, "name": name, "cursor": cursor, **extra}}
    ).encode()
    msg = ""
    for attempt in range(6):
        req = urllib.request.Request(
            "https://api.github.com/graphql", data=body, headers={"Authorization": f"bearer {_token()}"}
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read())
            if "errors" not in data:
                return data["data"]
            msg = str(data["errors"])[:200]
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            msg = str(e)[:200]
        print(f"{time.strftime('%H:%M:%S')} [{owner}/{name}] retry {attempt + 1}: {msg[:120]}", flush=True)
        time.sleep(60 * (attempt + 1) if "rate limit" in msg.lower() or "403" in msg else 5 * (attempt + 1))
    raise RuntimeError(f"GitHub query failed for {owner}/{name}: {msg}")


def collect(project: Project) -> None:
    d = GH_DIR / project.name
    d.mkdir(parents=True, exist_ok=True)
    pages, state = d / "prs.jsonl", d / "state.json"
    st = json.loads(state.read_text()) if state.exists() else {"cursor": None, "done": False, "count": 0}
    if st["done"]:
        return
    owner, name = project.repo.split("/")
    while True:
        data = _graphql(owner, name, st["cursor"])
        prs = data["repository"]["pullRequests"]
        with open(pages, "a") as f:
            for pr in prs["nodes"]:
                f.write(json.dumps(pr) + "\n")
        st["count"] += len(prs["nodes"])
        st["total"] = prs["totalCount"]
        st["cursor"] = prs["pageInfo"]["endCursor"]
        st["done"] = not prs["pageInfo"]["hasNextPage"]
        state.write_text(json.dumps(st))
        rl = data["rateLimit"]
        if rl["remaining"] < 100:
            wait = max(0, pd.Timestamp(rl["resetAt"]).timestamp() - time.time()) + 30
            print(f"rate limit almost used, sleeping {wait / 60:.0f} min", flush=True)
            time.sleep(wait)
        if st["done"]:
            print(f"{time.strftime('%H:%M:%S')} [{project.name}] {st['count']} pull requests", flush=True)
            return


def collect_issues(project: Project) -> None:
    """Issues carrying a bug-like label, with the date they were opened (used to check SZZ origins)."""
    d = GH_DIR / project.name
    d.mkdir(parents=True, exist_ok=True)
    pages, state = d / "bug_issues.jsonl", d / "issues_state.json"
    owner, name = project.repo.split("/")
    if state.exists():
        st = json.loads(state.read_text())
    else:
        names = [
            lb["name"] for lb in _graphql(owner, name, None, LABELS_QUERY)["repository"]["labels"]["nodes"]
        ]
        labels = [n for n in names if BUG_LABEL_RE.search(n) and not NOT_BUG_LABEL_RE.search(n)]
        st = {"labels": labels, "cursor": None, "done": not labels, "count": 0}
        state.write_text(json.dumps(st))
    while not st["done"]:
        data = _graphql(owner, name, st["cursor"], ISSUES_QUERY, labels=st["labels"])
        issues = data["repository"]["issues"]
        with open(pages, "a") as f:
            for i in issues["nodes"]:
                f.write(json.dumps(i) + "\n")
        st["count"] += len(issues["nodes"])
        st["cursor"] = issues["pageInfo"]["endCursor"]
        st["done"] = not issues["pageInfo"]["hasNextPage"]
        state.write_text(json.dumps(st))
        if data["rateLimit"]["remaining"] < 100:
            time.sleep(max(0, pd.Timestamp(data["rateLimit"]["resetAt"]).timestamp() - time.time()) + 30)
    print(f"{time.strftime('%H:%M:%S')} [{project.name}] {st['count']} bug issues {st['labels']}", flush=True)


def load_bug_issues(project: str) -> dict[int, float]:
    """Issue number -> creation time, for a project whose issue download finished."""
    path, state = GH_DIR / project / "bug_issues.jsonl", GH_DIR / project / "issues_state.json"
    if not state.exists() or not json.loads(state.read_text())["done"] or not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        i = json.loads(line)
        if i.get("stateReason") != "NOT_PLANNED":
            out[i["number"]] = pd.Timestamp(i["createdAt"]).timestamp()
    return out


def collect_all(names: list[str] | None, jobs: int, issues: bool = False) -> None:
    projects = [p for p in load_projects() if not names or p.name in names]
    task = collect_issues if issues else collect
    with ThreadPoolExecutor(jobs) as ex:
        for p, f in [(p, ex.submit(task, p)) for p in projects]:
            try:
                f.result()
            except Exception as e:
                print(f"FAILED {p.name}: {e}", flush=True)


BUG_LABEL = ("bug", "defect", "regression", "crash", "type: bug", "kind/bug")


def load_prs(project: str) -> list[dict]:
    """Pull requests of a project, only once the download is complete (a partial one would mislabel commits)."""
    path, state = GH_DIR / project / "prs.jsonl", GH_DIR / project / "state.json"
    if not path.exists() or not state.exists() or not json.loads(state.read_text())["done"]:
        return []
    return [json.loads(line) for line in open(path)]


def commit_to_pr(prs: list[dict]) -> tuple[dict, dict]:
    """sha -> pull request summary, and e-mail -> GitHub login learned from the PR commits."""
    by_sha, email_login = {}, defaultdict(Counter)
    for pr in prs:
        author = (pr.get("author") or {}).get("login")
        reviewers = {
            (r.get("author") or {}).get("login")
            for r in pr["reviews"]["nodes"]
            if (r.get("author") or {}).get("login") not in (None, author)
        }
        labels = {
            lb["name"].lower() for i in pr["closingIssuesReferences"]["nodes"] for lb in i["labels"]["nodes"]
        }
        info = {
            "pr": pr["number"],
            "pr_author": author,
            "reviewers": sorted(reviewers),
            "n_reviews": sum((r.get("author") or {}).get("login") != author for r in pr["reviews"]["nodes"]),
            "approved": any(r["state"] == "APPROVED" for r in pr["reviews"]["nodes"]),
            "merged_by_other": ((pr.get("mergedBy") or {}).get("login") not in (None, author)),
            "closes_bug_issue": any(any(b in lb for b in BUG_LABEL) for lb in labels),
            "issues": [i["number"] for i in pr["closingIssuesReferences"]["nodes"]],
        }
        shas = [n["commit"]["oid"] for n in pr["commits"]["nodes"]]
        if pr.get("mergeCommit"):
            shas.append(pr["mergeCommit"]["oid"])
        for s in shas:
            by_sha[s] = info
        for n in pr["commits"]["nodes"]:
            a = n["commit"]["author"]
            if a.get("user") and a.get("email"):
                email_login[a["email"].lower()][a["user"]["login"]] += 1
    return by_sha, {e: c.most_common(1)[0][0] for e, c in email_login.items()}


def review_features(df: pd.DataFrame, project: str, identity_emails: dict[str, list[str]]) -> pd.DataFrame:
    """Adds review columns to a project's commit table. Commits that never went through a PR get in_pr=False."""
    prs = load_prs(project)
    if not prs:
        return df.assign(gh=False)
    by_sha, email_login = commit_to_pr(prs)
    login_of = {}
    for ident, emails in identity_emails.items():
        logins = Counter(email_login[e] for e in emails if e in email_login)
        if ident.startswith("gh:"):
            logins[ident[3:]] += 1
        if logins:
            login_of[ident] = logins.most_common(1)[0][0].lower()
    first_pr = min(pd.Timestamp(p["mergedAt"]).timestamp() for p in prs if p.get("mergedAt"))
    cols = defaultdict(list)
    for sha, main, ts in zip(df.sha, df.mod_main, df.ts, strict=True):
        info = by_sha.get(sha)
        cols["in_pr"].append(info is not None)
        cols["n_reviews"].append(info["n_reviews"] if info else 0)
        cols["n_reviewers"].append(len(info["reviewers"]) if info else 0)
        cols["approved"].append(bool(info and info["approved"]))
        main_login = login_of.get(main) if isinstance(main, str) else None
        cols["main_reviewed"].append(
            bool(info and main_login and main_login in {r.lower() for r in info["reviewers"]})
        )
        cols["pr"].append(info["pr"] if info else None)
        cols["pr_era"].append(ts >= first_pr)
    out = df.assign(gh=True, **cols)
    return out
