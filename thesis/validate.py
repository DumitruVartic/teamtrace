"""Validarea structurii reconstruite din Git cu echipele declarate oficial de proiecte.

1) scikit-learn: echipele declarate (maintainers, documentation team, contributor experience team,
   communication team) — corespund rolurile declarate cu activitatea vizibilă în Git?
2) Apache Airflow: fișierul CODEOWNERS (responsabilii declarați pe directoare) — îi regăsim printre
   principalii contribuitori ai acelor directoare în ultimele 12 luni?
Rezultatele sunt agregate; nu se publică nume de persoane.
"""

import json
import random
import re
import unicodedata
from collections import defaultdict
from datetime import UTC, datetime

import numpy as np
from gitdata import clean_commits, git, read_log

SINCE_12M = datetime(2025, 11, 1, tzinfo=UTC).timestamp()
SINCE_24M = datetime(2024, 11, 1, tzinfo=UTC).timestamp()


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


def identity_index(commits):
    """Pentru fiecare identitate unificată: numele, adresele de e-mail și handle-urile GitHub vizibile."""
    info = defaultdict(lambda: {"names": set(), "emails": set(), "handles": set()})
    for c in commits:
        i = info[c["dev"]]
        i["names"].add(norm(c["name"]))
        i["emails"].add(c["email"])
        m = re.match(r"(?:\d+\+)?([^@]+)@users\.noreply\.github\.com", c["email"])
        if m:
            i["handles"].add(m.group(1).lower())
    return info


def match_handle(handle, real_name, info):
    """Găsește identitatea Git a unui handle GitHub (după handle în e-mail sau după numele real)."""
    h = handle.lower()
    cands = set()
    for dev, i in info.items():
        if (
            h in i["handles"]
            or any(e.split("@")[0] == h for e in i["emails"])
            or real_name
            and norm(real_name) in i["names"]
            or not real_name
            and len(h) >= 4
            and h in i["names"]
        ):
            cands.add(dev)
    return cands


# ------------------------------------------------------------------ scikit-learn
def sklearn_teams():
    repo = "repos/scikit-learn"
    commits, _ = clean_commits(read_log(repo), max_files=10**9)
    info = identity_index(commits)
    teams = {}
    for f, label in [
        ("doc/maintainers.rst", "maintainers"),
        ("doc/documentation_team.rst", "documentation"),
        ("doc/contributor_experience_team.rst", "contributor_experience"),
        ("doc/communication_team.rst", "communication"),
    ]:
        txt = git(repo, "show", f"HEAD:{f}")
        people = re.findall(r"github\.com/([\w\-]+)'>.*?<p>(.*?)</p>", txt, re.S)
        teams[label] = people

    # activitatea din ultimele 24 de luni, pe zone ale depozitului
    def zone(p):
        if p.startswith("sklearn/") and "/tests/" not in p and not p.split("/")[-1].startswith("test_"):
            return "cod sursă"
        if p.startswith("sklearn/"):
            return "teste"
        if p.startswith("doc/") or p.startswith("examples/"):
            return "documentație și exemple"
        return "infrastructură (CI, build)"

    act = defaultdict(lambda: defaultdict(int))
    for c in commits:
        if c["ts"] < SINCE_24M:
            continue
        for p, n in c["files"]:
            act[c["dev"]][zone(p)] += n
    total_src = sum(a["cod sursă"] for a in act.values())
    ranking = sorted(act, key=lambda d: -act[d]["cod sursă"])
    res = {}
    for label, people in teams.items():
        ids, matched = set(), 0
        for h, nm in people:
            m = match_handle(h, nm, info)
            if m:
                matched += 1
                ids |= m
        zones = defaultdict(int)
        for d in ids:
            for z, n in act.get(d, {}).items():
                zones[z] += n
        tot = sum(zones.values())
        res[label] = {
            "declared": len(people),
            "matched": matched,
            "active_24m": sum(1 for d in ids if d in act),
            "zone_share": {z: round(n / tot, 3) for z, n in zones.items()} if tot else {},
            "share_of_all_source_churn": round(
                sum(act[d]["cod sursă"] for d in ids if d in act) / total_src, 3
            ),
            "in_top10_source": sum(1 for d in ranking[:10] if d in ids),
            "in_top20_source": sum(1 for d in ranking[:20] if d in ids),
        }
    res["_contributors_24m"] = len(act)
    allz = defaultdict(int)
    for a in act.values():
        for z, n in a.items():
            allz[z] += n
    t = sum(allz.values())
    res["_all_zone_share"] = {z: round(n / t, 3) for z, n in allz.items()}
    return res


# ------------------------------------------------------------------ Airflow CODEOWNERS
def airflow_codeowners(tau=0.2, runs=2000, seed=3):
    repo = "repos/airflow"
    commits, _ = clean_commits(read_log(repo), max_files=100)
    info = identity_index(commits)
    lines = [
        l.split()
        for l in git(repo, "show", "HEAD:.github/CODEOWNERS").splitlines()
        if l.strip() and not l.startswith("#")
    ]
    rules = [
        (
            l[0].lstrip("/").rstrip("/").replace("*", ""),
            [h.lstrip("@") for h in l[1:] if h.startswith("@") and "/" not in h],
        )
        for l in lines
    ]
    rules = [(p, hs) for p, hs in rules if p and hs and "i18n/locales" not in p]
    churn = defaultdict(lambda: defaultdict(int))  # regulă -> dev -> linii
    for c in commits:
        if c["ts"] < SINCE_12M or c["big"]:
            continue
        for p, n in c["files"]:
            for i, (pref, _) in enumerate(rules):
                if p.startswith(pref):
                    churn[i][c["dev"]] += n
    rng = random.Random(seed)
    handles_all, handles_ok = set(), set()
    out = []
    for i, (pref, hs) in enumerate(rules):
        act = churn.get(i, {})
        if len(act) < 3:
            continue
        declared = set()
        for h in hs:
            handles_all.add(h)
            m = match_handle(h, None, info)
            if m:
                handles_ok.add(h)
                declared |= m
        declared &= set(act)
        if not declared:
            continue
        tot = sum(act.values())
        ranked = sorted(act, key=lambda d: -act[d])
        k = len(declared)
        top_k = set(ranked[:k])
        owners_git = {d for d, n in act.items() if n / tot >= tau}
        hit = len(top_k & declared) / k
        # nivelul de referință: k contribuitori aleși la întâmplare dintre cei activi
        base = np.mean([len(set(rng.sample(list(act), k)) & declared) / k for _ in range(runs)])
        out.append(
            {
                "rule": pref,
                "active": len(act),
                "declared_active": k,
                "recall_topk": hit,
                "random_topk": base,
                "declared_churn_share": sum(act[d] for d in declared) / tot,
                "top1_declared": ranked[0] in declared,
                "git_owner_is_declared": len(owners_git & declared) / len(owners_git)
                if owners_git
                else float("nan"),
            }
        )
    return {
        "rules_total": len(rules),
        "rules_evaluated": len(out),
        "handles_total": len(handles_all),
        "handles_matched": len(handles_ok),
        "mean_recall_topk": float(np.mean([o["recall_topk"] for o in out])),
        "mean_random_topk": float(np.mean([o["random_topk"] for o in out])),
        "share_top1_declared": float(np.mean([o["top1_declared"] for o in out])),
        "median_declared_churn_share": float(np.median([o["declared_churn_share"] for o in out])),
        "mean_git_owner_is_declared": float(np.nanmean([o["git_owner_is_declared"] for o in out])),
        "rules": out,
    }


if __name__ == "__main__":
    res = {"scikit-learn": sklearn_teams(), "airflow": airflow_codeowners()}
    json.dump(res, open("out/validation.json", "w"), indent=1, ensure_ascii=False)
    print(
        json.dumps(
            {
                k: (v if k != "airflow" else {a: b for a, b in v.items() if a != "rules"})
                for k, v in res.items()
            },
            indent=1,
            ensure_ascii=False,
        )
    )
