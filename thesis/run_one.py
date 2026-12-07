"""Analiza unui singur proiect (apelat de ruleaza_tot.py; directorul curent = rezultate/).

argumente: nume repo(owner/name) pachet containere(;) exclude(;) max_reparatii
"""

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

name, repo, pkg, containers, exclude, max_fixes = sys.argv[1:7]
max_fixes = int(max_fixes)
clone = os.path.join(HERE, "lucru", name)
os.makedirs("out", exist_ok=True)
t = {"start": time.time()}


def step(msg):
    print(time.strftime("%H:%M:%S"), name, msg, flush=True)


if not os.path.exists(os.path.join(clone, ".git")):
    step("clonare …")
    subprocess.run(
        ["git", "clone", "-q", "--no-tags", "--single-branch", f"https://github.com/{repo}.git", clone],
        check=True,
    )
head = subprocess.run(
    ["git", "-C", clone, "rev-parse", "HEAD"], capture_output=True, text=True
).stdout.strip()

import smells
import szz
import team_types
from gitdata import Project

pr = Project(
    name,
    clone,
    pkg,
    containers=[x for x in containers.split(";") if x],
    exclude=[x for x in exclude.split(";") if x],
)
team_types.ALL[name] = pr

step("tipuri de echipă și legături …")
t0 = time.time()
df, ed, core_work = team_types.run(pr)
MIN_SEM = 10
if len(df) and df.w.nunique() < MIN_SEM:
    json.dump(
        {
            "name": name,
            "repo": repo,
            "semestre": int(df.w.nunique()),
            "motiv": f"sub {MIN_SEM} semestre analizabile "
            "(pachetul există la calea actuală doar de puțin timp)",
        },
        open(f"out/exclus_{name}.json", "w"),
        indent=1,
    )
    raise SystemExit(f"exclus: doar {df.w.nunique()} semestre (minimum {MIN_SEM})")
df.to_csv(f"out/tt_{name}.csv", index=False)
ed.to_csv(f"out/ttedges_{name}.csv", index=False)
open(f"out/ttcore_{name}.txt", "w").write(str(core_work))
t["team_types"] = time.time() - t0
if len(df) == 0:
    raise SystemExit("niciun modul–semestru valid (pachetul nu are subpachete sau istoric suficient)")

step("mirosuri de cod …")
t0 = time.time()
smells.run(name)
t["smells"] = time.time() - t0

step("bug-uri (SZZ) …")
t0 = time.time()
szz.run(name, max_fixes=max_fixes)
t["szz"] = time.time() - t0

for f in (f"out/snap_{name}.pkl", f"out/smellcache_{name}.pkl"):
    if os.path.exists(f):
        os.remove(f)
info = {
    "name": name,
    "repo": repo,
    "pkg": pkg,
    "head": head,
    "rows": len(df),
    "subsystems": int(df.subsystem.nunique()),
    "semesters": int(df.w.nunique()),
    **getattr(szz.run, "stats", {}),
    "secunde": {k: round(v) for k, v in t.items() if k != "start"},
    "total_secunde": round(time.time() - t["start"]),
}
json.dump(info, open(f"out/done_{name}.json", "w"), indent=1)
step(f"gata: {info['rows']} module–semestre, {info['subsystems']} module")
