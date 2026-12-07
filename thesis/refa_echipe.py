"""Reface doar etapa „tipuri de echipă și legături” (tt_*, ttedges_*, ttcore_*) pentru proiectele date.
Mirosurile de cod și bug-urile (SZZ) nu depind de importuri și rămân neschimbate.

  python refa_echipe.py --doar werkzeug,pip --jobs 8
  python refa_echipe.py --prefixate --jobs 8      # toate proiectele gata, cu pachetul într-un subfolder
  python refa_echipe.py --vechi --jobs 8          # proiectele gata calculate cu un gitdata.py mai vechi
"""

import argparse
import csv
import glob
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "rezultate", "out")


def one(p):
    name = p["name"]
    clone = os.path.join(HERE, "lucru", name)
    log = open(os.path.join(HERE, "rezultate", "loguri", f"{name}_echipe.log"), "w")
    t0 = time.time()
    try:
        if not os.path.exists(os.path.join(clone, ".git")):
            env = dict(
                os.environ,
                GIT_CONFIG_COUNT="3",
                GIT_CONFIG_KEY_0="filter.lfs.process",
                GIT_CONFIG_VALUE_0="",
                GIT_CONFIG_KEY_1="filter.lfs.smudge",
                GIT_CONFIG_VALUE_1="cat",
                GIT_CONFIG_KEY_2="filter.lfs.required",
                GIT_CONFIG_VALUE_2="false",
            )
            subprocess.run(
                [
                    "git",
                    "clone",
                    "-q",
                    "--no-tags",
                    "--single-branch",
                    f"https://github.com/{p['repo']}.git",
                    clone,
                ],
                check=True,
                stdout=log,
                stderr=log,
                env=env,
            )
        code = (
            f"import sys; sys.path.insert(0, {HERE!r}); import team_types; from gitdata import Project\n"
            f"pr = Project({name!r}, {clone!r}, {p['pkg']!r}, containers={[x for x in p['containers'].split(';') if x]!r}, "
            f"exclude={[x for x in p['exclude'].split(';') if x]!r})\n"
            f"team_types.ALL[{name!r}] = pr\n"
            f"df, ed, cw = team_types.run(pr)\n"
            f"df.to_csv('out/tt_{name}.csv', index=False); ed.to_csv('out/ttedges_{name}.csv', index=False)\n"
            f"open('out/ttcore_{name}.txt', 'w').write(str(cw))\n"
        )
        snap = os.path.join(OUT, f"snap_{name}.pkl")
        if os.path.exists(snap):
            os.remove(snap)  # instantaneele vechi au importurile calculate greșit
        subprocess.run(
            [sys.executable, "-c", code],
            cwd=os.path.join(HERE, "rezultate"),
            check=True,
            stdout=log,
            stderr=log,
        )
        if os.path.exists(snap):
            os.remove(snap)
        return name, True, time.time() - t0
    except Exception as e:
        print(e, file=log)
        return name, False, time.time() - t0
    finally:
        shutil.rmtree(clone, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--doar", default="")
    ap.add_argument("--prefixate", action="store_true")
    ap.add_argument("--vechi", action="store_true")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    projects = list(csv.DictReader(open(os.path.join(HERE, "proiecte.csv"))))
    done = {os.path.basename(f)[5:-5] for f in glob.glob(os.path.join(OUT, "done_*.json"))}
    if a.doar:
        want = set(a.doar.split(","))
        sel = [p for p in projects if p["name"] in want]
    elif a.vechi:
        ref = os.path.getmtime(os.path.join(HERE, "gitdata.py"))
        sel = [
            p
            for p in projects
            if p["name"] in done and os.path.getmtime(os.path.join(OUT, f"tt_{p['name']}.csv")) < ref
        ]
    else:
        sel = [p for p in projects if p["name"] in done and "/" in p["pkg"]]
    print(f"{len(sel)} proiecte: {', '.join(p['name'] for p in sel)}", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        for f in as_completed([ex.submit(one, p) for p in sel]):
            n, ok, s = f.result()
            print(
                f"{time.strftime('%H:%M:%S')} {'ok' if ok else 'eșuat'} {n} în {s / 60:.1f} min", flush=True
            )
