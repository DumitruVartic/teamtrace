"""Rulează analiza completă pe lista de proiecte din proiecte.csv, câte unul pe rând (sau mai multe în paralel).

Pentru fiecare proiect: clonează depozitul, calculează tipul echipei și legăturile noi pe modul și semestru
(team_types), mirosurile de cod (smells), bug-urile urmărite înapoi (szz), apoi șterge clona.
Rezultatele (CSV, câțiva MB în total) ajung în rezultate/out/. Se poate opri și relua oricând:
proiectele terminate (rezultate/out/done_<nume>.json) sunt sărite.

Utilizare:
    python ruleaza_tot.py --verifica                 # verifică mediul și rulează un proiect mic de test
    python ruleaza_tot.py --jobs 6                   # analiza completă, până la 100 de proiecte reușite
    python ruleaza_tot.py --jobs 6 --tinta 100 --max-reparatii 3000
    python ruleaza_tot.py --doar scrapy,django       # doar anumite proiecte
    python ruleaza_tot.py --arhiveaza                # doar face arhiva rezultatelor
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "lucru")
RES = os.path.join(HERE, "rezultate")
OUT = os.path.join(RES, "out")
LOG = os.path.join(RES, "progres.log")


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def done(name):
    return os.path.exists(os.path.join(OUT, f"done_{name}.json"))


def failed(name):
    return os.path.exists(os.path.join(OUT, f"fail_{name}.json"))


def excluded(name):
    return os.path.exists(os.path.join(OUT, f"exclus_{name}.json"))


# filtrul Git LFS din ~/.gitconfig blochează clonarea dacă git-lfs nu e instalat; LFS ține doar imagini, nu cod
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


def run_project(p, max_fixes, timeout_h):
    name = p["name"]
    t0 = time.time()
    cmd = [
        sys.executable,
        os.path.join(HERE, "run_one.py"),
        name,
        p["repo"],
        p["pkg"],
        p["containers"],
        p["exclude"],
        str(max_fixes),
    ]
    errf = os.path.join(RES, "loguri", f"{name}.log")
    os.makedirs(os.path.dirname(errf), exist_ok=True)
    with open(errf, "w") as ef:
        try:
            r = subprocess.run(
                cmd, cwd=RES, stdout=ef, stderr=subprocess.STDOUT, timeout=timeout_h * 3600, env=GIT_ENV
            )
            ok = r.returncode == 0 and done(name)
        except subprocess.TimeoutExpired:
            ok = False
            ef.write(f"\nTIMEOUT după {timeout_h} h\n")
    shutil.rmtree(os.path.join(WORK, name), ignore_errors=True)
    if not ok and not done(name) and not excluded(name):
        json.dump(
            {"name": name, "repo": p["repo"], "secunde": round(time.time() - t0)},
            open(os.path.join(OUT, f"fail_{name}.json"), "w"),
        )
    return name, ok, time.time() - t0


def archive():
    z = os.path.join(HERE, "rezultate_proiecte.zip")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in sorted(os.listdir(OUT)):
            if fn.endswith((".csv", ".json", ".txt")):
                zf.write(os.path.join(OUT, fn), "out/" + fn)
        if os.path.exists(LOG):
            zf.write(LOG, "progres.log")
    log(f"arhivă: {z} ({os.path.getsize(z) / 1e6:.1f} MB)")
    return z


def check_env():
    log(f"Python {sys.version.split()[0]}")
    assert sys.version_info >= (3, 9), "e nevoie de Python 3.9+"
    log(subprocess.run(["git", "--version"], capture_output=True, text=True).stdout.strip())
    import networkx  # noqa: F401

    log("pachetele Python: OK")
    free = shutil.disk_usage(HERE).free / 1e9
    log(f"spațiu liber: {free:.0f} GB" + ("  (ATENȚIE: recomandat cel puțin 20 GB)" if free < 20 else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--tinta", type=int, default=100, help="câte proiecte reușite (implicit 100)")
    ap.add_argument(
        "--max-reparatii",
        type=int,
        default=3000,
        help="plafon de commit-uri de reparație urmărite pe proiect",
    )
    ap.add_argument("--timeout-ore", type=float, default=6)
    ap.add_argument("--doar", default="")
    ap.add_argument("--verifica", action="store_true")
    ap.add_argument("--arhiveaza", action="store_true")
    ap.add_argument("--reincearca", action="store_true", help="reia și proiectele care au eșuat anterior")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(WORK, exist_ok=True)
    if a.arhiveaza:
        archive()
        return
    projects = list(csv.DictReader(open(os.path.join(HERE, "proiecte.csv"))))
    if a.verifica:
        check_env()
        p = next(x for x in projects if x["name"] == "tox")
        log("test pe proiectul mic „tox” …")
        name, ok, sec = run_project(p, 300, 1)
        log(
            f"test {'REUȘIT' if ok else 'EȘUAT'} în {sec / 60:.1f} min"
            + ("" if ok else " — vezi rezultate/loguri/tox.log")
        )
        return
    if a.doar:
        want = set(a.doar.split(","))
        projects = [p for p in projects if p["name"] in want]
        a.tinta = len(projects)
    if a.reincearca:
        for p in projects:
            f = os.path.join(OUT, f"fail_{p['name']}.json")
            if os.path.exists(f):
                os.remove(f)
    queue = [p for p in projects if not done(p["name"]) and not failed(p["name"]) and not excluded(p["name"])]
    n_ok = sum(done(p["name"]) for p in projects)
    log(f"start: {n_ok} proiecte deja gata, ținta {a.tinta}, {a.jobs} în paralel, {len(queue)} în coadă")
    running = {}
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        while queue or running:
            while queue and len(running) < a.jobs and n_ok + len(running) < a.tinta:
                p = queue.pop(0)
                log(f"→ început {p['name']} ({p['repo']})")
                running[ex.submit(run_project, p, a.max_reparatii, a.timeout_ore)] = p["name"]
            if not running:
                break
            fut = next(as_completed(list(running)))
            running.pop(fut)
            name, ok, sec = fut.result()
            n_ok += ok
            log(
                f"{'ok' if ok else ('exclus (istoric scurt)' if excluded(name) else 'eșuat')} {name} în {sec / 60:.0f} min — reușite: {n_ok}/{a.tinta}"
            )
    log("terminat.")
    archive()


if __name__ == "__main__":
    main()
