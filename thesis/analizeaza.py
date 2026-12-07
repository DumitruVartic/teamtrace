"""Instrumentul de analiză: o singură comandă pentru un depozit Git al unui proiect Python.

Exemplu:
    python analizeaza.py --repo ~/proiecte/scrapy --pachet scrapy
    python analizeaza.py --repo ~/proiecte/django --pachet django --containere contrib --de-la 2018 --fara-buguri

Pașii (fiecare scrie în directorul de lucru, implicit ./rezultate/<nume>/):
  1. tipul echipei pe fiecare modul și semestru + legăturile noi dintre module (team_types.py);
  2. mirosurile de cod noi (smells.py);
  3. bug-urile urmărite înapoi până la codul care le-a cauzat, metoda SZZ (szz.py) — pasul cel mai lent;
  4. raportul HTML: ratele pe tip de echipă și lista modulelor care nu au un responsabil în ultimul semestru.
"""

import argparse
import base64
import html
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser(description="Structura colaborării și starea codului, din istoricul Git.")
    ap.add_argument("--repo", required=True, help="calea către clona Git a proiectului")
    ap.add_argument(
        "--pachet",
        required=True,
        help="directorul pachetului Python principal, relativ la depozit (ex. django, lib/sqlalchemy)",
    )
    ap.add_argument("--nume", help="numele proiectului (implicit: numele directorului depozitului)")
    ap.add_argument(
        "--containere", default="", help="directoare-container separate prin virgulă (ex. contrib,ext)"
    )
    ap.add_argument(
        "--exclude", default="", help="fragmente de cale de exclus, separate prin virgulă (ex. /locale/)"
    )
    ap.add_argument("--de-la", type=int, default=2012, help="primul an analizat (implicit 2012)")
    ap.add_argument("--fara-buguri", action="store_true", help="sare peste pasul SZZ (lent pe proiecte mari)")
    ap.add_argument("--iesire", default="rezultate", help="directorul pentru rezultate")
    a = ap.parse_args()

    repo = os.path.abspath(os.path.expanduser(a.repo))
    name = a.nume or os.path.basename(repo.rstrip("/"))
    work = os.path.abspath(os.path.join(a.iesire, name))
    os.makedirs(os.path.join(work, "out"), exist_ok=True)
    os.chdir(work)  # scripturile scriu în ./out/

    import smells
    import team_types
    from gitdata import Project

    pr = Project(
        name,
        repo,
        a.pachet,
        containers=[x for x in a.containere.split(",") if x],
        exclude=[x for x in a.exclude.split(",") if x],
    )
    team_types.ALL[name] = pr
    team_types.FIRST_W = a.de_la * 2

    print("1/4  tipuri de echipă și legături între module …", flush=True)
    df, ed, _ = team_types.run(pr)
    df.to_csv(f"out/tt_{name}.csv", index=False)
    print("2/4  mirosuri de cod …", flush=True)
    smells.run(name)
    if not a.fara_buguri:
        import szz

        print("3/4  bug-uri (SZZ) …", flush=True)
        szz.run(name, first_w=a.de_la * 2)
    else:
        print("3/4  bug-uri: omis (--fara-buguri)", flush=True)
    print("4/4  raport …", flush=True)
    path = report(name, work)
    print("gata:", path)


def report(name, work):
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from gitdata import window_label

    tt = pd.read_csv(f"out/tt_{name}.csv")
    sm = (
        pd.read_csv(f"out/smells_{name}.csv")
        if os.path.getsize(f"out/smells_{name}.csv") > 1
        else pd.DataFrame(columns=["subsystem", "w", "smells"])
    )
    tt = tt.merge(sm[["subsystem", "w", "smells"]], on=["subsystem", "w"], how="left").fillna({"smells": 0})
    have_bugs = os.path.exists(f"out/szz_{name}.csv")
    if have_bugs:
        sz = pd.read_csv(f"out/szz_{name}.csv")
        if len(sz):
            fx = (
                sz.groupby(["subsystem", "origin_w"])
                .fix.nunique()
                .rename("bugs")
                .reset_index()
                .rename(columns={"origin_w": "w"})
            )
            tt = tt.merge(fx, on=["subsystem", "w"], how="left")
        tt["bugs"] = tt.get("bugs", 0)
        tt["bugs"] = tt["bugs"].fillna(0)
    order = ["responsabil unic", "nucleu mic", "echipă dispersată"]
    cols = [("cross", "legături noi spre alte module"), ("smells", "mirosuri de cod noi")] + (
        [("bugs", "bug-uri reparate ulterior")] if have_bugs else []
    )
    g = tt.groupby("type")[[c for c, _ in cols] + ["churn"]].sum().reindex(order).fillna(0)
    rates = {c: (g[c] / g.churn.where(g.churn > 0) * 10000).round(1) for c, _ in cols}

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, len(cols), figsize=(3.6 * len(cols), 3.2))
    for ax, (c, lab) in zip(axes, cols):
        v = rates[c].values
        ax.bar(range(3), v, color=["#2a78d6", "#8fa6c4", "#eb6834"], width=0.6)
        for i, x in enumerate(v):
            ax.text(i, x, f"{x:.0f}" if x == x else "–", ha="center", va="bottom")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["responsabil\nunic", "nucleu\nmic", "echipă\ndispersată"])
        ax.set_title(lab + "\nla 10 000 de linii", fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150)
    plt.close()
    img = base64.b64encode(buf.getvalue()).decode()

    # predicția: șansa ca modulul să aibă ulterior multe defecte și motivul probabil (tiparul de organizare);
    # tabelul de risc vine din predictie.py (model_risc.json); fără el se folosesc valorile estimate pe 100 de proiecte
    import json

    from predictie import tipar

    risc = {
        "responsabil clar": 0.18,
        "responsabil, dar munca se suprapune": 0.21,
        "2–3 oameni fără lider": 0.26,
        "muncă împărțită între mulți": 0.29,
        "muncă împrăștiată": 0.23,
        "suprapunere fără coordonare": 0.34,
    }
    for f in (os.path.join(HERE, "model_risc.json"), "out/model_risc.json"):
        if os.path.exists(f):
            risc.update({t: v["sansa"] for t, v in json.load(open(f))["tipare"].items()})
    tt["tipar"] = [tipar(a, b, c) for a, b, c in zip(tt.top1, tt.top3, tt.devs)]
    tt["risc"] = tt.tipar.map(risc)

    last = tt.w.max()
    cur = tt[tt.w == last].sort_values("top1")
    alias = {
        d: f"P{i + 1}" for i, d in enumerate(pd.unique(tt.sort_values("churn", ascending=False).top_dev))
    }
    rows = "".join(
        f"<tr class='{'risc' if r.type != 'responsabil unic' else ''}'><td>{html.escape(str(r.subsystem))}</td><td>{r.type}</td>"
        f"<td>{r.devs}</td><td>{r.top1:.0%}</td><td>{alias[r.top_dev]}</td><td>{int(r.churn)}</td>"
        f"<td><b>{r.risc:.2f}</b></td><td>{r.tipar}</td></tr>".replace(
            f"{r.risc:.2f}", f"{r.risc:.2f}".replace(".", ",")
        )
        for r in cur.sort_values("risc", ascending=False).itertuples()
    )
    dist = tt.type.value_counts().reindex(order).fillna(0).astype(int)
    out = f"""<!doctype html><html lang="ro"><meta charset="utf-8"><title>Raport {html.escape(name)}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:960px;margin:32px auto;padding:0 16px;color:#14213d}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:6px 10px;border-bottom:1px solid #ddd;text-align:left}}
tr.risc td{{background:#fbede6}}img{{max-width:100%}}small{{color:#6a7280}}</style>
<h1>{html.escape(name)}: echipe și starea codului</h1>
<p>{tt.subsystem.nunique()} module · {tt.w.nunique()} semestre ({window_label(tt.w.min())} – {window_label(last)}) ·
responsabil unic {dist.iloc[0]}, nucleu mic {dist.iloc[1]}, echipă dispersată {dist.iloc[2]} perechi modul–semestru</p>
<h2>Ce apare în cod, după tipul echipei</h2><img src="data:image/png;base64,{img}" alt="rate pe tip de echipă">
<p><small>Responsabil unic: o persoană scrie cel puțin 60% din modificările modulului în semestru; nucleu mic: primele trei persoane
scriu cel puțin 80%; echipă dispersată: restul. Ratele sunt brute (fără efecte fixe); testul statistic este descris în teză.</small></p>
<h2>Modulele în {window_label(last)}</h2><p>Rândurile colorate nu au un responsabil unic. Modulele sunt ordonate după șansa estimată de a avea ulterior multe
defecte (semestru printre cele mai problematice 25% din proiect), după tiparul de organizare al muncii.</p>
<table><tr><th>Modul</th><th>Tip de echipă</th><th>Persoane</th><th>Cel mai activ a scris</th><th>Persoana principală</th><th>Linii modificate</th><th>Șansa de multe defecte</th><th>Motivul probabil</th></tr>{rows}</table>
<p><small>Persoanele sunt înlocuite cu pseudonime (P1, P2…). Datele complete: directorul out/.</small></p></html>"""
    path = os.path.join(work, f"raport_{name}.html")
    open(path, "w").write(out)
    return path


if __name__ == "__main__":
    main()
