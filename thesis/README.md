# Module-level analysis from the thesis

The scripts behind chapters 4 and 5 of the master's thesis *Analiza relației dintre structura colaborării
dezvoltatorilor și degradarea arhitecturală a sistemelor informatice* (Technical University of Moldova,
2027). They work on module × half-year data; the package in `src/teamtrace` is the later commit-level
version. Comments and output are in Romanian, as in the thesis.

```bash
pip install -r requirements.txt
python ruleaza_tot.py --jobs 6        # clone and analyse the projects in proiecte.csv (a few hours)
bash statistica.sh                     # statistics and figures, writes rezultate/out/
cd rezultate && python ../predictie.py out
```

One project on its own, with an HTML report of risk per module:

```bash
git clone https://github.com/scrapy/scrapy
python analizeaza.py --repo scrapy --pachet scrapy
```

| File | What it does | Thesis |
|---|---|---|
| `gitdata.py` | Git history, author identities, snapshots and the import graph | 4.2, 4.3 |
| `team_types.py` | team type and new cross-module imports per module and half-year | 4.4, 5.6 |
| `szz.py`, `szz_fixes.py` | bug fixes traced back to the commits that caused them | 5.7 |
| `smells.py`, `smells_fig.py` | new code smells per module and half-year | 5.8 |
| `fe.py` | Poisson regression with module fixed effects removed analytically | 4.7 |
| `tt_analysis.py`, `matrix.py`, `fig_dose.py` | regressions, bootstrap intervals, robustness checks | 5.6–5.11 |
| `predictie.py` | risk model per module and the risk table used by `analizeaza.py` | 5.9 |
| `analizeaza.py` | one command for any Python project | 5.10 |
| `pilot.py`, `analysis.py`, `team_check.py`, `validate.py` | pilot study and team checks | 4.5, 5.1–5.5 |
| `ruleaza_tot.py`, `run_one.py`, `refa_echipe.py` | batch run over the project list | 4.1 |
| `cifre_teza.py`, `figuri_teza.py`, `sumar_statistica.py`, `*fig*.py` | numbers and figures used in the text | – |
