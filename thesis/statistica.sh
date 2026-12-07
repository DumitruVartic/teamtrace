#!/bin/bash
# Refă toată statistica și figurile din teză pe proiectele din rezultate/out/ .
# Rulare:  bash statistica.sh        (din folderul analiza/)
set -e
cd "$(dirname "$0")/rezultate"
ln -sfn .. code
export PYTHONPATH=code
run() { echo "→ $1"; python3 "code/$1" > "out/$2" 2>&1 || { echo "  EȘUAT, vezi out/$2"; tail -5 "out/$2"; exit 1; }; }
run tt_analysis.py tt_analysis_all.txt
run tt_figs.py     tt_figs_all.txt
run szz_fixes.py   szz_fixes_all.txt
run szz_fig.py     szz_fig_all.txt
run figs_extra.py  figs_extra_all.txt
run fig_dose.py    dose_all.txt
run matrix.py      matrix_all.txt
run smells_fig.py  smells_fig_all.txt
echo "gata: rezultatele sunt în rezultate/out/*.json, figurile în rezultate/out/fig*.png"
