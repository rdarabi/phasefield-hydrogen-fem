#!/bin/bash
# Reproduces the finite-element reference solutions of the paper (SENT, Gc(0) = 2.7 N/mm).
# Each case runs on one CPU core; the cases are independent and can be run in parallel.
# The propagation steps are expensive (130-1000 staggered iterations each): a tolerance of 1e-3 is
# used, as in the paper. Interrupted runs resume automatically when the same command is repeated.
set -e
cd "$(dirname "$0")/.."
mkdir -p results
run () {  # cenv T last_step
  python fe_pf_hydrogen.py --mesh mesh/TensionPlate.msh --gc 2.7 --cenv $1 --T $2 \
         --umax $(python -c "print($3*0.01)") --steps $3 --tol 1e-3 \
         --out results/fe_Gc2.7_C$1_T$2 > results/log_C$1_T$2.txt 2>&1 &
}
run 0   300 15
run 0.1 300 11
run 0.5 300 8
run 1   300 8
run 0.5 250 7
wait
python scripts/plot_history.py results/fe_Gc2.7_C*_history.csv
