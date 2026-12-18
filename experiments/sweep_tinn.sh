#!/bin/bash
# TINN baseline (tinn.py, Levenberg-Marquardt) on the 1D inverse transport Peclet sweep. Run from experiments/.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
{
for c in 0.5 1.0 2.0 4.0 8.0; do for s in 0 1 2 3 4; do echo "--c $c --seed $s --frame_search 1"; done; done
for s in 0 1 2 3 4; do echo "--c 4.0 --seed $s --frame_search 0 --c0_init 4.0 --tag _cinit"; done
} | xargs -P ${WORKERS:-30} -I{} sh -c "$PY tinn.py {} --out results >> tinn.log 2>&1"
echo "TINN DONE" >> tinn.log
