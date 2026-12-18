#!/bin/bash
# SRI (layered source-receptor inversion) on all real events; protocol fixed before looking at forecast scores.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
{
for s in 0 1 2 3 4; do echo "--dataset etex --seed $s"; done
for r in 1 2 3 4 5 7; do for s in 0 1 2; do echo "--dataset captex --release $r --seed $s"; done; done
} | xargs -P ${WORKERS:-23} -I{} sh -c "$PY sri.py {} >> sri.log 2>&1"
echo "SRI DONE" >> sri.log
