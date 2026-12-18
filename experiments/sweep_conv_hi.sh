#!/bin/bash
# Convection at high beta (100, 200): CoLR forward/inverse and fixed-frame PINN reference. Run from experiments/.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
{
for b in 100 200; do for s in 0 1 2 3 4; do
  echo "--mode forward --model colr --beta $b --seed $s"
  echo "--mode inverse --model colr --beta $b --seed $s --beta_max 240"
  echo "--mode forward --model pinn --beta $b --seed $s"
done; done
} | xargs -P ${WORKERS:-10} -I{} sh -c "$PY convection_bench.py {} --out results_conv >> conv_hi.log 2>&1"
echo "CONVHI DONE" >> conv_hi.log
