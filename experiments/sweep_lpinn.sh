#!/bin/bash
# Lagrangian PINN baseline (lpinn.py). Run from experiments/:  bash sweep_lpinn.sh  (uses GNU parallel-free xargs, 1 thread/job)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
{
# 1D advection-diffusion, Peclet sweep, frame search on; official lr 1e-2 and a tuned lr 2e-3
for c in 0.5 1.0 2.0 4.0 8.0; do for s in 0 1 2 3 4; do
  echo "--task ade --c $c --seed $s --frame_search 1 --out results"
  echo "--task ade --c $c --seed $s --frame_search 1 --lr 2e-3 --tag _lr2e-3 --out results"
done; done
# oracle-initialised wind (upper bound for LPINN in the inverse setting)
for c in 4.0; do for s in 0 1 2 3 4; do
  echo "--task ade --c $c --seed $s --frame_search 0 --c0_init $c --lr 2e-3 --tag _cinit --out results"
done; done
# convection benchmark: forward (official protocol, 1e5 Adam + 100 L-BFGS) and inverse
for b in 30 50; do for s in 0 1 2; do for mode in forward inverse; do
  echo "--task conv --mode $mode --beta $b --seed $s --out results_conv"
done; done; done
} | xargs -P ${WORKERS:-40} -I{} sh -c "$PY lpinn.py {} >> lpinn.log 2>&1"
echo "LPINN DONE" >> lpinn.log
