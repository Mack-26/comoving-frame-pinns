#!/bin/bash
# Convection benchmark sweep (forward = published protocol; inverse = unknown beta, 8 sensors, forecast).
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}; OUT=results_conv
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
jobs_list() {
for b in 30 50; do for s in 0 1 2 3 4; do
  for mode in forward inverse; do
    echo "--mode $mode --model colr --beta $b --seed $s"
    echo "--mode $mode --model comlp --beta $b --seed $s"
    echo "--mode $mode --model pinn --beta $b --seed $s"
    echo "--mode $mode --model pinn --beta $b --seed $s --fp64 1 --lbfgs_steps 5000"
  done
  echo "--mode inverse --model pinn --beta $b --seed $s --beta_init $b --tag _oracleinit"
  echo "--mode inverse --model pinn --beta $b --seed $s --beta_init $b --fp64 1 --lbfgs_steps 5000 --tag _oracleinit"
done; done
for b in 30 50; do for s in 0 1 2; do for mode in forward inverse; do   # Xu et al. (NeurIPS 2025) setting: 3x512, FP64, L-BFGS
  echo "--mode $mode --model pinn --beta $b --seed $s --width 512 --depth 3 --fp64 1 --adam_steps 1000 --lbfgs_steps 15000 --tag _xu3x512"
done; done; done
}
jobs_list | xargs -P ${WORKERS:-12} -I{} bash -c "$PY convection_bench.py {} --out $OUT >> conv.log 2>&1"
echo CONV DONE >> conv.log
