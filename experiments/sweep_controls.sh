#!/bin/bash
# Mechanism controls (review 4): data-only fits (lambda = 0) and a non-periodic raw-input fixed-frame PINN, c = 4.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
{
for s in 0 1 2 3 4; do
  C="--c 4.0 --seed $s --frame_search 1 --sindy 0 --out results"
  for m in dense dense_ff frame_mlp colr; do echo "--model $m --lam 0 --tag _lam0 $C"; done
  echo "--model sep --R 16 --t_ff 32 --t_width 64 --lam 0 --tag _tff32_lam0 $C"
  echo "--model dense --raw_x 1 --tag _raw $C"
  echo "--model dense --raw_x 1 --lam 0 --tag _raw_lam0 $C"
done
} | xargs -P ${WORKERS:-35} -I{} sh -c "$PY study.py {} >> controls.log 2>&1"
echo "CONTROLS DONE" >> controls.log
