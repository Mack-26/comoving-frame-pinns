#!/bin/bash
# Multi-layer Lagrangian frames (MLF) on ETEX-1 and CAPTEX, same windows, winds and +-3 m/s bound as the baselines.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
{
for s in 0 1 2 3 4; do echo "--dataset etex --model mlf --wind met --seed $s --bias_max_ms 3 --tag _b3 --save_pred 1"; done
for r in 1 2 3 4 5 7; do for s in 0 1 2; do
  echo "--dataset captex --release $r --model mlf --wind met --seed $s --bias_max_ms 3 --tag _b3 --save_pred 1"
done; done
} | xargs -P ${WORKERS:-23} -I{} sh -c "$PY etex.py {} >> mlf.log 2>&1"
echo "MLF DONE" >> mlf.log
