#!/bin/bash
# Reanalysis-wind correction bounded to +-3 m/s per component (typical reanalysis wind error), all models, ETEX + CAPTEX.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
{
for r in 1 2 3 4 5 7; do for s in 0 1 2; do for m in colr comlp dense puff; do
  echo "--dataset captex --release $r --model $m --wind met --seed $s --bias_max_ms 3 --tag _b3 --save_pred 1"
done; done; done
for s in 0 1 2 3 4; do for m in colr comlp dense puff; do
  echo "--dataset etex --model $m --wind met --seed $s --bias_max_ms 3 --tag _b3 --save_pred 1"
done; done
} | xargs -P ${WORKERS:-32} -I{} sh -c "$PY etex.py {} >> bias.log 2>&1"
echo "BIAS DONE" >> bias.log
