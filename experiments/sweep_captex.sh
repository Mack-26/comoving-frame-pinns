#!/bin/bash
# CAPTEX: 6 releases x 4 field models x 2 wind models x 3 seeds (etex.py --dataset captex). Run from experiments/.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
{
for r in 1 2 3 4 5 7; do for s in 0 1 2; do for w in met learned; do for m in colr comlp dense puff; do
  echo "--dataset captex --release $r --model $m --wind $w --seed $s --c_max 1.6 --save_pred 1"
done; done; done; done
} | xargs -P ${WORKERS:-28} -I{} sh -c "$PY etex.py {} >> captex.log 2>&1"
echo "CAPTEX DONE" >> captex.log
