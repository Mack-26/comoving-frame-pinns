#!/bin/bash
# Seeds 5-9 at c=4 for the headline table: study.py models (sweep.py --exp seeds10) + Lagrangian PINN + TINN.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
$PY sweep.py --exp seeds10 --out results --workers ${WORKERS:-24} >> seeds10.log 2>&1 &
{
for s in 5 6 7 8 9; do
  echo "lpinn.py --task ade --c 4.0 --seed $s --frame_search 1 --out results"
  echo "lpinn.py --task ade --c 4.0 --seed $s --frame_search 1 --lr 2e-3 --tag _lr2e-3 --out results"
  echo "tinn.py --c 4.0 --seed $s --frame_search 1 --out results"
done
} | xargs -P 8 -I{} sh -c "$PY {} >> seeds10.log 2>&1"
wait
echo "SEEDS10 DONE" >> seeds10.log
