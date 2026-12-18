#!/bin/bash
# Flow-map pilot 2: all models start from the same imperfect prior velocity (reanalysis stand-in); n_rk check.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
{
for flow in swirl shear; do for amp in 1.0 2.0; do for s in 0 1 2; do
  if [ $flow = swirl ]; then fa="--flow swirl --A $amp"; else fa="--flow shear --s $amp"; fi
  for m in fmlr colr dense; do echo "$fa --model $m --seed $s --prior 1 --frame_search 0 --tag _prior"; done
  echo "$fa --model fmlr --seed $s --prior 1 --frame_search 0 --n_rk 16 --tag _prior_rk16"
  echo "$fa --model fmlr --seed $s --oracle 1 --frame_search 0 --n_rk 16 --tag _oracle_rk16"
done; done; done
} | xargs -P ${WORKERS:-40} -I{} sh -c "$PY flowmap.py {} --out results_flow >> flow2.log 2>&1"
echo "FLOW2 DONE" >> flow2.log
