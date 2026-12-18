#!/bin/bash
# Flow-map pilot 3: flow-aware frame search around the prior (shared init for every model).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
{
for flow in swirl shear; do for amp in 1.0 2.0; do for s in 0 1 2; do
  if [ $flow = swirl ]; then fa="--flow swirl --A $amp"; else fa="--flow shear --s $amp"; fi
  for m in fmlr colr dense; do echo "$fa --model $m --seed $s --prior 1 --flow_fs 1 --frame_search 0 --tag _ffs"; done
done; done; done
} | xargs -P ${WORKERS:-36} -I{} sh -c "$PY flowmap.py {} --out results_flow >> flow3.log 2>&1"
echo "FLOW3 DONE" >> flow3.log
