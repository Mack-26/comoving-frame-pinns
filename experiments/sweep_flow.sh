#!/bin/bash
# Flow-map low-rank PINN pilot (flowmap.py). Run from experiments/.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
{
for flow in swirl shear; do for amp in 1.0 2.0; do for s in 0 1 2; do
  if [ $flow = swirl ]; then fa="--flow swirl --A $amp"; else fa="--flow shear --s $amp"; fi
  for m in fmlr colr dense; do echo "$fa --model $m --seed $s"; done
  echo "$fa --model fmlr --seed $s --oracle 1 --frame_search 0 --tag _oracle"
done; done; done
} | xargs -P ${WORKERS:-48} -I{} sh -c "$PY flowmap.py {} --out results_flow >> flow.log 2>&1"
echo "FLOW DONE" >> flow.log
