#!/bin/bash
# USGS dye-tracer forecasting: observe stations 1-2, forecast all downstream stations. Protocol frozen before results:
# 6000 Adam steps, lr 2e-3, lambda 0.1, 2048 collocation points, 5 seeds; baselines deterministic.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
{
for e in umor ysr bpr; do
  for m in persist ade; do echo "--event $e --model $m"; done
  for m in pinn frame colr; do for s in 0 1 2 3 4; do echo "--event $e --model $m --seed $s"; done; done
done
} | xargs -P ${WORKERS:-51} -I{} sh -c "$PY dye.py {} >> dye.log 2>&1"
echo "DYE DONE" >> dye.log
