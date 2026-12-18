#!/bin/bash
# Transport-frame plug-in: co-moving versions of fixed-frame baselines (only change x -> x - X(t)); Peclet sweep,
# frame search with random grid offsets, seeds 0-4 (and 5-9 at c=4).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
{
for c in 0.5 1.0 2.0 4.0 8.0; do
  if [ $c = 4.0 ]; then SEEDS="0 1 2 3 4 5 6 7 8 9"; else SEEDS="0 1 2 3 4"; fi
  for s in $SEEDS; do
    for m in frame_ff frame_small frame_lowrank; do echo "study.py --model $m --c $c --seed $s --frame_search 1 --sindy 0 --out results"; done
    echo "tinn.py --c $c --seed $s --frame_search 1 --comoving 1 --out results"
  done
done
} | xargs -P ${WORKERS:-40} -I{} sh -c "$PY {} >> plugin.log 2>&1"
echo "PLUGIN DONE" >> plugin.log
