#!/bin/bash
# PDEBench advection: sensor-count sweep (16/32/64 sensors; 8 is in sweep_pdebench.sh), fixed vs transport frame.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
{
for S in 16 32 64; do for b in 1 4; do for i in 0 1 2 3 4 5 6 7 8 9; do
  P="--pdebench data/pdebench_adv_beta$b.npz --pdebench_sample $i --n_sensors $S --c_max 12 --sindy 0 --frame_search 1 --tag _pdeb${b}_i$i --out results_pdebench"
  for m in dense frame_mlp dense_ff frame_ff colr; do echo "study.py --model $m $P"; done
  echo "study.py --model sep --R 16 --t_ff 32 --t_width 64 $P"
done; done; done
} | xargs -P ${WORKERS:-60} -I{} sh -c "$PY {} >> pdeb_sensors.log 2>&1"
echo "PDEBSENS DONE" >> pdeb_sensors.log
