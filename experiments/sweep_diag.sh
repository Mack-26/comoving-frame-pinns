#!/bin/bash
# Diagnostic (reviewer): true wind given (oracle), dense noise-free data on t<=0.5 (all 256 grid points), c=4.
# Separates representation/extrapolation from identification and sparse sensing.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
C="--c 4.0 --oracle 1 --frame_search 1 --n_sensors 256 --noise 0.0 --sindy 0 --out results_diag"
{
for s in 0 1 2; do
  for R in 4 8 16 32 64; do
    echo "--model sep --R $R --tag _diagR$R --seed $s $C"
    echo "--model colr --R $R --tag _diagR$R --seed $s $C"
  done
  for m in dense dense_ff frame_mlp; do echo "--model $m --tag _diag --seed $s $C"; done
done
} | xargs -P ${WORKERS:-20} -I{} sh -c "$PY study.py {} >> diag.log 2>&1"
echo "DIAG DONE" >> diag.log
