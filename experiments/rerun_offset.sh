#!/bin/bash
# Full rerun with random per-seed frame-search grid offsets (true wind never on the grid). Run from experiments/ on a many-core machine.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
( $PY sweep.py --exp all --out results --workers 50 > rerun1d.log 2>&1; echo "R1D DONE" >> rerun1d.log ) &
( {
  for c in 0.5 1.0 2.0 4.0 8.0; do for s in 0 1 2 3 4; do
    echo "lpinn.py --task ade --c $c --seed $s --frame_search 1 --out results"
    echo "lpinn.py --task ade --c $c --seed $s --frame_search 1 --lr 2e-3 --tag _lr2e-3 --out results"
    echo "tinn.py --c $c --seed $s --frame_search 1 --out results"
  done; done
  for s in 5 6 7 8 9; do
    echo "lpinn.py --task ade --c 4.0 --seed $s --frame_search 1 --out results"
    echo "lpinn.py --task ade --c 4.0 --seed $s --frame_search 1 --lr 2e-3 --tag _lr2e-3 --out results"
    echo "tinn.py --c 4.0 --seed $s --frame_search 1 --out results"
  done
  for s in 0 1 2; do for m in colr comlp; do for b in 30 50 100 200; do
    echo "convection_bench.py --mode inverse --model $m --beta $b --seed $s --beta_max 240 --out results_conv"
  done; done; done
  for s in 3 4; do for b in 30 50 100 200; do
    echo "convection_bench.py --mode inverse --model colr --beta $b --seed $s --beta_max 240 --out results_conv"
  done; done
  for c in 4.0 8.0; do for s in 0 1 2; do for m in dense dense_ff colr; do
    echo "study.py --model $m --frame_search 1 --fp64 1 --lbfgs_steps 5000 --c $c --seed $s --sindy 0 --tag _fp64 --out fp64"
  done; done; done
} | xargs -P 20 -I{} sh -c "$PY {} >> rerun_other.log 2>&1"; echo "ROTHER DONE" >> rerun_other.log ) &
wait
( $PY sweep2d.py --out results2d --workers 40 > rerun2d.log 2>&1; echo "R2D DONE" >> rerun2d.log )
echo "RERUN DONE" >> rerun1d.log
