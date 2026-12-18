#!/bin/bash
# External benchmark: PDEBench 1D advection (beta = 1, 4), inverse setting (beta unknown, 8 sensors, 2% noise,
# first half of [0, 2] observed, second half forecast), fixed frame vs transport frame for each architecture.
# Extracts 10 samples per beta from the PDEBench 1D advection HDF5 files (DaRUS doi:10.18419/darus-2986), then runs.
# Set PDEB_DIR to the folder holding 1D_Advection_Sols_beta1.0.hdf5 and 1D_Advection_Sols_beta4.0.hdf5.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
PDEB_DIR=${PDEB_DIR:-data/pdebench_raw}
mkdir -p data
$PY pdebench_data.py --h5 $PDEB_DIR/1D_Advection_Sols_beta4.0.hdf5 --beta 4.0 --n 10 --nx 256 --out data/pdebench_adv_beta4.npz
$PY pdebench_data.py --h5 $PDEB_DIR/1D_Advection_Sols_beta1.0.hdf5 --beta 1.0 --n 10 --nx 256 --out data/pdebench_adv_beta1.npz
{
for b in 1 4; do for i in 0 1 2 3 4 5 6 7 8 9; do
  P="--pdebench data/pdebench_adv_beta$b.npz --pdebench_sample $i --c_max 12 --sindy 0 --frame_search 1 --tag _pdeb${b}_i$i --out results_pdebench"
  for m in dense frame_mlp dense_ff frame_ff small frame_small lowrank frame_lowrank colr; do echo "study.py --model $m $P"; done
  echo "study.py --model sep --R 16 --t_ff 32 --t_width 64 $P"
  if [ $i -lt 5 ]; then
    echo "tinn.py $P"; echo "tinn.py --comoving 1 $P"
  fi
done; done
} | xargs -P ${WORKERS:-60} -I{} sh -c "$PY {} >> pdebench.log 2>&1"
echo "PDEBENCH DONE" >> pdebench.log
