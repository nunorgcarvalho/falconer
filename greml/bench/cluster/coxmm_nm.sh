#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# COXMM vs fastgreml (pairwise, PQL) at n / M = 10 and 0.1 (bench/coxmm_vs_nm.py)
ROOT=$FALCONER_WORK; FG=${FASTGREML_DIR-$ROOT/greml}
W=$FALCONER_SCRATCH/greml/coxmm_nm; mkdir -p $W
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export FASTGREML_MKL=$ROOT/envs/greml312/lib/libmkl_rt.so.3 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
hostname; uptime
python3 $FG/bench/coxmm_vs_nm.py --n ${1-3000} --m ${2-300,30000} --reps ${3-3} --threads 16 --work $W --out $W/res.m${2-all}.tsv \
  --coxmm $ROOT/greml_ext/COXMM/coxmm.py --coxmm-python $ROOT/envs/greml312/bin/python
