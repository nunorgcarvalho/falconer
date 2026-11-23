#!/bin/bash
# usage: gemma_eval.sh NGENES SEED [extra args of test_gemma.py, e.g. --steps 20000,200000]
ROOT=$FT_ROOT
cd $ROOT
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -c "import sys; sys.path.insert(0, \"src\"); from fasttwas import kernel; assert kernel.load() is not None"
N=${1:-12}; S=${2:-7}; shift 2
python3 src/bench/test_gemma.py $ROOT/jobs/gemma.sh work/wsim/eur $ROOT/work/gemma_tmp_$SLURM_JOB_ID $N $S "$@"
rm -rf $ROOT/work/gemma_tmp_$SLURM_JOB_ID
