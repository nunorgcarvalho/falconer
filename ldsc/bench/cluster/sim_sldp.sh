#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
TAG=$1; CHR=$2; shift 2
ROOT=$FALCONER_WORK
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
python3 $ROOT/ldsc/sim/simulate_sldp.py --bfile-chr $FALCONER_REF/LDSC/REF/1000G.EUR.QC. --print-snps $ROOT/work/sldp/ref/print_snps.txt --chroms $CHR --out $ROOT/work/sldp/$TAG "$@"
