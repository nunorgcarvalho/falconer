#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: sim_mesc.sh TAG CHROMS [extra]
TAG=$1; CHR=$2; shift 2
ROOT=$FALCONER_WORK
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
python3 $ROOT/ldsc/sim/simulate_mesc.py --bfile-chr $FALCONER_REF/LDSC/REF/1000G.EUR.QC. --gene-coords $ROOT/ext/mesc/data/gene_coords.txt --hm3 $ROOT/ext/mesc/data/hm3_snps.txt --chroms $CHR --out $ROOT/work/mesc/$TAG "$@"
