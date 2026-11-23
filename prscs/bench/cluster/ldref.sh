#!/bin/bash
#SBATCH -p short -t 0:14:00 -n 1 -c 2 --mem=12G -J pcs_ld
# Build the PRS-CS-format LD panel (one chromosome per array task).  See sim/build_ldref.py.
source "$ROOT/env.sh"
python "$SRC/sim/build_ldref.py" --bfile-chr "$HM3" --blocks "$SRC/data/ldetect_EUR_fourier_ls-all.bed" \
    --out-dir "$ROOT/ref/ldblk_1kg_eur" --chrom "$SLURM_ARRAY_TASK_ID"
