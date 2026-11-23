#!/bin/bash
#SBATCH -p short -t 2:00:00 -n 1 -c 16 --mem=16G -J pcs_ldp
# Install bigsnpr into a private library (first run) and time LDpred2 / lassosum2 on chromosome 22.
module load R/4.5.1
export R_LIBS="$ROOT/Rlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$R_LIBS" "$ROOT/out/ldpred2"
Rscript -e 'if (!requireNamespace("bigsnpr", quietly = TRUE)) install.packages("bigsnpr", repos = "https://cloud.r-project.org", Ncpus = 8)' > "$ROOT/logs/ldpred2_install.log" 2>&1
# simulated trait t1 in BETA/SE layout, chromosome 22 genotypes of the panel
Rscript "$SRC/bench/competitors/ldpred2_chr.R" "${HM3:-$HM3PREFIX}22" "$ROOT/sims/t1.txt" 100000 "$ROOT/out/ldpred2" 8
