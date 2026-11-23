#!/bin/bash
#SBATCH -p short -n 1 -J pcs
# One timed PRS-CS run.  Environment (sbatch --export):
#   TOOL    ref | fast            reference PRScs.py or fastprscs.py
#   TRAIT   name of $ROOT/sims/<TRAIT>.txt (comma-separated list for fast)
#   NGWAS   sample size(s)
#   CHROM   chromosome list ("" = all 22); with an array job the task id is the chromosome
#   THREADS BLAS threads for ref, --n_threads for fast
#   TAG     output sub-directory / label prefix;  EXTRA  further options;  TSV  timing table
#   PANEL   LD reference directory (default: $REFDIR of env.sh)
source "$ROOT/env.sh"
[ -n "$PANEL" ] && REFDIR=$PANEL
CHROM=${SLURM_ARRAY_TASK_ID:-$CHROM}
THREADS=${THREADS:-1}
TSV=${TSV:-$ROOT/results/timings.tsv}
OUT="$ROOT/out/$TAG/$TOOL.t$THREADS"
mkdir -p "$OUT" "$ROOT/results"
LABEL="$TOOL.$TAG.${TRAIT//,/+}.chr${CHROM:-all}.t$THREADS"
SST=$(echo "$TRAIT" | sed -e "s#\([^,]*\)#$ROOT/sims/\1.txt#g")
ODIR=$(echo "$TRAIT" | sed -e "s#\([^,]*\)#$OUT/\1#g")
ARGS="--ref_dir=$REFDIR --bim_prefix=$ROOT/sims/target --sst_file=$SST --n_gwas=$NGWAS --out_dir=$ODIR $EXTRA"
[ -n "$CHROM" ] && ARGS="$ARGS --chrom=$CHROM"
if [ "$TOOL" = ref ]; then
    export OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OMP_NUM_THREADS=$THREADS
    python "$SRC/bench/timeit.py" "$LABEL" "$TSV" -- python "$REFPY/PRScs.py" $ARGS
else
    python "$SRC/bench/timeit.py" "$LABEL" "$TSV" -- python "$SRC/fastprscs.py" $ARGS --n_threads=$THREADS
fi
