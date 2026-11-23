#!/bin/bash
POP=$1
ROOT=$FT_ROOT; SIM=$ROOT/work/pipe/expr_$POP
cd $ROOT
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/usr/bin/python3 jobs/timeit.py fast.weights.pipe_$POP.batch.t1 work/timings.tsv -- python3 src/fasttwas.py weights --fusion_compat --bfile "$SIM/study.{chr}" --expr $SIM/expr.bed.gz --covar $SIM/covar.txt --out work/pipe/wfast_t1_$POP --models lasso,top1,enet --lasso_lambda 0.12 --threads 1 --no_rdat
