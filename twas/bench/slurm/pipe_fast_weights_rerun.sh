#!/bin/bash
# timing of the batch run (settings of the FUSION baseline) with a given number of processes
POP=$1; TH=${2:-8}
ROOT=$FT_ROOT; SIM=$ROOT/work/pipe/expr_$POP
cd $ROOT
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/usr/bin/python3 jobs/timeit.py fast.weights.pipe_$POP.batch.t$TH work/timings.tsv -- python3 src/fasttwas.py weights --fusion_compat --bfile "$SIM/study.{chr}" --expr $SIM/expr.bed.gz --covar $SIM/covar.txt --out work/pipe/wfast_rerun_$POP --models lasso,top1,enet --lasso_lambda 0.12 --threads $TH
python3 src/bench/compare_weights.py work/pipe/wfusion_$POP work/pipe/wfast_rerun_$POP --stochastic none
