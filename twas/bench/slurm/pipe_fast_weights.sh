#!/bin/bash
# fasttwas weights (batch mode) for a population.  usage: pipe_fast_weights.sh POP THREADS
POP=$1; TH=${2:-8}
ROOT=$FT_ROOT; SIM=$ROOT/work/pipe/expr_$POP
cd $ROOT
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -c "import sys; sys.path.insert(0, \"src\"); from fasttwas import kernel; assert kernel.load() is not None"
# (a) same models/settings as the FUSION baseline (lasso lambda fixed as there)
/usr/bin/python3 jobs/timeit.py fast.weights.pipe_$POP.batch.t$TH work/timings.tsv -- python3 src/fasttwas.py weights --fusion_compat --bfile "$SIM/study.{chr}" --expr $SIM/expr.bed.gz --covar $SIM/covar.txt --out work/pipe/wfast_$POP --models lasso,top1,enet --lasso_lambda 0.12 --threads $TH
# (b) FUSION defaults: blup, lasso (Monte-Carlo lambda), top1, enet
/usr/bin/python3 jobs/timeit.py fast.weights.pipe_$POP.batch4.t$TH work/timings.tsv -- python3 src/fasttwas.py weights --fusion_compat --bfile "$SIM/study.{chr}" --expr $SIM/expr.bed.gz --covar $SIM/covar.txt --out work/pipe/wfast4_$POP --models blup,lasso,top1,enet --threads $TH
# (c) without the elastic net
/usr/bin/python3 jobs/timeit.py fast.weights.pipe_$POP.batch3.t$TH work/timings.tsv -- python3 src/fasttwas.py weights --fusion_compat --bfile "$SIM/study.{chr}" --expr $SIM/expr.bed.gz --covar $SIM/covar.txt --out work/pipe/wfast3_$POP --models blup,lasso,top1 --threads $TH --no_rdat
echo "=== fast vs FUSION weights ($POP)"
python3 src/bench/compare_weights.py work/pipe/wfusion_$POP work/pipe/wfast_$POP --stochastic none
