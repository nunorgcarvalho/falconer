#!/bin/bash
# deterministic comparison incl. the lasso: FUSION run through the fixed-lambda plink wrapper vs fasttwas --lasso_lambda
ROOT=$FT_ROOT; SIM=$ROOT/work/wsim/eur
cd $ROOT
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 src/fasttwas.py weights --fusion_compat --bfile "$SIM/study.{chr}" --expr $SIM/expr.bed.gz --out work/wfast/eur_fix --models lasso,top1,enet --lasso_lambda 0.12 --threads 2
python3 src/fasttwas.py weights --fusion_compat --bfile "$SIM/study.{chr}" --expr $SIM/expr.bed.gz --covar $SIM/covar.txt --out work/wfast/eur_fix_cov --models lasso,top1,enet --lasso_lambda 0.12 --threads 2
echo "=== fixed lasso lambda, no covariates"; python3 src/bench/compare_weights.py work/wfusion/eur_fix work/wfast/eur_fix --stochastic none
echo "=== fixed lasso lambda, covariates"; python3 src/bench/compare_weights.py work/wfusion/eur_fix_cov work/wfast/eur_fix_cov --stochastic none
