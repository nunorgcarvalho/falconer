#!/bin/bash
# fasttwas with all five models on the genes of the FUSION five-model baseline (compat mode, same seeds) + comparison
ROOT=$FT_ROOT; SIM=$ROOT/work/wsim/eur
cd $ROOT
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
rm -rf work/wfast/eur5; mkdir -p work/wfast/eur5
for g in $(ls work/wfusion/eur5/*.wgt.RDat | xargs -n1 basename | sed "s/.wgt.RDat//"); do
  /usr/bin/python3 jobs/timeit.py fast.weights5.eur.$g work/timings.tsv -- python3 src/fasttwas.py weights --bfile $SIM/genes/$g --pheno $SIM/genes/$g.pheno --out work/wfast/eur5/$g --models blup,lasso,top1,enet,bslmm --lasso_lambda 0.12 --seed 7 --fusion_compat --verbose 0 2>/dev/null
done
python3 src/bench/compare_weights.py work/wfusion/eur5 work/wfast/eur5 --stochastic none --rtol 2e-6
