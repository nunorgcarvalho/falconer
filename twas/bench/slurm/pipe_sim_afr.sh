#!/bin/bash
ROOT=$FT_ROOT; L=$LDREF; G=$FUSION_DIR/glist-hg19
cd $ROOT
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
rm -rf work/pipe/expr_afr
python3 src/sim/simulate_expression.py --bfile-chr $L/1000G.AFR.nomono. --glist $G --chroms 1-22 --n-genes 20 --keep-n 500 --seed 22 --shared-with work/pipe/expr_eur --out work/pipe/expr_afr
python3 src/sim/simulate_gwas.py --ref-chr $L/1000G.AFR.nomono. --expr-sim work/pipe/expr_afr --causal-from work/pipe/gwas/eur.truth.tsv --seed 32 --out work/pipe/gwas/afr
wc -l work/pipe/expr_eur/genes.tsv work/pipe/expr_afr/genes.tsv; ls work/pipe/gwas | wc -l
