#!/bin/bash
ROOT=$FT_ROOT
cd $ROOT
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 src/bench/test_lasso.py $ROOT/bin/plink work/wsim/eur /tmp/ft_lasso_$$ 40
rm -rf /tmp/ft_lasso_$$
