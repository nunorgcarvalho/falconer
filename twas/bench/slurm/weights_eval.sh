#!/bin/bash
# end-to-end check of `fasttwas.py weights` against FUSION.compute_weights.R on a simulation
# usage: weights_eval.sh SIM(name under work/wsim) [n genes]
SIM=$1
ROOT=$FT_ROOT
cd $ROOT
source /etc/profile >/dev/null 2>&1
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -c "import sys; sys.path.insert(0, \"src\"); from fasttwas import kernel; assert kernel.load() is not None"
for cfg in nocov cov; do
  extra=""; ref=work/wfusion/$SIM; [ $cfg == cov ] && { extra="--covar $ROOT/work/wsim/$SIM/covar.txt"; ref=work/wfusion/${SIM}_cov; }
  rm -rf work/wfast/$SIM.$cfg; mkdir -p work/wfast/$SIM.$cfg
  jobs/fast_weights_loop.sh $ROOT/work/wsim/$SIM $ROOT/work/wfast/$SIM.$cfg $SIM.$cfg --models lasso,top1,enet $extra 2> work/wfast/$SIM.$cfg.log
  echo "=== $SIM $cfg : fast vs FUSION ($ref)"
  python3 src/bench/compare_weights.py $ref work/wfast/$SIM.$cfg
done
