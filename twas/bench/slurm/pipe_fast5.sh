#!/bin/bash
# default mode (corrected behaviour) on the simulated EUR study: (a) same models as the compat run -> comparison of
# the two modes; (b) all five models incl. the native BSLMM (timing).   usage: pipe_fast5.sh THREADS
TH=${1:-8}
ROOT=$FT_ROOT; SIM=$ROOT/work/pipe/expr_eur
cd $ROOT
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/usr/bin/python3 jobs/timeit.py fast.weights.pipe_eur.default.t$TH work/timings.tsv -- python3 src/fasttwas.py weights --bfile "$SIM/study.{chr}" --expr $SIM/expr.bed.gz --covar $SIM/covar.txt --out work/pipe/wdef_eur --models lasso,top1,enet --lasso_lambda 0.12 --threads $TH
echo "=== compat (A) vs default (B), lasso+top1+enet"
python3 src/bench/compare_modes.py work/pipe/wfast_eur work/pipe/wdef_eur
/usr/bin/python3 jobs/timeit.py fast.weights.pipe_eur.batch5.t$TH work/timings.tsv -- python3 src/fasttwas.py weights --bfile "$SIM/study.{chr}" --expr $SIM/expr.bed.gz --covar $SIM/covar.txt --out work/pipe/wdef5_eur --models blup,lasso,top1,enet,bslmm --threads $TH
python3 - <<PY
import pandas as pd, numpy as np, sys, glob, os
sys.path.insert(0, "src")
from fasttwas import rdata
from fasttwas.panel import _num
best = {}
for f in glob.glob("work/pipe/wdef5_eur/*.wgt.RDat"):
    d = rdata.load(f); cv = _num(d["cv.performance"]); cols = list(d["cv.performance"].colnames)
    k = int(np.nanargmax(cv[0])); best[cols[k]] = best.get(cols[k], 0) + 1
    for m, v in zip(cols, cv[0]): best.setdefault("R2:" + m, []).append(v)
print("best model by CV R2:", {k: v for k, v in best.items() if not k.startswith("R2:")})
print("mean CV R2:", {k[3:]: round(float(np.nanmean(v)), 4) for k, v in best.items() if k.startswith("R2:")})
PY
