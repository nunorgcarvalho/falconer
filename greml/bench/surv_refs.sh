#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# Cox mixed model: fastgreml vs COXMM vs coxme on one simulated survival trait.
# usage: surv_refs.sh TAG K(trait number) THREADS
TAG=$1; K=$2; THR=$3
ROOT=$FALCONER_WORK; W=$FALCONER_SCRATCH/greml/$TAG; O=$W/surv; mkdir -p $O
FG=${FASTGREML_DIR-$ROOT/greml}
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OMP_NUM_THREADS=$THR MKL_NUM_THREADS=$THR OPENBLAS_NUM_THREADS=$THR
export FASTGREML_MKL=$ROOT/envs/greml312/lib/libmkl_rt.so.3
python3 - <<PY
import pandas as pd
ph = pd.read_csv("$W/$TAG.phen.csv"); cv = pd.read_csv("$W/$TAG.covar.csv")
ids = [l.strip() for l in open("$W/grm/all.grm.iid")]
d = ph[["IID", "t$K", "e$K"]].merge(cv, on="IID").dropna()
d = d.set_index(d.IID.astype(str)).loc[[i for i in ids if i in set(d.IID.astype(str))]]
pd.DataFrame({"IID": d.IID, "start": 0, "stop": d["t$K"], "event": d["e$K"].astype(int)}).to_csv("$O/t$K.events.tsv", sep="\t", index=False)
d[["IID"] + [c for c in cv.columns if c not in ("IID", "intercept")]].to_csv("$O/t$K.fixed.tsv", sep="\t", index=False)
open("$O/t$K.keep", "w").write("\n".join(d.IID.astype(str)) + "\n")
PY
python3 $FG/bench/mph2gcta.py $W/grm/all $O/t$K.all $O/t$K.keep
echo "$W/grm/all 1" > $O/list.all.txt
T0=$SECONDS
python3 $FG/fastgreml.py --reml --grm_list $O/list.all.txt --phenotype_file $W/$TAG.phen.csv --trait t$K --cox_event e$K --estimator pql \
  --covariate_file $W/$TAG.covar.csv --covariate_names all --num_threads $THR --solver direct --output_file $O/fast.t$K > $O/fast.t$K.log 2>&1
echo "fastgreml t$K: $((SECONDS - T0)) s"; grep -E "total tau|PQL iterations" $O/fast.t$K.log
source $ROOT/envs/greml312/bin/activate
T0=$SECONDS
python $ROOT/greml_ext/COXMM/coxmm.py -e $O/t$K.events.tsv -g $O/t$K.all -f $O/t$K.fixed.tsv -s IID -o $O/coxmm.t$K.txt > $O/coxmm.t$K.log 2>&1
echo "COXMM t$K: $((SECONDS - T0)) s"; cat $O/coxmm.t$K.txt; tail -3 $O/coxmm.t$K.log
deactivate
module load R/4.5.1 >/dev/null 2>&1
R_LIBS=$ROOT/envs/Rlib Rscript $FG/bench/coxme_ref.R $O/t$K.all $O/t$K.events.tsv $O/t$K.fixed.tsv 2>&1 | tail -6
