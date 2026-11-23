#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# Logistic mixed model: fastgreml --binary vs GMMAT::glmmkin on one simulated 0/1 trait.
# usage: bin_refs.sh TAG TRAIT SET(all|g5|ld) LINK THREADS
TAG=$1; TR=$2; SET=$3; LINK=$4; THR=$5
ROOT=$FALCONER_WORK; W=$FALCONER_SCRATCH/greml/$TAG; O=$W/bin; mkdir -p $O
FG=${FASTGREML_DIR-$ROOT/greml}
case $SET in all) C="all";; g5) C=$(seq -f "g%g" 1 5);; ld) C=$(seq -f "ld%g" 1 6);; esac
L=$O/list.$SET.txt; for c in $C; do echo "$W/grm/$c 1"; done > $L
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OMP_NUM_THREADS=$THR MKL_NUM_THREADS=$THR OPENBLAS_NUM_THREADS=$THR
export FASTGREML_MKL=$ROOT/envs/greml312/lib/libmkl_rt.so.3
for s in direct chol; do
T0=$SECONDS
python3 $FG/fastgreml.py --reml --grm_list $L --phenotype_file $W/$TAG.phen.csv --trait $TR --binary $LINK --estimator pql \
  --covariate_file $W/$TAG.covar.csv --covariate_names all --num_threads $THR --solver $s --output_file $O/fast.$TR.$SET.$LINK.$s > $O/fast.$TR.$SET.$LINK.$s.log 2>&1
echo "fastgreml $s $TR $SET $LINK: $((SECONDS - T0)) s"; cat $O/fast.$TR.$SET.$LINK.$s.glmm.vc.csv; grep "PQL iterations" $O/fast.$TR.$SET.$LINK.$s.log
done
module load R/4.5.1 >/dev/null 2>&1
T0=$SECONDS
R_LIBS=$ROOT/envs/Rlib Rscript $FG/bench/gmmat_ref.R $L $W/$TAG.phen.csv $TR $W/$TAG.covar.csv $LINK $O/gmmat.$TR.$SET.$LINK.csv 2>&1 | tail -12
echo "GMMAT total $TR $SET $LINK: $((SECONDS - T0)) s"
