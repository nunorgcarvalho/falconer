#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# Bias of PQL and of the pairwise estimator as a function of n / M (bench/bias_vs_nm.py),
# four values of M in parallel on one exclusive node.   usage: biasnm.sh [N] [THREADS]
ROOT=$FALCONER_WORK; FG=${FASTGREML_DIR-$ROOT/greml}
W=$FALCONER_SCRATCH/greml/biasnm; mkdir -p $W
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export FASTGREML_MKL=$ROOT/envs/greml312/lib/libmkl_rt.so.3
N=${1-10000}; THR=${2-16}; TAG=${TAG-res}
hostname; uptime
for M in ${MLIST-1000 4000 16000 64000}; do
  OMP_NUM_THREADS=$THR OPENBLAS_NUM_THREADS=$THR python3 $FG/bench/bias_vs_nm.py --n $N --m $M --reps ${REPS-20} \
    --pql-reps ${PQLREPS-5} --seed ${SEED-1} --models ${MODELS-probit,logit,cox} --threads $THR --work $W/$TAG --out $W/$TAG.n$N.m$M.tsv > $W/log.$TAG.n$N.m$M.txt 2>&1 &
done
wait
tail -n 9 $W/log.$TAG.n$N.m*.txt
