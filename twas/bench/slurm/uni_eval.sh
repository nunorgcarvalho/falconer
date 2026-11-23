#!/bin/bash
# The unified weight engine (default mode) on the simulated EUR study (440 phenotypes, n = 400):
# wall/CPU time with 8 processes and with 1, with and without BSLMM; comparison with the
# FUSION-exact mode; out-of-sample accuracy against the simulated truth.   usage: uni_eval.sh [t8|cal|t1|acc|twas]
WHAT=${1:-t8}
ROOT=$FT_ROOT; SIM=$ROOT/work/pipe/expr_eur
cd $ROOT
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -c "import sys; sys.path.insert(0, \"src\"); from fasttwas import kernel; assert kernel.load() is not None"
run() {  # label out models threads
    /usr/bin/python3 jobs/timeit.py $1 work/timings.tsv -- python3 src/fasttwas.py weights --bfile "$SIM/study.{chr}" --expr $SIM/expr.bed.gz --covar $SIM/covar.txt --out work/pipe/$2 --models $3 --threads $4
}
if [ $WHAT = t8 ]; then
    run fast.weights.pipe_eur.unified5.t8 wuni5_eur blup,lasso,top1,enet,bslmm 8
    run fast.weights.pipe_eur.unified4.t8 wuni4_eur blup,lasso,top1,enet 8
    run fast.weights.pipe_eur.unified3.t8 wuni3_eur lasso,top1,enet 8
elif [ $WHAT = cal ]; then
    # like for like: the FUSION-exact mode and the unified engine back to back on one node
    /usr/bin/python3 jobs/timeit.py fast.weights.pipe_eur.batch.t8.ref work/timings.tsv -- python3 src/fasttwas.py weights --fusion_compat --bfile "$SIM/study.{chr}" --expr $SIM/expr.bed.gz --covar $SIM/covar.txt --out work/pipe/wcal_eur --models lasso,top1,enet --lasso_lambda 0.12 --threads 8 --no_rdat
    run fast.weights.pipe_eur.unified3.t8 wuni3_eur lasso,top1,enet 8
    run fast.weights.pipe_eur.unified4.t8 wuni4_eur blup,lasso,top1,enet 8
    run fast.weights.pipe_eur.unified5.t8 wuni5_eur blup,lasso,top1,enet,bslmm 8
elif [ $WHAT = t1 ]; then
    run fast.weights.pipe_eur.unified4.t1 wuni4t1_eur blup,lasso,top1,enet 1
    run fast.weights.pipe_eur.unified5.t1 wuni5t1_eur blup,lasso,top1,enet,bslmm 1
elif [ $WHAT = twas ]; then
    # the TWAS of the 20 simulated traits with the unified weights, against the TWAS with the FUSION-exact weights
    P=work/pipe; mkdir -p $P/twas_uni3 $P/twas_uni5
    SS=$(for t in $(seq 1 20); do printf "%s," $P/gwas/eur.$t.sumstats.gz; done | sed "s/,$//")
    for k in 3 5; do
        OUT=$(for t in $(seq 1 20); do printf "%s," "$P/twas_uni$k/t$t.{chr}.dat"; done | sed "s/,$//")
        python3 src/fasttwas.py assoc --sumstats $SS --weights $P/wuni${k}_eur.npz --ref_ld_chr $LDREF/1000G.EUR. --out "$OUT" --threads 8 > /dev/null
    done
    echo "=== TWAS, 20 traits: FUSION-exact weights (A) vs unified engine (B), lasso+top1+enet"
    python3 src/bench/compare_twas_runs.py "$P/twas_fast/t{trait}.{chr}.dat" "$P/twas_uni3/t{trait}.{chr}.dat" --truth $P/gwas/eur.truth.tsv
    echo "=== TWAS, 20 traits: FUSION-exact weights, 3 models (A) vs unified engine, all five models (B)"
    python3 src/bench/compare_twas_runs.py "$P/twas_fast/t{trait}.{chr}.dat" "$P/twas_uni5/t{trait}.{chr}.dat" --truth $P/gwas/eur.truth.tsv
else
    echo "=== FUSION-exact mode (A: blup,lasso,top1,enet) vs unified engine (B)"
    python3 src/bench/compare_modes.py work/pipe/wfast4_eur work/pipe/wuni5_eur
    echo "=== exact-chain default mode (A: genes finished within the time limit) vs unified engine (B)"
    python3 src/bench/compare_modes.py work/pipe/wdef5_eur work/pipe/wuni5_eur
    echo "=== out-of-sample accuracy, all genes: FUSION, FUSION-exact mode (fixed / Monte-Carlo lasso penalty), unified"
    python3 src/bench/eval_truth.py --truth $SIM/truth_beta.tsv.gz --genes $SIM/genes.tsv --bfile-chr $LDREF/1000G.EUR. --study-fam $SIM/study.1.fam \
        work/pipe/wfusion_eur work/pipe/wfast_eur work/pipe/wfast4_eur work/pipe/wuni5_eur
    echo "=== out-of-sample accuracy, genes with exact-chain BSLMM weights"
    python3 src/bench/eval_truth.py --truth $SIM/truth_beta.tsv.gz --genes $SIM/genes.tsv --bfile-chr $LDREF/1000G.EUR. --study-fam $SIM/study.1.fam \
        work/pipe/wdef5_eur work/pipe/wuni5_eur
fi
