#!/bin/bash
# Submit the reference (PRScs.py) baseline runs.
# usage: ROOT=... SRC=... bench/cluster/submit_ref.sh SECTION [CHROMS]
#   main    the two genome-wide traits, one chromosome per job, default settings (CHROMS, default 1-22)
#   chr22   the other simulated traits, option combinations, multi-threaded BLAS
#   scal    thread-scaling batch (chromosomes 1 and 22, 1 and 8 BLAS threads)
#   official  runs on the official PRS-CS panel (export PANEL=/path/ldblk_1kg_eur)
#   extra   other seeds, and fixed phi for the remaining traits (the many-chain comparison)
# Every run uses --seed=1 unless EXTRA says otherwise, and one BLAS thread unless THREADS is set.
set -e
export ROOT SRC PANEL
cd "$ROOT/logs"
SECTION=${1:?section}
CHROMS=${2:-1-22}
sub() {  # sub TAG TRAIT NGWAS THREADS TIME ARRAY EXTRA
    # variables travel through the environment: values with commas cannot go into --export=
    TOOL=ref TAG=$1 TRAIT=$2 NGWAS=$3 THREADS=$4 EXTRA="--seed=1 $7" \
        sbatch -t "$5" -c $((2 * $4)) --mem=6G --array="$6" -J "pr_$1" -o "ref_$1_$2_%a_t$4.log" \
        --export=ALL "$SRC/bench/cluster/run.sh"
}
case $SECTION in
main)
    for spec in "t1 100000" "prca 140254"; do
        set -- $spec
        sub genome $1 $2 1 2:55:00 $CHROMS ""
    done ;;
chr22)
    for spec in "t2 50000" "t3 20000" "t4 500000" "t5 200000" "t6 10000"; do
        set -- $spec
        sub genome $1 $2 1 0:40:00 22 ""
    done
    sub phi1e-2 t1 100000 1 0:40:00 22 "--phi=1e-2"
    sub phi1e-4 t1 100000 1 0:40:00 22 "--phi=1e-4 --write_psi=TRUE"
    sub ab t2 50000 1 0:40:00 22 "--a=1.5 --b=1 --beta_std=TRUE"
    sub pst t3 20000 1 0:40:00 22 "--n_iter=600 --n_burnin=300 --thin=3 --write_pst=TRUE --write_psi=TRUE"
    sub genome t1 100000 4 0:40:00 22 ""
    sub genome t1 100000 8 0:40:00 22 ""
    sub genome t1 100000 8 2:55:00 1 "" ;;
official)   # the official PRS-CS panel (PANEL=.../ldblk_1kg_eur must be exported)
    sub off prca 140254 1 2:55:00 $CHROMS ""
    sub off t1 100000 1 2:55:00 1,22 ""
    sub off t1 100000 8 2:55:00 1,22 "" ;;
scal)       # thread-scaling batch: submitted together with submit_fast.sh scal on an otherwise idle allocation
    for T in 1 8; do
        sub scal t1 100000 $T 0:40:00 22 ""
        sub scal t1 100000 $T 2:55:00 1 ""
    done ;;
extra)
    for S in 2 3; do
        sub seed$S t1 100000 1 0:40:00 22 "--seed=$S"
    done
    for spec in "t2 50000" "t3 20000" "t4 500000" "t5 200000" "t6 10000"; do
        set -- $spec
        sub phi1e-2 $1 $2 1 0:40:00 22 "--phi=1e-2"
        sub phi1e-4 $1 $2 1 0:40:00 22 "--phi=1e-4"
    done ;;
esac
