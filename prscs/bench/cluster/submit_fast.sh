#!/bin/bash
# Submit fastprscs runs that mirror bench/cluster/submit_ref.sh (same inputs, options, seed).
# Every run names its mode: --linalg=exact unless the section adds --linalg=fast (the default).
# usage: ROOT=... SRC=... bench/cluster/submit_fast.sh SECTION [CHROMS]
#   main    per-chromosome runs of the two genome-wide traits, 1 and 8 threads (CHROMS, default 1-22)
#   chr22   the other traits, the option combinations and thread scaling
#   fla     the same in the default mode, --linalg=fast (tags ending in fla)
#   fla2    default-mode runs of the option combinations, whole-genome and official-panel rows
#   scal    thread-scaling batch (chromosomes 1 and 22; 1, 2, 4, 8, 16 threads)
#   multi   18 chains (6 traits x 3 phi) in one run
#   wg      whole genome in one process
#   official  runs on the official PRS-CS panel (export PANEL=/path/ldblk_1kg_eur)
set -e
export ROOT SRC PANEL
cd "$ROOT/logs"
SECTION=${1:?section}
CHROMS=${2:-1-22}
# only the official-panel runs may use $PANEL; every other run uses the panel of env.sh
OFFICIAL_PANEL=$PANEL
PANEL=
[ "$SECTION" = official ] && PANEL=$OFFICIAL_PANEL
sub() {  # sub TAG TRAIT NGWAS THREADS TIME ARRAY EXTRA [MEM]
    # variables travel through the environment: values with commas cannot go into --export=
    TOOL=fast TAG=$1 TRAIT=$2 NGWAS=$3 THREADS=$4 CHROM=$CHROM EXTRA="--seed=1 --linalg=exact $7" \
        sbatch -t "$5" -c $((2 * $4)) --mem=${8:-8G} ${6:+--array=$6} -J "pf_$1" -o "fast_$1_${2//,/+}_%a_t$4.log" \
        --export=ALL "$SRC/bench/cluster/run.sh"
}
case $SECTION in
main)
    for spec in "t1 100000" "prca 140254"; do
        set -- $spec
        sub genome $1 $2 1 1:30:00 $CHROMS ""
        sub genome $1 $2 8 0:14:00 $CHROMS ""
    done ;;
chr22)
    for spec in "t2 50000" "t3 20000" "t4 500000" "t5 200000" "t6 10000"; do
        set -- $spec
        sub genome $1 $2 1 0:14:00 22 ""
        sub genome $1 $2 8 0:10:00 22 ""
        sub phi1e-2 $1 $2 8 0:10:00 22 "--phi=1e-2"
        sub phi1e-4 $1 $2 8 0:10:00 22 "--phi=1e-4"
    done
    for T in 1 8; do
        sub phi1e-2 t1 100000 $T 0:14:00 22 "--phi=1e-2"
        sub phi1e-4 t1 100000 $T 0:14:00 22 "--phi=1e-4 --write_psi=TRUE"
        sub ab t2 50000 $T 0:14:00 22 "--a=1.5 --b=1 --beta_std=TRUE"
        sub pst t3 20000 $T 0:14:00 22 "--n_iter=600 --n_burnin=300 --thin=3 --write_pst=TRUE --write_psi=TRUE"
    done
    for T in 2 4 16; do
        sub genome t1 100000 $T 0:14:00 22 ""
        sub genome t1 100000 $T 0:40:00 1 ""
    done
    for S in 2 3; do
        sub seed$S t1 100000 8 0:10:00 22 "--seed=$S"
    done ;;
scal)       # thread-scaling batch (see submit_ref.sh)
    for T in 1 2 4 8 16; do
        sub scal t1 100000 $T 0:14:00 22 ""
        sub scal t1 100000 $T 0:50:00 1 ""
        sub scalfla t1 100000 $T 0:14:00 22 "--linalg=fast"
        sub scalfla t1 100000 $T 0:40:00 1 "--linalg=fast"
    done ;;
fla)
    for spec in "t1 100000" "prca 140254"; do
        set -- $spec
        sub fla $1 $2 1 1:00:00 $CHROMS "--linalg=fast"
        sub fla $1 $2 8 0:14:00 $CHROMS "--linalg=fast"
    done
    for spec in "t2 50000" "t3 20000" "t4 500000" "t5 200000" "t6 10000"; do
        set -- $spec
        sub fla $1 $2 8 0:10:00 22 "--linalg=fast"
    done ;;
official)   # the official PRS-CS panel (PANEL=.../ldblk_1kg_eur must be exported)
    for T in 1 8; do
        sub off prca 140254 $T 1:30:00 $CHROMS ""
        sub off t1 100000 $T 1:30:00 1,22 ""
        sub offfla prca 140254 $T 1:00:00 $CHROMS "--linalg=fast"
    done
    CHROM= sub offwg prca 140254 8 1:30:00 "" "" 24G
    CHROM= sub offwg prca 140254 16 1:30:00 "" "" 24G ;;
fla2)
    F="--linalg=fast"
    for spec in "t2 50000" "t3 20000" "t4 500000" "t5 200000" "t6 10000"; do
        set -- $spec
        sub fla $1 $2 1 0:14:00 22 "$F"
    done
    for T in 1 8; do
        sub phi1e-2fla t1 100000 $T 0:14:00 22 "--phi=1e-2 $F"
        sub phi1e-4fla t1 100000 $T 0:14:00 22 "--phi=1e-4 --write_psi=TRUE $F"
        sub abfla t2 50000 $T 0:14:00 22 "--a=1.5 --b=1 --beta_std=TRUE $F"
        sub pstfla t3 20000 $T 0:14:00 22 "--n_iter=600 --n_burnin=300 --thin=3 --write_pst=TRUE --write_psi=TRUE $F"
    done
    CHROM= sub wgfla t1 100000 16 1:00:00 "" "$F" 24G
    CHROM= sub wgfla prca 140254 8 1:00:00 "" "$F" 24G
    if [ -n "$OFFICIAL_PANEL" ]; then
        PANEL=$OFFICIAL_PANEL
        for T in 1 8; do sub offfla t1 100000 $T 1:00:00 1,22 "$F"; done
        for T in 8 16; do CHROM= sub offwgfla prca 140254 $T 1:00:00 "" "$F" 24G; done
    fi ;;
multi)
    ALL=t1,t2,t3,t4,t5,t6
    NS=100000,50000,20000,500000,200000,10000
    for T in 8 16; do
        CHROM=22 sub multi $ALL $NS $T 0:30:00 "" "--phi=auto,1e-2,1e-4" 8G
        CHROM=22 sub multifla $ALL $NS $T 0:30:00 "" "--phi=auto,1e-2,1e-4 --linalg=fast" 8G
    done ;;
wg)
    for T in 8 16; do
        CHROM= sub wg t1 100000 $T 1:30:00 "" "" 24G
    done
    CHROM= sub wg prca 140254 8 1:30:00 "" "" 24G
    CHROM= sub wgfla t1 100000 8 1:00:00 "" "--linalg=fast" 24G ;;
esac
