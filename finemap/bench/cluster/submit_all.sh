#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: submit_all.sh TAG   -> submits the benchmark suite for snapshot TAG (see snap.sh)
F=$FALCONER_WORK/finemap; TAG=$1; L=$F/work/loci; O=$F/work/res/$TAG; mkdir -p $O
sb() { local name=$1 thr=$2 mem=$3 tl=$4; shift 4; sbatch -p short -n 1 -c $((thr*2)) --mem $mem -t $tl -J $name -o $F/logs/$name.$TAG.out --export=ALL,TAG=$TAG $F/jobs/bench.sh $name $thr "$@" | tail -1; }
for t in 1 8; do sb fm_rss$t $t 24G 20 bench_susie.R --loci $L/std_all --out $O/susie_rss.t$t.tsv --mode rss; done
sb fm_ref1 1 24G 25 bench_susie.R --loci $L/std_all --out $O/susie_rss_ref.t1.tsv --mode rss_ref
sb fm_fac1 1 24G 15 bench_susie.R --loci $L/std_all --out $O/susie_rss_factor.t1.tsv --mode rss_factor
for t in 1 8; do sb fm_ind$t $t 24G 15 bench_susie.R --loci $L/std_all --out $O/susie_indiv.t$t.tsv --mode indiv; done
sb fm_big8 8 80G 20 bench_susie.R --loci $L/big_all --out $O/susie_rss_big.t8.tsv --mode rss
sb fm_big1 1 80G 120 bench_susie.R --loci $L/big_all --out $O/susie_rss_big.t1.tsv --mode rss
for t in 1 8; do sb fm_many$t $t 32G 20 bench_susie.R --loci $L/many_all --out $O/susie_rss_many.t$t.tsv --mode rss --ref-traits 16; done
for t in 1 8; do sb fm_col$t $t 32G 20 bench_coloc.R --loci $L/std_all --out $O/coloc.t$t.tsv; done
# peak memory: reference and falconer in separate processes (max RSS is recorded by timeit.py)
for set in mem5k mem20k; do for only in ref fast; do tl=15; [ $set$only = mem20kref ] && tl=45
  sb fm_${set}_$only 1 80G $tl bench_susie.R --loci $L/$set --out $O/${set}_$only.tsv --mode rss --only $only --max-traits 2 --batch FALSE; done; done
