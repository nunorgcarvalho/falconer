#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# fastmesc vs MESC: h2med outputs (same expression scores given to both) and expression scores
R=$FALCONER_WORK; O=$R/work/mesc/orig; F=$R/work/mesc/fast; C=$R/ldsc/bench/compare_files.py
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
for e in indiv ssg8; do for t in 1 2 3; do for thr in 1 8; do
  [ -e $O/h2med.$e.t$t.all.h2med ] && [ -e $F/h2med.$e.t$t.thr$thr.all.h2med ] && { echo "== h2med $e trait $t (fast, $thr threads)"; python3 $C $O/h2med.$e.t$t $F/h2med.$e.t$t.thr$thr .all.h2med .categories.h2med; }
done; done; done
for c in $(seq 1 22); do [ -e $O/ss.$c.expscore.gz ] && { echo "== expscore-sumstat chr$c"; python3 $C $O/ss.$c $F/ss8.$c .hsq .gannot.gz .G .ave_h2cis .expscore.gz; }; done
for c in $(seq 1 22); do [ -e $O/ssg.$c.expscore.gz ] && { echo "== expscore-sumstat + gene sets chr$c"; python3 $C $O/ssg.$c $F/ssg8b.$c .hsq .gannot.gz .G .ave_h2cis .expscore.gz; }; done
for c in $(seq 1 22); do [ -e $O/indiv_tmp$c.$c.expscore.gz ] && { ln -sf indiv_tmp$c.$c.hsq $O/indiv.$c.hsq; for x in lasso gannot.gz G ave_h2cis expscore.gz; do ln -sf indiv_tmp$c.$c.$x $O/indiv.$c.$x; done; echo "== expscore-indiv chr$c"; python3 $R/ldsc/bench/compare_mesc.py $O/indiv $F/indiv $c; }; done
