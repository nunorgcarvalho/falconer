#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# final-code timing of 20 cell-type annotations in one pass (chr22) + comparison with the 20 CBIIT runs
R=$FALCONER_WORK
$R/jobs/cts_l2.sh fast 22 20 1
$R/jobs/cts_l2.sh fast 22 20 8
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
for k in $(seq 1 20); do python3 $R/ldsc/bench/compare_outputs.py $R/work/cts/cbiit/ct$k.22 $R/work/cts/fast/ct$k.22 --label cts.ct$k.chr22; done
