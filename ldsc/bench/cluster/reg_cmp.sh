#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# fastldsc vs CBIIT / bulik on the simulated traits: h2 (two reference sets), rg, h2-cts
R=$FALCONER_WORK; W=$R/work/reg; C=$R/ldsc/bench/compare_outputs.py
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
cd $W
for t in $(seq 1 10); do
  for k in base uni; do
    python3 $C cbiit.h2.$k.sim50.$t fast.h2.$k.sim50.$t --label h2.$k.single.$t
    python3 $C cbiit.h2.$k.sim50.$t fast.h2multi.$k.t1.sim50.$t --label h2.$k.multi_t1.$t
    python3 $C cbiit.h2.$k.sim50.$t fast.h2multi.$k.t8.sim50.$t --label h2.$k.multi_t8.$t
  done
done
python3 $C cbiit.rg.1v49 fast.rg.1v49.t1 --label rg.1v49
[ -e fast.rg.1v49.t8.log ] && python3 $C cbiit.rg.1v49 fast.rg.1v49.t8 --label rg.1v49.t8
python3 $C cbiit.rg.2v48 fast.rg.2v48.t1 --label rg.2v48
python3 $C cbiit.rg.2v48 fast.rg.2v48.t8 --label rg.2v48.t8
python3 $C bulik.h2cts fast.h2cts.t1 --label h2cts.vs.bulik.t1
python3 $C bulik.h2cts fast.h2cts.t8 --label h2cts.vs.bulik.t8
