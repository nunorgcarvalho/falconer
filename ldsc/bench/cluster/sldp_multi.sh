#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# fastsldp: 4 traits in one run (shared signed LD profiles and SVD loads) + check against single-trait runs
R=$FALCONER_WORK; W=$R/work/sldp/fast8; J=$R/jobs/sldp_fast.sh
for THR in 1 8; do
THR=$THR $J sldp.sim4traits.v2.t$THR $W/config.json sldp --pss-chr $W/pheno/sim.1.KG3.95/ $W/pheno/sim.2.KG3.95/ $W/pheno/sim.3.KG3.95/ $W/pheno/sim.4.KG3.95/ --sannot-chr $W/annot/sim.annot. --outfile-stem $W/res.multi.t$THR --seed 0
done
THR=1 $J sldp.sim1.v2.t1 $W/config.json sldp --pss-chr $W/pheno/sim.1.KG3.95/ --sannot-chr $W/annot/sim.annot. --outfile-stem $W/res.v2.sim1 --seed 0
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
python3 - <<PY
import pandas as pd
m = pd.read_csv("$W/res.multi.t8.gwresults", sep="\t")
s = pd.concat([pd.read_csv("$R/work/sldp/orig/res.sim%d.gwresults" % t, sep="\t") for t in (1, 2, 3, 4)], ignore_index=True)
num = [c for c in m.columns if c not in ("pheno", "annot")]
print("multi-trait run vs 4 original single-trait runs: rows", len(m), len(s), "max abs rel diff", float(((m[num] - s[num]).abs() / s[num].abs().max()).max().max()), "p identical", bool((m.p == s.p).all()))
PY
