#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# background-annotation test: annotations TF19/TF20 as a separate "background" set
R=$FALCONER_WORK; W=$R/work/sldp/bg
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
python3 - <<PY
import pandas as pd
for c in range(1, 23):
    a = pd.read_csv("$R/work/sldp/sim.annot.%d.sannot.gz" % c, sep="\t")
    a[["SNP", "A1", "A2", "TF19", "TF20"]].rename(columns={"TF19": "BG1", "TF20": "BG2"}).to_csv("$W/bg.%d.sannot.gz" % c, sep="\t", index=False, compression="gzip")
    a.drop(columns=["TF19", "TF20"]).to_csv("$W/fg.%d.sannot.gz" % c, sep="\t", index=False, compression="gzip")
PY
THR=${THR:-8} $R/jobs/sldp_fast.sh annot.bgfg.t${THR:-8} $R/work/sldp/fast8/config.json preprocessannot --sannot-chr $W/bg. $W/fg.
for t in 1 3; do
  $R/jobs/sldp_base.sh sldp.bg.sim$t sldp --pss-chr $R/work/sldp/orig/pheno/sim.$t.KG3.95/ --sannot-chr $W/fg. --background-sannot-chr $W/bg. --outfile-stem $W/orig.sim$t --seed 0
  THR=1 $R/jobs/sldp_fast.sh sldp.bg.sim$t.t1 $R/work/sldp/orig/config.json sldp --pss-chr $R/work/sldp/orig/pheno/sim.$t.KG3.95/ --sannot-chr $W/fg. --background-sannot-chr $W/bg. --outfile-stem $W/fast.sim$t --seed 0
  python3 $R/ldsc/bench/compare_sldp.py tab $W/orig.sim$t.gwresults $W/fast.sim$t.gwresults
done
