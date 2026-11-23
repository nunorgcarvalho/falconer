#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# fastsldp: all four steps on the simulated data; THR threads; usage: sldp_fast_all.sh TAG
TAG=$1; R=$FALCONER_WORK; W=$R/work/sldp/fast$TAG; J=$R/jobs/sldp_fast.sh
mkdir -p $W/svd $W/annot $W/pheno
sed "s#sldp/orig/svd/#sldp/fast$TAG/svd/#" $R/work/sldp/orig/config.json > $W/config.json
for c in $(seq 1 22); do ln -sf $R/work/sldp/sim.annot.$c.sannot.gz $W/annot/; done
for t in 1 2 3 4; do ln -sf $R/work/sldp/sim.$t.sumstats.gz $W/pheno/; done
$J refpanel.all.t$THR $W/config.json preprocessrefpanel
$J annot.all.t$THR $W/config.json preprocessannot --sannot-chr $W/annot/sim.annot.
for t in 1 2 3 4; do $J pheno.sim$t.t$THR $W/config.json preprocesspheno --sumstats-stem $W/pheno/sim.$t; done
for t in 1 2 3 4; do $J sldp.sim$t.t$THR $W/config.json sldp --pss-chr $W/pheno/sim.$t.KG3.95/ --sannot-chr $W/annot/sim.annot. --outfile-stem $W/res.sim$t --seed 0; done
$J sldp.sim4traits.t$THR $W/config.json sldp --pss-chr $W/pheno/sim.1.KG3.95/ $W/pheno/sim.2.KG3.95/ $W/pheno/sim.3.KG3.95/ $W/pheno/sim.4.KG3.95/ --sannot-chr $W/annot/sim.annot. --outfile-stem $W/res.sim1234 --seed 0
