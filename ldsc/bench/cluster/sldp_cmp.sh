#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# compare fastsldp outputs (work/sldp/fast$TAG) with the original (work/sldp/orig)
TAG=$1; R=$FALCONER_WORK; O=$R/work/sldp/orig; F=$R/work/sldp/fast$TAG; C=$R/ldsc/bench/compare_sldp.py
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "== SVD"; python3 $C svd $O/svd $F/svd
echo "== RV / info"; for c in $(seq 1 22); do echo -n "chr$c RV: "; python3 $C tab $O/annot/sim.annot.$c.RV.gz $F/annot/sim.annot.$c.RV.gz | tail -1; echo -n "chr$c info: "; python3 $C tab $O/annot/sim.annot.$c.info $F/annot/sim.annot.$c.info | tail -1; done
echo "== pss"; for t in 1 2 3 4; do echo -n "trait$t info: "; python3 $C tab $O/pheno/sim.$t.KG3.95/info $F/pheno/sim.$t.KG3.95/info | tail -1; for c in $(seq 1 22); do echo -n "trait$t chr$c: "; python3 $C tab $O/pheno/sim.$t.KG3.95/$c.pss.gz $F/pheno/sim.$t.KG3.95/$c.pss.gz | tail -1; done; done
echo "== gwresults"; for t in 1 2 3 4; do [ -e $O/res.sim$t.gwresults ] && python3 $C tab $O/res.sim$t.gwresults $F/res.sim$t.gwresults; done
