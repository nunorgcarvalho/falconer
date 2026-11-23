#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
source $FALCONER_WORK/finemap/jobs/env.sh
S=$F/snap/$TAG; export R_LIBS=$S/lib:$F/Rlib R_LIBS_USER=$S/lib
for c in 6 16; do Rscript $S/run/sim/simulate_loci.R --bfile $FALCONER_REF/LDSC/REF/1000G.EUR.QC.$c --out $F/work/loci/synth/chr$c --n-loci 2 --p 2000,5000 --traits 8 --seed 1$c --n-synth 3000; done
mkdir -p $F/work/loci/synth_all; for c in 6 16; do for f in $F/work/loci/synth/chr$c/locus*.rds; do ln -sf $f $F/work/loci/synth_all/locus_chr${c}_$(basename $f | sed "s/locus//"); done; done
