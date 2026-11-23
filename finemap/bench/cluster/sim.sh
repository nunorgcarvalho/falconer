#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: TAG=<snapshot> sim.sh SET "P_LIST" N_LOCI_PER_CHR TRAITS "CHRS"
source $FALCONER_WORK/finemap/jobs/env.sh
S=$F/snap/$TAG; export R_LIBS=$S/lib:$F/Rlib R_LIBS_USER=$S/lib
SET=$1; P=$2; NL=$3; T=$4; CHRS=$5
for c in $CHRS; do
  Rscript $S/run/sim/simulate_loci.R --bfile $FALCONER_REF/LDSC/REF/1000G.EUR.QC.$c --out $F/work/loci/$SET/chr$c --n-loci $NL --p $P --traits $T --seed $c
done
