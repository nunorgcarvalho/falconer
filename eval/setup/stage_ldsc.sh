#!/bin/bash
# Stage the public LD Score regression inputs used by tasks 01-04 into $EVAL/data/ldsc.
# Sources: LDSC reference files distributed by the Price lab / Broad (1000 Genomes Phase 3
# European plink files, baseline-LD v2.2 annotations, HapMap3 SNP list and regression weights).
# the evaluation directory: $EVAL if set, else the parent of the directory of this script (sbatch runs a copy of the script, so ask SLURM where the original is)
[ -n "$EVAL" ] || { _s=$([ -n "$SLURM_JOB_ID" ] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p'); export EVAL=$(cd "$(dirname "${_s:-$0}")/.." && pwd); }
[ -f "$EVAL/env/cluster.sh" ] || { echo "set EVAL to the evaluation directory" >&2; exit 1; }
source "$EVAL/env/cluster.sh"
S=$FALCONER_REF/LDSC; D=$DATA/ldsc; mkdir -p "$D"
for C in 22 21 10; do
  cp -n $S/REF/1000G.EUR.QC.$C.bed $S/REF/1000G.EUR.QC.$C.bim $S/REF/1000G.EUR.QC.$C.fam $S/REF/1000G.EUR.QC.$C.frq "$D/"
  cp -n $S/baselineLD_v2.2/baselineLD.$C.annot.gz "$D/"
done
cp -n $S/WGT/baseline.snp "$D/print_snps.txt"
ls -la "$D" | head -30
