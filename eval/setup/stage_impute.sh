#!/bin/bash
# Stage task 12 (summary-statistics imputation): inputs into $EVAL/data/impute/<set>, truth into
# tasks/12_impute/truth/<set>.
# Run as a job:  sbatch -p short,normal -n 1 -c 2 --mem 8G -t 20:00 setup/stage_impute.sh
#
# Provenance.  GWAS: the prostate-cancer GWAS (PRAD, Schumacher et al. 2018, N = 140,254; HapMap3
# SNPs, as staged for task 02) and the simulated traits of task 02 (data/ldsc/sumstats; simulated
# from the LD of the same 1000 Genomes panel, so their imputation is easier than for a real GWAS).
# Reference panel: 1000 Genomes Phase 3 Europeans, data/ldsc/1000G.EUR.QC.<chr> (489 individuals;
# 141k / 139k / 511k SNPs on chromosomes 22 / 21 / 10).  20% of the panel's SNPs are drawn at random
# per set and hidden in every trait (tasks/12_impute/make_masked.py); their Z-scores are the truth.
#   dev    chromosome 22:        PRAD + simulated traits 1-4 of the dev simulation, seed 1201
#   test   chromosomes 21, 10:   PRAD + simulated traits 1-2 of the test simulation, seed 1202
#   multi  chromosome 22:        simulated traits 1-16 of task 02's multi set, seed 1203
# (sized by the published tool: RAISS needs about 80 s per trait on chromosome 22 on one thread, and a
# recording job is limited to 30 minutes)
# the evaluation directory: $EVAL if set, else the parent of the directory of this script (sbatch runs a copy of the script, so ask SLURM where the original is)
[ -n "$EVAL" ] || { _s=$([ -n "$SLURM_JOB_ID" ] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p'); export EVAL=$(cd "$(dirname "${_s:-$0}")/.." && pwd); }
[ -f "$EVAL/env/cluster.sh" ] || { echo "set EVAL to the evaluation directory" >&2; exit 1; }
source "$EVAL/env/cluster.sh"; source "$EVAL/env/impute.sh"; use_py312
T=$EVAL/tasks/12_impute; S=$DATA/ldsc/sumstats; P=$DATA/ldsc/1000G.EUR.QC.@
MK="python3 $T/make_masked.py --bfile $P --suite $FALCONER_SUITE --hide 0.2"
spec() { local dir=$1; shift; for k in "$@"; do printf "sim%s=%s/sim.%s.sumstats.gz " $k $dir $k; done; }
[ -d "$T/truth/dev" ]   || $MK --chr 22 --seed 1201 --data $DATA/impute/dev --truth $T/truth/dev PRAD=$S/dev/PRAD.sumstats.gz $(spec $S/dev 1 2 3 4) || exit 1
[ -d "$T/truth/test" ]  || $MK --chr 21 10 --seed 1202 --data $DATA/impute/test --truth $T/truth/test PRAD=$S/dev/PRAD.sumstats.gz $(spec $S/test $(ls $S/test | sed "s/sim\.//; s/\.sumstats\.gz//" | sort -n | head -2)) || exit 1
[ -d "$T/truth/multi" ] || $MK --chr 22 --seed 1203 --data $DATA/impute/multi --truth $T/truth/multi $(spec $S/multi $(seq 1 16)) || exit 1
for s in dev test multi; do ls $DATA/impute/$s | sed "s/\.sumstats\.gz//" > $DATA/impute/$s/traits.txt; sed -i "/^traits.txt$/d" $DATA/impute/$s/traits.txt; done
du -sh $DATA/impute; wc -l $DATA/impute/*/traits.txt
