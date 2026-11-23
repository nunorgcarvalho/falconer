#!/bin/bash
# Stage the inputs of task 08 (GREML) into $EVAL/data/greml and its truth into tasks/08_greml/truth.
# Run as a job:  sbatch -p short,normal -n 1 -c 8 --mem 16G -t 30:00 setup/stage_greml.sh [dev|test ...]
#
# Provenance.  Nothing is copied except the published program: both cohorts are simulated with the
# suite's simulator (suite/greml/sim/simulate_cohort.py: every individual is a mosaic of 0.5-cM
# segments of the 489 1000 Genomes Europeans in $FALCONER_REF/LDSC/WGT/1000G.EUR.QC.hm3_noMHC.*, with an
# ancestry cline; sparse SNP effects enriched in "functional" 20-kb blocks; covariates sex, age,
# age^2, 5 PCs; 3% of every trait missing).  The GRMs are built with MPH --make_grm (as in the
# existing benchmark, greml/bench/cluster/mkgrm.sh); building them is not part of the timed task.
#   dev : n = 8000, ~100k SNPs, seed 811, alpha = -0.38 (rarer variants have larger effects), structure 1.0
#   multi: n = 6000, ~100k SNPs, seed 813, alpha = -0.38, structure 1.0, 20 traits (10 pairs with genetic
#         correlations between -0.8 and 0.9); individuals with any trait missing are dropped from every
#         trait (prep_inputs.py ... complete), so all analyses share one set of individuals
#   test: n = 10000, ~120k SNPs, seed 812, alpha =  0.0 (no frequency dependence), structure 2.0 (stronger
#         ancestry cline); the heritabilities, causal fractions and enrichments are drawn anew by the seed
# 10 quantitative traits each (h2 0.1-0.7, 0.2%-20% of SNPs causal, functional enrichment 1-8x).
# tools/mph: MPH v0.55.1 source + the binary built on this cluster, from $FM/greml_ext/mph.
# No native format: fastgreml reads MPH's GRM files (.grm.bin/.grm.iid) as they are.
# the evaluation directory: $EVAL if set, else the parent of the directory of this script (sbatch runs a copy of the script, so ask SLURM where the original is)
[ -n "$EVAL" ] || { _s=$([ -n "$SLURM_JOB_ID" ] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p'); export EVAL=$(cd "$(dirname "${_s:-$0}")/.." && pwd); }
[ -f "$EVAL/env/cluster.sh" ] || { echo "set EVAL to the evaluation directory" >&2; exit 1; }
source "$EVAL/env/cluster.sh"; source "$EVAL/env/greml.sh"; use_py312
THR=${SLURM_CPUS_PER_TASK:-4}; threads $THR
T=$EVAL/tasks/08_greml
mkdir -p "$EVAL/tools/mph"
for f in src Makefile README.md LICENSE CHANGELOG.md mph_gcc_mkl; do [ -e "$EVAL/tools/mph/$f" ] || cp -r "$FM/greml_ext/mph/$f" "$EVAL/tools/mph/"; done
for SET in ${@:-dev test multi}; do
  NP=5; CC=
  case $SET in
    dev)  N=8000; M=100000; SEED=811; XA="--alpha -0.38 --structure 1.0";;
    test) N=10000; M=120000; SEED=812; XA="--alpha 0.0 --structure 2.0";;
    multi) N=6000; M=100000; SEED=813; XA="--alpha -0.38 --structure 1.0"; NP=10; CC=complete;;
  esac
  D=$DATA/greml/$SET; TR=$T/truth/$SET
  mkdir -p "$D/grm" "$TR/sim"
  if [ ! -f "$D/cohort.bed" ]; then
    python3 "$SUITE/greml/sim/simulate_cohort.py" --bfile-chr $GREML_SIM_PANEL --n $N --n-snps $M --seed $SEED \
        --n-pairs ${NP:-5} $XA --out "$D/cohort" || exit 1
    # the simulator writes truth and the binary / survival versions of the traits next to the
    # genotypes: move everything that is not an input of this task out of data/
    mv "$D/cohort.truth.tsv" "$D/cohort.gv.npz" "$D/cohort.phen.csv" "$D/cohort.covar.csv" "$D/cohort.snp_info.csv" "$TR/sim/"
    ( cd "$TR/sim" && python3 "$T/prep_inputs.py" cohort "$D" "$TR" $CC ) || exit 1
  fi
  for c in all func nonfunc; do
    [ -f "$D/grm/$c.grm.bin" ] || $MPH --make_grm --binary_genotype_file "$D/cohort" --min_maf 0 --min_hwe_pval 0 \
        --snp_info_file "$D/snp_info.csv" --snp_weight_name $c --num_threads $THR --output_file "$D/grm/$c" | tail -3
  done
  echo "$D/grm/all 1" > "$D/grms.one.txt"
  if [ $SET = multi ]; then      # bivariate models: the 153 pairs of the first 18 traits (what fits the job limit)
    head -18 "$D/traits.txt" > "$D/traits.pairs.txt"
    [ -f "$TR/truth_rg.all.tsv" ] || mv "$TR/truth_rg.tsv" "$TR/truth_rg.all.tsv"
    awk 'NR==FNR{k[$1]; next} FNR==1 || (($1 in k) && ($2 in k))' "$D/traits.pairs.txt" "$TR/truth_rg.all.tsv" > "$TR/truth_rg.tsv"
  fi
  printf "%s 1\n" "$D/grm/func" "$D/grm/nonfunc" > "$D/grms.two.txt"
  ls -la "$D" "$D/grm"; head -5 "$TR/truth.tsv"
done
du -sh "$DATA/greml"
