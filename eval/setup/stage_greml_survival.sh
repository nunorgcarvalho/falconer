#!/bin/bash
# Stage the survival sets of task 08 into $EVAL/data/greml/survival_{dev,test,cohort} and their truth
# into tasks/08_greml/truth/survival_{dev,test,cohort}.  (Three sets because the published tool needs
# about 160 s per trait on one thread and a recording job is limited to 30 minutes.)
# Run as a job:  sbatch -p short,normal -n 1 -c 8 --mem 16G -t 30:00 setup/stage_greml_survival.sh
#
# Provenance.  Everything is simulated (tasks/08_greml/make_survival.py documents the generative
# models); the only thing copied is the published program, COXMM, from $FM/greml_ext/COXMM.
#   survival_dev   nm10     3000 individuals, 300 independent SNPs (10 individuals per SNP), 5 traits,
#                           frailty variance 0.8, Weibull shape 1.3, censoring quantile 0.7, seed 831
#                  nm0.1    3000 individuals, 30,000 independent SNPs (0.1 per SNP), 5 traits, same model,
#                           seed 832
#   survival_test  nm1      3000 individuals, 3000 independent SNPs (1 per SNP), 4 traits, frailty
#                           variance 0.4, Weibull shape 0.9, censoring quantile 0.5 (heavier censoring),
#                           seed 841
#   survival_cohort cohort  3000 mosaics of 1000 Genomes Europeans, ~60k SNPs with real LD and an ancestry
#                           cline, sparse frequency-dependent enriched effects, 6 traits whose frailty
#                           variance, Weibull shape and censoring are drawn per trait, seed 842
# Each group gets its GRM in MPH format (all.grm.*; what fastgreml reads) and in GCTA format
# (gcta.grm.*; what COXMM reads), converted here, outside any timed command.
# the evaluation directory: $EVAL if set, else the parent of the directory of this script (sbatch runs a copy of the script, so ask SLURM where the original is)
[ -n "$EVAL" ] || { _s=$([ -n "$SLURM_JOB_ID" ] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p'); export EVAL=$(cd "$(dirname "${_s:-$0}")/.." && pwd); }
[ -f "$EVAL/env/cluster.sh" ] || { echo "set EVAL to the evaluation directory" >&2; exit 1; }
source "$EVAL/env/cluster.sh"; source "$EVAL/env/greml.sh"; use_py312
THR=${SLURM_CPUS_PER_TASK:-4}; threads $THR
T=$EVAL/tasks/08_greml
mkdir -p "$EVAL/tools/COXMM"
for f in coxmm.py utils README.md LICENSE install; do [ -e "$EVAL/tools/COXMM/$f" ] || cp -r "$FM/greml_ext/COXMM/$f" "$EVAL/tools/COXMM/"; done
MK="python3 $T/make_survival.py"
for SET in survival_dev survival_test survival_cohort; do
  D=$DATA/greml/$SET; TR=$T/truth/$SET
  if [ -f "$TR/truth.tsv" ]; then echo "$SET already staged"; continue; fi
  mkdir -p "$D" "$TR"
  if [ $SET = survival_dev ]; then
    GROUPS_="nm10 nm0.1"
    $MK controlled --n 3000 --m 300 --traits 5 --tau 0.8 --shape 1.3 --cens-q 0.7 --seed 831 --data "$D/nm10" --truth "$TR/truth.tsv" --group nm10 || exit 1
    $MK controlled --n 3000 --m 30000 --traits 5 --tau 0.8 --shape 1.3 --cens-q 0.7 --seed 832 --data "$D/nm0.1" --truth "$TR/truth.tsv" --group nm0.1 || exit 1
  elif [ $SET = survival_test ]; then
    GROUPS_="nm1"
    $MK controlled --n 3000 --m 3000 --traits 4 --tau 0.4 --shape 0.9 --cens-q 0.5 --seed 841 --data "$D/nm1" --truth "$TR/truth.tsv" --group nm1 || exit 1
  else
    GROUPS_="cohort"
    mkdir -p "$D/cohort" "$TR/sim_cohort"
    python3 "$SUITE/greml/sim/simulate_cohort.py" --bfile-chr $GREML_SIM_PANEL --n 3000 --n-snps 60000 --seed 842 \
        --n-pairs 3 --alpha -0.38 --structure 1.0 --out "$D/cohort/cohort" || exit 1
    $MK cohort --prefix "$D/cohort/cohort" --data "$D/cohort" --truth "$TR/truth.tsv" --group cohort || exit 1
    $MPH --make_grm --binary_genotype_file "$D/cohort/cohort" --min_maf 0 --min_hwe_pval 0 \
        --snp_info_file "$D/cohort/cohort.snp_info.csv" --snp_weight_name all --num_threads $THR --output_file "$D/cohort/all" | tail -3
    # truth and the other versions of the traits are not inputs: out of data/
    mv "$D/cohort/cohort.truth.tsv" "$D/cohort/cohort.gv.npz" "$D/cohort/cohort.phen.csv" "$D/cohort/cohort.covar.csv" "$TR/sim_cohort/"
  fi
  : > "$D/groups.txt"
  for G in $GROUPS_; do
    echo $G >> "$D/groups.txt"
    echo "$D/$G/all 1" > "$D/$G/grms.txt"
    python3 "$SUITE/greml/bench/mph2gcta.py" "$D/$G/all" "$D/$G/gcta" || exit 1
    ls "$D/$G" | tr "\n" " "; echo
  done
  cat "$TR/truth.tsv"
done
du -sh "$DATA/greml/survival_dev" "$DATA/greml/survival_test" "$DATA/greml/survival_cohort"
