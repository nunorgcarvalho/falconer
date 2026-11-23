#!/bin/bash
# Stage the inputs of tasks 02 (LD Score regression), 03 (MESC) and 04 (SLDP).
# usage: bash $EVAL/setup/stage_ldsc_family.sh STEP [STEP ...]     (run as a small SLURM job)
#   ref      public reference files for the regressions            -> data/ldsc
#   tools    sources of the published tools MESC and SLDP          -> tools/{mesc,sldp}
#   sim02    summary statistics of task 02 (dev: copy; test: simulate) + truth
#   native02 binary cache of the reference LD Score files for fastldsc (timed, prep.tsv)
#   mesc     inputs of task 03: MESC's data/ subset, simulated expression and traits + truth
#   mesc_fixed  expression scores of the published tool, given to every tool for Track A (~8 min per set)
#   multi02 multi03 multi04   the many-trait sets (see the end of this file)
#   sldp     inputs of task 04: reference subset, simulated annotations and traits + truth,
#            heritability of the published estimator (h2g.tsv)
# Order used: ref tools | sim02 | native02 | mesc | mesc_fixed | sldp   (sim02: 8 CPUs, 12 GB, 17 min).
# Sizes: data/ldsc 3.7 GB (of which native/ 1.3 GB, sumstats 0.45 GB, task 01's files 0.25 GB),
#        data/mesc 61 MB, data/sldp 96 MB, tools/mesc 14 MB, tools/sldp 1.6 MB.
# Nothing is downloaded: sources are the LDSC reference files distributed by the Price lab /
# Broad as mirrored in $FALCONER_REF/LDSC, the MESC and SLDP checkouts in $FM/ext, and the
# simulators of the suite ($SUITE/ldsc/sim).  Existing files are never overwritten (cp -n).
set -e
# the evaluation directory: $EVAL if set, else the parent of the directory of this script (sbatch runs a copy of the script, so ask SLURM where the original is)
[ -n "$EVAL" ] || { _s=$([ -n "$SLURM_JOB_ID" ] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p'); export EVAL=$(cd "$(dirname "${_s:-$0}")/.." && pwd); }
[ -f "$EVAL/env/cluster.sh" ] || { echo "set EVAL to the evaluation directory" >&2; exit 1; }
source "$EVAL/env/cluster.sh"; source "$EVAL/env/ldsc.sh"
S=$FALCONER_REF/LDSC; D=$DATA/ldsc; T=$EVAL/tasks
NT=${SLURM_CPUS_PER_TASK:-4}

step_ref() {
  mkdir -p $D/eur_w_ld_chr
  for C in $(seq 1 22); do
    # 1000 Genomes Phase 3 EUR allele frequencies (for --overlap-annot / M_5_50)
    cp -n $S/REF/1000G.EUR.QC.$C.frq $D/
    # baseline-LD v2.2: annotations (overlap matrix), LD Scores, SNP counts
    cp -n $S/baselineLD_v2.2/baselineLD.$C.annot.gz $S/baselineLD_v2.2/baselineLD.$C.l2.ldscore.gz \
          $S/baselineLD_v2.2/baselineLD.$C.l2.M $S/baselineLD_v2.2/baselineLD.$C.l2.M_5_50 $D/
    # regression weights (HapMap3, no MHC)
    cp -n $S/WGT/weights.hm3_noMHC.$C.l2.ldscore.gz $D/
    # univariate European LD Scores (eur_w_ld_chr of the LDSC tutorial)
    cp -n $S/eur_w_ld_chr/eur_w_ld_chr/$C.l2.ldscore.gz $S/eur_w_ld_chr/eur_w_ld_chr/$C.l2.M_5_50 $D/eur_w_ld_chr/
  done
  du -sh $D
}

step_tools() {
  # MESC (github.com/douglasyao/mesc) as benchmarked: code and the bundled GCTA binary; its
  # data/ directory goes (two chromosomes only) to data/mesc/mesc_data
  mkdir -p $EVAL/tools/mesc $EVAL/tools/sldp
  ( cd $FM/ext/mesc && tar cf - --exclude='*.pyc' --exclude=data --exclude=tmp . ) | ( cd $EVAL/tools/mesc && tar xf - )
  # SLDP (github.com/yakirr/sldp with gprim and ypy), the Python 3 port that was benchmarked,
  # the patch that produced it from the upstream checkouts, and the matplotlib stub
  ( cd $FM/ext && tar cf - --exclude=__pycache__ --exclude=.DS_Store sldp_py3 sldp_py3.patch ) | ( cd $EVAL/tools/sldp && tar xf - )
  mkdir -p $EVAL/tools/sldp/stub
  ( cd $FM/envs/sldp_stub && tar cf - --exclude=__pycache__ . ) | ( cd $EVAL/tools/sldp/stub && tar xf - )
  du -sh $EVAL/tools/*
}

# ---------------------------------------------------------------- task 02
SIM="python3 $SUITE/ldsc/sim/simulate_sumstats.py --bfile-chr $S/REF/1000G.EUR.QC. --annot-chr $S/baselineLD_v2.2/baselineLD. --print-snps $S/WGT/baseline.snp"
ENR_DEV="Coding_UCSC:8,Conserved_LindbladToh:6,Enhancer_Hoffman:3"
ENR_TEST="TSS_Hoffman:10,H3K27ac_Hnisz:4,Repressed_Hoffman:0.5"
step_sim02() {
  use_py312; threads $NT
  mkdir -p $D/sumstats/dev $D/sumstats/test $T/02_ldsc_regression/truth/dev $T/02_ldsc_regression/truth/test $D/sumstats/simtmp
  # dev: the first 20 of the 50 traits simulated for the suite's own benchmarks
  #   (jobs/sim.sh 50 1 sim50 = $SIM --n-traits 50 --seed 1 --enrich $ENR_DEV, all other options at
  #   their defaults: h2 0.05-0.6, N 30,000-500,000, 0.05%-5% causal, alpha -0.38, 3 genetic factors)
  #   work/simf is the run with the current simulator (work/sim, from an earlier version, has allele
  #   codings that make ldsc.py --rg stop with "Incompatible alleles"; same seed, same truth)
  W=$FM/work/simf
  for k in $(seq 1 20); do cp -n $W/sim50.$k.sumstats.gz $D/sumstats/dev/sim.$k.sumstats.gz; done
  for f in truth.tsv truth_rg.tsv truth_intercepts.tsv; do cp -n $W/sim50.$f $T/02_ldsc_regression/truth/dev/sim.$f; done
  # one real GWAS: prostate cancer (Schumacher et al. 2018), as munged for LDSC
  cp -n $S/RUN/ProstateCancer_Meta_Schumacher2018.nodup.sumstats.gz $D/sumstats/dev/PRAD.sumstats.gz
  # test: new seed and another architecture (lower heritability, smaller studies, more polygenic,
  #   weaker frequency dependence, other enriched / depleted annotations, 2 genetic factors, more overlap)
  if [ ! -e $D/sumstats/test/sim.20.sumstats.gz ]; then
    $SIM --n-traits 20 --seed 4202 --h2 0.05,0.3 --n 50000,300000 --p-causal 0.002,0.2 --alpha -0.25 \
         --enrich $ENR_TEST --rg-factors 2 --overlap-corr 0,0.6 --out $D/sumstats/simtmp/sim
    for k in $(seq 1 20); do mv -n $D/sumstats/simtmp/sim.$k.sumstats.gz $D/sumstats/test/; done
    for f in truth.tsv truth_rg.tsv truth_intercepts.tsv; do cp -n $D/sumstats/simtmp/sim.$f $T/02_ldsc_regression/truth/test/sim.$f; done
  fi
  # truth of the quantities LDSC estimates (common-SNP heritability, enrichment, genetic correlation)
  python3 $T/02_ldsc_regression/make_truth.py --frq-chr $D/1000G.EUR.QC. --annot-chr $D/baselineLD. \
      --truth $T/02_ldsc_regression/truth/dev/sim --alpha -0.38 --enrich $ENR_DEV --n-traits 20
  python3 $T/02_ldsc_regression/make_truth.py --frq-chr $D/1000G.EUR.QC. --annot-chr $D/baselineLD. \
      --truth $T/02_ldsc_regression/truth/test/sim --alpha -0.25 --enrich $ENR_TEST --n-traits 20
}

# ---------------------------------------------------------------- task 03 (MESC)
# One chromosome per set (dev: 22, test: 21) and at most 250 genes, because the published tool
# needs ~1.7 s per gene.  The traits are simulated on that chromosome only, with a heritability
# (dev 0.02-0.06) that gives the per-SNP signal of a genome-wide h2 of ~1-4 at the same N.
MESC_SIM="python3 $SUITE/ldsc/sim/simulate_mesc.py --bfile-chr $S/REF/1000G.EUR.QC. --gene-coords $FM/ext/mesc/data/gene_coords.txt --hm3 $FM/ext/mesc/data/hm3_snps.txt --max-genes-per-chr 250 --n-traits 20"
step_mesc() {
  use_py312; threads $NT
  M=$DATA/mesc; X=$FM/ext/mesc/data; T3=$T/03_mesc/truth
  mkdir -p $M/mesc_data/frq_common $M/mesc_data/baselineLD_v2.0_pruned $M/mesc_data/1000G_Phase3_weights_hm3_no_MHC
  # MESC's own data/ directory (github.com/douglasyao/mesc), chromosomes 21 and 22
  cp -n $X/gene_coords.txt $X/hm3_snps.txt $M/mesc_data/
  for C in 21 22; do
    cp -n $X/frq_common/1000G.EUR.QC.$C.frq $M/mesc_data/frq_common/
    cp -n $X/baselineLD_v2.0_pruned/baselineLD.$C.l2.ldscore.gz $X/baselineLD_v2.0_pruned/baselineLD.$C.l2.M_5_50 $M/mesc_data/baselineLD_v2.0_pruned/
    cp -n $X/1000G_Phase3_weights_hm3_no_MHC/weights.hm3_noMHC.$C.l2.ldscore.gz $M/mesc_data/1000G_Phase3_weights_hm3_no_MHC/
  done
  # genotypes (expression panel = LD reference panel = 1000 Genomes EUR): data/ldsc/1000G.EUR.QC.{21,22}
  for set in dev test; do
    mkdir -p $M/$set $T3/$set
    if [ ! -e $M/$set/sim.expression.txt.gz ]; then
      case $set in
        dev)  $MESC_SIM --chroms 22 --seed 11 --h2 0.02,0.06 --prop-med 0.05,0.4 --n 100000,400000 --out $M/$set/sim;;
        test) $MESC_SIM --chroms 21 --seed 12 --h2 0.01,0.04 --prop-med 0.1,0.6 --n 150000,500000 \
                        --frac-zero-h2cis 0.4 --frac-causal-genes 0.4 --p-causal 0.02 --out $M/$set/sim;;
      esac
      mv -n $M/$set/sim.truth_genes.tsv $M/$set/sim.truth_traits.tsv $T3/$set/
    fi
  done
}
# expression scores of the published tool, given to both tools for the Track A regression step
step_mesc_fixed() {
  M=$DATA/mesc; threads 1
  for set in ${SETS03:-dev test}; do
    case $set in dev|multi) C=22;; test) C=21;; esac
    mkdir -p $M/$set/expscore $M/$set/tmp_fixed
    [ -e $M/$set/expscore/fixed.$C.expscore.gz ] || \
    mesc_py2 --compute-expscore-indiv --plink-path $PLINK19 --gcta-path $MESC_HOME/gcta_nr_robust \
        --expression-matrix $M/$set/sim.expression.txt.gz --covariates $M/$set/sim.covar \
        --exp-bfile $D/1000G.EUR.QC.$C --geno-bfile $D/1000G.EUR.QC.$C --chr $C --tmp $M/$set/tmp_fixed \
        --keep $M/mesc_data/hm3_snps.txt --frqfile-chr $M/mesc_data/frq_common/1000G.EUR.QC. --out $M/$set/expscore/fixed
  done
}

# ---------------------------------------------------------------- task 04 (SLDP)
# A few chromosomes per set (dev: 19-22, test: 16-18): SLDP's reference-panel preprocessing takes
# ~20 min genome-wide.  Traits and signed annotations are simulated on those chromosomes only.
# Three properties of the published code shape the staged files:
#   * preprocesspheno writes the trait's `info` file only when chromosome 1 is processed, so the runs
#     list chromosome 1 (its .bim is staged) with an LD-block file that has no block on it;
#   * sldp reads the annotation names from the chromosome-22 file, so the test set has an all-zero
#     placeholder annotation for chromosome 22;
#   * preprocesspheno reads genome-wide LD Scores (data/ldsc/eur_w_ld_chr) for its heritability estimate.
SLDP_SIM="python3 $SUITE/ldsc/sim/simulate_sldp.py --bfile-chr $S/REF/1000G.EUR.QC. --print-snps $FM/work/sldp/ref/print_snps.txt --n-annots 20 --n-traits 10 --n-directional 7"
step_sldp() {
  use_py312; threads $NT
  P=$DATA/sldp; T4=$T/04_sldp/truth
  mkdir -p $P/ref $P/reg
  # SNPs for which signed LD profiles are computed (HapMap3) and SLDP's approximately independent LD blocks
  cp -n $FM/work/sldp/ref/print_snps.txt $FM/work/sldp/ref/ldblocks.eur.bed $P/ref/
  cp -n $S/REF/1000G.EUR.QC.1.bim $D/
  for C in $(seq 16 22); do
    cp -n $S/REF/1000G.EUR.QC.$C.bed $S/REF/1000G.EUR.QC.$C.bim $S/REF/1000G.EUR.QC.$C.fam $D/
    cp -n $S/WGT/1000G.EUR.QC.hm3_noMHC.$C.bed $S/WGT/1000G.EUR.QC.hm3_noMHC.$C.bim $S/WGT/1000G.EUR.QC.hm3_noMHC.$C.fam $P/reg/
  done
  for set in dev test; do
    mkdir -p $P/$set $T4/$set
    case $set in dev) CH="19 20 21 22";; test) CH="16 17 18";; esac
    [ -e $P/$set/ldblocks.bed ] || for C in $CH; do awk -v c=chr$C '$1==c' $P/ref/ldblocks.eur.bed; done > $P/$set/ldblocks.bed
    if [ ! -e $P/$set/sim.10.sumstats.gz ]; then
      case $set in
        dev)  $SLDP_SIM --chroms 19-22 --seed 21 --rf ${RF_DEV:-0.07} --h2 0.01,0.03 --n 100000,400000 --out $P/$set/sim;;
        test) $SLDP_SIM --chroms 16-18 --seed 22 --rf ${RF_TEST:-0.06} --h2 0.02,0.06 --n 50000,200000 --p-causal 0.002 \
                        --annot-density 0.005,0.05 --out $P/$set/sim
              # placeholder: the same annotation names on chromosome 22, all zero
              python3 -c "
import pandas as pd
b = pd.read_csv('$S/REF/1000G.EUR.QC.22.bim', sep='\t', header=None, usecols=[1, 4, 5], names=['SNP', 'A1', 'A2'])
for k in range(1, 21): b['TF%d' % k] = 0.0
b.to_csv('$P/$set/sim.annot.22.sannot.gz', sep='\t', index=False, compression='gzip')";;
      esac
      mv -n $P/$set/sim.truth.tsv $T4/$set/
    fi
    # heritability of the published estimator (preprocesspheno.py: (mean chi2 - 1) / mean(N L2) * M, floor 0.03)
    python3 $T/04_sldp/make_h2g.py --sumstats $P/$set/sim --n-traits 10 --print-snps $P/ref/print_snps.txt \
        --ldscores-chr $D/eur_w_ld_chr/ --out $P/$set/h2g.tsv
  done
}

# ---------------------------------------------------------------- native format (task 02)
# fastldsc keeps parsed reference files (LD Scores, regression weights, annotation overlap matrix)
# as binary arrays in --cache-dir, keyed by path, size and modification time of the text files.
# One regression per reference file set fills the cache; the cost (parsing + writing + that one
# regression) is recorded in native/prep.tsv and is not part of any run's perf.tsv.
# Tasks 03 and 04 have no native input format: fastmesc --h2med and fastsldp read the published
# tools' own files (fastsldp's preprocessed reference panel is SLDP's .npz format, built in the run).
step_native02() {
  use_py312; threads 1
  N=$D/native; mkdir -p $N/cache $N/log
  source $T/02_ldsc_regression/sets.sh dev
  $TI prep.cache_univariate $N/prep.tsv -- $FASTLDSC --n-threads 1 --cache-dir $N/cache --h2 $SS/sim.1.sumstats.gz $UNI --out $N/log/uni
  $TI prep.cache_baselineLD $N/prep.tsv -- $FASTLDSC --n-threads 1 --cache-dir $N/cache --h2 $SS/sim.1.sumstats.gz $BASE --out $N/log/base
  $TI prep.cache_rg $N/prep.tsv -- $FASTLDSC --n-threads 1 --cache-dir $N/cache --rg $SS/sim.1.sumstats.gz,$SS/sim.2.sumstats.gz $UNI --out $N/log/rg
  ls -la $N/cache; du -sh $N/cache; cat $N/prep.tsv
}

# ---------------------------------------------------------------- many-trait sets (`multi`)
# 02: 40 of the 50 traits of the dev simulation (work/simf, seed 1; 1-20 are the dev files).
step_multi02() {
  use_py312
  mkdir -p $D/sumstats/multi $T/02_ldsc_regression/truth/multi
  for k in $(seq 1 20); do [ -e $D/sumstats/multi/sim.$k.sumstats.gz ] || ln -s ../dev/sim.$k.sumstats.gz $D/sumstats/multi/sim.$k.sumstats.gz; done
  for k in $(seq 21 40); do cp -n $FM/work/simf/sim50.$k.sumstats.gz $D/sumstats/multi/sim.$k.sumstats.gz; done
  for f in truth.tsv truth_rg.tsv truth_intercepts.tsv; do cp -n $FM/work/simf/sim50.$f $T/02_ldsc_regression/truth/multi/sim.$f; done
  python3 $T/02_ldsc_regression/make_truth.py --frq-chr $D/1000G.EUR.QC. --annot-chr $D/baselineLD. \
      --truth $T/02_ldsc_regression/truth/multi/sim --alpha -0.38 --enrich $ENR_DEV --n-traits 40
}
# 03: chromosome 22, 250 genes, 200 traits (dev architecture, new seed); then `mesc_fixed`.
step_multi03() {
  use_py312; threads $NT
  M=$DATA/mesc; mkdir -p $M/multi $T/03_mesc/truth/multi
  if [ ! -e $M/multi/sim.expression.txt.gz ]; then
    $MESC_SIM --n-traits 200 --chroms 22 --seed 13 --h2 0.02,0.06 --prop-med 0.05,0.4 --n 100000,400000 --out $M/multi/sim
    mv -n $M/multi/sim.truth_genes.tsv $M/multi/sim.truth_traits.tsv $T/03_mesc/truth/multi/
  fi
  SETS03="multi" step_mesc_fixed
}
# 04: chromosomes 19-22, 20 annotations, 24 traits (12 directional; dev architecture, new seed), and the
# trait-independent preprocessing (LD-block decompositions, signed LD profiles) done once by the
# published tool: both tools are given these files in the multi set (cost in multi/prep/prep.tsv).
step_multi04() {
  use_py312; threads $NT
  P=$DATA/sldp; mkdir -p $P/multi/prep/svd $P/multi/prep/annot $T/04_sldp/truth/multi
  cp -n $P/dev/ldblocks.bed $P/multi/ldblocks.bed
  if [ ! -e $P/multi/sim.24.sumstats.gz ]; then
    $SLDP_SIM --n-traits 24 --n-directional 12 --chroms 19-22 --seed 23 --rf 0.07 --h2 0.01,0.03 --n 100000,400000 --out $P/multi/sim
    mv -n $P/multi/sim.truth.tsv $T/04_sldp/truth/multi/
  fi
  python3 $T/04_sldp/make_h2g.py --sumstats $P/multi/sim --n-traits 24 --print-snps $P/ref/print_snps.txt \
      --ldscores-chr $D/eur_w_ld_chr/ --out $P/multi/h2g.tsv
  for c in 19 20 21 22; do ln -sf $P/multi/sim.annot.$c.sannot.gz $P/multi/prep/annot/sim.annot.$c.sannot.gz; done
  cat > $P/multi/prep/config.json <<JSON
{"svd-stem": "$P/multi/prep/svd/", "bfile-chr": "$D/1000G.EUR.QC.", "print-snps": "$P/ref/print_snps.txt",
 "ld-blocks": "$P/multi/ldblocks.bed", "ldscores-chr": "$D/eur_w_ld_chr/",
 "bfile-reg-chr": "$P/reg/1000G.EUR.QC.hm3_noMHC."}
JSON
  threads 1
  if [ ! -e $P/multi/prep/annot/sim.annot.22.RV.gz ]; then
    $TI prep.refpanel $P/multi/prep/prep.tsv -- bash -c "sldp_py3 preprocessrefpanel --config $P/multi/prep/config.json --chroms 19 20 21 22"
    $TI prep.annot $P/multi/prep/prep.tsv -- bash -c "sldp_py3 preprocessannot --config $P/multi/prep/config.json --sannot-chr $P/multi/prep/annot/sim.annot. --chroms 19 20 21 22"
  fi
  du -sh $P/multi
}

#MORE_STEPS
for s in "$@"; do echo "== step $s"; step_$s; done
