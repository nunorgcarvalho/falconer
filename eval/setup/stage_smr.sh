#!/bin/bash
# Stage task 13 (SMR / HEIDI): the published program, public eQTL data, simulated sets and their truth.
# Run as a job:  sbatch -p short,normal -n 1 -c 2 --mem 16G -t 60:00 setup/stage_smr.sh
#
# Provenance.
#   tools/smr                 SMR 1.3.1 static Linux binary and source (see env/smr.sh for the URLs)
#   data/smr/westra           blood cis-eQTL summary data of Westra et al. 2013 (5,966 probes, 506k SNPs, sparse
#                             BESD, hg19), as distributed on the SMR site:
#                             https://yanglab-obs.lab.westlake.edu.cn/files/data/SMR/westra_eqtl_hg19.zip
#   data/smr/genes.v19.tsv    protein-coding genes (chr, TSS, name) of GENCODE v19 (hg19),
#                             $FALCONER_REF/REF/GENCODE/gencode.v19.annotation.gtf.gz
#   data/smr/<set>            simulated sets (tasks/13_smr/simulate_smr.py; genotypes: 1000 Genomes Phase 3
#                             Europeans, 489 individuals, data/ldsc/1000G.EUR.QC.<chr>, as staged for task 01):
#       dev    chromosomes 22, 21   seed 1301   6 traits; reference panel = the study sample
#       test   chromosomes 20, 19   seed 1302   6 traits; --split: study sample and reference panel are
#                                               disjoint halves of the 489 individuals
#       multi  chromosome 22        seed 1303   30 traits: 20 report every SNP, 10 a common 90% of them
#   data/smr/real             the prostate-cancer GWAS (PRAD, Schumacher et al. 2018, N = 140,254; HapMap3 SNPs, as
#                             staged for task 02) as .ma files (tasks/13_smr/make_ma.py) and merged HapMap3
#                             reference panels (data/twas/LDREF/1000G.EUR.<chr>, 489 individuals):
#                             chromosomes 16-22 for dev, 9-15 for test
#   data/smr/test/dense       a dense BESD of 40 probes of the test simulation (written by falconer.smr.write_besd)
#   data/smr/native           the eQTL data in the suite's layout (falconer smr prep), conversion timed in prep.tsv
[ -n "$EVAL" ] || { _s=$([ -n "$SLURM_JOB_ID" ] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p'); export EVAL=$(cd "$(dirname "${_s:-$0}")/.." && pwd); }
[ -f "$EVAL/env/cluster.sh" ] || { echo "set EVAL to the evaluation directory" >&2; exit 1; }
source "$EVAL/env/cluster.sh"; source "$EVAL/env/smr.sh"; use_py312; threads 1
T=$EVAL/tasks/13_smr; D=$SMR_DATA; SITE=https://yanglab.westlake.edu.cn/software/smr
mkdir -p $EVAL/tools/smr $D/westra $D/real $D/native
if [ ! -x $SMR_BIN ]; then
  ( cd $EVAL/tools/smr && curl -sLO $SITE/download/smr-1.3.1-linux-x86_64.zip && unzip -o -q smr-1.3.1-linux-x86_64.zip ) || exit 1
fi
if [ ! -s $D/westra/westra_eqtl_hg19.besd ]; then
  ( cd $D/westra && curl -sLO https://yanglab-obs.lab.westlake.edu.cn/files/data/SMR/westra_eqtl_hg19.zip && unzip -o -q westra_eqtl_hg19.zip ) || exit 1
fi
[ -s $D/genes.v19.tsv ] || zcat $FALCONER_REF/REF/GENCODE/gencode.v19.annotation.gtf.gz | \
  awk -F'\t' '$3 == "gene" && $9 ~ /gene_type "protein_coding"/ { match($9, /gene_name "[^"]+"/); n = substr($9, RSTART + 11, RLENGTH - 12);
       c = $1; sub(/^chr/, "", c); print c, ($7 == "+" ? $4 : $5), n }' > $D/genes.v19.tsv
SIM="python3 $T/simulate_smr.py --suite $SUITE --bfile $DATA/ldsc/1000G.EUR.QC.@ --genes $D/genes.v19.tsv"
[ -s $D/dev/eqtl.besd ]   || $SIM --chr 22 21 --seed 1301 --traits 6 --data $D/dev --truth $T/truth/dev || exit 1
[ -s $D/test/eqtl.besd ]  || $SIM --chr 20 19 --seed 1302 --traits 6 --split --data $D/test --truth $T/truth/test || exit 1
[ -s $D/multi/eqtl.besd ] || $SIM --chr 22 --seed 1303 --traits 30 --patterns 20:1,10:0.9 --data $D/multi --truth $T/truth/multi || exit 1
# real data: merged HapMap3 panels and PRAD as .ma
merge() { local out=$1; shift
  ( printf '\x6c\x1b\x01'; for c in "$@"; do tail -c +4 $DATA/twas/LDREF/1000G.EUR.$c.bed; done ) > $out.bed
  for c in "$@"; do cat $DATA/twas/LDREF/1000G.EUR.$c.bim; done > $out.bim
  cp $DATA/twas/LDREF/1000G.EUR.$1.fam $out.fam; }
[ -s $D/real/ref_dev.bed ]  || merge $D/real/ref_dev 16 17 18 19 20 21 22
[ -s $D/real/ref_test.bed ] || merge $D/real/ref_test 9 10 11 12 13 14 15
for s in dev test; do
  mkdir -p $D/real/gwas_$s
  [ -s $D/real/gwas_$s/PRAD.ma ] || python3 $T/make_ma.py --suite $SUITE --bfile $D/real/ref_$s \
      --sumstats $DATA/ldsc/sumstats/dev/PRAD.sumstats.gz --out $D/real/gwas_$s/PRAD.ma || exit 1
done
# a dense BESD: 40 probes with an eQTL from the end of the test simulation, the SNPs they span
[ -s $D/test/dense.besd ] || python3 - $SUITE $D/test $T/truth/test <<'PY' || exit 1
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, sys.argv[1])
from falconer import smr as S
eq = S.Eqtl(sys.argv[2] + '/eqtl')
g = pd.read_csv(sys.argv[3] + '/genes.tsv', sep='\t')
pick = np.flatnonzero(g.has_eqtl.values == 1)[-40:]
ent = [eq.probe(i) for i in pick]
lo, hi = min(e[0].min() for e in ent), max(e[0].max() for e in ent) + 1
S.write_besd(sys.argv[2] + '/dense', eq.esi.iloc[lo:hi], eq.epi.iloc[pick], [(e[0] - lo, e[1], e[2]) for e in ent], dense=True)
print('dense BESD: %d probes x %d SNPs' % (len(pick), hi - lo))
PY
# the suite's layout of the eQTL data (one-time conversion, timed)
: > $D/native/prep.tsv
for p in dev/eqtl test/eqtl multi/eqtl test/dense westra/westra_eqtl_hg19; do
  n=$(echo $p | tr / _)
  $TI prep.$n $D/native/prep.tsv -- $FALCONER_SMR prep --beqtl-summary $D/$p --out $D/native/$n
done
lst() { tr '\n' ',' < $1 | sed 's/,$//'; }
echo "sim dev/eqtl native/dev_eqtl.npz dev/ref dev/gwas $(lst $D/dev/traits.txt)" > $D/dev/analyses.tsv
echo "real westra/westra_eqtl_hg19 native/westra_westra_eqtl_hg19.npz real/ref_dev real/gwas_dev PRAD" >> $D/dev/analyses.tsv
echo "sim test/eqtl native/test_eqtl.npz test/ref test/gwas $(lst $D/test/traits.txt)" > $D/test/analyses.tsv
echo "real westra/westra_eqtl_hg19 native/westra_westra_eqtl_hg19.npz real/ref_test real/gwas_test PRAD" >> $D/test/analyses.tsv
echo "dense test/dense native/test_dense.npz test/ref test/gwas sim1" >> $D/test/analyses.tsv
echo "sim multi/eqtl native/multi_eqtl.npz multi/ref multi/gwas $(lst $D/multi/traits.txt)" > $D/multi/analyses.tsv
du -sh $D $D/*; ls -la $D/*/eqtl.besd $D/native; cat $D/native/prep.tsv
