#!/bin/bash
# Stage task 14 (MAGMA gene and gene-set analysis): the published program into $EVAL/tools/magma,
# inputs into $EVAL/data/magma, simulation truth into tasks/14_magma/truth/<set>.
# Run as a job:  sbatch -p short,normal -n 1 -c 2 --mem 12G -t 60:00 setup/stage_magma.sh
# Re-running skips what exists.
#
# Provenance
#   tools/magma        MAGMA v1.10: static Linux binary, source archive and gene locations of build 37
#                      (NCBI37.3.gene.loc: Entrez id, chromosome, start, stop, strand, symbol), downloaded
#                      from the links on https://cncr.nl/research/magma/
#   tools/magma/sets   Reactome pathways, ReactomePathways.gmt (https://reactome.org/download/current/,
#                      CC0), 2,874 human pathways as gene symbols; prep.py maps symbols to Entrez ids
#                      through the gene-location file and keeps pathways with enough mapped genes
#   hm3/g1000_eur_hm3  1000 Genomes Phase 3 Europeans (489 individuals) at HapMap3 SNPs: the 22 files of
#                      FUSION's LD reference ($FALCONER_REF/TWAS/LDREF/1000G.EUR.<chr>,
#                      https://data.broadinstitute.org/alkesgroup/FUSION/LDREF.tar.bz2) merged into one file
#                      set (MAGMA takes one --bfile); ..._c19_22 = chromosomes 19-22 of it
#   dense/g1000_eur_c20_22   the same individuals at all common SNPs (data/ldsc/1000G.EUR.QC.<chr>, as staged
#                      for task 01), chromosomes 20-22 merged
#   PRAD               prostate-cancer GWAS (Schumacher et al. 2018, N = 140,254; HapMap3 SNPs), as staged
#                      for task 02 (data/ldsc/sumstats/dev/PRAD.sumstats.gz)
#   simulated traits   tasks/14_magma/simulate.py (see its header and task.md)
#
#   set    panel (SNPs)                 window   traits
#   dev    hm3, chr 1-22 (1.19 M)       35,10    PRAD + 1 simulated (causal genes, 3 enriched sets), seed 1401
#   test   dense, chr 20-22             10,10    PRAD + 3 simulated (2 with causal genes, 1 null), seed 1402
#   multi  hm3, chr 19-22               35,10    24 simulated: 16 with causal genes (6 of them each lacking a
#                                                random 2% of the SNPs) and 8 null, seed 1403
# (sized by the published program: about 7 minutes per trait genome-wide at HapMap3 density on one thread)
[ -n "$EVAL" ] || { _s=$([ -n "$SLURM_JOB_ID" ] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p'); export EVAL=$(cd "$(dirname "${_s:-$0}")/.." && pwd); }
[ -f "$EVAL/env/cluster.sh" ] || { echo "set EVAL to the evaluation directory" >&2; exit 1; }
source "$EVAL/env/cluster.sh"; source "$EVAL/env/magma.sh"; use_py312; threads 1
: ${FALCONER_REF:?set FALCONER_REF to the reference-data directory (env/site.sh)}
: ${PLINK19:?set PLINK19 to the PLINK 1.9 binary (env/site.sh)}
T=$EVAL/tasks/14_magma; D=$MAGMA_DATA; M=$EVAL/tools/magma
mkdir -p $M/dl $M/bin $M/src $M/loc $M/sets $D/hm3 $D/dense

echo "== tools"
get() { [ -s "$2" ] || curl -sL -o "$2" "$1"; }
get https://vu.data.surfsara.nl/index.php/s/lxDgt2dNdNr6DYt/download $M/dl/magma_static.zip
get https://vu.data.surfsara.nl/index.php/s/1OOi7bxLWef0GwY/download $M/dl/magma_source.zip
get https://vu.data.surfsara.nl/index.php/s/Pj2orwuF2JYyKxq/download $M/dl/geneloc37.zip
get https://reactome.org/download/current/ReactomePathways.gmt.zip $M/sets/ReactomePathways.gmt.zip
[ -x $MAGMA ] || { unzip -qo $M/dl/magma_static.zip -d $M/bin; chmod +x $MAGMA; }
[ -d $M/src/src ] || unzip -qo $M/dl/magma_source.zip -d $M/src
[ -f $MAGMA_GENELOC ] || unzip -qo $M/dl/geneloc37.zip -d $M/loc
[ -f $M/sets/ReactomePathways.gmt ] || unzip -qo $M/sets/ReactomePathways.gmt.zip -d $M/sets

echo "== panels"
if [ ! -f $D/hm3/g1000_eur_hm3.bed ]; then
  for c in $(seq 2 22); do echo $FALCONER_REF/TWAS/LDREF/1000G.EUR.$c; done > $D/hm3/merge.txt
  $PLINK19 --bfile $FALCONER_REF/TWAS/LDREF/1000G.EUR.1 --merge-list $D/hm3/merge.txt --make-bed --out $D/hm3/g1000_eur_hm3 > /dev/null
fi
[ -f $D/hm3/g1000_eur_hm3_c19_22.bed ] || $PLINK19 --bfile $D/hm3/g1000_eur_hm3 --chr 19-22 --make-bed --out $D/hm3/g1000_eur_hm3_c19_22 > /dev/null
if [ ! -f $D/dense/g1000_eur_c20_22.bed ]; then
  for c in 21 22; do echo $DATA/ldsc/1000G.EUR.QC.$c; done > $D/dense/merge.txt
  $PLINK19 --bfile $DATA/ldsc/1000G.EUR.QC.20 --merge-list $D/dense/merge.txt --make-bed --out $D/dense/g1000_eur_c20_22 > /dev/null
fi

echo "== gene sets (Reactome + 200 sets of random genes per evaluation set)"
mkdir -p $D/dev $D/test $D/multi
GMT=$M/sets/ReactomePathways.gmt
[ -f $D/dev/sets.txt ]   || python3 $T/prep.py sets --gmt $GMT --gene-loc $MAGMA_GENELOC --out $D/dev/sets.txt --min 10 --max 500 --random 200 --seed 1411
[ -f $D/test/sets.txt ]  || python3 $T/prep.py sets --gmt $GMT --gene-loc $MAGMA_GENELOC --out $D/test/sets.txt --chr 20 21 22 --min 8 --max 500 --random 200 --seed 1412
[ -f $D/multi/sets.txt ] || python3 $T/prep.py sets --gmt $GMT --gene-loc $MAGMA_GENELOC --out $D/multi/sets.txt --chr 19 20 21 22 --min 10 --max 500 --random 200 --seed 1413

echo "== GWAS"
SIM="python3 $T/simulate.py --gene-loc $MAGMA_GENELOC --suite $SUITE"
PRAD=$DATA/ldsc/sumstats/dev/PRAD.sumstats.gz
if [ ! -f $T/truth/dev/traits.tsv ]; then
  $SIM --bfile $D/hm3/g1000_eur_hm3 --sets $D/dev/sets.txt --prefix dsim --n-traits 1 --n-enriched 3 --set-frac 0.3 --n-random 30 \
       --shift 3.5,5.5 --seed 1401 --data $D/dev --truth $T/truth/dev || exit 1
  cp $PRAD $D/dev/PRAD.sumstats.gz
fi
if [ ! -f $T/truth/test/traits.tsv ]; then
  $SIM --bfile $D/dense/g1000_eur_c20_22 --sets $D/test/sets.txt --prefix tsim --n-traits 3 --n-null 1 --n-enriched 2 --set-frac 0.4 --set-min 8 \
       --n-random 10 --shift 3,5 --seed 1402 --data $D/test --truth $T/truth/test || exit 1
  cp $PRAD $D/test/PRAD.sumstats.gz
fi
if [ ! -f $T/truth/multi/traits.tsv ]; then
  $SIM --bfile $D/hm3/g1000_eur_hm3_c19_22 --sets $D/multi/sets.txt --prefix msim --n-traits 24 --n-null 8 --n-sparse 6 --n-enriched 2 --set-frac 0.3 \
       --set-min 12 --n-random 12 --shift 3.5,5.5 --seed 1403 --data $D/multi --truth $T/truth/multi || exit 1
fi
# multi: the traits that report the same SNPs (all but the six that each lack 2% of them)
awk -F"\t" 'NR > 1 && $8 == 0 {print $1}' $T/truth/multi/traits.tsv > $D/multi/traits_same_snps.txt
# the same GWAS in the format MAGMA reads (SNP P N; P two-sided from Z with 12 significant digits)
for s in dev test multi; do
  mkdir -p $D/$s/pval
  ls $D/$s | sed -n "s/\.sumstats\.gz$//p" | sort -V > $D/$s/traits.txt
  for t in $(cat $D/$s/traits.txt); do
    [ -f $D/$s/pval/$t.pval ] || python3 $T/prep.py pval --sumstats $D/$s/$t.sumstats.gz --out $D/$s/pval/$t.pval
  done
done
python3 -c "import sys; sys.path.insert(0, '$SUITE'); from falconer import magma, geno; print('kernels:', magma._lib() is not None, geno._lib() is not None)"
du -sh $D $M; wc -l $D/*/traits.txt $D/*/sets.txt
