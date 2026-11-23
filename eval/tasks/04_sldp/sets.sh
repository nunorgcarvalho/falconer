# Sets of task 04, shared by reference.sh and ours.sh (a submission's run.sh may source it).
# usage: source sets.sh SET OUTDIR   -> CHRS, TRAITS, input paths; prepares OUTDIR/work (not timed)
P=$DATA/sldp
TRAITS=$(seq 1 10)
case $1 in dev) CHRS="19 20 21 22"; ACHRS="$CHRS";; test) CHRS="16 17 18"; ACHRS="$CHRS 22";;
  multi) CHRS="19 20 21 22"; ACHRS="$CHRS"; TRAITS=$(seq 1 24);; *) echo "unknown set $1"; exit 1;; esac
SANNOT=$P/$1/sim.annot.           # signed annotations: <prefix><chr>.sannot.gz (SNP A1 A2 TF1..TF20)
SS=$P/$1/sim                      # GWAS summary statistics: $SS.<k>.sumstats.gz
H2G=$P/$1/h2g.tsv                 # heritability per trait (the published estimator's value)
h2g_of() { awk -v t=sim.$1 '$1==t{print $2}' $H2G; }
W=$2/work
# SLDP writes its intermediate files next to its inputs: link the inputs into OUTDIR/work
mkdir -p $W/svd $W/annot $W/pheno
for c in $ACHRS; do ln -sf ${SANNOT}$c.sannot.gz $W/annot/sim.annot.$c.sannot.gz; done
for k in $TRAITS; do ln -sf $SS.$k.sumstats.gz $W/pheno/sim.$k.sumstats.gz; done
SVD=$W/svd/; AN=$W/annot/sim.annot.; PREP=1
# multi: the trait-independent preprocessing (LD-block decompositions, signed LD profiles) is given
if [ $1 = multi ]; then SVD=$P/multi/prep/svd/; AN=$P/multi/prep/annot/sim.annot.; PREP=0; fi
cat > $W/config.json <<JSON
{"svd-stem": "$SVD", "bfile-chr": "$DATA/ldsc/1000G.EUR.QC.", "print-snps": "$P/ref/print_snps.txt",
 "ld-blocks": "$P/$1/ldblocks.bed", "ldscores-chr": "$DATA/ldsc/eur_w_ld_chr/",
 "bfile-reg-chr": "$P/reg/1000G.EUR.QC.hm3_noMHC."}
JSON
