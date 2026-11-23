# Sets of task 03, shared by reference.sh and ours.sh (and a submission's run.sh may source it).
# usage: source sets.sh SET     -> C (chromosome), TRAITS, and the input paths
M=$DATA/mesc
# multi: the regression step only, for 200 traits from one set of expression scores
STEP1=1; WHICH="fixed own"
case $1 in dev) C=22; TRAITS=$(seq 1 20);; test) C=21; TRAITS=$(seq 1 20);;
  multi) C=22; TRAITS=$(seq 1 200); STEP1=0; WHICH="fixed";; *) echo "unknown set $1"; exit 1;; esac
EXPR=$M/$1/sim.expression.txt.gz        # expression matrix: GENE CHR GENE_COORD + one column per individual
COVAR=$M/$1/sim.covar                   # expression covariates: FID IID C1 C2
GENO=$DATA/ldsc/1000G.EUR.QC.$C         # PLINK genotypes of the same 489 individuals (also the LD reference)
SS=$M/$1/sim                            # GWAS summary statistics: $SS.<k>.sumstats.gz
FIXED=$M/$1/expscore/fixed.$C           # expression scores given to every tool for the regression step
MD=$M/mesc_data                         # MESC's data/ directory (chromosomes 21, 22)
REFLD=$MD/baselineLD_v2.0_pruned/baselineLD.$C
WLD=$MD/1000G_Phase3_weights_hm3_no_MHC/weights.hm3_noMHC.$C
FRQ=$MD/frq_common/1000G.EUR.QC.
