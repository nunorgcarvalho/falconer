#!/bin/bash
# FUSION.assoc_test.R on the FUSION-computed weights, one trait (array index), all chromosomes; then post_process
T=$SLURM_ARRAY_TASK_ID
ROOT=$FT_ROOT; P=$ROOT/work/pipe
module load R/4.5.1 >/dev/null 2>&1
export R_LIBS_USER=$FT_ENVS/Rlib
mkdir -p $P/twas_fusion $P/post_fusion
/usr/bin/python3 $ROOT/jobs/make_pos.py $P/expr_eur/genes.tsv $P/wfusion_eur $P/wfusion_eur.pos 400
cd $ROOT/ext/fusion_twas
for C in $(seq 1 22); do
  /usr/bin/python3 $ROOT/jobs/timeit.py fusion.assoc.pipe.t$T.chr$C $ROOT/work/timings.tsv -- Rscript FUSION.assoc_test.R --sumstats $P/gwas/eur.$T.sumstats.gz --weights $P/wfusion_eur.pos --weights_dir $P/ --ref_ld_chr $LDREF/1000G.EUR. --chr $C --out $P/twas_fusion/t$T.$C.dat > $P/twas_fusion/t$T.$C.stdout 2>&1
done
for C in $(seq 1 22); do
  /usr/bin/python3 $ROOT/jobs/timeit.py fusion.post.pipe.t$T.chr$C $ROOT/work/timings.tsv -- Rscript FUSION.post_process.R --input $P/twas_fusion/t$T.$C.dat --sumstats $P/gwas/eur.$T.sumstats.gz --ref_ld_chr $LDREF/1000G.EUR. --chr $C --out $P/post_fusion/t$T.$C --save_loci --locus_win 100000 > $P/post_fusion/t$T.$C.stdout 2>&1
done
