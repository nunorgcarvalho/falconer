#!/bin/bash
# Stage the inputs of the TWAS tasks (05_twas_weights, 06_twas_assoc, 07_focus) into
# $EVAL/data/twas, the published tools into $EVAL/tools, the one-time conversions to
# fastStatGen's own formats into $EVAL/data/twas/native (timed: native/prep.tsv), and the
# simulation truth into tasks/<task>/truth/<set>/.  Re-running skips what exists (cp -n).
#
# Provenance
#   LDREF/1000G.EUR.<chr>       FUSION's 1000 Genomes Phase 3 LD reference (489 Europeans, HapMap3 SNPs),
#                               $FALCONER_REF/TWAS/LDREF (https://data.broadinstitute.org/alkesgroup/FUSION/LDREF.tar.bz2)
#   panels/CMC.BRAIN.RNASEQ     FUSION weight panel of the CommonMind Consortium brain RNA-seq (public,
#                               gusevlab.org/projects/fusion), $FALCONER_REF/TWAS/WEIGHTS; chromosomes 17, 19-22
#   focus/CMC.EUR.db            the same panel as a FOCUS database (pyfocus schema; built by the TWAS session
#                               with twas/bench/make_focus_db.py = the model-selection rule of `focus import`)
#   gwas/PRAD.<set>.sumstats.gz prostate-cancer GWAS (public summary statistics, munged: CHR SNP BP A1 A2 Z N),
#                               $TW/work/gwas/PRAD.sumstats.gz, restricted to the chromosomes of the set
#   weights/d1, weights/t1      simulated eQTL study: twas/sim/simulate_expression.py on LDREF EUR, 400 of the
#                               489 samples, seed 21 ($TW/work/pipe/expr_eur; twas/bench/slurm/pipe_sim.sh);
#                               d1 = genes of chromosomes 21-22, t1 = chromosomes 19-20
#   weights/t2                  a second simulated study made here: chromosome 18, 250 samples, 3 covariates,
#                               1% missing genotype calls, seed 105
#   panels/SIM                  weights FUSION.compute_weights.R computed for the simulated study
#                               ($TW/work/pipe/wfusion_eur: lasso, top1, enet), chromosomes 9-22
#   gwas/sim.<set>.<t>.sumstats.gz   GWAS simulated here with twas/sim/simulate_gwas.py from the TRUE eQTL
#                               effects of the simulated study (dev: chromosomes 16-22, seed 61; test: 9-15, seed 62; parameters below)
#   focus/genelevel.<set>.npz   gene-level fine-mapping problems: tasks/07_focus/make_genelevel.py
# usage: stage_twas.sh [REPS_DEV REPS_TEST]   (replicates per region of the gene-level simulation: 400, 100)
#    (run inside a job: sbatch -p short -c 4 --mem 16G -t 1:00:00)
# the evaluation directory: $EVAL if set, else the parent of the directory of this script (sbatch runs a copy of the script, so ask SLURM where the original is)
[ -n "$EVAL" ] || { _s=$([ -n "$SLURM_JOB_ID" ] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p'); export EVAL=$(cd "$(dirname "${_s:-$0}")/.." && pwd); }
[ -f "$EVAL/env/cluster.sh" ] || { echo "set EVAL to the evaluation directory" >&2; exit 1; }
source "$EVAL/env/cluster.sh"; source "$EVAL/env/twas.sh"; use_py312; threads 1
set -u
TW=$FALCONER_WORK/twas; W=$TW/work; P=$W/pipe
SRC_LD=$FALCONER_REF/TWAS/LDREF; SRC_WGT=$FALCONER_REF/TWAS/WEIGHTS
D=$TWAS_DATA; N=$TWAS_NATIVE
T5=$EVAL/tasks/05_twas_weights; T6=$EVAL/tasks/06_twas_assoc; T7=$EVAL/tasks/07_focus
mkdir -p $D/LDREF $D/gwas $D/panels/CMC.BRAIN.RNASEQ $D/panels/SIM $D/focus $D/weights $N/weights \
         $EVAL/tools/twas_bin $T5/truth/dev $T5/truth/test $T5/truth/multi $T6/truth/dev $T6/truth/test $T7/truth

echo "== tools"
if [ ! -d $FUSION_DIR ]; then
  mkdir -p $FUSION_DIR/utils
  cp $TW/ext/fusion_twas/FUSION.*.R $TW/ext/fusion_twas/LICENSE $TW/ext/fusion_twas/README.md $TW/ext/fusion_twas/glist-hg19 $FUSION_DIR/
  cp $TW/ext/fusion_twas/utils/* $FUSION_DIR/utils/
fi
touch $FUSION_DIR/.here                    # root marker for R's here(): the scripts source utils/ relative to it
cp -n $FALCONER_REF/TWAS/fusion_twas-master/gcta_nr_robust $TW/bin/plink $EVAL/tools/twas_bin/
cp -n $TW/ext/GEMMA/bin/gemma $EVAL/tools/twas_bin/
mkdir -p $EVAL/tools/twas_bin/gemma_libs; cp -n $TW/bin/gemma_libs/* $EVAL/tools/twas_bin/gemma_libs/
# GEMMA writes to ./output/ whereas FUSION reads next to its --tmp prefix (fusion_twas issue #19):
# the wrapper turns "-o DIR/NAME" into "-outdir DIR -o NAME".  Nothing else is changed.
cat > $EVAL/tools/twas_bin/gemma_wrap.sh <<'EOF'
#!/bin/bash
B=$(dirname "$(readlink -f "$0")")
export LD_LIBRARY_PATH=$B/gemma_libs:$LD_LIBRARY_PATH OPENBLAS_NUM_THREADS=1
args=(); out=""
while [ $# -gt 0 ]; do if [ "$1" == "-o" ]; then out=$2; shift 2; else args+=("$1"); shift; fi; done
if [ -n "$out" ]; then case "$out" in */*) args+=("-outdir" "$(dirname "$out")" "-o" "$(basename "$out")");; *) args+=("-o" "$out");; esac; fi
exec $B/gemma "${args[@]}"
EOF
chmod +x $EVAL/tools/twas_bin/gemma_wrap.sh

echo "== LD reference (chromosomes 9-22)"
for C in $(seq 9 22); do for e in bed bim fam; do cp -n $SRC_LD/1000G.EUR.$C.$e $D/LDREF/; done; done

echo "== 05: simulated eQTL studies"
stage_batch() {   # stage_batch SIMDIR BATCH SET "CHRS"
  local S=$1 B=$2 SET=$3 CHRS=$4 O=$D/weights/$2
  mkdir -p $O/genes $N/weights/$B
  cp -n $S/covar.txt $O/
  for C in $CHRS; do cp -n $S/study.$C.bed $S/study.$C.bim $S/study.$C.fam $O/; done
  python3 - $S $O $T5/truth/$SET/$B "$CHRS" <<'EOF'
import sys, shutil, os
import pandas as pd
S, O, T, chrs = sys.argv[1], sys.argv[2], sys.argv[3], [int(c) for c in sys.argv[4].split()]
g = pd.read_csv(S + '/genes.tsv', sep='\t')
g = g[g.chr.isin(chrs)]
g[['gene', 'chr', 'start', 'end', 'nsnp']].to_csv(O + '/genes.tsv', sep='\t', index=False)      # no truth columns
g.to_csv(T + '.genes.tsv', sep='\t', index=False)                                              # with h2, ncausal
b = pd.read_csv(S + '/truth_beta.tsv.gz', sep='\t')
b[b.gene.isin(g.gene)].to_csv(T + '.truth_beta.tsv.gz', sep='\t', index=False)
for x in g.gene:
    for e in ('bed', 'bim', 'fam', 'pheno'):
        if not os.path.exists('%s/genes/%s.%s' % (O, x, e)):
            shutil.copy('%s/genes/%s.%s' % (S, x, e), '%s/genes/%s.%s' % (O, x, e))
print(O, len(g), 'genes')
EOF
  # native input of `fasttwas weights --expr`: one expression matrix for all genes of the batch
  [ -f $N/weights/$B/expr.bed.gz ] || $TI prep.expr_matrix.$B $N/prep.tsv -- python3 $T5/make_expr_matrix.py $O/genes.tsv $O/genes $N/weights/$B/expr.bed.gz
}
stage_batch $P/expr_eur d1 dev "21 22"
stage_batch $P/expr_eur t1 test "19 20"
SIM2=$T5/truth/test/_sim2
if [ ! -f $SIM2/genes.tsv ]; then
  python3 $SUITE/twas/sim/simulate_expression.py --bfile-chr $D/LDREF/1000G.EUR. --glist $FUSION_DIR/glist-hg19 \
      --chroms 18 --n-genes 20 --keep-n 250 --n-covar 3 --miss 0.01 --seed 105 --out $SIM2
fi
stage_batch $SIM2 t2 test "18"
stage_batch $P/expr_eur m1 multi "12 13 14 15 16 17"       # multi: a larger batch (120 genes) of the first study

echo "== 06: GWAS and weight panels"
[ -f $D/gwas/PRAD.dev.sumstats.gz ] || zcat $W/gwas/PRAD.sumstats.gz | awk 'NR==1 || $1==17 || $1==22' | gzip > $D/gwas/PRAD.dev.sumstats.gz
[ -f $D/gwas/PRAD.test.sumstats.gz ] || zcat $W/gwas/PRAD.sumstats.gz | awk 'NR==1 || $1==19 || $1==20 || $1==21' | gzip > $D/gwas/PRAD.test.sumstats.gz
awk 'NR==1 || $4==17 || $4==22' $SRC_WGT/CMC.BRAIN.RNASEQ.pos > $D/panels/CMC.dev.pos
awk 'NR==1 || $4==19 || $4==20 || $4==21' $SRC_WGT/CMC.BRAIN.RNASEQ.pos > $D/panels/CMC.test.pos
for f in $(awk 'FNR>1{print $2}' $D/panels/CMC.dev.pos $D/panels/CMC.test.pos); do cp -n $SRC_WGT/$f $D/panels/CMC.BRAIN.RNASEQ/; done
awk 'BEGIN{OFS="\t"} NR==1{print; next} $4>=9 {sub("wfusion_eur/","SIM/",$2); $1="SIM"; print}' $P/wfusion_eur.pos > $D/panels/SIM.all.pos
awk 'NR==1 || $4>=16' $D/panels/SIM.all.pos > $D/panels/SIM.dev.pos
awk 'NR==1 || $4<=15' $D/panels/SIM.all.pos > $D/panels/SIM.test.pos
for f in $(awk 'NR>1{print $3}' $D/panels/SIM.all.pos); do cp -n $P/wfusion_eur/$f.wgt.RDat $D/panels/SIM/; done
# simulate_gwas.py computes the association statistics in the 489 reference-panel individuals and
# scales them to the GWAS sample size N.  Any genetic signal of total variance h2 therefore also
# reaches every unlinked gene through chance correlation in those 489 people: expected chi-square
# 1 + N h2 / 489.  With the simulator's defaults (N 50,000-300,000, h2 > 0.1) every gene of the
# genome is "significant".  The traits here are simulated at a modest total non-centrality
# (N h2 of the mediated part 60-320, background 10-120) so that genes far from the causal ones
# have a mean chi-square of about 1.1-1.8 and power is neither 0 nor 1.
if [ ! -f $T6/truth/dev/sim.truth.tsv ]; then
  python3 $SUITE/twas/sim/simulate_gwas.py --ref-chr $D/LDREF/1000G.EUR. --expr-sim $P/expr_eur --chroms 16-22 \
      --n-traits 8 --n-causal 5 --h2-expr 0.003,0.006 --n-gwas 20000,50000 --h2-bg 0.0005,0.002 --p-bg 0.005 --seed 61 --out $T6/truth/dev/sim
  for t in $(seq 1 8); do mv $T6/truth/dev/sim.$t.sumstats.gz $D/gwas/sim.dev.$t.sumstats.gz; done
fi
if [ ! -f $T6/truth/test/sim.truth.tsv ]; then     # other chromosomes, more causal genes per trait, denser background
  python3 $SUITE/twas/sim/simulate_gwas.py --ref-chr $D/LDREF/1000G.EUR. --expr-sim $P/expr_eur --chroms 9-15 \
      --n-traits 8 --n-causal 8 --h2-expr 0.004,0.008 --n-gwas 20000,40000 --h2-bg 0.001,0.003 --p-bg 0.02 --seed 62 --out $T6/truth/test/sim
  for t in $(seq 1 8); do mv $T6/truth/test/sim.$t.sumstats.gz $D/gwas/sim.test.$t.sumstats.gz; done
fi
for S in dev test; do      # gene coordinates and which genes were simulated (truth side: h2 of every simulated gene)
  cp -n $P/expr_eur/genes.tsv $T6/truth/$S/sim.genes.tsv
done
# native: packed panels (`fasttwas convert`: one .npz instead of one .wgt.RDat per gene)
for X in CMC.dev CMC.test SIM.dev SIM.test; do
  [ -f $N/$X.npz ] || $TI prep.convert.$X $N/prep.tsv -- $FASTTWAS convert --weights $D/panels/$X.pos --weights_dir $D/panels/ --out $N/$X.npz --threads 1
done

echo "== 07: FOCUS database and gene-level simulation"
cp -n $W/focus/CMC.EUR.db $D/focus/
if [ ! -f $D/focus/genelevel.test.npz ]; then
  python3 $T7/make_genelevel.py --suite $SUITE --out-data $D/focus --out-truth $T7/truth --reps-dev ${1:-400} --reps-test ${2:-100} -- \
      $W/gwas/PRAD.sumstats.gz $SRC_LD/1000G.EUR. $W/focus/CMC.EUR.db --locations 37:EUR --prior-prob gencode37
fi

echo "== multi sets: 50 simulated GWAS ($W/gwas/sim50.*: traits simulated by the TWAS session, munged like PRAD) x CMC panel, chromosomes 20-22"
for t in $(seq 1 50); do
  [ -f $D/gwas/sim50.multi.$t.sumstats.gz ] || zcat $W/gwas/sim50.$t.sumstats.gz | awk 'NR==1 || $1==20 || $1==21 || $1==22' | gzip > $D/gwas/sim50.multi.$t.sumstats.gz
done
awk 'NR==1 || $4==20 || $4==21 || $4==22' $SRC_WGT/CMC.BRAIN.RNASEQ.pos > $D/panels/CMC.multi.pos
[ -f $N/CMC.multi.npz ] || $TI prep.convert.CMC.multi $N/prep.tsv -- $FASTTWAS convert --weights $D/panels/CMC.multi.pos --weights_dir $D/panels/ --out $N/CMC.multi.npz --threads 1
if [ ! -f $D/focus/genelevel.multi.npz ]; then
  python3 $T7/make_genelevel.py --suite $SUITE --out-data $D/focus --out-truth $T7/truth --sets multi --reps-multi 200 -- \
      $W/gwas/PRAD.sumstats.gz $SRC_LD/1000G.EUR. $W/focus/CMC.EUR.db --locations 37:EUR --prior-prob gencode37
fi
du -sh $D $N; cat $N/prep.tsv
