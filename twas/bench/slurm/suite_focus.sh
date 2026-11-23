#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# Unified-suite check of fasttwas assoc / post / focus on the cluster: byte comparison with
# the outputs of the pre-unification code (work/final, validated against FUSION / pyfocus),
# then FOCUS by enumeration vs --finemap susie on real data (PRAD) and on 20 simulated
# traits with known causal genes.
# usage: sbatch -p debug -c 16 -t 30:00 suite_focus.sh SUITE_DIR OUT_DIR
S=${1:?suite directory}; O=${2:?output directory}
T=$FALCONER_WORK/twas; L=$FALCONER_REF/TWAS/LDREF; W=$T/work; P=$W/pipe
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$O/assoc" "$O/post" "$O/focus" "$O/pipe"; cd "$O" || exit 1
FT="python3 $S/twas/fasttwas.py"; TI="/usr/bin/python3 $S/finemap/bench/timeit.py"
$TI suite.assoc.PRAD.t8 $O/timings.tsv -- $FT assoc --sumstats $W/gwas/PRAD.sumstats.gz --weights $W/final/CMC.npz --ref_ld_chr $L/1000G.EUR. --out "$O/assoc/PRAD.{chr}.dat" --threads 8 > $O/assoc.stdout 2>&1
$TI suite.post.PRAD $O/timings.tsv -- $FT post --input "$W/fusion/CMC.BRAIN.RNASEQ.PRAD.{chr}.dat" --sumstats $W/gwas/PRAD.sumstats.gz --ref_ld_chr $L/1000G.EUR. --weights $W/final/CMC.npz --chr $(seq -s, 1 22) --out $O/post/PRAD --save_loci --locus_win 100000 > $O/post.stdout 2>&1
$TI suite.focus.single $O/timings.tsv -- $FT focus $W/gwas/PRAD.sumstats.gz $L/1000G.EUR. $W/focus/CMC.EUR.db --locations 37:EUR --prior-prob gencode37 -o $O/focus/PRAD > $O/focus.single.stdout 2>&1
$TI suite.focus.MA $O/timings.tsv -- $FT focus $W/gwas/PRAD.sumstats.gz:$W/gwas/sim50.3.sumstats.gz $L/1000G.EUR.:$L/1000G.AFR.nomono. $W/focus/CMC.EUR.db:$W/focus/CMC.EUR.db --locations 37:EUR-AFR --prior-prob gencode37 -o $O/focus/MA > $O/focus.ma.stdout 2>&1
echo "== byte comparison with the pre-unification outputs (work/final)"
for d in assoc post focus; do
  n=0; bad=0
  for f in $(cd $W/final/$d && ls); do
    case $f in pyfocus*) continue;; esac
    [ -f $O/$d/$f ] || { echo "$d/$f MISSING"; bad=$((bad+1)); continue; }
    n=$((n+1)); cmp -s $W/final/$d/$f $O/$d/$f || { bad=$((bad+1)); echo "$d/$f differs"; }
  done
  echo "$d: $n files compared, $bad different or missing"
done 2>&1 | tail -30
$TI suite.focus.susie $O/timings.tsv -- $FT focus $W/gwas/PRAD.sumstats.gz $L/1000G.EUR. $W/focus/CMC.EUR.db --locations 37:EUR --prior-prob gencode37 --finemap susie -o $O/focus/PRAD.susie > $O/focus.susie.stdout 2>&1
echo "== simulated traits: FOCUS enumeration vs SuSiE"
WP=$P/wfast_eur.npz; [ -f $WP ] || WP=$P/wdef_eur.npz
for t in $(seq 1 20); do for m in focus susie; do
  ( $TI pipe.$m $O/timings.tsv -- $FT focus $P/gwas/eur.$t.sumstats.gz $L/1000G.EUR. $WP --locations 37:EUR --prior-prob gencode37 --p-threshold 5e-8 --finemap $m -o $O/pipe/$m.$t > $O/pipe/$m.$t.stdout 2>&1 ) &
  while [ $(jobs -r | wc -l) -ge 8 ]; do sleep 1; done
done; done; wait
python3 $S/twas/bench/eval_focus_truth.py --truth $P/gwas/eur.truth.tsv "enumeration=$O/pipe/focus.{trait}.focus.tsv" "susie=$O/pipe/susie.{trait}.focus.tsv"
echo "== PRAD (real data)"
python3 $S/twas/bench/compare_focus_modes.py $O/focus/PRAD.focus.tsv $O/focus/PRAD.susie.focus.tsv
echo "== timings"
awk -F'\t' 'NR > 1 {a[$1] += $2; n[$1]++} END {for (k in a) printf "%s\t%d runs\t%.1f s mean wall\n", k, n[k], a[k] / n[k]}' $O/timings.tsv | sort
