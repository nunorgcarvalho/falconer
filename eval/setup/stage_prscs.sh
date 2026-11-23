#!/bin/bash
# Stage the inputs of task 11 (PRS-CS) into $EVAL/data/prscs and its truth into tasks/11_prscs/truth.
# Run as a job:  sbatch -p short,normal -n 1 -c 2 --mem 6G -t 15:00 setup/stage_prscs.sh
#
# Provenance.
#  * ldblk_1kg_eur/: chromosomes 21 and 22 and the SNP table of the official PRS-CS LD panel
#    (1000 Genomes Phase 3 EUR, 503 samples, HapMap3 SNPs; "ldblk_1kg_eur.tar.gz" linked from
#    https://github.com/getian107/PRScs), copied from $FM/prscs/ref_official.  The whole panel is
#    5 GB; the task uses a few LD blocks of two chromosomes.
#  * <set>/*.txt, target.bim, traits.tsv: simulated by tasks/11_prscs/simulate.py on the 489
#    1000 Genomes Europeans of the FUSION LD reference ($FALCONER_REF/TWAS/LDREF/1000G.EUR.<chr>).
#  * tools/PRScs: the published program, copied from $FM/prscs/PRScs (getian107/PRScs @ fbc9ec0).
# No native format: fastprscs reads exactly the published tool's files (nothing to convert).
# After staging, the chains of the published tool that Track A's statistical criterion is calibrated on:
#   for s in dev test; do for k in 2 3 4; do sbatch -p short,normal -n 1 -c 2 --mem 4G -t 25:00 tasks/11_prscs/calib.sh $s $k; done; done
# the evaluation directory: $EVAL if set, else the parent of the directory of this script (sbatch runs a copy of the script, so ask SLURM where the original is)
[ -n "$EVAL" ] || { _s=$([ -n "$SLURM_JOB_ID" ] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p'); export EVAL=$(cd "$(dirname "${_s:-$0}")/.." && pwd); }
[ -f "$EVAL/env/cluster.sh" ] || { echo "set EVAL to the evaluation directory" >&2; exit 1; }
source "$EVAL/env/cluster.sh"; source "$EVAL/env/prscs.sh"; use_prscs_py; threads 1
T=$EVAL/tasks/11_prscs; D=$DATA/prscs
mkdir -p "$D/ldblk_1kg_eur" "$EVAL/tools/PRScs"
for f in ldblk_1kg_chr21.hdf5 ldblk_1kg_chr22.hdf5 snpinfo_1kg_hm3; do cp -n "$PRSCS_REF_FULL/$f" "$D/ldblk_1kg_eur/"; done
for f in PRScs.py parse_genet.py mcmc_gtb.py gigrnd.py README.md LICENSE; do cp -n "$FM/prscs/PRScs/$f" "$EVAL/tools/PRScs/"; done
for SET in ${@:-dev test multi}; do
  [ -f "$D/$SET/traits.tsv" ] && { echo "$SET: already staged"; continue; }
  python "$T/simulate.py" $SET --ref-dir "$D/ldblk_1kg_eur" --bfile-chr "$PRSCS_SIM_GENO" --data "$D/$SET" --truth "$T/truth/$SET" || exit 1
done
ls -la "$D" "$D"/dev "$D"/test "$T"/truth/*; du -sh "$D"
