#!/bin/bash
# Pre-processing of the GWAS given to tasks 06_twas_assoc and 07_focus: summary-statistics
# imputation with `falconer impute` (Falconer's TWAS steps do not impute; FUSION and pyfocus
# impute missing variants gene by gene / region by region from the gene's own variants).
# Every GWAS of data/twas/gwas is imputed to the variants of the LD reference panel and written
# under the same name to data/twas/gwas_imputed; both the published tools and ours read those.
# --min-r2 0 --min-typed 1: every panel variant that can be imputed is written, whatever its
# predicted accuracy, so that no tool has anything left to impute and the comparison is
# between association / fine-mapping steps only.  (Default settings of `falconer impute` keep
# variants with predicted r2 >= 0.6; then a few genes keep missing variants.)
# Timed: data/twas/gwas_imputed/prep.tsv.
# usage: sbatch -p short,normal -n 1 -c 16 --mem 16G -t 20:00 -o $EVAL/logs/stage_twas_imputed.%j.out $EVAL/setup/stage_twas_imputed.sh
# the evaluation directory: $EVAL if set, else the parent of the directory of this script (sbatch runs a copy of the script, so ask SLURM where the original is)
[ -n "$EVAL" ] || { _s=$([ -n "$SLURM_JOB_ID" ] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p'); export EVAL=$(cd "$(dirname "${_s:-$0}")/.." && pwd); }
[ -f "$EVAL/env/cluster.sh" ] || { echo "set EVAL to the evaluation directory" >&2; exit 1; }
source "$EVAL/env/cluster.sh"; source "$EVAL/env/twas.sh"; use_py312; threads 1
G=$TWAS_DATA/gwas; O=$TWAS_GWAS; mkdir -p $O; : > $O/prep.tsv
IMP="$FALCONER_CMD impute --bfile $LDREF/1000G.EUR.@ --min-r2 0 --min-typed 1 --threads 8"
$TI impute.PRAD.dev $O/prep.tsv -- $IMP --sumstats $G/PRAD.dev.sumstats.gz --names dev --out $O/PRAD
$TI impute.PRAD.test $O/prep.tsv -- $IMP --sumstats $G/PRAD.test.sumstats.gz --names test --out $O/PRAD
for s in dev test; do
  F=$(for t in 1 2 3 4 5 6 7 8; do printf "%s," $G/sim.$s.$t.sumstats.gz; done | sed 's/,$//')
  $TI impute.sim.$s $O/prep.tsv -- $IMP --sumstats $F --names 1,2,3,4,5,6,7,8 --out $O/sim.$s
done
F=$(for t in $(seq 1 50); do printf "%s," $G/sim50.multi.$t.sumstats.gz; done | sed 's/,$//')
$TI impute.sim50.multi $O/prep.tsv -- $IMP --sumstats $F --names $(seq -s, 1 50) --out $O/sim50.multi
cut -f1-6 $O/prep.tsv
python3 - $G $O <<'EOF2'
import glob, os, sys
import pandas as pd
G, O = sys.argv[1:3]
rows = []
for f in sorted(glob.glob(G + '/*.sumstats.gz')):
    b = os.path.basename(f)
    a = pd.read_csv(f, sep=r'\s+', usecols=['SNP'])
    try:
        d = pd.read_csv(O + '/' + b, sep='\t', usecols=['SNP', 'IMPUTED', 'R2'])
    except Exception as e:
        rows.append((b, len(a), 'MISSING', str(e)[:60], '', '')); continue
    im = d[d.IMPUTED == 1]
    rows.append((b, len(a), len(d), len(im), round(float(im.R2.mean()), 3) if len(im) else 'NA', int((im.R2 < 0.6).sum())))
t = pd.DataFrame(rows, columns=['file', 'snps_in', 'snps_out', 'imputed', 'mean_r2_imputed', 'imputed_r2_below_0.6'])
t.to_csv(O + '/summary.tsv', sep='\t', index=False)
print(t.head(12).to_string()); print('files', len(t), 'missing', int((t.snps_out == 'MISSING').sum()))
EOF2
