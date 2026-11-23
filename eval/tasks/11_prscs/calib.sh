#!/bin/bash
# Further chains of the published tool (other seeds), which define how far two correct runs of this
# Monte-Carlo method are from each other: calib/<set>/seed<k>/.  Not timed for the record.
# usage: sbatch -p short,normal -n 1 -c 2 --mem 4G -t 25:00 calib.sh SET SEED
# the evaluation directory: $EVAL if set, else two levels above this script (sbatch runs a copy of the script, so ask SLURM where the original is)
[ -n "$EVAL" ] || { _s=$([ -n "$SLURM_JOB_ID" ] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p'); export EVAL=$(cd "$(dirname "${_s:-$0}")/../.." && pwd); }
[ -f "$EVAL/env/cluster.sh" ] || { echo "set EVAL to the evaluation directory" >&2; exit 1; }
SET=$1; SEED=$2
O=$EVAL/tasks/11_prscs/calib/$SET/seed$SEED; mkdir -p $O; : > $O/perf.tsv
bash $EVAL/tasks/11_prscs/reference.sh $SET $O $SEED > $O/run.log 2>&1
cut -f1-6 $O/perf.tsv
