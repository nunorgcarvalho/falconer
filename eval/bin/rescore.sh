#!/bin/bash
# Re-score every recorded run with the current scorers and rewrite results/summary.md.
# (Scoring only: the tools are not re-run.)
# usage: sbatch -p debug -n 1 -c 4 --mem 16G -t 30:00 -o $EVAL/logs/rescore.%j.out $EVAL/bin/rescore.sh [TASK ...]
# the evaluation directory: $EVAL if set, else the parent of the directory of this script (sbatch runs a copy of the script, so ask SLURM where the original is)
[ -n "$EVAL" ] || { _s=$([ -n "$SLURM_JOB_ID" ] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p'); export EVAL=$(cd "$(dirname "${_s:-$0}")/.." && pwd); }
[ -f "$EVAL/env/cluster.sh" ] || { echo "set EVAL to the evaluation directory" >&2; exit 1; }
source "$EVAL/env/cluster.sh"; use_py312
cd "$EVAL" || exit 1
TASKS=${*:-$(ls tasks)}
for t in $TASKS; do for set in $(ls tasks/$t/expected 2>/dev/null); do for w in reference ours.t1 ours.t8; do
  d=tasks/$t/expected/$set/$w
  [ -d "$d" ] || { echo "MISSING $d"; continue; }
  python3 tasks/$t/score.py --set $set --submission $d --out $d/score.json > /dev/null 2> $d/score.err || echo "SCORING FAILED $d: $(tail -1 $d/score.err)"
done; done; done
python3 bin/summarize.py --write
