#!/bin/bash
# Additional check, not one of the recorded sets: every chromosome left out, for one trait of the dev set.
# The published program needs 23 runs (about 20 minutes); ours one call.  Both run in this job, one after the
# other, on whatever node the job gets (a shared node: the times are indicative only).
#   usage: sbatch -p short,normal -n 1 -c 16 --mem 16G -t 45:00 tasks/15_pops/loco22_check.sh [TRAIT]
# Writes tasks/15_pops/expected/dev_loco22/{reference,ours.t1,ours.t8}/ with perf.tsv and score.json.
[ -n "$EVAL" ] || { _s=$([ -n "$SLURM_JOB_ID" ] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p'); export EVAL=$(cd "$(dirname "${_s:-$0}")/../.." && pwd); }
[ -f "$EVAL/env/cluster.sh" ] || { echo "set EVAL to the evaluation directory" >&2; exit 1; }
source "$EVAL/env/cluster.sh"
export POPS_TRAITS=${1:-d2} POPS_LOCO="$(seq 1 22 | tr '\n' ' ')"
T=$EVAL/tasks/15_pops; X=$T/expected/dev_loco22
for w in reference ours.t1 ours.t8; do
  mkdir -p $X/$w; : > $X/$w/perf.tsv
  case $w in
    reference) bash $T/reference.sh dev $X/$w > $X/$w/run.log 2>&1;;
    ours.t*)   bash $T/ours.sh dev $X/$w ${w#ours.t} > $X/$w/run.log 2>&1;;
  esac
  cut -f1-6 $X/$w/perf.tsv | tail -n 3
done
use_py312
for w in reference ours.t1 ours.t8; do
  python3 $T/score.py --set dev --submission $X/$w --reference $X/reference --out $X/$w/score.json > /dev/null || echo "SCORING FAILED $w"
done
python3 -c "
import json
for w in ('reference', 'ours.t1', 'ours.t8'):
    r = json.load(open('$X/' + w + '/score.json'))
    e = r['equivalence']
    print(w, 'Track A:', None if e is None else (e['pass'], len(e['files']), 'checks'), r['accuracy']['headline'], {k: r['performance'][k] for k in ('wall_s', 'cpu_s', 'max_rss_mb')})
"
