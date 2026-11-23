#!/bin/bash
# Benchmark one task: the published tool and ours, back to back on the same node, then score.
# usage: sbatch -p debug --exclusive --mem 64G -t 30:00 -J ev_TASK -o $EVAL/logs/%x.%j.out \
#            $EVAL/bin/bench.sh TASK ["dev test"] ["reference ours.t1 ours.t8"]
# Writes tasks/TASK/expected/<set>/<what>/{outputs, perf.tsv, run.log, score.json}; an existing
# recording of the same run is renamed to <what>.prev.<time>.
# the evaluation directory: $EVAL if set, else the parent of the directory of this script (sbatch runs a copy of the script, so ask SLURM where the original is)
[ -n "$EVAL" ] || { _s=$([ -n "$SLURM_JOB_ID" ] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p'); export EVAL=$(cd "$(dirname "${_s:-$0}")/.." && pwd); }
[ -f "$EVAL/env/cluster.sh" ] || { echo "set EVAL to the evaluation directory" >&2; exit 1; }
TASK=${1:?task}; SETS=${2:-"dev test"}; WHAT=${3:-"reference ours.t1 ours.t8"}
source "$EVAL/env/cluster.sh"
T=$EVAL/tasks/$TASK
[ -d "$T" ] || { echo "no such task: $TASK"; exit 1; }
hostname; lscpu | grep "Model name"; date
for set in $SETS; do for w in $WHAT; do
  out=$T/expected/$set/$w
  # a previous recording is moved aside, never mixed with the new one
  if [ -d "$out" ]; then mv "$out" "$out.prev.$(date +%Y%m%d_%H%M%S)"; fi
  mkdir -p "$out"; : > "$out/perf.tsv"
  echo "== $TASK $set $w"
  case $w in
    reference) bash "$T/reference.sh" $set "$out" > "$out/run.log" 2>&1;;
    ours.t*)   bash "$T/ours.sh" $set "$out" ${w#ours.t} > "$out/run.log" 2>&1;;
  esac
  echo "exit $?"; cut -f1-6 "$out/perf.tsv"
done; done
for set in $SETS; do for w in $WHAT; do
  ( use_py312; python3 "$T/score.py" --set $set --submission "$T/expected/$set/$w" --out "$T/expected/$set/$w/score.json" > /dev/null ) || echo "SCORING FAILED: $set $w"
done; done
( use_py312; python3 "$EVAL/bin/summarize.py" $TASK )
date
