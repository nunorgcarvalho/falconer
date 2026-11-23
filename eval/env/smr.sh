# Site configuration for the SMR / HEIDI task (13).  Sourced after env/cluster.sh.
# Ours: smr/smr.py of the copy of the repository under $EVAL/suite_next.
export SUITE=$EVAL/suite_next
[ -n "$FALCONER_REF" ] || { [ -f "$EVAL/env/site.sh" ] && source "$EVAL/env/site.sh"; }
export FALCONER_SMR="python3 $SUITE/smr/smr.py"
# Published tool: SMR 1.3.1, static Linux binary from https://yanglab.westlake.edu.cn/software/smr/
# (download/smr-1.3.1-linux-x86_64.zip; MIT licence; source https://github.com/jianyangqt/smr, kept in
# $EVAL/tools/smr/src for reference).
export SMR_BIN=$EVAL/tools/smr/smr-1.3.1-linux-x86_64/smr
# SMR 1.4.3 (download/smr-1.4.3-linux-x86_64.zip, built September 2026) is run next to it for information:
# reference.sh records its time and output under <outdir>/v143 (not part of the run's totals).
export SMR_BIN_NEW=$EVAL/tools/smr/smr-1.4.3-linux-x86_64/smr
export SMR_DATA=$DATA/smr
# Analyses of a set: $SMR_DATA/<set>/analyses.tsv, one line per analysis:
#   name  BESD prefix  native .npz  panel prefix  directory of the .ma files  traits (comma separated)
# (paths relative to $SMR_DATA)
smr_analyses() { grep -v '^#' "$SMR_DATA/$1/analyses.tsv"; }
