# Site configuration: where the published tools and their interpreters live relative to the
# work directory.  Everything else in eval/ is relative to $EVAL.
export EVAL=${EVAL:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}      # the evaluation directory: the parent of env/
# Paths of this site are not kept in the repository: env/site.sh (not tracked; copy
# env/site.example.sh) sets FALCONER_WORK, FALCONER_REF, FALCONER_SCRATCH and PLINK19.
[ -f "$EVAL/env/site.sh" ] && source "$EVAL/env/site.sh"
export FALCONER_WORK=${FALCONER_WORK:-$(dirname "$EVAL")}       # work directory: tool installs, interpreters (envs/), sources (ext/)
export FALCONER_REF=${FALCONER_REF:-$FALCONER_WORK/ref}          # public reference data: 1000G/, LDSC/, REF/, TWAS/
export PLINK19=${PLINK19:-plink}
FM=$FALCONER_WORK
export DATA=$EVAL/data
export SUITE=$EVAL/suite                          # frozen copy of the fastStatGen repository ("ours")
export TI="/usr/bin/python3 $EVAL/bin/timeit.py"
use_py312() { module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1; }
threads() { export OPENBLAS_NUM_THREADS=$1 OMP_NUM_THREADS=$1 MKL_NUM_THREADS=$1; }
# published tools (sources copied to $EVAL/tools; interpreters are site installs)
export LDSC_PY2="$FM/envs/py27/bin/python -s $EVAL/tools/ldsc/ldsc.py"
