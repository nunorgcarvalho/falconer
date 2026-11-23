#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# Unified-suite check of fine-mapping on the cluster: rebuild the R package on the shared C
# core, run the R and Python self-checks, and time R vs Python on the benchmark loci.
# usage: sbatch -p debug --exclusive -t 30:00 suite_python.sh SUITE_DIR OUT_DIR
S=${1:?suite directory}; O=${2:?output directory}; F=$FALCONER_WORK/finemap
source $F/jobs/env.sh
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
mkdir -p "$O/lib" "$O/scratch"; export TMPDIR="$O/scratch"
R CMD INSTALL --no-docs --no-multiarch --library="$O/lib" "$S/finemap/rpkg" > "$O/build.log" 2>&1 || { echo BUILD FAILED; tail -20 "$O/build.log"; exit 1; }
export R_LIBS=$O/lib:$F/Rlib R_LIBS_USER=$O/lib
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
echo "== R selfcheck"; Rscript "$S/finemap/tests/selfcheck.R" 2>&1 | tail -18
echo "== Python vs R"; bash "$S/tests/check_finemap_vs_R.sh" 2>&1 | tail -8
echo "== Python selfcheck"; python3 "$S/finemap/tests/selfcheck.py" 2>&1 | tail -16
echo "== coloc.abf vs R"; bash "$S/tests/check_coloc_vs_R.sh" 2>&1 | tail -2
echo "== timings"; Rscript "$S/finemap/bench/export_loci.R" --loci $F/work/loci/std_all --out "$O/loci" 2>&1 | tail -2
python3 "$S/finemap/bench/bench_python.py" "$O/loci" --threads 1 --out "$O/python.t1.tsv"
OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 python3 "$S/finemap/bench/bench_python.py" "$O/loci" --threads 8 --out "$O/python.t8.tsv"
# the exported matrices (several GB) are left in $O/loci: remove them by hand when done
