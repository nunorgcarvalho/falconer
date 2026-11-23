#!/bin/bash
# GEMMA 0.98.5 built in ext/GEMMA, with its runtime libraries; single-threaded BLAS.
#  * GEMMA_SEED, if set, is passed as -seed (GEMMA otherwise seeds its MCMC from the clock);
#  * "-o DIR/NAME" is turned into "-outdir DIR -o NAME": GEMMA writes to ./output/ whereas
#    FUSION expects the files next to its temporary prefix.
ROOT=$FT_ROOT
export LD_LIBRARY_PATH=$ROOT/bin/gemma_libs:$LD_LIBRARY_PATH OPENBLAS_NUM_THREADS=1
args=(); out=""
while [ $# -gt 0 ]; do if [ "$1" == "-o" ]; then out=$2; shift 2; else args+=("$1"); shift; fi; done
if [ -n "$out" ]; then case "$out" in */*) args+=("-outdir" "$(dirname "$out")" "-o" "$(basename "$out")");; *) args+=("-o" "$out");; esac; fi
case " ${args[*]} " in *" -bslmm "*) [ -n "$GEMMA_SEED" ] && args+=("-seed" "$GEMMA_SEED");; esac
exec $ROOT/ext/GEMMA/bin/gemma "${args[@]}"
