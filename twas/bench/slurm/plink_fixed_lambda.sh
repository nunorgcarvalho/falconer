#!/bin/bash
# plink wrapper for a deterministic FUSION baseline: passes a fixed minimum lambda to --lasso
# (plink otherwise sets it from an unseeded random draw).  LASSO_LAMBDA defaults to 0.12.
args=()
while [ $# -gt 0 ]; do
  if [ "$1" == "--lasso" ]; then args+=("--lasso" "$2" "${LASSO_LAMBDA:-0.12}"); shift 2; else args+=("$1"); shift; fi
done
exec $FT_ROOT/bin/plink "${args[@]}"
