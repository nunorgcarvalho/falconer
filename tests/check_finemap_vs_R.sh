#!/bin/bash
# falconer.susie / falconer.coloc (Python) against the R package falconer (same C core) and,
# when installed, susieR and coloc, on one synthetic locus with variants in perfect LD:
# 15 option sets x 6 traits, and colocalisation of all pairs of traits.
# usage: tests/check_finemap_vs_R.sh [R library path with falconer (and susieR, coloc)]
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d)
python3 "$ROOT/tests/finemap_vs_R.py" gen "$TMP"
Rscript "$ROOT/tests/finemap_vs_R.R" "$TMP" "${1:-}"
python3 "$ROOT/tests/finemap_vs_R.py" compare "$TMP"
rm -rf "$TMP"
