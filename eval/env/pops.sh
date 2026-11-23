# Site configuration for the PoPS task (15).  Sourced after env/cluster.sh.
# Ours: the falconer suite from the copy of the repository under $EVAL/suite_next.
export SUITE=${POPS_SUITE:-$EVAL/suite_next}          # POPS_SUITE: another copy of the repository (trials)
export FPOPS="python3 $SUITE/pops/pops.py"
export POPS_DATA=$DATA/pops
export POPS_NATIVE=$DATA/pops/native
# Published tool: PoPS v0.2 (https://github.com/FinucaneLab/pops, commit 76eb86c of 2025-07-21), source in
# $EVAL/tools/pops/pops_src.  Its requirements.txt pins 2021 versions (numpy 1.19, scikit-learn 0.24) that have
# no wheels for the cluster's Python 3.12; it is run with the versions recorded in $EVAL/tools/pops/env.versions.txt
# (a virtual environment on top of the Python 3.12 module: numpy / scipy / pandas of the module + scikit-learn).
export POPS_SRC=$EVAL/tools/pops/pops_src
export POPS_PY=$EVAL/tools/pops/env/bin/python
# MAGMA v1.10 (static Linux binary from https://cncr.nl/research/magma/), used only to stage gene-level results
export MAGMA=$EVAL/tools/pops/magma/magma
# PLINK 1.9 ($PLINK19) and the reference-data directory ($FALCONER_REF) come from env/cluster.sh / env/site.sh
