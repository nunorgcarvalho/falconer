# Site configuration for the summary-statistics imputation task (12).  Sourced after env/cluster.sh.
# Ours: the falconer command from a frozen copy of the repository under its current name
# (suite_falconer; the older tasks still use $SUITE).
export FALCONER_SUITE=$EVAL/suite_falconer
export FALCONER="python3 $FALCONER_SUITE/bin/falconer"
# Published tool: RAISS 4.0.1 (MIT; https://gitlab.pasteur.fr/statistical-genetics/raiss, commit baa02304),
# source in $EVAL/tools/raiss_src, installed with pip into $EVAL/tools/raiss_env (Python 3.12, numpy 2.3,
# pandas 2.3, scipy 1.16, joblib 1.6).  It calls PLINK 1.9 to compute LD.
export RAISS_PY=$EVAL/tools/raiss_env/bin/python
export RAISS=$EVAL/tools/raiss_env/bin/raiss
export RAISS_REGIONS=$(ls $EVAL/tools/raiss_src/raiss-master-*/data/LD_hg37/Region_LD_Eur.csv 2>/dev/null | head -1)
