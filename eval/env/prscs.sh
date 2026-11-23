# Site configuration for the PRS-CS task (11).  Sourced after env/cluster.sh.
# Published tool: PRScs.py (getian107/PRScs @ fbc9ec0; source copied to $EVAL/tools/PRScs), run with
# Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, h5py 3.16.0 (module Python + a venv that adds h5py).
# fastprscs needs the same interpreter (numpy, scipy, h5py) and a C compiler.
use_prscs_py() { module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1; source $FM/prscs/env/bin/activate; export PYTHONWARNINGS=ignore; }
export PRSCS_PY=$EVAL/tools/PRScs/PRScs.py
export PRSCS_REF=$DATA/prscs/ldblk_1kg_eur            # official 1000G EUR panel, chromosomes 21 and 22 only
# staging only (setup/stage_prscs.sh):
export PRSCS_REF_FULL=$FM/prscs/ref_official/ldblk_1kg_eur
export PRSCS_SIM_GENO=$FALCONER_REF/TWAS/LDREF/1000G.EUR.      # 489 Europeans, HapMap3 SNPs (FUSION LDREF)
