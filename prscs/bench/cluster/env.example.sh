# Sourced by every job script (copy to $ROOT/env.sh and edit).  ROOT = work directory on
# the cluster, SRC = frozen snapshot of this repository, REFPY = the reference PRS-CS
# checkout, HM3 = PLINK prefix of the HapMap3 reference genotypes (chromosome appended).
module load Python/3.12.12-gfbf-2024a-Bundle
source "$ROOT/env/bin/activate"
export REFPY="$ROOT/PRScs"
export HM3=/path/to/LDREF/1000G.EUR.
export REFDIR="$ROOT/ref/ldblk_1kg_eur"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONWARNINGS=ignore
