# Site configuration of the TWAS tasks (05_twas_weights, 06_twas_assoc, 07_focus).
# Source after env/cluster.sh.  Published tools:
#   FUSION (gusevlab/fusion_twas; scripts copied to $EVAL/tools/fusion_twas) under R 4.5.1 with
#     optparse, here, glmnet 5.2 ($FM/envs/Rlib); it calls PLINK 1.90b7.11, FUSION's
#     gcta_nr_robust (GCTA 1.21) and GEMMA 0.98.5 (binaries copied to $EVAL/tools/twas_bin)
#   pyfocus 0.803 (mancusolab/ma-focus) in a Python 3.9 virtualenv ($FM/envs/focus39)
export TWAS_DATA=$DATA/twas
export TWAS_NATIVE=$DATA/twas/native                 # inputs converted once to fastStatGen's formats
export LDREF=$TWAS_DATA/LDREF                         # FUSION's 1000 Genomes LD reference (EUR, n = 489)
export FUSION_DIR=$EVAL/tools/fusion_twas
export TWAS_BIN=$EVAL/tools/twas_bin
export FUSION_PLINK=$TWAS_BIN/plink
export FUSION_GCTA=$TWAS_BIN/gcta_nr_robust
export FUSION_GEMMA=$TWAS_BIN/gemma_wrap.sh
export FOCUS_PY=$FM/envs/focus39/bin/python
export FOCUS_BIN=$FM/envs/focus39/bin/focus
export FASTTWAS="python3 $SUITE/twas/fasttwas.py"          # task 05 (frozen pre-rename suite)
# Tasks 06 and 07 use the current suite, whose TWAS steps do not impute summary statistics, and
# GWAS pre-processed with `falconer impute` (setup/stage_twas_imputed.sh; data/twas/gwas holds the originals).
export FALCONER_SUITE=$EVAL/suite_next
export FALCONER_CMD="python3 $FALCONER_SUITE/bin/falconer"
export FALCONER_TWAS="$FALCONER_CMD twas"
export TWAS_GWAS=$TWAS_DATA/gwas_imputed
# R is an Apptainer wrapper on this cluster: it sees the work and reference-data directories only, so every
# binary R calls and every temporary file has to live under $EVAL.
use_R() { module load R/4.5.1 >/dev/null 2>&1; export R_LIBS_USER=$FM/envs/Rlib; }
