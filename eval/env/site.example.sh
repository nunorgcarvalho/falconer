# Site paths of the evaluation and benchmark scripts.  Copy to env/site.sh (not tracked) and edit.
export FALCONER_WORK=/path/to/work            # the directory that holds eval/, envs/, ext/ ...
export FALCONER_REF=/path/to/reference        # public reference data, with sub-directories 1000G/, LDSC/, REF/, TWAS/
export FALCONER_SCRATCH=/path/to/scratch      # large temporary benchmark data (only the per-tool bench/ scripts use it)
export PLINK19=plink                          # PLINK 1.9 binary
# export EVAL=/path/to/work/eval              # only if the evaluation directory must be addressed through a particular
#                                             # path (e.g. a symbolic link that containers see); default: located by the scripts
