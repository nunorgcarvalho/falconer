: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
module load R/4.5.1 >/dev/null 2>&1
export F=$FALCONER_WORK/finemap
export R_LIBS_USER=$F/Rlib
export R_LIBS=$F/Rlib
