#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
module load R/4.5.1
F=$FALCONER_WORK/finemap
export R_LIBS_USER=$F/Rlib
Rscript -e "lib <- Sys.getenv(\"R_LIBS_USER\"); .libPaths(c(lib, .libPaths())); if (!requireNamespace(\"RcppParallel\", quietly=TRUE)) install.packages(\"https://cloud.r-project.org/src/contrib/Archive/RcppParallel/RcppParallel_5.1.9.tar.gz\", lib=lib, repos=NULL, type=\"source\"); for (p in c(\"Rfast\")) if (!requireNamespace(p, quietly=TRUE)) install.packages(p, lib=lib, repos=\"https://cloud.r-project.org\", Ncpus=8)" 2>&1 | grep -v "^g++\|^gcc\|^ccache" | tail -15
for d in susieR coloc; do R CMD INSTALL --no-docs --no-multiarch --library=$R_LIBS_USER $F/ext/$d 2>&1 | grep -v "^g++\|^gcc" | tail -3; done
Rscript -e ".libPaths(c(Sys.getenv(\"R_LIBS_USER\"), .libPaths())); for (p in c(\"susieR\",\"coloc\",\"Rfast\",\"RcppParallel\")) cat(p, as.character(packageVersion(p)), \"\n\")"
