#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# Freeze sources AND an installed copy of falconer under a new tag, so that later syncs /
# rebuilds never touch what a running job is using.  Prints the tag.
# The R package compiles the suite's shared core (../../falconer), so the snapshot holds
# falconer/ and finemap/ side by side; SUITE = a synced checkout of the repository.
source $FALCONER_WORK/finemap/jobs/env.sh
SUITE=${SUITE:-$FALCONER_WORK/suite3}
TAG=$(date +%m%d_%H%M%S)
D=$F/snap/$TAG
mkdir -p $D/lib $D/suite && cp -r $SUITE/falconer $SUITE/finemap $D/suite/ && ln -s suite/finemap $D/run
(cd $D && R CMD INSTALL --no-docs --no-multiarch --library=$D/lib suite/finemap/rpkg > build.log 2>&1) || { echo "BUILD FAILED: $D/build.log" >&2; tail -5 $D/build.log >&2; exit 1; }
echo $TAG > $F/current_tag
echo $TAG
