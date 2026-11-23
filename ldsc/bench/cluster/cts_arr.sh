#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
exec $FALCONER_WORK/jobs/cts_l2.sh fast $SLURM_ARRAY_TASK_ID 20 8
