#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
exec $FALCONER_WORK/jobs/sldp_base.sh refpanel.chr$SLURM_ARRAY_TASK_ID preprocessrefpanel --chroms $SLURM_ARRAY_TASK_ID
