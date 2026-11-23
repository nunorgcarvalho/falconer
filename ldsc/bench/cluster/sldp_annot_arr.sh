#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
c=$SLURM_ARRAY_TASK_ID; R=$FALCONER_WORK
exec $R/jobs/sldp_base.sh annot.chr$c preprocessannot --sannot-chr $R/work/sldp/orig/annot/sim.annot. --chroms $c
