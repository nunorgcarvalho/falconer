#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# original SLDP: preprocesspheno + sldp for simulated trait $SLURM_ARRAY_TASK_ID
t=$SLURM_ARRAY_TASK_ID; R=$FALCONER_WORK; W=$R/work/sldp/orig
$R/jobs/sldp_base.sh pheno.sim$t preprocesspheno --sumstats-stem $W/pheno/sim.$t
$R/jobs/sldp_base.sh sldp.sim$t sldp --pss-chr $W/pheno/sim.$t.KG3.95/ --sannot-chr $W/annot/sim.annot. --outfile-stem $W/res.sim$t --seed 0
