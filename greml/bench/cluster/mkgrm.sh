#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: mkgrm.sh TAG COMPONENT  (or array: components listed in $W/components.txt, line = SLURM_ARRAY_TASK_ID)
TAG=$1; COMP=$2
ROOT=$FALCONER_WORK; W=$FALCONER_SCRATCH/greml/$TAG
[ -n "$SLURM_ARRAY_TASK_ID" ] && COMP=$(sed -n "${SLURM_ARRAY_TASK_ID}p" $W/components.txt)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p $W/grm
/usr/bin/python3 $ROOT/ldsc/bench/timeit.py mph.make_grm.$TAG.$COMP $ROOT/greml_timings.tsv -- $ROOT/greml_ext/mph/mph_gcc_mkl --make_grm --binary_genotype_file $W/$TAG --min_maf 0 --min_hwe_pval 0 --snp_info_file $W/$TAG.snp_info.csv --snp_weight_name $COMP --num_threads $SLURM_CPUS_PER_TASK --output_file $W/grm/$COMP
