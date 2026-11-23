# Site configuration for the GREML task (08).  Sourced after env/cluster.sh.
# Published tool: MPH v0.55.1 (https://github.com/jiang18/mph), built from source on this cluster with
# g++ -O3 + Eigen + MKL; source and the binary as benchmarked are copied to $EVAL/tools/mph.
export MPH=$EVAL/tools/mph/mph_gcc_mkl
# fastgreml calls MKL through ctypes when it finds one (MPH links MKL too: with the OpenBLAS of the
# scipy wheels spotrf is 2x and spotrs 7x slower, which would not be a like-for-like comparison).
# numpy / scipy / pandas come from the Python module (use_py312).
export FASTGREML_MKL=${FASTGREML_MKL-$FM/envs/greml312/lib/libmkl_rt.so.3}
# staging only (setup/stage_greml.sh): 1000 Genomes EUR, HapMap3 SNPs without the MHC
export GREML_SIM_PANEL=$FALCONER_REF/LDSC/WGT/1000G.EUR.QC.hm3_noMHC.
# survival sets: COXMM (source copied to $EVAL/tools/COXMM as benchmarked) runs in the
# greml312 environment (numpy, scipy, pandas, pybobyqa)
export COXMM=$EVAL/tools/COXMM/coxmm.py
export COXMM_PY=$FM/envs/greml312/bin/python
