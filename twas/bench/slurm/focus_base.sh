#!/bin/bash
# usage: focus_base.sh TAG GWAS REF DB CHR [extra]   (":"-separated for several populations)
TAG=$1; GWAS=$2; REF=$3; DB=$4; CHR=$5; shift 5
ROOT=$FT_ROOT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/usr/bin/python3 $ROOT/jobs/timeit.py pyfocus.$TAG.chr$CHR $ROOT/work/timings.tsv -- $FT_ENVS/focus39/bin/focus finemap $GWAS $REF $DB --chr $CHR --locations 37:EUR --prior-prob gencode37 -o $ROOT/work/focus/pyfocus.$TAG.$CHR "$@"
