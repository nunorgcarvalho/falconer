#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# usage: cts_l2.sh TOOL(fast|cbiit) CHR K THREADS : LD Scores for K cell-type annotations
TOOL=$1; CHR=$2; K=$3; THR=$4
ROOT=$FALCONER_WORK
export OPENBLAS_NUM_THREADS=$THR OMP_NUM_THREADS=$THR
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
A=$ROOT/work/cts/annot/ct
[ -f ${A}1.$CHR.annot.gz ] || python3 $ROOT/ldsc/bench/make_cts_annots.py $FALCONER_REF/LDSC/REF/1000G.EUR.QC.$CHR.bim $A $K 1
COMMON="--l2 --bfile $FALCONER_REF/LDSC/REF/1000G.EUR.QC.$CHR --ld-wind-cm 1 --print-snps $FALCONER_REF/LDSC/WGT/baseline.snp"
if [ "$TOOL" = "fast" ]; then
  ANN=$(for k in $(seq 1 $K); do printf "%s%d.%s.annot.gz," $A $k $CHR; done | sed "s/,$//")
  OUT=$(for k in $(seq 1 $K); do printf "%s/work/cts/fast/ct%d.%s," $ROOT $k $CHR; done | sed "s/,$//")
  /usr/bin/python3 $ROOT/ldsc/bench/timeit.py fast.ctsl2.K$K.chr$CHR.t$THR $ROOT/work/timings.tsv -- python3 $ROOT/ldsc_run/fastldsc.py $COMMON --annot $ANN --out $OUT --n-threads $THR --timing --quiet
else
  for k in $(seq 1 $K); do
    /usr/bin/python3 $ROOT/ldsc/bench/timeit.py cbiit.ctsl2.one.chr$CHR.t$THR $ROOT/work/timings.tsv -- $ROOT/envs/cbiit39/bin/python $ROOT/ext/ldsc_cbiit/ldsc.py $COMMON --annot ${A}$k.$CHR.annot.gz --out $ROOT/work/cts/cbiit/ct$k.$CHR > /dev/null
  done
fi
