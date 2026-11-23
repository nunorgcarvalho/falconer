#!/bin/bash
ROOT=$FT_ROOT
cd $ROOT
jobs/py.sh python3 src/sim/simulate_expression.py --bfile-chr $LDREF/1000G.EUR. --glist $FUSION_DIR/glist-hg19 --chroms 20-21 --n-genes 150 --keep-n 120 --seed 12 --out work/wsim/small
jobs/gcta_logs.sh $ROOT/work/wsim/small $ROOT/work/wfusion/gcta_small
jobs/py.sh python3 src/bench/test_reml.py work/wfusion/gcta_small work/wsim/small > work/wfusion/gcta_small.test.txt 2>&1
