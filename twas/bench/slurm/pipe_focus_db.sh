#!/bin/bash
ROOT=$FT_ROOT; P=$ROOT/work/pipe
cd $ROOT; mkdir -p $P/focus; rm -f $P/focus/eur.db $P/focus/afr.db
PY=$FT_ENVS/focus39/bin/python
$PY src/bench/make_focus_db.py $P/wfast_eur.npz "" $P/focus/eur.db --name sim_eur --tissue sim --assay rnaseq
$PY src/bench/make_focus_db.py $P/wfast_afr.npz "" $P/focus/afr.db --name sim_afr --tissue sim --assay rnaseq
ls -la $P/focus/*.db
