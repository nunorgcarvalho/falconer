# Site configuration of the LD Score regression family (tasks 02-04): source after cluster.sh.
# Published tools: sources are in $EVAL/tools, interpreters are site installs.
#   ldsc  (bulik/ldsc, Python 2.7)         $LDSC_PY2 (cluster.sh): numpy, scipy, pandas, bitarray
#   MESC  (douglasyao/mesc, Python 2.7)    same interpreter + envs/py27_mesc on PYTHONPATH;
#         calls PLINK 1.9 and its bundled GCTA binary (tools/mesc/gcta_nr_robust)
#   SLDP  (yakirr/sldp + gprim + ypy, patched to Python 3: tools/sldp/sldp_py3.patch)
#         Python 3.9 with numpy, scipy, pandas, pysnptools; matplotlib is stubbed (tools/sldp/stub)
export LDSC_DATA=$DATA/ldsc MESC_DATA=$DATA/mesc SLDP_DATA=$DATA/sldp
export MESC_HOME=$EVAL/tools/mesc
mesc_py2() { PYTHONPATH=$FM/envs/py27_mesc $FM/envs/py27/bin/python -s $MESC_HOME/run_mesc.py "$@"; }
sldp_py3() { local mod=$1; shift; PYTHONPATH=$EVAL/tools/sldp/sldp_py3:$EVAL/tools/sldp/stub $FM/envs/sldp39/bin/python -m sldp.$mod "$@"; }
export -f mesc_py2 sldp_py3
export FM
# fastStatGen
export FASTLDSC="python3 $SUITE/ldsc/fastldsc.py" FASTMESC="python3 $SUITE/ldsc/fastmesc.py" FASTSLDP="python3 $SUITE/ldsc/fastsldp.py"
# native (binary) form of the reference LD Score files for fastldsc (--cache-dir), filled once by
# setup/stage_ldsc_family.sh native02; NATIVE=0 makes ours.sh of task 02 parse the text files instead
export LDSC_CACHE=$DATA/ldsc/native/cache
