# Site configuration of the MAGMA task (14).  Sourced after env/cluster.sh.
# Ours: falconer magma from the copy of the repository under $EVAL/suite_next.
export SUITE=$EVAL/suite_next
export FALCONER_MAGMA="python3 $SUITE/magma/magma.py"
# Published tool: MAGMA v1.10 (de Leeuw et al. 2015), the statically linked Linux binary from
# https://cncr.nl/research/magma/ (also there: the source archive, unpacked in tools/magma/src, and
# the gene locations of build 37, NCBI37.3.gene.loc).  setup/stage_magma.sh downloads all three.
export MAGMA=$EVAL/tools/magma/bin/magma
export MAGMA_GENELOC=$EVAL/tools/magma/loc/NCBI37.3.gene.loc
export MAGMA_DATA=$DATA/magma
# per set: reference panel (one PLINK file set, as MAGMA needs) and the annotation window in kb (before,after)
magma_set() {
  case $1 in
    dev)   PANEL=$MAGMA_DATA/hm3/g1000_eur_hm3;        WINDOW=35,10;;
    test)  PANEL=$MAGMA_DATA/dense/g1000_eur_c20_22;   WINDOW=10,10;;
    multi) PANEL=$MAGMA_DATA/hm3/g1000_eur_hm3_c19_22; WINDOW=35,10;;
    *) echo "unknown set $1" >&2; return 1;;
  esac
}
