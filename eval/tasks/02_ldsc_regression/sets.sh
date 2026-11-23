# Sets of task 02, shared by reference.sh and ours.sh (a submission's run.sh may source it).
# usage: source sets.sh SET
D=$DATA/ldsc
SS=$D/sumstats/$1                         # <trait>.sumstats.gz (SNP A1 A2 N Z)
case $1 in
  dev)  H2="$(for k in $(seq 1 16); do echo sim.$k; done) PRAD"   # univariate heritability
        PART="sim.1 PRAD";;                                   # partitioned heritability (baseline-LD)
  test) H2="$(for k in $(seq 1 16); do echo sim.$k; done)"
        PART="sim.1 sim.2";;
  multi) H2="$(for k in $(seq 1 40); do echo sim.$k; done)"         # many traits, one reference
        PART="sim.1 sim.2 sim.3"
        RGALL="$(for k in $(seq 1 10); do echo sim.$k; done)";;     # genetic correlation of all 45 pairs
  *) echo "unknown set $1"; exit 1;;
esac
# genetic correlation runs, one per line: the first trait against the others
rgruns() {
  if [ -n "$RGALL" ]; then   # all pairs: trait i against the traits after it
    set -- $RGALL
    while [ $# -gt 1 ]; do echo "$*"; shift; done
  else
    echo "sim.1 sim.2 sim.3 sim.4 sim.5 sim.6 sim.7 sim.8"
    echo "sim.9 sim.10 sim.11 sim.12 sim.13 sim.14 sim.15 sim.16"
    echo "sim.5 sim.9 sim.10 sim.11 sim.12 sim.13 sim.14 sim.15"
  fi
}
mapfile -t RGRUNS < <(rgruns)
rglist() { local o=""; for t in $1; do o="$o,$SS/$t.sumstats.gz"; done; echo ${o#,}; }
# reference files
UNI="--ref-ld-chr $D/eur_w_ld_chr/ --w-ld-chr $D/eur_w_ld_chr/"                 # one LD Score per SNP
BASE="--ref-ld-chr $D/baselineLD. --w-ld-chr $D/weights.hm3_noMHC. --overlap-annot --frqfile-chr $D/1000G.EUR.QC. --print-coefficients"   # 97 baseline-LD v2.2 annotations
