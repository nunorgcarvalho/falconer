# Sets of task 15: feature subset, traits and the chromosomes left out for the leave-one-chromosome-out check.
# Sourced by reference.sh and ours.sh after env/pops.sh (needs SET).  POPS_LOCO and POPS_TRAITS, if set, replace
# the left-out chromosomes and the traits (used by loco22_check.sh).
case $SET in
  dev)   FS=dev;  LOCO="6 16 21";;
  test)  FS=test; LOCO="1 12 22";;
  multi) FS=dev;  LOCO="";;
  *) echo "unknown set $SET"; exit 1;;
esac
D=$POPS_DATA/$SET
TRAITS=${POPS_TRAITS:-$(cat $D/traits.txt)}
LOCO=${POPS_LOCO:-$LOCO}
ANNOT=$POPS_SRC/example/data/utils/gene_annot_jun10.txt
CONTROL=$POPS_SRC/example/data/utils/features_jul17_control.txt
FEAT=$POPS_DATA/$FS/features/pops_features; NCH=$(cat $POPS_DATA/$FS/features/num_chunks.txt)
NATIVE=$POPS_NATIVE/$FS
