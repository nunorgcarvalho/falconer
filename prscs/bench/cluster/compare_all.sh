#!/bin/bash
# Compare every fastprscs output with the reference output of the same run (bench/compare.py).
# usage: ROOT=... SRC=... bench/cluster/compare_all.sh > results/compare.txt
source "$ROOT/env.sh"
O="$ROOT/out"
cmp() { python "$SRC/bench/compare.py" "$@" --quiet; }
echo "# fastprscs (default mode) against PRScs.py, same --seed"
for T in 1 8; do
    for tr in t1 prca; do cmp "genome.$tr.fast-t$T.vs.ref" "$O/genome/ref.t1" "$O/genome/fast.t$T" --prefix "${tr}_"; done
    for tr in t2 t3 t4 t5 t6; do cmp "chr22.$tr.fast-t$T.vs.ref" "$O/genome/ref.t1" "$O/genome/fast.t$T" --prefix "${tr}_"; done
    # (fixed phi was run for all six traits at 8 threads and for trait t1 at 1 thread)
    for tag in phi1e-2 phi1e-4; do cmp "$tag.fast-t$T.vs.ref" "$O/$tag/fast.t$T" "$O/$tag/ref.t1"; done
    for tag in ab pst; do cmp "$tag.fast-t$T.vs.ref" "$O/$tag/ref.t1" "$O/$tag/fast.t$T"; done
done
for T in 2 4 16; do cmp "threads.fast-t$T.vs.fast-t1" "$O/genome/fast.t$T" "$O/genome/fast.t1" --prefix t1_; done
for S in 2 3; do cmp "seed$S.fast-t8.vs.ref" "$O/seed$S/ref.t1" "$O/seed$S/fast.t8"; done
echo "# many chains in one run against the separate reference runs"
for T in 8 16; do
    cmp "multi-t$T.phi-auto.vs.ref" "$O/multi/fast.t$T" "$O/genome/ref.t1" --contains phiauto
    cmp "multi-t$T.phi-1e-2.vs.ref" "$O/multi/fast.t$T" "$O/phi1e-2/ref.t1" --contains phi1e-02
    cmp "multi-t$T.phi-1e-4.vs.ref" "$O/multi/fast.t$T" "$O/phi1e-4/ref.t1" --contains phi1e-04
    cmp "wholegenome-t$T.t1.vs.ref" "$O/genome/ref.t1" "$O/wg/fast.t$T" --prefix t1_
done
cmp "wholegenome-t8.prca.vs.ref" "$O/genome/ref.t1" "$O/wg/fast.t8" --prefix prca_
echo "# the official PRS-CS panel"
for T in 1 8; do
    cmp "official.prca.fast-t$T.vs.ref" "$O/off/ref.t1" "$O/off/fast.t$T" --prefix prca_
    cmp "official.t1.fast-t$T.vs.ref" "$O/off/ref.t1" "$O/off/fast.t$T" --prefix t1_
    python "$SRC/bench/compare.py" "official.linalg-fast.prca.t$T.vs.ref" "$O/off/ref.t1" "$O/offfla/fast.t$T" --prefix prca_ --quiet
done
for T in 8 16; do cmp "official.wholegenome-t$T.prca.vs.ref" "$O/off/ref.t1" "$O/offwg/fast.t$T" --prefix prca_; done
cmp "official.ref.blas8.vs.ref.blas1" "$O/off/ref.t8" "$O/off/ref.t1"
echo "# the reference against itself"
cmp "ref.blas4.vs.ref.blas1" "$O/genome/ref.t4" "$O/genome/ref.t1"
cmp "ref.blas8.vs.ref.blas1" "$O/genome/ref.t8" "$O/genome/ref.t1"
python "$SRC/bench/compare.py" "ref.seed2.vs.ref.seed1" "$O/seed2/ref.t1" "$O/genome/ref.t1" --prefix t1_pst_eff_a1_b0.5_phiauto_chr22
python "$SRC/bench/compare.py" "ref.seed3.vs.ref.seed1" "$O/seed3/ref.t1" "$O/genome/ref.t1" --prefix t1_pst_eff_a1_b0.5_phiauto_chr22
python "$SRC/bench/compare.py" "ref.seed3.vs.ref.seed2" "$O/seed3/ref.t1" "$O/seed2/ref.t1"
echo "# the default mode (--linalg=fast) against the reference, same --seed"
for T in 1 8; do
    for tr in t1 prca; do python "$SRC/bench/compare.py" "linalg-fast.$tr.t$T.vs.ref" "$O/genome/ref.t1" "$O/fla/fast.t$T" --prefix "${tr}_"; done
done
for T in 1 8; do
    for tr in t2 t3 t4 t5 t6; do python "$SRC/bench/compare.py" "linalg-fast.$tr.t$T.vs.ref" "$O/genome/ref.t1" "$O/fla/fast.t$T" --prefix "${tr}_"; done
    for tag in phi1e-2 phi1e-4 ab pst; do
        python "$SRC/bench/compare.py" "linalg-fast.$tag.t$T.vs.ref" "$O/${tag}fla/fast.t$T" "$O/$tag/ref.t1" --quiet
    done
    python "$SRC/bench/compare.py" "official.linalg-fast.t1.t$T.vs.ref" "$O/off/ref.t1" "$O/offfla/fast.t$T" --prefix t1_ --quiet
done
python "$SRC/bench/compare.py" "linalg-fast.wholegenome-t16.t1.vs.ref" "$O/genome/ref.t1" "$O/wgfla/fast.t16" --prefix t1_ --quiet
python "$SRC/bench/compare.py" "linalg-fast.wholegenome-t8.prca.vs.ref" "$O/genome/ref.t1" "$O/wgfla/fast.t8" --prefix prca_ --quiet
for T in 8 16; do
    python "$SRC/bench/compare.py" "official.linalg-fast.wholegenome-t$T.prca.vs.ref" "$O/off/ref.t1" "$O/offwgfla/fast.t$T" --prefix prca_ --quiet
done
python "$SRC/bench/compare.py" "linalg-fast.t1.t8.vs.t1" "$O/fla/fast.t1" "$O/fla/fast.t8" --prefix t1_ --quiet
python "$SRC/bench/compare.py" "linalg-fast.wholegenome-t8.t1.vs.ref" "$O/genome/ref.t1" "$O/wgfla/fast.t8" --prefix t1_ --quiet
for T in 8 16; do
    python "$SRC/bench/compare.py" "linalg-fast.multi-t$T.phi-auto.vs.ref" "$O/multifla/fast.t$T" "$O/genome/ref.t1" --contains phiauto --quiet
    python "$SRC/bench/compare.py" "linalg-fast.multi-t$T.phi-1e-2.vs.ref" "$O/multifla/fast.t$T" "$O/phi1e-2/ref.t1" --contains phi1e-02 --quiet
    python "$SRC/bench/compare.py" "linalg-fast.multi-t$T.phi-1e-4.vs.ref" "$O/multifla/fast.t$T" "$O/phi1e-4/ref.t1" --contains phi1e-04 --quiet
done
echo "# the thread-scaling batch (chromosomes 1 and 22 of trait t1)"
for T in 1 2 4 8 16; do
    cmp "scal.fast-t$T.vs.ref" "$O/scal/ref.t1" "$O/scal/fast.t$T"
    python "$SRC/bench/compare.py" "linalg-fast.scal.t$T.vs.ref" "$O/scal/ref.t1" "$O/scalfla/fast.t$T" --quiet
done
cmp "scal.ref.blas8.vs.ref.blas1" "$O/scal/ref.t8" "$O/scal/ref.t1"
