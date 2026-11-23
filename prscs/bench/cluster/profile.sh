#!/bin/bash
#SBATCH -p short -t 0:40:00 -n 1 -c 16 --mem=8G -J pcs_prof
# Component benchmarks and checks whose output is kept under results/.
source "$ROOT/env.sh"
R="$ROOT/results"
mkdir -p "$R"
python "$SRC/tests/selfcheck.py" > "$R/selfcheck_cluster.txt" 2>&1
python "$SRC/bench/blas_alignment.py" > "$R/blas_alignment.txt" 2>&1
python "$SRC/bench/chol_bench.py" > "$R/chol_bench.txt" 2>&1
python "$SRC/bench/profile_ref.py" "$REFPY" "$REFDIR" "$ROOT/sims/target" "$ROOT/sims/t1.txt" 100000 22 20 2>&1 | grep -v "^\.\.\." > "$R/profile_ref_chr22.txt"
python "$SRC/bench/profile_fast.py" "$REFDIR" "$ROOT/sims/target" "$ROOT/sims/t1.txt" 100000 22 50 1 fast > "$R/profile_fast_chr22.txt" 2>&1
python "$SRC/bench/profile_fast.py" "$REFDIR" "$ROOT/sims/target" "$ROOT/sims/t1.txt" 100000 22 50 1 exact > "$R/profile_fast_chr22_exact.txt" 2>&1
# processed LD blocks against parse_genet.parse_ldblk, both panels
{
    echo "# panel built with sim/build_ldref.py, prostate cancer, chromosome 22"
    python "$SRC/bench/compare_ld.py" "$REFPY" "$REFDIR" "$ROOT/sims/target" "$ROOT/sims/prca.txt" 140254 22 8
    echo "# panel built with sim/build_ldref.py, trait t5 (OR/P layout, 3% of SNPs missing), chromosome 16"
    python "$SRC/bench/compare_ld.py" "$REFPY" "$REFDIR" "$ROOT/sims/target" "$ROOT/sims/t5.txt" 200000 16 8
    echo "# official ldblk_1kg_eur, prostate cancer, chromosome 21"
    python "$SRC/bench/compare_ld.py" "$REFPY" "$OFFICIAL" "$ROOT/sims/target" "$ROOT/sims/prca.txt" 140254 21 8
    echo "# official ldblk_1kg_eur, trait t4, chromosome 22"
    python "$SRC/bench/compare_ld.py" "$REFPY" "$OFFICIAL" "$ROOT/sims/target" "$ROOT/sims/t4.txt" 500000 22 8
} > "$R/compare_ld.txt" 2>&1
