#!/bin/bash
#SBATCH -p short -t 0:14:00 -n 1 -c 2 --mem=8G -J pcs_sim
# Simulated traits on the real panel, and the real trait converted to PRS-CS's layout.
source "$ROOT/env.sh"
python "$SRC/sim/simulate_sumstats.py" --bfile-chr "$HM3" --out-dir "$ROOT/sims"
python "$SRC/sim/ldsc_to_prscs.py" "$REAL_SUMSTATS" "$ROOT/sims/prca.txt" > "$ROOT/sims/prca.n"
