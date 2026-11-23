#!/bin/bash
: "${FALCONER_WORK:?set FALCONER_WORK (work directory), and FALCONER_REF (reference data) / FALCONER_SCRATCH where the script uses them}"
# 60 random gene sets (50-2000 genes) from the simulated genes
module load Python/3.12.12-gfbf-2024a-Bundle >/dev/null 2>&1
python3 - <<PY
import numpy as np, pandas as pd
g = pd.read_csv("$FALCONER_WORK/work/mesc/full.truth_genes.tsv", sep="\t")["Gene"].values
rng = np.random.default_rng(3)
with open("$FALCONER_WORK/work/mesc/full.gsets.txt", "w") as f:
    for k in range(60):
        n = int(np.exp(rng.uniform(np.log(50), np.log(2000))))
        f.write("GS%d " % (k + 1) + " ".join(rng.choice(g, n, replace=False)) + "\n")
PY
