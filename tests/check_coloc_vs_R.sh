#!/bin/bash
# falconer.coloc.abf against coloc::coloc.abf (R package coloc) on random regions.
# usage: tests/check_coloc_vs_R.sh [R library path with coloc installed]
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
RLIB=${1:-}
TMP=$(mktemp -d)
python3 - "$ROOT" "$TMP" <<'PY'
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from falconer import coloc
rng = np.random.default_rng(1)
with open(sys.argv[2] + '/cases.tsv', 'w') as f, open(sys.argv[2] + '/py.tsv', 'w') as o:
    for case in range(40):
        m = int(rng.integers(20, 800))
        n1, n2 = int(rng.integers(200, 5000)), int(rng.integers(5000, 400000))
        z1, z2 = rng.normal(size=m), rng.normal(size=m)
        j = rng.integers(0, m)
        if case % 4 >= 1:
            z1[j] += rng.uniform(4, 12)                       # signal in trait 1
        if case % 4 == 2:
            z2[j] += rng.uniform(4, 12)                       # shared causal variant
        if case % 4 == 3:
            z2[(j + m // 2) % m] += rng.uniform(4, 12)        # different variants
        b1, v1 = z1 / np.sqrt(n1), np.full(m, 1.0 / n1)
        se2 = rng.uniform(0.5, 1.5, m) / np.sqrt(n2)
        b2, v2 = z2 * se2, se2 ** 2
        for i in range(m):
            f.write('%d\t%d\t%.17g\t%.17g\t%.17g\t%.17g\n' % (case, n1, b1[i], v1[i], b2[i], v2[i]))
        _, pp = coloc.abf(b1, v1, b2, v2)
        o.write('\t'.join('%.12g' % x for x in pp) + '\n')
PY
Rscript - "$TMP" "$RLIB" <<'RS'
a <- commandArgs(TRUE)
if (length(a) > 1 && nzchar(a[2])) .libPaths(c(a[2], .libPaths()))
suppressMessages(library(coloc))
d <- read.table(file.path(a[1], "cases.tsv"), sep = "\t")
py <- as.matrix(read.table(file.path(a[1], "py.tsv"), sep = "\t"))
worst <- 0
for (k in unique(d$V1)) {
  x <- d[d$V1 == k, ]
  snp <- paste0("s", seq_len(nrow(x)))
  d1 <- list(beta = x$V3, varbeta = x$V4, type = "quant", sdY = 1, N = x$V2[1], snp = snp)
  d2 <- list(beta = x$V5, varbeta = x$V6, type = "quant", sdY = 1, snp = snp)
  r <- suppressWarnings(suppressMessages({ sink(tempfile()); o <- coloc.abf(d1, d2); sink(); o }))
  worst <- max(worst, max(abs(r$summary[2:6] - py[k + 1, ])))
}
cat(sprintf("falconer.coloc.abf vs coloc::coloc.abf (coloc %s): %d regions, max |PP difference| = %.2e\n",
            as.character(packageVersion("coloc")), length(unique(d$V1)), worst))
RS
rm -rf "$TMP"
