#!/usr/bin/env Rscript
# Build the dense LD (correlation) matrix that susie_rss(z, R, n) takes from the PLINK
# genotypes of each locus:  R = cor(X), as one BLAS cross-product of the standardised
# genotypes.  Written as p x p doubles to SCRATCH/<locus>.ld.bin.
# usage: ref_ld.R SETDIR GROUP SCRATCH
a <- commandArgs(TRUE)
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "fmio.R"))
loci <- group_loci(a[1], a[2])
for (l in loci$locus) {
  X <- read_bed(file.path(a[1], l, "geno"))$X
  n <- nrow(X)
  cm <- colMeans(X); s <- 1 / sqrt(colSums(X^2) - n * cm^2)
  Xs <- (X - rep(cm, each = n)) * rep(s, each = n)
  R <- crossprod(Xs); diag(R) <- 1
  writeBin(as.vector(R), file.path(a[3], paste0(l, ".ld.bin")), size = 8)
  cat(sprintf("%s: n = %d, p = %d, LD matrix %.0f MB\n", l, n, ncol(X), 8 * length(R) / 2^20))
}
