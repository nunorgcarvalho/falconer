# Readers shared by the reference scripts (base R + data.table only).
suppressMessages(library(data.table))
# PLINK .bed -> n x p matrix of A1 dosages (00 -> 2, 10 -> 1, 11 -> 0, 01 -> missing = column mean)
read_bed <- function(prefix) {
  bim <- fread(paste0(prefix, ".bim"), header = FALSE, col.names = c("chr", "snp", "cm", "bp", "a1", "a2"))
  n <- nrow(fread(paste0(prefix, ".fam"), header = FALSE)); p <- nrow(bim); bps <- (n + 3) %/% 4
  con <- file(paste0(prefix, ".bed"), "rb"); magic <- readBin(con, "raw", 3)
  stopifnot(identical(magic, as.raw(c(0x6c, 0x1b, 0x01))))
  b <- matrix(as.integer(readBin(con, "raw", bps * p)), bps, p); close(con)
  lut <- c(2, NA, 1, 0)
  X <- matrix(0, 4 * bps, p)
  for (k in 0:3) X[seq(k + 1, 4 * bps, by = 4), ] <- lut[(b %/% 4L^k) %% 4L + 1L]
  X <- X[seq_len(n), , drop = FALSE]
  if (anyNA(X)) for (j in which(colSums(is.na(X)) > 0)) X[is.na(X[, j]), j] <- mean(X[, j], na.rm = TRUE)
  colnames(X) <- bim$snp
  list(X = X, bim = bim)
}
read_z <- function(dir) as.data.table(read.delim(gzfile(file.path(dir, "zscores.tsv.gz")), check.names = FALSE, stringsAsFactors = FALSE))
group_loci <- function(setdir, g) { l <- as.data.frame(fread(file.path(setdir, "loci.tsv"))); l[l[["group"]] == g, , drop = FALSE] }
read_ld <- function(file, snp) {                 # dense p x p doubles written by ref_ld.R
  p <- length(snp)
  R <- matrix(readBin(file, "double", p * p), p, p, dimnames = list(snp, snp))
  stopifnot(length(R) == p * p)
  R
}
