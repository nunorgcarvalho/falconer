#' Read a region of a PLINK bed/bim/fam fileset
#'
#' @param bfile path without extension
#' @param chr,from,to region (base pairs); or \code{snps}: SNP ids / row indices of the .bim
#' @param impute replace missing calls by the SNP mean
#' @return list(X = n x p matrix of A1 dosages, bim, fam)
read_plink_region <- function(bfile, chr = NULL, from = NULL, to = NULL, snps = NULL, impute = TRUE) {
  bim <- utils::read.table(paste0(bfile, ".bim"), header = FALSE, stringsAsFactors = FALSE,
                           col.names = c("chr", "snp", "cm", "bp", "a1", "a2"), comment.char = "")
  fam <- utils::read.table(paste0(bfile, ".fam"), header = FALSE, stringsAsFactors = FALSE, comment.char = "")
  idx <- if (!is.null(snps)) {
    if (is.character(snps)) match(snps, bim$snp) else as.integer(snps)
  } else which((is.null(chr) | bim$chr == chr) & bim$bp >= from & bim$bp <= to)
  if (anyNA(idx)) stop("some SNPs were not found in the .bim file")
  X <- .Call(fm_read_bed, path.expand(paste0(bfile, ".bed")), nrow(fam), as.integer(idx))
  if (impute && anyNA(X)) {
    mu <- colMeans(X, na.rm = TRUE)
    w <- which(is.na(X), arr.ind = TRUE)
    X[w] <- mu[w[, 2]]
  }
  colnames(X) <- bim$snp[idx]
  rownames(X) <- fam[[2]]
  list(X = X, bim = bim[idx, ], fam = fam)
}

#' LD (correlation) matrix of a genotype matrix
#'
#' Same values as \code{stats::cor(X)} up to rounding, computed with one BLAS
#' cross-product (\code{cor} is a single-threaded scalar loop, typically 10-50x slower).
#' Constant columns get zero correlation with everything (and 1 on the diagonal).
ld_matrix <- function(X) {
  n <- nrow(X)
  cm <- colMeans(X)
  css <- colSums(X^2) - n * cm^2
  s <- 1 / sqrt(css)
  s[!(css > 0)] <- 0
  Xs <- (X - rep(cm, each = n)) * rep(s, each = n)
  R <- crossprod(Xs)
  diag(R) <- 1
  dimnames(R) <- list(colnames(X), colnames(X))
  R
}
