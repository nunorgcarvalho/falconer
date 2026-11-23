#!/usr/bin/env Rscript
# Simulate realistic fine-mapping / colocalization inputs from a real reference panel.
#
# For each locus (a window of consecutive common SNPs of a PLINK fileset):
#   X      n x p genotype matrix of the panel (missing calls mean-imputed)
#   R      in-sample LD (correlation) matrix of X            } recomputed on load by
#   R_ref  LD from a random half of the panel (an "external  } bench/locus_ld.R
#          reference" with the usual finite-sample mismatch) }
#   for T traits: causal variants (0-5 per trait, some shared between traits so that
#   colocalization has both shared and distinct signals), GWAS z-scores for a sample of
#   size N with LD exactly R:
#        z = sqrt(N) R b + Xs' e / sqrt(n),   e ~ N(0, I_n),  Xs = standardised X
#   (so Cov(z) = R), with per-variant non-centrality N * pve drawn log-uniformly in
#   --ncp (default 25-400, i.e. |z| from 5 to 20 at a causal variant in isolation);
#   and an "eQTL-like" individual-level phenotype y = X b + e for the n panel individuals
#   with cis-heritability drawn uniformly in --h2 (default 0.05-0.5).
#
# Nothing in the fitting code depends on these choices; they only define test inputs.
#
# usage: simulate_loci.R --bfile PREFIX --out DIR --n-loci 20 --p 1000,5000 --traits 8 --seed 1
#        [--n-synth N]   replace the panel by N mosaic individuals with the same local LD
suppressMessages(library(falconer))
args <- commandArgs(TRUE)
opt <- list(bfile = NULL, out = NULL, `n-loci` = "10", p = "1000,2000,5000", traits = "8",
            seed = "1", ncp = "25,400", h2 = "0.05,0.5", N = "50000,500000", maf = "0.01",
            `max-causal` = "5", `p-shared` = "0.5", `n-synth` = "0", `seg-len` = "300")
i <- 1
while (i <= length(args)) { opt[[sub("^--", "", args[i])]] <- args[i + 1]; i <- i + 2 }
num <- function(s) as.numeric(strsplit(s, ",")[[1]])
set.seed(as.integer(opt$seed))
dir.create(opt$out, showWarnings = FALSE, recursive = TRUE)
bim <- read.table(paste0(opt$bfile, ".bim"), col.names = c("chr", "snp", "cm", "bp", "a1", "a2"),
                  stringsAsFactors = FALSE)
frq <- if (file.exists(paste0(opt$bfile, ".frq"))) read.table(paste0(opt$bfile, ".frq"), header = TRUE) else NULL
common <- if (!is.null(frq)) which(frq$MAF >= as.numeric(opt$maf)) else seq_len(nrow(bim))
ps <- num(opt$p)
nl <- as.integer(opt$`n-loci`)
T <- as.integer(opt$traits)
ncp <- num(opt$ncp); h2r <- num(opt$h2); Nr <- num(opt$N)
for (k in seq_len(nl)) {
  p <- ps[(k - 1) %% length(ps) + 1]
  s <- sample(length(common) - p, 1)
  idx <- common[s:(s + p - 1)]
  d <- read_plink_region(opt$bfile, snps = idx)
  X <- d$X
  if (as.integer(opt$`n-synth`) > 0) {
    # A larger panel with the same local LD: each synthetic individual is a mosaic of
    # genotype segments copied from random panel individuals (segment length geometric,
    # mean --seg-len SNPs).  Used to test scaling in the number of samples.
    ns <- as.integer(opt$`n-synth`); p0 <- ncol(X); Xn <- matrix(0, ns, p0)
    for (i in seq_len(ns)) {
      pos <- 1L
      while (pos <= p0) {
        len <- 1L + rgeom(1, 1 / as.numeric(opt$`seg-len`))
        end <- min(p0, pos + len - 1L)
        Xn[i, pos:end] <- X[sample.int(nrow(X), 1), pos:end]
        pos <- end + 1L
      }
    }
    dimnames(Xn) <- list(paste0("synth", seq_len(ns)), colnames(X))
    X <- Xn
  }
  keep <- apply(X, 2, sd) > 0
  X <- X[, keep]; idx <- idx[keep]; p <- ncol(X); n <- nrow(X)
  Xs <- scale(X) * sqrt(n / (n - 1))            # unit variance (1/n)
  R <- crossprod(Xs) / n
  half <- sort(sample(n, n %/% 2))             # individuals of the "external reference" panel
  # causal configurations: a pool of candidate causal variants; each trait picks 0..max
  maxc <- as.integer(opt$`max-causal`)
  pool <- sort(sample(p, maxc))
  Z <- matrix(0, p, T); Y <- matrix(0, n, T); N <- numeric(T); truth <- vector("list", T)
  for (t in seq_len(T)) {
    K <- sample(0:maxc, 1, prob = c(0.1, 0.35, 0.25, 0.15, 0.1, 0.05)[seq_len(maxc + 1)])
    causal <- integer(0)
    if (K > 0) {
      shared <- pool[runif(maxc) < as.numeric(opt$`p-shared`)]
      causal <- head(unique(c(sample(shared, min(length(shared), K)), sample(p, K))), K)
    }
    N[t] <- round(exp(runif(1, log(Nr[1]), log(Nr[2]))))
    b <- numeric(p)
    if (K > 0) b[causal] <- sqrt(exp(runif(K, log(ncp[1]), log(ncp[2]))) / N[t]) * sample(c(-1, 1), K, TRUE)
    Z[, t] <- drop(R %*% (sqrt(N[t]) * b)) + drop(crossprod(Xs, rnorm(n))) / sqrt(n)
    # eQTL-like phenotype on the panel individuals
    h2 <- if (K > 0) runif(1, h2r[1], h2r[2]) else 0
    be <- numeric(p)
    if (K > 0) be[causal] <- rnorm(K)
    g <- drop(Xs %*% be)
    if (K > 0) g <- g * sqrt(h2 / mean(g^2))
    Y[, t] <- g + rnorm(n, sd = sqrt(1 - h2))
    truth[[t]] <- list(causal = causal, N = N[t], h2 = h2)
  }
  colnames(Z) <- colnames(Y) <- paste0("trait", seq_len(T))
  rownames(Z) <- colnames(X)
  # R and R_ref are not stored (p x p each): locus_ld() recomputes them from X and `half`
  saveRDS(list(X = X, half = half, Z = Z, Y = Y, N = N, truth = truth,
               bim = d$bim[keep, ], chr = d$bim$chr[1]),
          file.path(opt$out, sprintf("locus%03d.rds", k)), compress = FALSE)
  cat(sprintf("locus %d: chr%s %d-%d  p=%d  n=%d  causal per trait: %s\n", k, d$bim$chr[1],
              min(d$bim$bp), max(d$bim$bp), p, n,
              paste(sapply(truth, function(x) length(x$causal)), collapse = " ")))
}
