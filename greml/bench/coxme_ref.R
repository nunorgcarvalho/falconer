# Reference Cox mixed model fit with coxme (Laplace-approximated integrated partial likelihood).
# usage: Rscript coxme_ref.R GCTA_GRM_PREFIX EVENTS.tsv FIXED.tsv
suppressMessages({library(coxme); library(survival)})
a <- commandArgs(TRUE)
ids <- read.table(paste0(a[1], ".grm.id"), stringsAsFactors = FALSE)[, 2]
n <- length(ids)
v <- readBin(paste0(a[1], ".grm.bin"), numeric(), n * (n + 1) / 2, size = 4)
G <- matrix(0, n, n); G[upper.tri(G, diag = TRUE)] <- v; G <- G + t(G) - diag(diag(G))
# a GRM from centred genotypes has the constant vector in its null space; coxme insists on
# a positive definite matrix, so add a negligible ridge
G <- G + diag(1e-4, n)
dimnames(G) <- list(ids, ids)
ev <- read.delim(a[2], stringsAsFactors = FALSE); fx <- read.delim(a[3], stringsAsFactors = FALSE)
d <- merge(ev, fx, by = "IID"); d <- d[match(ids, d$IID), ]
covs <- setdiff(names(fx), "IID")
t0 <- proc.time()
fit <- coxme(as.formula(paste("Surv(stop, event) ~", paste(covs, collapse = "+"), "+ (1|IID)")),
             data = d, varlist = coxmeMlist(list(G), rescale = FALSE))
cat("coxme elapsed:", (proc.time() - t0)[3], "s\n")
tau <- unlist(VarCorr(fit))
cat("coxme tau:", tau, " h2 = tau/(tau+pi^2/6):", tau / (tau + pi^2 / 6), "\n")
print(fixef(fit))
