# Reference fit with GMMAT::glmmkin (PQL + AI-REML) for comparison with fastgreml --binary.
# usage: Rscript gmmat_ref.R GRM_LIST PHEN.csv TRAIT COVAR.csv LINK OUT.csv
suppressMessages(library(GMMAT))
a <- commandArgs(TRUE)
lst <- read.table(a[1], stringsAsFactors = FALSE)[, 1]
readgrm <- function(p) {
  ids <- readLines(paste0(p, ".grm.iid"))
  con <- file(paste0(p, ".grm.bin"), "rb")
  n <- readBin(con, integer(), 1, size = 4); w <- readBin(con, numeric(), 1, size = 4)
  v <- readBin(con, numeric(), n * (n + 1) / 2, size = 4); close(con)
  G <- matrix(0, n, n); G[lower.tri(G, diag = TRUE)] <- v
  G <- G + t(G) - diag(diag(G)); dimnames(G) <- list(ids, ids); G / w
}
ph <- read.csv(a[2], stringsAsFactors = FALSE); cv <- read.csv(a[4], stringsAsFactors = FALSE)
d <- merge(ph[, c(names(ph)[1], a[3])], cv, by.x = names(ph)[1], by.y = names(cv)[1])
d <- d[complete.cases(d), ]; names(d)[1:2] <- c("id", "y")
K <- lapply(lst, readgrm); names(K) <- basename(lst)
keep <- intersect(rownames(K[[1]]), d$id); d <- d[match(keep, d$id), ]
K <- lapply(K, function(g) g[keep, keep])
covs <- setdiff(names(d), c("id", "y", "intercept"))
t0 <- proc.time()
fit <- glmmkin(as.formula(paste("y ~", paste(covs, collapse = "+"))), data = d, kins = K, id = "id",
               family = binomial(link = a[5]), method = "REML", method.optim = "AI", verbose = TRUE)
el <- (proc.time() - t0)[3]
out <- data.frame(vc_name = names(K), tau = fit$theta[-1])   # glmmkin reports no SE for tau
write.csv(out, a[6], row.names = FALSE, quote = FALSE)
cat("GMMAT elapsed (fit only):", el, "s; converged:", fit$converged, "\n"); print(out)
print(cbind(estimate = fit$coefficients, se = sqrt(diag(as.matrix(fit$cov)))))
