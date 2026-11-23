#!/usr/bin/env Rscript
# Self-contained check of falconer on a small synthetic locus (no external data):
#   1. the vectorised exp kernel against libm;
#   2. susie / susie_rss / susie_ss against susieR over a grid of options;
#   3. batched many-trait fits against one-at-a-time fits;
#   4. runsusie / coloc.susie / coloc.bf_bf / coloc_susie_multi against coloc;
# Reference packages that are not installed are skipped (and reported).
# usage: Rscript tests/selfcheck.R
suppressMessages(library(falconer))
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "compare_fits.R"))
quiet <- function(e) suppressWarnings(suppressMessages(e))
ok <- TRUE
check <- function(cond, what) { cat(sprintf("%-58s %s\n", what, if (isTRUE(cond)) "ok" else "FAILED")); if (!isTRUE(cond)) ok <<- FALSE }
has <- function(p) requireNamespace(p, quietly = TRUE)

# ---- synthetic genotype-like locus -------------------------------------------------
set.seed(1)
n <- 400; p <- 1500
Z0 <- matrix(rnorm(n * p), n, p); X <- Z0
for (j in 2:p) X[, j] <- 0.96 * X[, j - 1] + sqrt(1 - 0.96^2) * Z0[, j]
X <- round(pmin(pmax(X + 1, 0), 2)); X <- X[, apply(X, 2, sd) > 0]
X <- cbind(X, X[, 700], X[, 100])                 # variants in perfect LD (ties)
p <- ncol(X); colnames(X) <- paste0("rs", seq_len(p))
Xs <- scale(X) * sqrt(n / (n - 1)); R <- crossprod(Xs) / n; diag(R) <- 1
T <- 6; Ns <- round(exp(runif(T, log(5e4), log(4e5))))
caus <- list(c(100, 700), c(100, 1200), 700, integer(0), c(300, 700, 1400), c(100))
Zs <- sapply(seq_len(T), function(t) { b <- numeric(p); b[caus[[t]]] <- sqrt(runif(length(caus[[t]]), 30, 250) / Ns[t]) * sample(c(-1, 1), length(caus[[t]]), TRUE)
  drop(R %*% (sqrt(Ns[t]) * b)) + drop(crossprod(Xs, rnorm(n))) / sqrt(n) })
Y <- sapply(seq_len(T), function(t) { b <- numeric(p); b[caus[[t]]] <- 0.35 * sample(c(-1, 1), length(caus[[t]]), TRUE); drop(Xs %*% b) + rnorm(n) })
dimnames(Zs) <- list(colnames(X), paste0("t", seq_len(T))); colnames(Y) <- colnames(Zs)

# ---- 1. exp kernel -------------------------------------------------------------------
be <- .Call(falconer:::fm_bench_exp, -abs(rnorm(4000)) * 40)
cat(sprintf("exp kernel: %.2f ns/element (libm %.2f)\n", be[1], be[2]))
check(be[3] < 1e-13, "exp kernel agrees with libm")

# ---- 2. SuSiE vs susieR --------------------------------------------------------------
if (has("susieR")) {
  grid <- list(list(), list(L = 4), list(estimate_prior_method = "EM"), list(estimate_prior_method = "simple"),
               list(estimate_prior_variance = FALSE), list(null_weight = 0.4), list(standardize = FALSE),
               list(estimate_residual_variance = TRUE), list(coverage = 0.6, min_abs_corr = 0.2),
               list(prior_weights = runif(p)), list(check_null_threshold = 0.1), list(median_abs_corr = 0.3))
  res <- sapply(grid, function(a) all(sapply(c(1, 5), function(t)
    cmp_fit(quiet(do.call(susieR::susie_rss, c(list(z = Zs[, t], R = R, n = Ns[t]), a))),
            quiet(do.call(falconer::susie_rss, c(list(z = Zs[, t], R = R, n = Ns[t]), a))), quiet = TRUE)$ok)))
  check(all(res), sprintf("susie_rss vs susieR, %d option sets x 2 traits", length(grid)))
  if (!all(res)) print(sapply(grid[!res], function(a) paste(names(a), collapse = ",")))
  check(cmp_fit(quiet(susieR::susie_rss(Zs[, 1], R)), quiet(falconer::susie_rss(Zs[, 1], R)), quiet = TRUE)$res["alpha"] < 1e-6,
        "susie_rss without n")
  # (credible sets of equal purity - here two sets of perfectly correlated variants - are
  #  ordered by last-bit rounding of the purity in both packages: compare them as a set)
  fa <- quiet(susieR::susie_rss(Zs[, 2], X = X[1:200, ], n = Ns[2])); fb <- quiet(falconer::susie_rss(Zs[, 2], X = X[1:200, ], n = Ns[2]))
  check(max(cmp_fit(fa, fb, quiet = TRUE)$res) < 1e-6 && setequal(lapply(fa$sets$cs, unname), lapply(fb$sets$cs, unname)),
        "susie_rss with a genotype factor (X)")
  g2 <- list(list(), list(intercept = FALSE), list(standardize = FALSE), list(null_weight = 0.3),
             list(estimate_residual_variance = FALSE), list(estimate_prior_method = "EM"), list(gram = "always"))
  res <- sapply(g2, function(a) cmp_fit(quiet(do.call(susieR::susie, c(list(X, Y[, 1]), a[setdiff(names(a), "gram")]))),
                                        quiet(do.call(falconer::susie, c(list(X, Y[, 1]), a))), quiet = TRUE)$ok)
  check(all(res), sprintf("susie vs susieR, %d option sets", length(g2)))
  Xc <- scale(X, scale = FALSE); yc <- Y[, 3] - mean(Y[, 3])
  check(cmp_fit(quiet(susieR::susie_ss(crossprod(Xc), drop(crossprod(Xc, yc)), sum(yc^2), n)),
                quiet(falconer::susie_ss(crossprod(Xc), drop(crossprod(Xc, yc)), sum(yc^2), n)), quiet = TRUE)$ok, "susie_ss vs susieR")
} else cat("susieR not installed: comparisons skipped\n")

# ---- 3. batched vs single ------------------------------------------------------------
B <- falconer::susie_rss(Zs, R, n = Ns)
S <- lapply(seq_len(T), function(t) falconer::susie_rss(Zs[, t], R, n = Ns[t]))
check(all(sapply(seq_len(T), function(t) cmp_fit(S[[t]], B[[t]], tol = 1e-5, quiet = TRUE)$ok)), "batched susie_rss == one trait at a time")
B <- falconer::susie(X, Y); S <- lapply(seq_len(T), function(t) falconer::susie(X, Y[, t]))
check(all(sapply(seq_len(T), function(t) cmp_fit(S[[t]], B[[t]], tol = 1e-5, quiet = TRUE)$ok)), "batched susie == one trait at a time")

# results must not depend on the number of threads (bit for bit)
check(identical(falconer::susie_rss(Zs, R, n = Ns, nthreads = 1), falconer::susie_rss(Zs, R, n = Ns, nthreads = 4)) &&
        identical(falconer::susie_rss(Zs[, 1], R, n = Ns[1], nthreads = 1), falconer::susie_rss(Zs[, 1], R, n = Ns[1], nthreads = 3)) &&
        identical(falconer::susie(X, Y, nthreads = 1), falconer::susie(X, Y, nthreads = 4)),
      "fits identical for 1 and several threads")

# ---- 4. coloc ------------------------------------------------------------------------
if (has("coloc") && has("susieR")) {
  suppressMessages(library(data.table))
  dimnames(R) <- list(colnames(X), colnames(X))
  D <- lapply(seq_len(T), function(t) list(beta = Zs[, t] / sqrt(Ns[t]), varbeta = rep(1 / Ns[t], p), N = Ns[t], sdY = 1,
                                           type = "quant", snp = colnames(X), LD = R, position = seq_len(p)))
  S1 <- lapply(D, function(d) quiet(coloc::runsusie(d))); S2 <- lapply(D, function(d) quiet(falconer::runsusie(d)))
  check(all(sapply(seq_len(T), function(t) cmp_fit(S1[[t]], S2[[t]], quiet = TRUE)$ok && identical(names(S1[[t]]), names(S2[[t]])))), "runsusie vs coloc")
  eqc <- function(a, b) if (is.data.table(a)) isTRUE(all.equal(a, b)) else
    isTRUE(all.equal(a$summary, b$summary, tolerance = 1e-8)) && isTRUE(all.equal(a$results, b$results, tolerance = 1e-8)) && identical(a$priors, b$priors)
  prs <- t(combn(T, 2))
  check(all(apply(prs, 1, function(k) eqc(quiet(coloc::coloc.susie(S1[[k[1]]], S1[[k[2]]])), quiet(falconer::coloc.susie(S1[[k[1]]], S1[[k[2]]]))))),
        sprintf("coloc.susie vs coloc, %d trait pairs", nrow(prs)))
  w <- runif(p)
  check(eqc(quiet(coloc::coloc.susie(S1[[1]], S1[[2]], prior_weights1 = w, p12 = 1e-6)), quiet(falconer::coloc.susie(S1[[1]], S1[[2]], prior_weights1 = w, p12 = 1e-6))),
        "coloc.susie with prior weights")
  names(S1) <- colnames(Zs)
  M <- falconer::coloc_susie_multi(S1)
  ref <- rbindlist(apply(prs, 1, function(k) { x <- quiet(coloc::coloc.susie(S1[[k[1]]], S1[[k[2]]]))
    if (is.data.table(x)) NULL else cbind(trait1 = names(S1)[k[1]], trait2 = names(S1)[k[2]], x$summary) }))
  key <- c("trait1", "trait2", "idx1", "idx2"); setkeyv(M, key); setkeyv(ref, key)
  check(nrow(M) == nrow(ref) && max(abs(as.matrix(M[, 6:10]) - as.matrix(ref[, 6:10]))) < 1e-10 && identical(M$hit1, ref$hit1),
        sprintf("coloc_susie_multi vs pairwise coloc.susie (%d rows)", nrow(M)))
  Zr <- Zs; M2 <- falconer::coloc_susie_multi(quiet(falconer::runsusie_multi(Zr, R, Ns))); setkeyv(M2, key)
  check(nrow(M2) == nrow(ref) && max(abs(as.matrix(M2[, 6:10]) - as.matrix(ref[, 6:10]))) < 1e-5, "runsusie_multi + coloc_susie_multi")
} else cat("coloc / susieR not installed: comparisons skipped\n")

cat(if (ok) "\nALL CHECKS PASSED\n" else "\nSOME CHECKS FAILED\n")
quit(status = if (ok) 0 else 1)
