# Reference fits for tests/check_finemap_vs_R.sh: the R package falconer (same C core as the
# Python front end) and, when installed, susieR and coloc.
# usage: Rscript finemap_vs_R.R DIR [R library path]
a <- commandArgs(TRUE); dir <- a[1]
if (length(a) > 1 && nzchar(a[2])) .libPaths(c(a[2], .libPaths()))
quiet <- function(e) suppressWarnings(suppressMessages(e))
has <- function(p) requireNamespace(p, quietly = TRUE)
dm <- scan(file.path(dir, "dims.txt"), quiet = TRUE); n <- dm[1]; p <- dm[2]; T <- dm[3]; pu <- dm[4]
rd <- function(f, nr, nc) matrix(readBin(file.path(dir, f), "double", nr * nc), nr, nc)
X <- rd("X.bin", n, p); Y <- rd("Y.bin", n, T); Z <- rd("Z.bin", p, T); R <- rd("R.bin", p, p)
N <- scan(file.path(dir, "N.txt"), quiet = TRUE); w <- scan(file.path(dir, "w.txt"), quiet = TRUE)
snp <- paste0("rs", seq_len(p)); colnames(X) <- colnames(R) <- rownames(R) <- rownames(Z) <- snp
colnames(Z) <- colnames(Y) <- paste0("t", seq_len(T))
con <- file(file.path(dir, "r.tsv"), "w")
num <- function(v) paste(sprintf("%.17g", as.numeric(v)), collapse = ",")
emit <- function(case, ref, t, f) {
  wr <- function(key, v) cat(case, ref, t, key, num(v), sep = "\t", file = con, fill = FALSE, append = TRUE, "\n")
  wr <- function(key, v) writeLines(paste(case, ref, t, key, num(v), sep = "\t"), con)
  wr("pip", f$pip); wr("V", f$V); wr("sigma2", f$sigma2); wr("niter", f$niter)
  cs <- f$sets$cs
  wr("ncs", length(cs))
  if (length(cs)) {
    wr("cs_index", f$sets$cs_index)
    for (k in seq_along(cs)) wr(paste0("cs", k), cs[[k]])
    wr("purity", as.vector(t(as.matrix(f$sets$purity))))
  }
}
refs <- c("falconer", if (has("susieR")) "susieR")
ns <- function(ref) asNamespace(ref)
run <- function(case, fn, ..., only = refs) for (ref in intersect(refs, only)) for (t in seq_len(T)) {
  args <- lapply(list(...), function(x) if (is.function(x)) x(t) else x)
  emit(case, ref, t, quiet(do.call(get(fn, ns(ref)), args)))
}
zt <- function(t) Z[, t]; nt <- function(t) N[t]
rss <- list(list(), list(L = 5, estimate_prior_method = "EM"), list(null_weight = 0.3),
            list(estimate_residual_variance = TRUE), list(prior_weights = w),
            list(estimate_prior_variance = FALSE), list(coverage = 0.9, min_abs_corr = 0.8),
            list(estimate_prior_method = "simple", check_null_threshold = 0.1))
for (k in seq_along(rss)) do.call(run, c(list(paste0("rss", k), "susie_rss", z = zt, R = R, n = nt), rss[[k]]))
run("rss_non", "susie_rss", z = zt, R = R)
run("rss_factor", "susie_rss", z = zt, X = X, n = nt, only = "falconer")
sh <- function(t) 1 / sqrt(N[t] * (0.5 + seq_len(p) %% 7) / 4)
run("rss_bs", "susie_rss", bhat = function(t) Z[, t] * sh(t), shat = sh, R = R, n = nt, var_y = 1.3)
Xu <- X[, seq_len(pu)]; yt <- function(t) Y[, t]
ind <- list(list(), list(standardize = FALSE, intercept = FALSE),
            list(null_weight = 0.2, estimate_prior_method = "simple"), list(L = 3, estimate_residual_variance = FALSE))
for (k in seq_along(ind)) do.call(run, c(list(paste0("ind", k), "susie", X = Xu, y = yt), ind[[k]]))
run("ind_factor", "susie", X = Xu, y = yt, gram = "never", only = "falconer")
Xc <- scale(Xu, scale = FALSE); Yc <- scale(Y, scale = FALSE); XtX <- crossprod(Xc)
run("ss", "susie_ss", XtX = XtX, Xty = function(t) drop(crossprod(Xc, Yc[, t])), yty = function(t) sum(Yc[, t]^2), n = n)
# colocalisation of all pairs of traits
cw <- function(ref, x) for (i in seq_len(nrow(x)))
  writeLines(paste("coloc", ref, x$trait1[i], x$trait2[i], x$idx1[i], x$idx2[i], x$hit1[i], x$hit2[i],
                   num(unlist(x[i, paste0("PP.H", 0:4, ".abf"), with = FALSE])), sep = "\t"), con)
S1 <- quiet(falconer::runsusie_multi(Z, R, N))
cw("falconer", falconer::coloc_susie_multi(S1))
x <- quiet(falconer::coloc.susie(S1[[1]], S1[[2]], prior_weights1 = w))$summary
cw("falconer_w", cbind(trait1 = "t1", trait2 = "t2", x))
if (has("coloc") && has("susieR")) {
  prs <- t(combn(T, 2))
  for (k in seq_len(nrow(prs))) {
    x <- quiet(coloc::coloc.susie(S1[[prs[k, 1]]], S1[[prs[k, 2]]]))
    if (!data.table::is.data.table(x)) cw("coloc", cbind(trait1 = names(S1)[prs[k, 1]], trait2 = names(S1)[prs[k, 2]], x$summary))
  }
}
close(con)
cat("references:", paste(refs, collapse = ", "), if (has("coloc")) ", coloc", "\n")
