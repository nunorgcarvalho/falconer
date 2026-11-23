# compare two susie fits field by field; returns max relative difference per field
cmp_fit <- function(a, b, tol = 1e-6, label = "", quiet = FALSE) {
  flds <- c("alpha", "mu", "mu2", "V", "KL", "lbf", "lbf_variable", "sigma2", "pi", "elbo",
            "pip", "intercept", "fitted", "Xr", "XtXr", "X_column_scale_factors")
  res <- c()
  for (f in flds) {
    x <- a[[f]]; y <- b[[f]]
    if (is.null(x) && is.null(y)) next
    if (is.null(x) || is.null(y) || length(x) != length(y)) { res[f] <- Inf; next }
    if (any(is.na(x) != is.na(y))) { res[f] <- Inf; next }
    sc <- max(abs(x), 1e-300, na.rm = TRUE)
    res[f] <- if (all(is.na(x))) 0 else max(abs(x - y), na.rm = TRUE) / sc
  }
  same_names <- identical(names(a), names(b))
  cs_same <- identical(unname(lapply(a$sets$cs, unname)), unname(lapply(b$sets$cs, unname))) &&
    identical(a$sets$cs_index, b$sets$cs_index) && identical(names(a$sets$cs), names(b$sets$cs))
  pur <- if (!is.null(a$sets$purity) && !is.null(b$sets$purity) && identical(dim(a$sets$purity), dim(b$sets$purity)))
    max(abs(as.matrix(a$sets$purity) - as.matrix(b$sets$purity))) else if (is.null(a$sets$purity) && is.null(b$sets$purity)) 0 else Inf
  ok <- all(res < tol) && cs_same && pur < tol && identical(a$niter, b$niter) &&
    identical(a$converged, b$converged) && same_names && identical(dimnames(a$alpha), dimnames(b$alpha)) &&
    identical(names(a$pip), names(b$pip))
  if (!quiet)
    cat(sprintf("%-34s %s  maxrel=%.1e (%s)  niter %d/%d  cs %s  names %s\n", label,
                if (ok) "PASS" else "FAIL", max(res), names(res)[which.max(res)], a$niter, b$niter,
                if (cs_same) "same" else "DIFF", if (same_names) "same" else "DIFF"))
  invisible(list(ok = ok, res = res))
}
