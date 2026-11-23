# Credible sets and PIPs, as susieR::susie_get_cs / susie_get_pip.

`[.fm_cov` <- function(x, i, j, drop = TRUE) {
  V <- x$A[i, j, drop = FALSE]
  d <- sqrt(diag(V))
  d_inv <- 1 / d
  d_inv[d == 0] <- 0
  R <- V * d_inv
  R <- t(R) * d_inv
  diag(R) <- 1
  if (drop && (nrow(R) == 1L || ncol(R) == 1L)) R <- drop(R)
  R
}

.resolve_n_purity <- function(n_purity, n_samples, n_vars) {
  if (identical(n_purity, "auto")) {
    memory_budget <- 512 * 1024^2
    n_samples <- max(1, n_samples)
    cap <- min(n_vars, max(500, sqrt(2e10 / n_samples)), memory_budget / (16 * n_samples),
               sqrt(memory_budget / 32))
    return(max(1, floor(cap)))
  }
  if (!is.numeric(n_purity) || length(n_purity) != 1 || is.na(n_purity))
    stop("n_purity must be \"auto\" or a number")
  if (n_purity > 0) max(1, min(n_vars, floor(n_purity))) else n_vars
}

# min / mean / median absolute correlation within a set.  `thresh`: when finite, a set whose
# minimum falls below it may be reported as c(min, NA, NA) without computing the rest (it is
# dropped by the caller, so its purity is never output).
.get_purity <- function(pos, X, Xcorr, squared = FALSE, n = "auto", thresh = NA_real_) {
  if (length(pos) == 1) return(c(1, 1, 1))
  if (inherits(Xcorr, "fm_cov"))
    return(.Call(fm_purity_sym, Xcorr$A, as.integer(pos), as.double(thresh), squared,
                 if (is.null(Xcorr$mult)) 1 else as.double(Xcorr$mult)))
  if (is.null(Xcorr)) {
    n <- .resolve_n_purity(n, nrow(X), length(pos))
    if (length(pos) > n) pos <- sample(pos, n)
    if (is.finite(thresh) && is.double(X) && is.matrix(X)) {   # cheap screen for impure sets
      v <- .Call(fm_purity_screen_x, X, as.integer(pos), as.double(thresh), squared)
      if (!is.na(v)) return(c(v, NA, NA))
    }
    Xs <- .std_cols(X, pos)
    C <- crossprod(Xs)
    diag(C) <- 1
  } else C <- Xcorr[pos, pos]
  value <- abs(C[upper.tri(C)])
  if (squared) value <- value^2
  result <- c(min(value), sum(value) / length(value), stats::median(value))
  if (any(is.na(result) | is.nan(result)))
    stop("get_purity returned NaN/NA. Check for constant columns or data issues.")
  result
}

# columns `pos` of X, centred and scaled to unit norm (constant columns -> 0)
.std_cols <- function(X, pos) {
  Xs <- as.matrix(X[, pos, drop = FALSE])
  n <- nrow(Xs)
  cm <- colMeans(Xs)
  css <- colSums(Xs^2) - n * cm^2
  sds_inv <- 1 / sqrt(css)
  sds_inv[css <= 0] <- 0
  (Xs - rep(cm, each = n)) * rep(sds_inv, each = n)
}

.in_CS_x <- function(x, coverage = 0.9) {
  n <- sum(cumsum(sort(x, decreasing = TRUE)) < coverage) + 1
  o <- order(x, decreasing = TRUE)
  result <- rep(0, length(x))
  result[o[1:n]] <- 1
  result
}

#' Credible sets of a SuSiE fit (susieR::susie_get_cs)
susie_get_cs <- function(res, X = NULL, Xcorr = NULL, coverage = 0.95, min_abs_corr = 0.5,
                         dedup = TRUE, squared = FALSE, check_symmetric = TRUE,
                         n_purity = "auto", median_abs_corr = NULL) {
  if (!is.null(X) && !is.null(Xcorr)) stop("Only one of X or Xcorr should be specified")
  if (check_symmetric && !is.null(Xcorr) && is.matrix(Xcorr) && !isSymmetric(unname(Xcorr))) {
    warning("Xcorr is not symmetric; using (Xcorr + t(Xcorr))/2.", call. = FALSE)
    Xcorr <- (Xcorr + t(Xcorr)) / 2
  }
  null_index <- 0
  include_idx <- rep(TRUE, nrow(res$alpha))
  if (!is.null(res$null_index)) null_index <- res$null_index
  if (is.numeric(res$V)) include_idx <- res$V > 1e-9
  status <- t(apply(res$alpha, 1, function(x) .in_CS_x(x, coverage)))
  cs <- lapply(1:nrow(status), function(i) which(status[i, ] != 0))
  claimed_coverage <- sapply(1:length(cs), function(i) sum(res$alpha[i, ][cs[[i]]]))
  include_idx <- include_idx * (lapply(cs, length) > 0)
  if (null_index > 0)
    include_idx <- include_idx & !vapply(cs, function(s) null_index %in% s, logical(1))
  if (dedup) include_idx <- include_idx * (!duplicated(cs))
  include_idx <- as.logical(include_idx)
  if (sum(include_idx) == 0)
    return(list(cs = NULL, coverage = NULL, requested_coverage = coverage))
  cs <- cs[include_idx]
  claimed_coverage <- claimed_coverage[include_idx]
  effect_indices <- which(include_idx)
  if (is.null(Xcorr) && is.null(X)) {
    names(cs) <- paste0("L", effect_indices)
    return(list(cs = cs, coverage = claimed_coverage, requested_coverage = coverage))
  }
  purity <- NULL
  thr <- if (!is.null(min_abs_corr) && is.null(median_abs_corr))
    (if (squared) min_abs_corr^2 else min_abs_corr) else NA_real_
  for (i in 1:length(cs))
    purity <- rbind(purity, matrix(.get_purity(cs[[i]], X, Xcorr, squared, n_purity, thr), 1, 3))
  purity <- as.data.frame(purity)
  colnames(purity) <- if (squared) c("min.sq.corr", "mean.sq.corr", "median.sq.corr")
                      else c("min.abs.corr", "mean.abs.corr", "median.abs.corr")
  keep <- rep(FALSE, nrow(purity))
  active <- FALSE
  if (!is.null(min_abs_corr)) {
    keep <- keep | (purity[, 1] >= if (squared) min_abs_corr^2 else min_abs_corr)
    active <- TRUE
  }
  if (!is.null(median_abs_corr)) {
    keep <- keep | (purity[, 3] >= if (squared) median_abs_corr^2 else median_abs_corr)
    active <- TRUE
  }
  if (!active) keep[] <- TRUE
  is_pure <- which(keep)
  if (length(is_pure) == 0)
    return(list(cs = NULL, coverage = NULL, requested_coverage = coverage))
  cs <- cs[is_pure]
  purity <- purity[is_pure, , drop = FALSE]
  claimed_coverage <- claimed_coverage[is_pure]
  effect_indices <- effect_indices[is_pure]
  row_names <- paste0("L", effect_indices)
  names(cs) <- row_names
  rownames(purity) <- row_names
  order_col <- if (!is.null(min_abs_corr)) 1L else if (!is.null(median_abs_corr)) 3L else 1L
  ordering <- order(purity[, order_col], decreasing = TRUE)
  list(cs = cs[ordering], purity = purity[ordering, , drop = FALSE],
       cs_index = effect_indices[ordering], coverage = claimed_coverage[ordering],
       requested_coverage = coverage)
}

#' Posterior inclusion probabilities of a SuSiE fit (susieR::susie_get_pip)
susie_get_pip <- function(res, prune_by_cs = FALSE, prior_tol = 1e-9) {
  if (inherits(res, "susie")) {
    if (!is.null(res$null_index) && res$null_index > 0)
      res$alpha <- res$alpha[, -res$null_index, drop = FALSE]
    include_idx <- if (is.numeric(res$V)) which(res$V > prior_tol) else 1:nrow(res$alpha)
    if (!is.null(res$sets$cs_index) && prune_by_cs)
      include_idx <- intersect(include_idx, res$sets$cs_index)
    if (is.null(res$sets$cs_index) && prune_by_cs) include_idx <- numeric(0)
    res <- if (length(include_idx) > 0) res$alpha[include_idx, , drop = FALSE]
           else matrix(0, 1, ncol(res$alpha))
  }
  as.vector(1 - apply(1 - res, 2, prod))
}
