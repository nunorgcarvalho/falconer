# Fast SuSiE: susie(), susie_ss(), susie_rss() with the model, defaults and outputs of
# susieR 2.0 (default Gaussian-prior path), for one trait or many traits sharing the
# same predictors.  See src/susie_core.c for what is done differently.

.unsupported <- function(dots, fn) {
  if (length(dots))
    stop(fn, ": argument(s) not supported by falconer: ",
         paste(names(dots), collapse = ", "),
         ". Use susieR for these options.", call. = FALSE)
}

.prior_code <- function(estimate_prior_variance, estimate_prior_method) {
  if (!estimate_prior_variance) return(0L)
  switch(estimate_prior_method, optim = 1L, EM = 2L, simple = 3L,
         stop("estimate_prior_method must be one of 'optim', 'EM', 'simple'"))
}

# null weight / prior weights exactly as susieR (normalize_null_weight,
# normalize_prior_weights)
.priors <- function(prior_weights, null_weight, p) {
  if (!is.null(null_weight)) {
    if (!is.numeric(null_weight) || length(null_weight) != 1L || is.na(null_weight))
      stop("Null weight must be numeric.")
    if (null_weight == 0) null_weight <- NULL
  }
  add_null <- !is.null(null_weight)
  if (add_null) {
    if (null_weight < 0 || null_weight >= 1)
      stop("Null weight must be between 0 and 1.")
    prior_weights <- if (is.null(prior_weights)) c(rep((1 - null_weight) / p, p), null_weight)
                     else c(prior_weights * (1 - null_weight), null_weight)
    p <- p + 1L
  }
  if (is.null(prior_weights)) prior_weights <- rep(1 / p, p)
  if (length(prior_weights) != p) stop("Prior weights must have length p.")
  if (all(prior_weights == 0))
    stop("Prior weight should be greater than 0 for at least one variable.")
  list(pi = prior_weights / sum(prior_weights), null_weight = null_weight,
       add_null = add_null, p = p)
}

# model_init -> per-trait list(alpha, mu, mu2, V, sigma2) with L rows (susieR:
# extract_model_init_fields / prune_single_effects, common cases)
.init_fields <- function(model_init, L, p, V_default, estimate_residual_variance) {
  if (is.null(model_init)) return(NULL)
  if (is.null(model_init$alpha) || is.null(model_init$mu) || is.null(model_init$mu2))
    stop("model_init must contain alpha, mu and mu2")
  if (ncol(model_init$alpha) != p)
    stop("model_init has ", ncol(model_init$alpha), " variables; expected ", p)
  all_zero <- function(x) is.null(x) || length(x) == 0 || all(x == 0, na.rm = TRUE)
  if (all_zero(model_init$V) && all_zero(model_init$mu)) return(NULL)
  k <- nrow(model_init$alpha)
  if (k > L) stop("model_init has more effects than L")
  V <- V_default
  if (!is.null(model_init$V)) V[seq_len(k)] <- model_init$V
  pad <- function(m, fill) if (k < L) rbind(m, matrix(fill, L - k, p)) else m
  out <- list(alpha = pad(unname(model_init$alpha), 1 / p), mu = pad(unname(model_init$mu), 0),
              mu2 = pad(unname(model_init$mu2), 0), V = V)
  storage.mode(out$alpha) <- storage.mode(out$mu) <- storage.mode(out$mu2) <- "double"
  if (estimate_residual_variance && !is.null(model_init$sigma2)) out$sigma2 <- model_init$sigma2
  out
}

# Run the engine for T traits and assemble susie objects.
#   A, type ("sym" | "factor"), g (NULL, pd vector or pd x T), cm (factor centre), mult (T)
#   Xty, d: p x T;  yty, n, var_y: T;  csd: scale factors (pd [x T])
.fit_ss <- function(A, type, g, cm, mult, Xty, d, yty, n, var_y, pr, L,
                    scaled_prior_variance, residual_variance, estimate_residual_variance,
                    residual_variance_lowerbound, residual_variance_upperbound,
                    estimate_prior_variance, estimate_prior_method, check_null_threshold,
                    prior_tol, max_iter, tol, model_init, nthreads) {
  p <- pr$p
  T <- ncol(Xty)
  L <- as.integer(min(L, p))
  if (is.null(tol)) tol <- 1e-4
  if (!is.numeric(tol) || length(tol) != 1 || is.na(tol) || tol < 0)
    stop("tol must be a non-negative numeric scalar.")
  if (!is.numeric(prior_tol) || length(prior_tol) != 1 || prior_tol < 0)
    stop("prior_tol must be a non-negative numeric scalar.")
  sigma2 <- if (is.null(residual_variance)) var_y else rep_len(as.numeric(residual_variance), T)
  if (any(!is.finite(sigma2)) || any(sigma2 <= 0))
    stop("Residual variance sigma2 must be positive (is your var(Y) zero?).")
  V0 <- vapply(seq_len(T), function(t)
    if (length(scaled_prior_variance) == 1) rep(scaled_prior_variance * var_y[t], L)
    else rep_len(scaled_prior_variance * var_y[t], L), numeric(L))
  V0 <- matrix(V0, L, T)
  init <- NULL
  if (!is.null(model_init)) {
    if (!is.null(model_init$alpha)) model_init <- rep(list(model_init), T)
    init <- vector("list", T)
    for (t in seq_len(T)) {
      it <- .init_fields(model_init[[t]], L, p, V0[, t], estimate_residual_variance)
      if (is.null(it)) next
      V0[, t] <- it$V
      if (!is.null(it$sigma2)) sigma2[t] <- it$sigma2
      init[[t]] <- it[c("alpha", "mu", "mu2")]
    }
    if (all(vapply(init, is.null, logical(1)))) init <- NULL
  }
  par <- list(type = if (type == "sym") 0 else 1, p = p, L = L,
              est_prior = .prior_code(estimate_prior_variance, estimate_prior_method),
              est_sigma = as.integer(isTRUE(estimate_residual_variance)),
              max_iter = as.integer(max_iter), tol = tol, check_null = check_null_threshold,
              nthreads = as.integer(nthreads),
              fast_products = as.integer(isTRUE(getOption("falconer.fast_products"))))
  raw <- .Call(fm_susie_ibss, A, par, as.double(mult), g, cm, Xty, d, as.double(pr$pi),
               as.double(yty), as.double(n), as.double(sigma2),
               rep_len(as.double(residual_variance_lowerbound), T),
               rep_len(as.double(residual_variance_upperbound), T), V0, init)
  for (t in seq_len(T)) {
    f <- raw[[t]]
    if (f$converged == -1L)
      stop("falconer: the ELBO became NA/infinite (trait ", t, "); the pip-based fallback of susieR ",
           "is not implemented. This usually indicates a mismatch between z and R.")
    if (f$converged == -2L)
      stop("est_residual_variance() failed: the estimated value is negative")
    f$converged <- f$converged == 1L
    if (!f$converged)
      warning("IBSS algorithm did not converge in ", max_iter, " iterations!", call. = FALSE)
    # trim_null_effects
    nul <- which(f$V < prior_tol)
    if (length(nul)) {
      f$V[nul] <- 0
      f$alpha[nul, ] <- rep(pr$pi, each = length(nul))
      f$mu[nul, ] <- 0
      f$mu2[nul, ] <- 0
      f$lbf_variable[nul, ] <- 0
      f$lbf[nul] <- 0
      f$KL[nul] <- 0
    }
    f$pi <- pr$pi
    f$null_index <- if (pr$add_null) p else 0
    raw[[t]] <- f
  }
  raw
}

.finalize <- function(f, fitted_name, fitted_value, csd, intercept, fitted, cs_fun, varnames,
                      pr, prior_tol, stats = isTRUE(getOption("falconer.stats"))) {
  out <- list(alpha = f$alpha, mu = f$mu, mu2 = f$mu2, V = f$V, KL = f$KL, lbf = f$lbf,
              lbf_variable = f$lbf_variable, sigma2 = f$sigma2, pi = f$pi,
              null_index = f$null_index)
  out[[fitted_name]] <- fitted_value
  out$converged <- f$converged
  out$elbo <- f$elbo
  out$niter <- f$niter
  out$X_column_scale_factors <- csd
  out$intercept <- intercept
  if (!is.null(fitted)) out$fitted <- fitted
  class(out) <- "susie"
  out$sets <- cs_fun(out)
  out$pip <- susie_get_pip(out, prior_tol = prior_tol)
  if (!is.null(varnames)) {
    if (pr$add_null) {
      varnames[length(varnames)] <- "null"
      names(out$pip) <- varnames[-pr$p]
    } else names(out$pip) <- varnames
    colnames(out$alpha) <- colnames(out$mu) <- colnames(out$mu2) <-
      colnames(out$lbf_variable) <- varnames
  }
  if (stats) attr(out, "falconer") <- list(n_products = f$nprod, n_ser_evaluations = f$nser_eval)
  out
}

.as_traits <- function(x, nm) {
  if (is.matrix(x)) return(list(m = x, multi = TRUE))
  if (!is.numeric(x)) stop(nm, " must be numeric.")
  list(m = matrix(as.numeric(x), ncol = 1, dimnames = list(names(x), NULL)), multi = FALSE)
}

.sym_checked <- function(M, name, check = TRUE) {
  if (!(is.double(M) && is.matrix(M)))
    stop(name, " must be a numeric (double) dense matrix.")
  if (check && !.Call(fm_is_symmetric, M)) {
    warning(name, " is not symmetric; using (", name, " + t(", name, "))/2.", call. = FALSE)
    M <- (M + t(M)) / 2
  }
  M
}

#' SuSiE from sufficient statistics (susieR::susie_ss / susie_suff_stat)
#'
#' Same model, defaults and output as \code{susieR::susie_ss}.  \code{Xty} may be a
#' p x T matrix (with \code{yty}, \code{n} of length T): the T traits are then fitted
#' together and a list of T fits is returned.  \code{XtX} is used in place (it is never
#' copied or rescaled).
susie_ss <- function(XtX, Xty, yty, n, L = min(10, ncol(XtX)),
                     X_colmeans = NA, y_mean = NA, maf = NULL, maf_thresh = 0,
                     standardize = TRUE, scaled_prior_variance = 0.2,
                     residual_variance = NULL, prior_weights = NULL, null_weight = 0,
                     model_init = NULL,
                     estimate_residual_variance = TRUE,
                     residual_variance_lowerbound = 0, residual_variance_upperbound = Inf,
                     estimate_prior_variance = TRUE,
                     estimate_prior_method = c("optim", "EM", "simple"),
                     check_null_threshold = 0, prior_tol = 1e-9, max_iter = 100, tol = NULL,
                     coverage = 0.95, min_abs_corr = 0.5, median_abs_corr = NULL,
                     n_purity = "auto", nthreads = 0, check_symmetric = TRUE, ...) {
  .unsupported(list(...), "susie_ss")
  estimate_prior_method <- match.arg(estimate_prior_method)
  if (missing(n)) stop("n must be provided.")
  if (any(n <= 1)) stop("n must be greater than 1.")
  if (missing(XtX) || missing(Xty) || missing(yty)) stop("XtX, Xty, yty must all be provided.")
  xt <- .as_traits(Xty, "Xty")
  Xty <- xt$m
  T <- ncol(Xty)
  if (ncol(XtX) != nrow(Xty))
    stop("The dimension of XtX (", nrow(XtX), " by ", ncol(XtX), ") does not agree with expected (",
         nrow(Xty), " by ", nrow(Xty), ").")
  XtX <- .sym_checked(XtX, "XtX", check_symmetric)
  if (!is.null(maf)) {
    if (length(maf) != nrow(Xty)) stop("The length of maf does not agree with expected ", nrow(Xty), ".")
    id <- which(maf > maf_thresh)
    XtX <- XtX[id, id]
    Xty <- Xty[id, , drop = FALSE]
    if (!is.null(prior_weights)) prior_weights <- prior_weights[id]
  }
  if (anyNA(XtX)) stop("Input XtX matrix contains NAs.")
  if (any(is.infinite(Xty))) stop("Input Xty contains infinite values.")
  if (anyNA(Xty)) {
    warning("NA values in Xty are replaced with 0.", call. = FALSE)
    Xty[is.na(Xty)] <- 0
  }
  yty <- rep_len(as.numeric(yty), T)
  n <- rep_len(as.numeric(n), T)
  .ss_core(A = XtX, type = "sym", g0 = NULL, cm = NULL, mult = rep(1, T), diagA = .Call(fm_diag, XtX),
           Xty = Xty, yty = yty, n = n, multi = xt$multi, varnames = colnames(XtX),
           X_colmeans = X_colmeans, y_mean = y_mean, L = L, standardize = standardize,
           scaled_prior_variance = scaled_prior_variance, residual_variance = residual_variance,
           prior_weights = prior_weights, null_weight = null_weight, model_init = model_init,
           estimate_residual_variance = estimate_residual_variance,
           residual_variance_lowerbound = residual_variance_lowerbound,
           residual_variance_upperbound = residual_variance_upperbound,
           estimate_prior_variance = estimate_prior_variance,
           estimate_prior_method = estimate_prior_method,
           check_null_threshold = check_null_threshold, prior_tol = prior_tol,
           max_iter = max_iter, tol = tol, coverage = coverage, min_abs_corr = min_abs_corr,
           median_abs_corr = median_abs_corr, n_purity = n_purity, nthreads = nthreads)
}

#' @rdname susie_ss
susie_suff_stat <- function(...) susie_ss(...)

# Shared back end of susie_ss / susie_rss.
#   XtX_t = mult_t * G_t A G_t (type "sym"),  or mult_t * G_t Xc'Xc G_t (type "factor"),
#   G_t = diag(g0[, t]) (g0 NULL = identity);  diagA = diag(A) or centred column sums of
#   squares of the factor.
.ss_core <- function(A, type, g0, cm, mult, diagA, Xty, yty, n, multi, varnames,
                     X_colmeans, y_mean, L, standardize, scaled_prior_variance,
                     residual_variance, prior_weights, null_weight, model_init,
                     estimate_residual_variance, residual_variance_lowerbound,
                     residual_variance_upperbound, estimate_prior_variance,
                     estimate_prior_method, check_null_threshold, prior_tol, max_iter, tol,
                     coverage, min_abs_corr, median_abs_corr, n_purity, nthreads,
                     csd_fixed = NULL) {
  pd <- nrow(Xty)
  T <- ncol(Xty)
  pr <- .priors(prior_weights, null_weight, pd)
  p <- pr$p
  # diag(XtX) per trait before standardisation
  dX <- if (is.null(g0)) outer(diagA, mult) else {
    gm <- if (is.matrix(g0)) g0 else matrix(g0, pd, T)
    t(t(gm * diagA * gm) * mult)
  }
  if (standardize) {
    csd <- sqrt(t(t(dX) / (n - 1)))
    csd[csd == 0] <- 1
    Xty <- Xty / csd
    d <- (dX / csd) / csd
    g <- if (is.null(g0)) 1 / csd else {
      gm <- if (is.matrix(g0)) g0 else matrix(g0, pd, T)
      gm / csd
    }
    if (all(g == 1)) g <- NULL
    else if (T > 1 && all(g == g[, 1])) g <- g[, 1]
    else if (T == 1) g <- as.numeric(g)
  } else {
    csd <- matrix(1, pd, T)
    d <- dX
    g <- g0
  }
  if (!is.null(csd_fixed)) csd <- matrix(csd_fixed, pd, T)
  if (pr$add_null) {
    Xty <- rbind(Xty, 0)
    d <- rbind(d, 0)
    csd <- rbind(csd, 1)
    if (length(X_colmeans) == 1) X_colmeans <- rep(X_colmeans, pd)
    if (length(X_colmeans) != pd)
      stop("The length of X_colmeans does not agree with number of variables.")
    X_colmeans <- c(X_colmeans, 0)
    if (!is.null(varnames)) varnames <- c(varnames, "null")
  }
  if (length(X_colmeans) == 1) X_colmeans <- rep(X_colmeans, p)
  if (length(X_colmeans) != p)
    stop("`X_colmeans` length (", length(X_colmeans), ") does not match number of variables (", p, ").")
  storage.mode(Xty) <- storage.mode(d) <- "double"
  var_y <- yty / (n - 1)
  raw <- .fit_ss(A, type, g, cm, mult, Xty, d, yty, n, var_y, pr, L, scaled_prior_variance,
                 residual_variance, estimate_residual_variance, residual_variance_lowerbound,
                 residual_variance_upperbound, estimate_prior_variance, estimate_prior_method,
                 check_null_threshold, prior_tol, max_iter, tol, model_init, nthreads)
  purity_src <- if (type == "sym") list(Xcorr = structure(list(A = A, mult = mult[1]), class = "fm_cov"))
                else list(X = A)
  cs_fun <- function(fit) {
    if (is.null(coverage) || (is.null(min_abs_corr) && is.null(median_abs_corr))) return(NULL)
    do.call(susie_get_cs, c(list(fit, coverage = coverage, min_abs_corr = min_abs_corr,
                                 median_abs_corr = median_abs_corr, n_purity = n_purity,
                                 check_symmetric = FALSE), purity_src))
  }
  y_mean <- rep_len(y_mean, T)
  fits <- lapply(seq_len(T), function(t) {
    f <- raw[[t]]
    b <- colSums(f$alpha * f$mu)
    .finalize(f, "XtXr", f$XtXr, csd[, t], y_mean[t] - sum(X_colmeans * (b / csd[, t])), NULL,
              cs_fun, varnames, pr, prior_tol)
  })
  if (multi) { names(fits) <- colnames(Xty); fits } else fits[[1]]
}

#' SuSiE from summary statistics (susieR::susie_rss)
#'
#' Same model, defaults and output as \code{susieR::susie_rss} (single reference panel).
#' \code{z} (or \code{bhat}, \code{shat}) may be p x T matrices, with \code{n} (and
#' \code{var_y}) of length 1 or T: the T traits are then fitted together against the same
#' \code{R}, and a list of T fits is returned.  \code{R} is used in place; alternatively
#' \code{X} gives a reference genotype matrix (rows = reference samples), used as a factor
#' of R when it has fewer rows than columns.
susie_rss <- function(z = NULL, R = NULL, n = NULL, X = NULL, bhat = NULL, shat = NULL,
                      var_y = NULL, L = 10, maf = NULL, maf_thresh = 0,
                      prior_variance = 50, scaled_prior_variance = 0.2,
                      residual_variance = NULL, prior_weights = NULL, null_weight = 0,
                      standardize = TRUE, estimate_residual_variance = FALSE,
                      z_method = c("wald", "score"),
                      estimate_prior_variance = TRUE,
                      estimate_prior_method = c("optim", "EM", "simple"),
                      check_null_threshold = 0, prior_tol = 1e-9,
                      residual_variance_lowerbound = 0, residual_variance_upperbound = Inf,
                      model_init = NULL, coverage = 0.95, min_abs_corr = 0.5,
                      median_abs_corr = NULL, max_iter = 50, tol = NULL, n_purity = "auto",
                      nthreads = 0, check_symmetric = TRUE, ...) {
  .unsupported(list(...), "susie_rss")
  estimate_prior_method <- match.arg(estimate_prior_method)
  z_method <- match.arg(z_method)
  if (is.null(R) && is.null(X)) stop("Please provide either R (correlation matrix) or X (factor matrix).")
  if (!is.null(R) && !is.null(X)) stop("Please provide either R or X, but not both.")
  if (!is.null(z) && (!is.null(bhat) || !is.null(shat)))
    stop("Please provide either z or (bhat, shat), but not both.")
  if (is.null(z) && (is.null(bhat) || is.null(shat))) stop("Please provide either z or (bhat, shat).")
  if (is.null(z)) {
    bt <- .as_traits(bhat, "bhat")
    bhat <- bt$m
    shat <- if (length(shat) == 1L) matrix(shat, nrow(bhat), ncol(bhat)) else .as_traits(shat, "shat")$m
    if (!identical(dim(bhat), dim(shat))) stop("The lengths of bhat and shat do not agree.")
    if (anyNA(bhat) || anyNA(shat)) stop("bhat, shat cannot have missing values.")
    if (any(shat <= 0)) stop("shat cannot have zero or negative elements.")
    z <- bhat / shat
    multi <- bt$multi
    if (z_method == "score") z_method <- "wald"
  } else {
    zt <- .as_traits(z, "z")
    z <- zt$m
    multi <- zt$multi
  }
  p <- nrow(z)
  T <- ncol(z)
  if (p < 1L) stop("Input vector z should have at least one element.")
  if (!is.null(n)) {
    if (any(n <= 1)) stop("n must be greater than 1.")
    n <- rep_len(as.numeric(n), T)
  }
  if (!is.null(var_y)) var_y <- rep_len(as.numeric(var_y), T)
  # reference: correlation matrix, or factor
  type <- "sym"
  cm <- NULL
  if (!is.null(X)) {
    if (!is.matrix(X) || !is.numeric(X)) stop("X must be a numeric matrix.")
    if (ncol(X) != p) stop("The number of columns of X (", ncol(X), ") does not agree with expected (", p, ").")
    needs_R <- !is.null(var_y) && !is.null(shat)
    if (nrow(X) >= ncol(X) || needs_R) {
      R <- suppressWarnings(stats::cor(X))
      R[is.na(R)] <- 0
      diag(R) <- 1
      X <- NULL
    } else {
      type <- "factor"
      storage.mode(X) <- "double"
    }
  }
  if (type == "sym") {
    if (nrow(R) != p)
      stop("The dimension of R (", nrow(R), " x ", ncol(R), ") does not agree with expected (", p, " x ", p, ").")
    R <- .sym_checked(R, "R", check_symmetric)
  }
  z[is.na(z)] <- 0
  adj <- NULL
  if (!is.null(n)) {
    if (z_method == "score") adj <- matrix(1, p, T)
    else {
      adj <- t((n - 1) / (t(z^2) + n - 2))
      z <- sqrt(adj) * z
    }
  }
  if (!is.null(maf)) {
    if (length(maf) != p) stop("The length of maf does not agree with expected ", p)
    id <- which(maf > maf_thresh)
    if (type == "sym") R <- R[id, id] else X <- X[, id, drop = FALSE]
    z <- z[id, , drop = FALSE]
    if (!is.null(bhat)) bhat <- bhat[id, , drop = FALSE]
    if (!is.null(shat)) shat <- shat[id, , drop = FALSE]
    if (!is.null(adj)) adj <- adj[id, , drop = FALSE]
    if (!is.null(prior_weights)) prior_weights <- prior_weights[id]
    p <- nrow(z)
  }
  if (type == "sym") {
    A <- R
    diagA <- .Call(fm_diag, R)
    g_base <- NULL
    varnames <- colnames(R)
  } else {
    # standardize_X without copying X: columns centred and scaled to unit norm
    A <- X
    cm <- colMeans(X)
    css <- colSums(X^2) - nrow(X) * cm^2
    sds <- sqrt(pmax(css, 0) / nrow(X))
    sds[sds < .Machine$double.eps] <- 1
    g_base <- 1 / (sds * sqrt(nrow(X)))
    diagA <- pmax(css, 0)
    varnames <- if (!is.null(rownames(z))) rownames(z) else colnames(X)
  }
  gmat <- function(v) if (is.null(g_base)) v else v * g_base
  if (is.null(n)) {
    message("HINT: Providing the sample size (n), or even a rough estimate of n, is highly ",
            "recommended. Without n, the implicit assumption is n is large (Inf) and the ",
            "effect sizes are small (close to zero).")
    Xty <- z
    yty <- rep(1, T)
    nn <- rep(2, T)
    mult <- rep(1, T)
    g0 <- g_base
    scaled_prior_variance <- prior_variance
  } else if (!is.null(shat) && !is.null(var_y)) {
    XtXdiag <- t(var_y * t(adj / shat^2))
    Xty <- t(var_y * t(z * sqrt(adj) / shat))
    yty <- (n - 1) * var_y
    nn <- n
    mult <- rep(1, T)
    g0 <- sqrt(XtXdiag)
    if (T == 1) g0 <- as.numeric(g0)
  } else {
    Xty <- t(sqrt(n - 1) * t(z))
    yty <- (n - 1) * (if (!is.null(var_y)) var_y else 1)
    nn <- n
    mult <- n - 1
    g0 <- g_base
  }
  .ss_core(A = A, type = type, g0 = g0, cm = cm, mult = mult, diagA = diagA,
           Xty = Xty, yty = yty, n = nn, multi = multi, varnames = varnames,
           X_colmeans = NA, y_mean = NA, L = min(L, p), standardize = standardize,
           scaled_prior_variance = scaled_prior_variance, residual_variance = residual_variance,
           prior_weights = prior_weights, null_weight = null_weight, model_init = model_init,
           estimate_residual_variance = estimate_residual_variance,
           residual_variance_lowerbound = residual_variance_lowerbound,
           residual_variance_upperbound = residual_variance_upperbound,
           estimate_prior_variance = estimate_prior_variance,
           estimate_prior_method = estimate_prior_method,
           check_null_threshold = check_null_threshold, prior_tol = prior_tol,
           max_iter = max_iter, tol = tol, coverage = coverage, min_abs_corr = min_abs_corr,
           median_abs_corr = median_abs_corr, n_purity = n_purity, nthreads = nthreads)
}

#' SuSiE from individual-level data (susieR::susie)
#'
#' Same model, defaults and output as \code{susieR::susie}.  \code{y} may be an n x T
#' matrix: the T traits are then fitted together and a list of T fits is returned.
#' \code{X} is never copied: centring and scaling are applied implicitly.
#'
#' @param gram "auto" (default) forms the p x p cross-product once when n >= p, and
#'   otherwise works with X directly; "never" / "always" force one or the other.  The
#'   fitted model is the same either way.
susie <- function(X, y, L = min(10, ncol(X)), scaled_prior_variance = 0.2,
                  residual_variance = NULL, prior_weights = NULL, null_weight = 0,
                  standardize = TRUE, intercept = TRUE, estimate_residual_variance = TRUE,
                  estimate_prior_variance = TRUE,
                  estimate_prior_method = c("optim", "EM", "simple"),
                  check_null_threshold = 0, prior_tol = 1e-9,
                  residual_variance_upperbound = Inf, model_init = NULL, coverage = 0.95,
                  min_abs_corr = 0.5, median_abs_corr = NULL, max_iter = 100, tol = NULL,
                  residual_variance_lowerbound = NULL, n_purity = "auto",
                  gram = c("auto", "never", "always"), nthreads = 0, ...) {
  .unsupported(list(...), "susie")
  estimate_prior_method <- match.arg(estimate_prior_method)
  gram <- match.arg(gram)
  if (!(is.double(X) && is.matrix(X))) stop("Input X must be a double-precision dense matrix (falconer).")
  if (anyNA(X)) stop("X contains NA values.")
  yt <- .as_traits(y, "y")
  Y <- yt$m
  if (anyNA(Y)) stop("Input y must not contain missing values.")
  n <- nrow(X)
  pd <- ncol(X)
  T <- ncol(Y)
  if (nrow(Y) != n) stop("X and y have different numbers of rows")
  mean_y <- colMeans(Y)
  var_y <- apply(Y, 2, var)
  if (is.null(residual_variance_lowerbound)) residual_variance_lowerbound <- var_y / 1e4
  if (intercept) Y <- t(t(Y) - mean_y)
  xbar <- colMeans(X)
  s2 <- (colSums(X^2) - n * xbar^2) / (n - 1)            # column variances
  s2[s2 < 0] <- 0
  sdx <- sqrt(s2)
  cm <- if (intercept) xbar else rep(0, pd)
  csd <- if (standardize) { z <- sdx; z[z == 0] <- 1; z } else rep(1, pd)
  d <- (n * xbar^2 + (n - 1) * sdx^2 - n * cm^2) / csd^2
  Xty <- (crossprod(X, Y) / csd) - (cm / csd) %o% colSums(Y)
  yty <- colSums(Y^2)
  pr <- .priors(prior_weights, null_weight, pd)
  p <- pr$p
  g <- if (all(csd == 1)) NULL else 1 / csd
  use_gram <- gram == "always" || (gram == "auto" && n >= pd)
  if (use_gram) {
    A <- crossprod(X)                                    # dsyrk; centring is a rank-1 update
    if (intercept) A <- A - n * tcrossprod(cm)
    type <- "sym"
    cmo <- NULL
  } else {
    A <- X
    type <- "factor"
    cmo <- if (intercept) cm else NULL
  }
  dm <- matrix(d, pd, T)
  csdo <- csd
  varnames <- colnames(X)
  if (pr$add_null) {
    Xty <- rbind(Xty, 0)
    dm <- rbind(dm, 0)
    csdo <- c(csd, 1)
    cm <- c(cm, 0)
    if (!is.null(varnames)) varnames <- c(varnames, "null")
  }
  storage.mode(Xty) <- "double"
  raw <- .fit_ss(A, type, g, cmo, rep(1, T), Xty, dm, yty, rep(n, T), var_y, pr, L,
                 scaled_prior_variance, residual_variance, estimate_residual_variance,
                 residual_variance_lowerbound, residual_variance_upperbound,
                 estimate_prior_variance, estimate_prior_method, check_null_threshold,
                 prior_tol, max_iter, tol, model_init, nthreads)
  cs_fun <- function(fit) {
    if (is.null(coverage) || is.null(min_abs_corr)) return(NULL)
    susie_get_cs(fit, X = X, coverage = coverage, min_abs_corr = min_abs_corr,
                 median_abs_corr = median_abs_corr, n_purity = n_purity)
  }
  fits <- lapply(seq_len(T), function(t) {
    f <- raw[[t]]
    b <- colSums(f$alpha * f$mu)
    bs <- (b / csdo)[seq_len(pd)]
    Xr <- drop(X %*% bs) - sum(cm[seq_len(pd)] * bs)
    icpt <- if (intercept) mean_y[t] - sum(cm * (b / csdo)) else 0
    fitted <- if (intercept) Xr + mean_y[t] else Xr
    names(fitted) <- if (is.null(rownames(Y))) rownames(X) else rownames(Y)
    .finalize(f, "Xr", Xr, csdo, icpt, fitted, cs_fun, varnames, pr, prior_tol)
  })
  if (yt$multi) { names(fits) <- colnames(Y); fits } else fits[[1]]
}
