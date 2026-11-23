# SuSiE-based colocalisation with the semantics and outputs of coloc (>= 5.2):
# runsusie(), coloc.susie(), coloc.bf_bf(); plus coloc_susie_multi() for all pairs of
# many traits.  See src/coloc.c for what is done differently.

.logsum <- function(x) { m <- max(x); m + log(sum(exp(x - m))) }
.logdiff <- function(x, y) { m <- pmax(x, y); m + log(pmax(exp(x - m) - exp(y - m), 0)) }
.rowlogsum <- function(M) { m <- apply(M, 1, max); m + log(rowSums(exp(M - m))) }

.logbf_to_pp <- function(bf, pi, last_is_null) {
  n <- if (last_is_null) ncol(bf) - 1 else ncol(bf)
  if (length(pi) == 1) {
    if (pi > 1 / n) pi <- 1 / n
    pi <- if (last_is_null) c(rep(pi, n), 1 - n * pi) else rep(pi, n)
  }
  if (any(pi == 0)) { pi[pi == 0] <- 1e-16; pi <- pi / sum(pi) }
  if (last_is_null) bf <- bf - bf[, ncol(bf)]
  priors <- matrix(log(pi), nrow(bf), ncol(bf), byrow = TRUE)
  x <- bf + priors
  exp(x - .rowlogsum(x))
}

# PP.H0..H4 for all pairs from per-set and per-pair log sums (coloc:::combine.abf)
.combine_abf_pairs <- function(ls1, ls2, ls12, p1, p2, p12) {
  lH1 <- log(p1) + ls1
  lH2 <- log(p2) + ls2
  lH3 <- log(p1) + log(p2) + .logdiff(ls1 + ls2, ls12)
  lH4 <- log(p12) + ls12
  all <- cbind(0, lH1, lH2, lH3, lH4)
  m <- apply(all, 1, max)
  den <- m + log(rowSums(exp(all - m)))
  pp <- exp(all - den)
  colnames(pp) <- paste0("PP.H", 0:4, ".abf")
  pp
}

#' Colocalisation of two sets of log Bayes factors (coloc::coloc.bf_bf)
#'
#' Same arguments and output as \code{coloc::coloc.bf_bf}; all pairs of rows are
#' evaluated together instead of in a loop.
coloc.bf_bf <- function(bf1, bf2, p1 = 1e-4, p2 = 1e-4, p12 = 5e-6, overlap.min = 0.5,
                        trim_by_posterior = TRUE, prior_weights1 = NULL, prior_weights2 = NULL,
                        nthreads = 0) {
  i <- j <- idx1 <- idx2 <- NULL
  if ((length(p1) != 1 || length(p2) != 1 || length(p12) != 1) &&
      (!is.null(prior_weights1) || !is.null(prior_weights2)))
    stop("Prior weights can only be used with single values of the prior parameters.")
  if (!is.null(prior_weights1) && any(is.na(prior_weights1) | (prior_weights1 <= 0)))
    stop("prior_weights1 must contain non-NA/non-negative weights.")
  if (!is.null(prior_weights2) && any(is.na(prior_weights2) | (prior_weights2 <= 0)))
    stop("prior_weights2 must contain non-NA/non-negative weights.")
  if (is.vector(bf1)) bf1 <- matrix(bf1, nrow = 1, dimnames = list(NULL, names(bf1)))
  if (is.vector(bf2)) bf2 <- matrix(bf2, nrow = 1, dimnames = list(NULL, names(bf2)))
  if (!is.null(prior_weights1) && ncol(bf1) != length(prior_weights1))
    stop("Length of prior_weights1 must match size of dataset 1")
  if (!is.null(prior_weights2) && ncol(bf2) != length(prior_weights2))
    stop("Length of prior_weights2 must match size of dataset 2")
  todo <- data.table::as.data.table(expand.grid(i = 1:nrow(bf1), j = 1:nrow(bf2)))
  isnps <- setdiff(intersect(colnames(bf1), colnames(bf2)), "null")
  if (!length(isnps)) return(data.table::data.table(nsnps = NA))
  nulllast <- function(m) m[, c(setdiff(colnames(m), "null"), "null"), drop = FALSE]
  if ("null" %in% colnames(bf1)) bf1 <- nulllast(bf1) - matrix(bf1[, "null"], nrow(bf1), ncol(bf1))
  if ("null" %in% colnames(bf2)) bf2 <- nulllast(bf2) - matrix(bf2[, "null"], nrow(bf2), ncol(bf2))
  pp1 <- .logbf_to_pp(bf1, p1, last_is_null = "null" %in% colnames(bf1))
  pp2 <- .logbf_to_pp(bf2, p2, last_is_null = "null" %in% colnames(bf2))
  ph0.1 <- if ("null" %in% colnames(pp1)) pp1[, "null"] else 1 - rowSums(pp1)
  ph0.2 <- if ("null" %in% colnames(pp2)) pp2[, "null"] else 1 - rowSums(pp2)
  prop1 <- rowSums(pp1[, isnps, drop = FALSE]) / rowSums(pp1[, setdiff(colnames(pp1), "null"), drop = FALSE])
  prop2 <- rowSums(pp2[, isnps, drop = FALSE]) / rowSums(pp2[, setdiff(colnames(pp2), "null"), drop = FALSE])
  if (trim_by_posterior == TRUE) {
    drop <- prop1[todo$i] < overlap.min | prop2[todo$j] < overlap.min
    if (all(drop)) {
      warning("snp overlap too small between datasets: too few snps with high posterior in one trait represented in other")
      return(list(summary = cbind(
        data.table::data.table(nsnps = length(isnps),
                               hit1 = colnames(pp1)[apply(pp1, 1, which.max)][todo$i],
                               hit2 = colnames(pp2)[apply(pp2, 1, which.max)][todo$j],
                               PP.H0.abf = pmin(ph0.1[todo$i], ph0.2[todo$j]),
                               PP.H1.abf = NA, PP.H2.abf = NA, PP.H3.abf = NA, PP.H4.abf = NA),
        todo[, list(idx1 = i, idx2 = j)])))
    }
    if (any(drop)) todo <- todo[!drop, , drop = FALSE]
  }
  if (length(p12) > 1 && (length(isnps) != ncol(bf1) || length(isnps) != ncol(bf2)))
    stop("p12 must have length 1 or equal length to p1 and p2, but different numbers of snps between datasets")
  if (!identical(colnames(bf1), isnps)) {
    keep <- match(isnps, colnames(bf1))
    prior_weights1 <- prior_weights1[keep]
    bf1 <- bf1[, keep, drop = FALSE]
    if (length(p1) > 1) p1 <- p1[keep]
  }
  if (!identical(colnames(bf2), isnps)) {
    keep <- match(isnps, colnames(bf2))
    prior_weights2 <- prior_weights2[keep]
    bf2 <- bf2[, keep, drop = FALSE]
    if (length(p2) > 1) p2 <- p2[keep]
  }
  if (length(p12) == 1 && (length(p1) > 1 || length(p2) > 1)) {
    c12 <- p12 / min(p1) / min(p2)
    p12 <- p1 * p2 * c12
  }
  storage.mode(bf1) <- storage.mode(bf2) <- "double"
  # per-variant prior terms: with scalar priors and no weights this is coloc's
  # combine.abf; otherwise combine_abf_weighted (weights) / vector priors
  weighted <- !is.null(prior_weights1) || !is.null(prior_weights2)
  Q <- length(isnps)
  if (weighted) {
    p1v <- if (is.null(prior_weights1)) rep(p1, Q) else Q * p1 * prior_weights1 / sum(prior_weights1)
    p2v <- if (is.null(prior_weights2)) rep(p2, Q) else Q * p2 * prior_weights2 / sum(prior_weights2)
    p12v <- p1v * p2v * (p12 / (p1 * p2))
  }
  ui <- sort(unique(todo$i)); uj <- sort(unique(todo$j))
  A <- bf1[ui, , drop = FALSE]; B <- bf2[uj, , drop = FALSE]
  S12 <- .Call(fm_pair_logsum, A, B, as.integer(nthreads))          # logsum(l1 + l2), all pairs
  ii <- match(todo$i, ui); jj <- match(todo$j, uj)
  ls12 <- S12[cbind(ii, jj)]
  if (!weighted && length(p1) == 1 && length(p2) == 1 && length(p12) == 1) {
    pp <- .combine_abf_pairs(.rowlogsum(A)[ii], .rowlogsum(B)[jj], ls12, p1, p2, p12)
  } else {
    if (!weighted) { p1v <- rep_len(p1, Q); p2v <- rep_len(p2, Q); p12v <- rep_len(p12, Q) }
    Aw <- t(t(A) + log(p1v)); Bw <- t(t(B) + log(p2v))
    l1 <- .rowlogsum(Aw)[ii]; l2 <- .rowlogsum(Bw)[jj]
    l12w <- .Call(fm_pair_logsum, Aw, Bw, as.integer(nthreads))[cbind(ii, jj)]
    l4 <- .Call(fm_pair_logsum, t(t(A) + log(p12v)), B, as.integer(nthreads))[cbind(ii, jj)]
    if (weighted) {
      all <- cbind(0, l1, l2, .logdiff(l1 + l2, l12w), l4)
    } else {
      # coloc::combine.abf with vector p1, p2, p12 (element-wise recycling of log(p) + logsum)
      stop("vector-valued p1/p2/p12 are not supported by falconer::coloc.bf_bf; use coloc::coloc.bf_bf")
    }
    m <- apply(all, 1, max)
    pp <- exp(all - (m + log(rowSums(exp(all - m)))))
    colnames(pp) <- paste0("PP.H", 0:4, ".abf")
  }
  # per-variant PP.H4 for each pair
  PP <- exp(bf1[todo$i, , drop = FALSE] + bf2[todo$j, , drop = FALSE] - ls12)
  bad <- which(apply(is.na(PP), 1, all))
  if (length(bad)) pp[bad, ] <- rep(c(1, 0, 0, 0, 0), each = length(bad))
  hit1 <- isnps[apply(bf1, 1, which.max)][todo$i]
  hit2 <- isnps[apply(bf2, 1, which.max)][todo$j]
  results <- data.table::data.table(nsnps = Q, hit1 = hit1, hit2 = hit2)
  results <- cbind(results, data.table::as.data.table(pp))
  PP <- data.table::as.data.table(t(PP))
  colnames(PP) <- if (nrow(todo) > 1) paste0("SNP.PP.H4.row", 1:nrow(todo)) else "SNP.PP.H4.abf"
  results <- cbind(results, todo[, list(idx1 = i, idx2 = j)])
  PP <- cbind(data.table::data.table(snp = isnps), PP)
  list(summary = results, results = PP,
       priors = if (length(p1) == 1 && length(p2) == 1 && length(p12) == 1) c(p1 = p1, p2 = p2, p12 = p12)
                else list(p1 = p1, p2 = p2, p12 = p12))
}

.check_dataset_susie <- function(d, suffix) {
  if (requireNamespace("coloc", quietly = TRUE)) {
    coloc::check_dataset(d, suffix, req = c("beta", "varbeta", "LD", "snp", "N"))
  } else {
    miss <- setdiff(c("beta", "varbeta", "LD", "snp", "N"), names(d))
    if (length(miss)) stop("dataset ", suffix, ": missing required element(s) ", paste(miss, collapse = ", "))
    if (any(duplicated(d$snp))) stop("dataset ", suffix, ": duplicated snps found")
  }
  LD <- d$LD
  if (!is.matrix(LD)) stop("LD must be of class matrix")
  if (nrow(LD) != ncol(LD)) stop("LD not square")
  if (!identical(colnames(LD), rownames(LD))) stop("LD rownames != colnames")
  if (length(setdiff(d$snp, colnames(LD)))) stop("colnames in LD do not contain all SNPs")
}

.susie_setld <- function(s, ld) {
  stmp <- lapply(s, names)
  if (!length(stmp)) return(0)
  if (length(stmp) == 1) return(matrix(0, 1, 1, dimnames = list(names(stmp), names(stmp))))
  sld <- matrix(0, length(stmp), length(stmp), dimnames = list(names(stmp), names(stmp)))
  for (i in 2:length(stmp)) for (j in 1:(i - 1))
    sld[i, j] <- if (length(stmp[[i]]) && length(stmp[[j]])) max(ld[stmp[[i]], stmp[[j]]]^2, na.rm = TRUE) else 0
  sld
}

#' Run SuSiE on a coloc dataset (coloc::runsusie)
#'
#' Same arguments and output as \code{coloc::runsusie}, with the fit done by
#' \code{falconer::susie_rss}.  The LD matrix is not copied when it is already in the order
#' of \code{d$snp}.
runsusie <- function(d, suffix = 1, maxit = 100, repeat_until_convergence = TRUE, s_init = NULL, ...) {
  .check_dataset_susie(d, suffix)
  z <- if (!("z" %in% names(d))) d$beta / sqrt(d$varbeta) else d$z
  LD <- if (identical(colnames(d$LD), d$snp)) d$LD else d$LD[d$snp, d$snp]
  names(z) <- d$snp
  snp <- d$snp
  susie_args <- list(...)
  if ("max_iter" %in% names(susie_args)) {
    maxit <- susie_args$max_iter
    susie_args <- susie_args[setdiff(names(susie_args), "max_iter")]
  }
  if (!("n" %in% names(susie_args))) susie_args <- c(list(n = d$N), susie_args)
  converged <- FALSE
  while (!converged) {
    message("running max iterations: ", maxit)
    res <- withCallingHandlers(
      do.call(susie_rss, c(list(z = z, R = LD, max_iter = maxit), susie_args)),
      warning = function(w) if (grepl("did not converge", conditionMessage(w))) invokeRestart("muffleWarning"))
    converged <- res$converged
    message("\tconverged: ", converged)
    if (!converged && repeat_until_convergence == FALSE)
      stop("susie_rss() did not converge in ", maxit, " iterations. Try running with run_until_convergence=TRUE")
    if (!converged) maxit <- maxit * 100
  }
  colnames(res$lbf_variable) <- c(snp, "null")[1:ncol(res$lbf_variable)]
  colnames(res$alpha) <- c(snp, "null")[1:ncol(res$alpha)]
  names(res$pip) <- snp
  if (length(res$sets$cs)) res$sets$cs <- lapply(res$sets$cs, function(x) { names(x) <- snp[x]; x })
  res$sld <- .susie_setld(res$sets$cs, LD)
  res$pruned <- FALSE
  res
}

#' Colocalisation with SuSiE (coloc::coloc.susie)
#'
#' Same arguments and output as \code{coloc::coloc.susie}.
coloc.susie <- function(dataset1, dataset2, back_calculate_lbf = FALSE, susie.args = list(), ...) {
  idx1 <- idx2 <- NULL
  s1 <- if ("susie" %in% class(dataset1)) dataset1 else do.call("runsusie", c(list(d = dataset1, suffix = 1), susie.args))
  s2 <- if ("susie" %in% class(dataset2)) dataset2 else do.call("runsusie", c(list(d = dataset2, suffix = 2), susie.args))
  cs1 <- s1$sets
  cs2 <- s2$sets
  if (is.null(cs1$cs) || is.null(cs2$cs) || length(cs1$cs) == 0 || length(cs2$cs) == 0) {
    warning("at least one dataset has no credible sets, nothing to colocalise")
    return(data.table::data.table(nsnps = NA))
  }
  bf1 <- s1$lbf_variable[cs1$cs_index, , drop = FALSE]
  bf2 <- s2$lbf_variable[cs2$cs_index, , drop = FALSE]
  ret <- coloc.bf_bf(bf1, bf2, ...)
  ret$summary[, idx1 := cs1$cs_index[idx1]]
  ret$summary[, idx2 := cs2$cs_index[idx2]]
  ret
}

#' SuSiE colocalisation for all pairs of many traits
#'
#' \code{fits}: named list of SuSiE fits (from \code{runsusie} / \code{susie_rss}) over the
#' same variants.  Every credible set of every trait is compared with every credible set
#' of every other trait in one pass.  Each row of the result equals the corresponding row
#' of \code{coloc.susie(fits[[trait1]], fits[[trait2]])$summary}.
#' @return data.table: trait1, trait2, nsnps, hit1, hit2, PP.H0.abf..PP.H4.abf, idx1, idx2
coloc_susie_multi <- function(fits, p1 = 1e-4, p2 = 1e-4, p12 = 5e-6, overlap.min = 0.5,
                              trim_by_posterior = TRUE, nthreads = 0) {
  nm <- names(fits)
  if (is.null(nm)) nm <- paste0("trait", seq_along(fits))
  cols <- colnames(fits[[1]]$lbf_variable)
  if (is.null(cols)) stop("fits must have variant names (colnames of lbf_variable)")
  for (f in fits) if (!identical(colnames(f$lbf_variable), cols))
    stop("all fits must be over the same variants in the same order")
  tr <- integer(0); idx <- integer(0)
  for (t in seq_along(fits)) {
    ci <- fits[[t]]$sets$cs_index
    if (length(ci)) { tr <- c(tr, rep(t, length(ci))); idx <- c(idx, ci) }
  }
  if (length(unique(tr)) < 2) return(data.table::data.table())
  BF <- do.call(rbind, lapply(seq_along(fits), function(t)
    fits[[t]]$lbf_variable[fits[[t]]$sets$cs_index, , drop = FALSE]))
  has_null <- "null" %in% cols
  if (has_null) BF <- BF[, c(setdiff(cols, "null"), "null"), drop = FALSE] - BF[, "null"]
  isnps <- setdiff(colnames(BF), "null")
  # the trim_by_posterior test: all variants are shared, so prop = 1 for every set
  A <- BF[, isnps, drop = FALSE]
  storage.mode(A) <- "double"
  S <- .Call(fm_pair_logsum, A, A, as.integer(nthreads))
  pr <- which(outer(tr, tr, "<"), arr.ind = TRUE)
  pr <- pr[order(tr[pr[, 1]], tr[pr[, 2]], pr[, 2], pr[, 1]), , drop = FALSE]
  ls <- .rowlogsum(A)
  pp <- .combine_abf_pairs(ls[pr[, 1]], ls[pr[, 2]], S[pr], p1, p2, p12)
  hit <- isnps[apply(A, 1, which.max)]
  out <- data.table::data.table(trait1 = nm[tr[pr[, 1]]], trait2 = nm[tr[pr[, 2]]], nsnps = length(isnps),
                                hit1 = hit[pr[, 1]], hit2 = hit[pr[, 2]])
  cbind(out, data.table::as.data.table(pp), data.table::data.table(idx1 = idx[pr[, 1]], idx2 = idx[pr[, 2]]))
}

#' runsusie() for many traits that share one LD matrix
#'
#' @param Z p x T matrix of z-scores (columns = traits), \code{LD} the p x p LD matrix,
#'   \code{N} sample sizes (length 1 or T).  Other arguments as \code{runsusie}.
#' @return named list of T fits, each identical in content to
#'   \code{runsusie(list(z = Z[, t], LD = LD, N = N[t], ...))}.
runsusie_multi <- function(Z, LD, N, snp = rownames(Z), maxit = 100, repeat_until_convergence = TRUE, ...) {
  if (is.null(snp)) snp <- colnames(LD)
  if (is.null(snp)) stop("variant names are required (rownames(Z) or colnames(LD))")
  if (!identical(colnames(LD), snp)) LD <- LD[snp, snp]
  T <- ncol(Z)
  N <- rep_len(N, T)
  fits <- withCallingHandlers(susie_rss(Z, LD, n = N, max_iter = maxit, ...),
    warning = function(w) if (grepl("did not converge", conditionMessage(w))) invokeRestart("muffleWarning"))
  for (t in seq_len(T)) {
    res <- fits[[t]]
    mi <- maxit
    while (!res$converged) {
      if (!repeat_until_convergence)
        stop("susie_rss() did not converge in ", mi, " iterations. Try running with run_until_convergence=TRUE")
      mi <- mi * 100
      res <- withCallingHandlers(susie_rss(Z[, t], LD, n = N[t], max_iter = mi, ...),
        warning = function(w) if (grepl("did not converge", conditionMessage(w))) invokeRestart("muffleWarning"))
    }
    colnames(res$lbf_variable) <- c(snp, "null")[1:ncol(res$lbf_variable)]
    colnames(res$alpha) <- c(snp, "null")[1:ncol(res$alpha)]
    names(res$pip) <- snp
    if (length(res$sets$cs)) res$sets$cs <- lapply(res$sets$cs, function(x) { names(x) <- snp[x]; x })
    res$sld <- .susie_setld(res$sets$cs, LD)
    res$pruned <- FALSE
    fits[[t]] <- res
  }
  if (is.null(names(fits))) names(fits) <- paste0("trait", seq_len(T))
  fits
}
