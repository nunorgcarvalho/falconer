#!/usr/bin/env Rscript
# Benchmark falconer against susieR on simulated loci (sim/simulate_loci.R), trait by trait,
# and check that the two give the same fit.
#
# usage: bench_susie.R --loci DIR --out FILE.tsv --mode rss|rss_ref|rss_factor|indiv
#                      [--only ref|fast|both] [--max-traits K] [--L 10] [--batch TRUE]
# Modes:  rss        susie_rss(z, R, n)             in-sample LD matrix
#         rss_ref    susie_rss(z, R_ref, n)         LD from half the panel (mismatch)
#         rss_factor susie_rss(z, X = X, n)         LD given as a genotype factor
#         indiv      susie(X, y)                    individual-level data
suppressMessages(library(falconer))
args <- commandArgs(TRUE)
opt <- list(loci = NULL, out = NULL, mode = "rss", only = "both", `max-traits` = "100", L = "10",
            batch = "TRUE", `max-loci` = "100000", `ref-traits` = "100000")
i <- 1
while (i <= length(args)) { opt[[sub("^--", "", args[i])]] <- args[i + 1]; i <- i + 2 }
src <- function(f) source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), f))
if (opt$only != "fast") suppressMessages(library(susieR))
src("../tests/compare_fits.R")
src("locus_ld.R")
options(falconer.stats = TRUE)
files <- head(sort(list.files(opt$loci, pattern = "^locus.*rds$", full.names = TRUE)), as.integer(opt$`max-loci`))
L <- as.integer(opt$L)
quiet <- function(e) suppressWarnings(suppressMessages(e))
run <- function(pkg, d, t) {
  ns <- asNamespace(pkg)
  switch(opt$mode,
         rss = ns$susie_rss(d$Z[, t], d$R, n = d$N[t], L = L),
         rss_ref = ns$susie_rss(d$Z[, t], d$R_ref, n = d$N[t], L = L),
         rss_factor = ns$susie_rss(d$Z[, t], X = d$X, n = d$N[t], L = L),
         indiv = ns$susie(d$X, d$Y[, t], L = L))
}
run_batch <- function(d, tt) switch(opt$mode,
  rss = falconer::susie_rss(d$Z[, tt, drop = FALSE], d$R, n = d$N[tt], L = L),
  rss_ref = falconer::susie_rss(d$Z[, tt, drop = FALSE], d$R_ref, n = d$N[tt], L = L),
  rss_factor = falconer::susie_rss(d$Z[, tt, drop = FALSE], X = d$X, n = d$N[tt], L = L),
  indiv = falconer::susie(d$X, d$Y[, tt, drop = FALSE], L = L))
rows <- list()
for (f in files) {
  d <- locus_ld(readRDS(f), ref = opt$mode == "rss_ref")
  tt <- seq_len(min(ncol(d$Z), as.integer(opt$`max-traits`)))
  p <- ncol(d$X)
  fits_fast <- list()
  for (t in tt) {
    r <- list(locus = basename(f), mode = opt$mode, p = p, n_panel = nrow(d$X), trait = t,
              n_causal = length(d$truth[[t]]$causal))
    do_ref <- opt$only != "fast" && t <= as.integer(opt$`ref-traits`)
    if (do_ref) {
      r$t_ref <- system.time(a <- quiet(run("susieR", d, t)))[["elapsed"]]
      r$niter_ref <- a$niter; r$conv_ref <- a$converged; r$ncs_ref <- length(a$sets$cs)
    }
    if (opt$only != "ref") {
      r$t_fast <- system.time(b <- quiet(run("falconer", d, t)))[["elapsed"]]
      r$niter_fast <- b$niter; r$conv_fast <- b$converged; r$ncs_fast <- length(b$sets$cs)
      r$n_products <- attr(b, "falconer")$n_products; r$n_ser_eval <- attr(b, "falconer")$n_ser_evaluations
      fits_fast[[t]] <- b
    }
    if (opt$only == "both" && do_ref) {
      cm <- cmp_fit(a, b, quiet = TRUE)
      same_len <- a$niter == b$niter
      r$same_cs <- identical(unname(lapply(a$sets$cs, unname)), unname(lapply(b$sets$cs, unname)))
      # "equivalent": the same sets up to exchanging variants that are in perfect LD with
      # each other (their posterior weights are exactly tied; see README, "Ties")
      r$equiv_cs <- r$same_cs || (length(a$sets$cs) == length(b$sets$cs) && setequal(names(a$sets$cs), names(b$sets$cs)) &&
        all(vapply(names(a$sets$cs), function(nm) {
          x <- a$sets$cs[[nm]]; y <- b$sets$cs[[nm]]
          ox <- setdiff(x, y); oy <- setdiff(y, x)
          if (length(ox) != length(oy)) return(FALSE)
          if (!length(ox)) return(TRUE)
          C <- abs(crossprod(scale(d$X[, ox, drop = FALSE]), scale(d$X[, oy, drop = FALSE]))) / (nrow(d$X) - 1)
          all(apply(C, 1, max) > 1 - 1e-9) && all(apply(C, 2, max) > 1 - 1e-9)
        }, logical(1))))
      r$max_pip_diff <- max(abs(a$pip - b$pip))
      r$max_alpha_diff <- if (same_len || TRUE) max(abs(a$alpha - b$alpha)) else NA
      r$max_lbf_diff <- max(abs(a$lbf_variable - b$lbf_variable))
      r$elbo_diff <- abs(tail(a$elbo, 1) - tail(b$elbo, 1))
      r$max_rel_diff <- max(cm$res[setdiff(names(cm$res), "elbo")])
      r$pass <- cm$ok
    }
    rows[[length(rows) + 1]] <- as.data.frame(r, stringsAsFactors = FALSE)
  }
  if (isTRUE(as.logical(opt$batch)) && opt$only != "ref" && length(tt) > 1) {
    tb <- system.time(bb <- quiet(run_batch(d, tt)))[["elapsed"]]
    bd <- max(sapply(tt, function(t) max(abs(bb[[t]]$alpha - fits_fast[[t]]$alpha))))
    k <- length(rows)
    for (j in (k - length(tt) + 1):k) { rows[[j]]$t_fast_batch <- tb / length(tt); rows[[j]]$batch_vs_single <- bd }
  }
  cat(sprintf("%s p=%d: %s\n", basename(f), p, paste(sprintf("%s=%.3g", c("ref_s", "fast_s", "batch_s/trait"),
      c(if (opt$only != "fast") sum(unlist(lapply(tail(rows, length(tt)), `[[`, "t_ref"))) else NA,
        if (opt$only != "ref") sum(sapply(tail(rows, length(tt)), `[[`, "t_fast")) else NA,
        if (!is.null(rows[[length(rows)]]$t_fast_batch)) rows[[length(rows)]]$t_fast_batch else NA)), collapse = " ")))
}
all_cols <- unique(unlist(lapply(rows, names)))
tab <- do.call(rbind, lapply(rows, function(r) { r[setdiff(all_cols, names(r))] <- NA; r[all_cols] }))
write.table(tab, opt$out, sep = "\t", quote = FALSE, row.names = FALSE)
if (opt$only == "both") {
  cc <- tab[!is.na(tab$t_ref), ]
  cat(sprintf("\n%d fits compared: %d pass strict comparison, %d identical credible sets, %d equivalent (perfect-LD swaps), %d same iteration count, max PIP diff %.2e; susieR %.1fs, falconer %.1fs (%.1fx)%s\n",
              nrow(cc), sum(cc$pass), sum(cc$same_cs), sum(cc$equiv_cs), sum(cc$niter_ref == cc$niter_fast), max(cc$max_pip_diff), sum(cc$t_ref), sum(cc$t_fast),
              sum(cc$t_ref) / sum(cc$t_fast),
              if (!is.null(cc$t_fast_batch)) sprintf(", batched %.1fs (%.1fx)", sum(cc$t_fast_batch), sum(cc$t_ref) / sum(cc$t_fast_batch)) else ""))
}
