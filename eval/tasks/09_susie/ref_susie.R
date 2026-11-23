#!/usr/bin/env Rscript
# Published tool: susieR::susie_rss(z, R, n = N, L = 10), all other arguments at their
# defaults, one fit per (locus, trait).  R is the dense LD matrix written by ref_ld.R
# (read here, then deleted).
# usage: ref_susie.R SETDIR GROUP SCRATCH OUTDIR
a <- commandArgs(TRUE)
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "fmio.R"))
suppressMessages(library(susieR))
loci <- group_loci(a[1], a[2])
for (l in loci$locus) {
  z <- read_z(file.path(a[1], l)); N <- fread(file.path(a[1], l, "traits.tsv"))
  snp <- z$SNP
  f <- file.path(a[3], paste0(l, ".ld.bin")); R <- read_ld(f, snp); file.remove(f)
  pip <- data.table(SNP = snp); cs <- list(); t0 <- proc.time()[["elapsed"]]
  for (t in N$trait) {
    w <- character(0)
    fit <- withCallingHandlers(susie_rss(z[[t]], R, n = N$N[N$trait == t], L = 10),
                               warning = function(e) { w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") },
                               message = function(e) invokeRestart("muffleMessage"))
    pip[[t]] <- as.numeric(fit$pip)
    s <- fit$sets
    for (k in seq_along(s$cs)) cs[[length(cs) + 1]] <- data.table(
      locus = l, trait = t, cs = names(s$cs)[k], size = length(s$cs[[k]]), coverage = s$coverage[k],
      min_abs_corr = s$purity[k, 1], mean_abs_corr = s$purity[k, 2], median_abs_corr = s$purity[k, 3],
      variants = paste(snp[sort(s$cs[[k]])], collapse = ","))
    cat(sprintf("%s %s: %d iterations, converged %s, %d credible sets%s\n", l, t, fit$niter, fit$converged, length(s$cs),
                if (length(w)) paste0("; warnings: ", paste(unique(w), collapse = " | ")) else ""))
  }
  fwrite(pip, file.path(a[4], paste0(l, ".pip.tsv.gz")), sep = "\t")
  cs <- if (length(cs)) rbindlist(cs) else data.table(locus = character(0), trait = character(0), cs = character(0), size = integer(0),
            coverage = numeric(0), min_abs_corr = numeric(0), mean_abs_corr = numeric(0), median_abs_corr = numeric(0), variants = character(0))
  fwrite(cs, file.path(a[4], paste0(l, ".cs.tsv")), sep = "\t")
  cat(sprintf("%s: p = %d, %.1f s\n", l, length(snp), proc.time()[["elapsed"]] - t0))
}
