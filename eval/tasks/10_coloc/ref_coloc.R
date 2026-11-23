#!/usr/bin/env Rscript
# Published tool: coloc 6.0.3.  For every pair of the traits of a locus:
#   coloc.abf(D1, D2)                       single causal variant per trait
#   coloc.susie(runsusie(D1), runsusie(D2)) every pair of credible sets (runsusie once per trait)
# with D = list(beta = z / sqrt(N), varbeta = 1 / N, N, sdY = 1, type = "quant", snp, LD) and
# all other arguments at their defaults.  LD is the dense matrix written by ref_ld.R (read
# here, then deleted).
# usage: ref_coloc.R SETDIR GROUP SCRATCH OUTDIR
a <- commandArgs(TRUE)
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "fmio.R"))
suppressMessages({library(coloc); library(susieR)})
quiet <- function(e) suppressWarnings(suppressMessages(e))
pp <- paste0("PP.H", 0:4, ".abf")
loci <- group_loci(a[1], a[2])
for (l in loci$locus) {
  z <- read_z(file.path(a[1], l)); N <- fread(file.path(a[1], l, "traits.tsv"))
  snp <- z$SNP; p <- length(snp); tr <- N$trait
  f <- file.path(a[3], paste0(l, ".ld.bin")); R <- read_ld(f, snp); file.remove(f)
  D <- lapply(seq_along(tr), function(t) list(beta = z[[tr[t]]] / sqrt(N$N[t]), varbeta = rep(1 / N$N[t], p), N = N$N[t],
                                               sdY = 1, type = "quant", snp = snp))
  prs <- t(combn(length(tr), 2))
  t0 <- proc.time()[["elapsed"]]
  abf <- rbindlist(lapply(seq_len(nrow(prs)), function(k) {
    invisible(capture.output(x <- quiet(coloc.abf(D[[prs[k, 1]]], D[[prs[k, 2]]]))))
    data.table(locus = l, trait1 = tr[prs[k, 1]], trait2 = tr[prs[k, 2]], nsnps = x$summary[["nsnps"]], t(x$summary[pp]))
  }))
  setnames(abf, pp, paste0("PP.H", 0:4))
  fwrite(abf, file.path(a[4], paste0(l, ".coloc_abf.tsv")), sep = "\t")
  t1 <- proc.time()[["elapsed"]]
  S <- lapply(D, function(d) quiet(runsusie(c(d, list(LD = R)))))
  t2 <- proc.time()[["elapsed"]]
  cs <- rbindlist(lapply(seq_len(nrow(prs)), function(k) {
    x <- quiet(coloc.susie(S[[prs[k, 1]]], S[[prs[k, 2]]]))
    if (is.data.table(x) || is.null(x$summary)) return(NULL)
    s <- x$summary
    data.table(locus = l, trait1 = tr[prs[k, 1]], trait2 = tr[prs[k, 2]], idx1 = s$idx1, idx2 = s$idx2, hit1 = s$hit1, hit2 = s$hit2,
               nsnps = s$nsnps, as.data.table(s)[, pp, with = FALSE])
  }))
  if (!nrow(cs)) cs <- data.table(locus = character(0), trait1 = character(0), trait2 = character(0), idx1 = integer(0), idx2 = integer(0),
                                  hit1 = character(0), hit2 = character(0), nsnps = integer(0), matrix(numeric(0), 0, 5, dimnames = list(NULL, pp)))
  setnames(cs, pp, paste0("PP.H", 0:4))
  fwrite(cs, file.path(a[4], paste0(l, ".coloc_susie.tsv")), sep = "\t")
  cat(sprintf("%s: p = %d; coloc.abf %.1f s; runsusie %.1f s (iterations %s; converged %s; credible sets %s); coloc.susie %.1f s, %d rows\n", l, p,
              t1 - t0, t2 - t1, paste(sapply(S, `[[`, "niter"), collapse = " "), paste(as.integer(sapply(S, `[[`, "converged")), collapse = ""),
              paste(sapply(S, function(s) length(s$sets$cs)), collapse = " "), proc.time()[["elapsed"]] - t2, nrow(cs)))
}
