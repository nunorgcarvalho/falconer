#!/usr/bin/env Rscript
# Turn the benchmark TSVs of one run (bench_susie.R / bench_coloc.R)
# into the markdown tables of the README.
# usage: summarize.R RESULTS_DIR > results.md
args <- commandArgs(TRUE)
dir <- args[1]
rd <- function(f) if (file.exists(file.path(dir, f))) read.delim(file.path(dir, f), stringsAsFactors = FALSE) else NULL
f1 <- function(x) formatC(x, format = "f", digits = 1)
f2 <- function(x) formatC(x, format = "f", digits = 2)
f3 <- function(x) formatC(x, format = "f", digits = 3)
pct <- function(a, b) sprintf("%d / %d", a, b)

cat("## SuSiE fine-mapping: falconer vs susieR 2.0.0\n\n")
cat("Seconds per fit (mean over fits); `batched` = all traits of a locus in one call, per trait.\n\n")
cat("| mode | threads | p | fits | susieR | falconer | speed-up | falconer batched | speed-up | identical CS | equivalent CS | same #iter | max PIP diff |\n")
cat("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
for (spec in list(c("rss", "susie_rss.t1.tsv", 1), c("rss", "susie_rss.t8.tsv", 8), c("rss, big", "susie_rss_big.t1.tsv", 1),
                  c("rss, big", "susie_rss_big.t8.tsv", 8), c("rss, mismatched LD", "susie_rss_ref.t1.tsv", 1),
                  c("rss, LD as genotype factor", "susie_rss_factor.t1.tsv", 1), c("individual-level", "susie_indiv.t1.tsv", 1),
                  c("individual-level", "susie_indiv.t8.tsv", 8), c("rss, 200 traits", "susie_rss_many.t1.tsv", 1),
                  c("rss, 200 traits", "susie_rss_many.t8.tsv", 8))) {
  x <- rd(spec[2]); if (is.null(x)) next
  x <- x[!is.na(x$t_ref), ]
  for (p in sort(unique(x$p))) {
    y <- x[x$p == p, ]
    cat(sprintf("| %s | %s | %d | %d | %s | %s | %sx | %s | %sx | %s | %s | %s | %.1e |\n", spec[1], spec[3], p, nrow(y),
                f2(mean(y$t_ref)), f3(mean(y$t_fast)), f1(sum(y$t_ref) / sum(y$t_fast)),
                if (!is.null(y$t_fast_batch)) f3(mean(y$t_fast_batch)) else "-",
                if (!is.null(y$t_fast_batch)) f1(sum(y$t_ref) / sum(y$t_fast_batch)) else "-",
                pct(sum(y$same_cs), nrow(y)), pct(sum(y$equiv_cs), nrow(y)), pct(sum(y$niter_ref == y$niter_fast), nrow(y)),
                max(y$max_pip_diff)))
  }
}
x <- rd("susie_rss.t1.tsv")
if (!is.null(x)) {
  cat(sprintf("\nMatrix products per fit (p x p or n x p passes), `rss` mode: falconer mean %.1f (median %d); susieR performs (3L+1) = 31 per iteration with L = 10, i.e. mean %.0f over the same fits.\n",
              mean(x$n_products), as.integer(median(x$n_products)), mean(31 * x$niter_ref, na.rm = TRUE)))
}

x <- rd("coloc.t1.tsv"); x8 <- rd("coloc.t8.tsv")
if (!is.null(x)) {
  cat("\n## SuSiE colocalization of all trait pairs at a locus: falconer vs coloc 6.0.3\n\n")
  cat("8 traits per locus (28 trait pairs, up to 10 credible sets per trait). Seconds per locus.\n\n")
  cat("| threads | p | loci | coloc: runsusie | coloc: coloc.susie | falconer drop-in (runsusie + coloc.susie) | speed-up | falconer batched (runsusie_multi + coloc_susie_multi) | speed-up | max abs PP diff | rows identical | rows equivalent |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
  for (z in list(list(x, 1), list(x8, 8))) {
    y0 <- z[[1]]; if (is.null(y0)) next
    for (p in sort(unique(y0$p))) {
      y <- y0[y0$p == p, ]
      cat(sprintf("| %d | %d | %d | %s | %s | %s | %sx | %s | %sx | %.1e | %s | %s |\n", z[[2]], p, nrow(y), f2(mean(y$t_ref_susie)), f2(mean(y$t_ref_coloc)),
                  f2(mean(y$t_fast_susie + y$t_fast_coloc)), f1(sum(y$t_ref_susie + y$t_ref_coloc) / sum(y$t_fast_susie + y$t_fast_coloc)),
                  f3(mean(y$t_batch_susie + y$t_batch_coloc)), f1(sum(y$t_ref_susie + y$t_ref_coloc) / sum(y$t_batch_susie + y$t_batch_coloc)),
                  max(y$maxdiff_dropin, y$maxdiff_batch), pct(sum(y$same_dropin == 1 & y$same_batch == 1), nrow(y)),
                  pct(sum(y$equiv_dropin == 1 & y$equiv_batch == 1), nrow(y))))
    }
  }
}

