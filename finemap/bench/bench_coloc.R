#!/usr/bin/env Rscript
# Benchmark SuSiE colocalisation of all pairs of T traits at each simulated locus:
#   reference: coloc::runsusie() per trait + coloc::coloc.susie() per trait pair
#   falconer   : (a) falconer::runsusie() per trait + falconer::coloc.susie() per pair (drop-in)
#              (b) falconer::runsusie_multi() + falconer::coloc_susie_multi()       (batched)
# usage: bench_coloc.R --loci DIR --out FILE.tsv [--max-loci K] [--only ref|fast|both]
suppressMessages({library(data.table); library(falconer)})
args <- commandArgs(TRUE)
opt <- list(loci = NULL, out = NULL, `max-loci` = "100000", only = "both")
i <- 1
while (i <= length(args)) { opt[[sub("^--", "", args[i])]] <- args[i + 1]; i <- i + 2 }
src <- function(f) source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), f))
src("locus_ld.R")
quiet <- function(e) suppressWarnings(suppressMessages(e))
files <- head(sort(list.files(opt$loci, pattern = "^locus.*rds$", full.names = TRUE)), as.integer(opt$`max-loci`))
rows <- list()
for (f in files) {
  d <- locus_ld(readRDS(f))
  T <- ncol(d$Z); p <- ncol(d$X); snp <- colnames(d$X)
  D <- lapply(seq_len(T), function(t) list(beta = d$Z[, t] / sqrt(d$N[t]), varbeta = rep(1 / d$N[t], p),
                                           N = d$N[t], sdY = 1, type = "quant", snp = snp, LD = d$R, position = d$bim$bp))
  prs <- t(combn(T, 2))
  r <- list(locus = basename(f), p = p, traits = T)
  if (opt$only != "fast") {
    r$t_ref_susie <- system.time(S <- lapply(D, function(x) quiet(coloc::runsusie(x))))[["elapsed"]]
    r$t_ref_coloc <- system.time(C <- lapply(seq_len(nrow(prs)), function(k) {
      x <- quiet(coloc::coloc.susie(S[[prs[k, 1]]], S[[prs[k, 2]]]))
      if (is.list(x) && !is.data.table(x)) cbind(trait1 = paste0("trait", prs[k, 1]), trait2 = paste0("trait", prs[k, 2]), x$summary) else NULL
    }))[["elapsed"]]
    ref <- rbindlist(C)
  }
  if (opt$only != "ref") {
    r$t_fast_susie <- system.time(S2 <- lapply(D, function(x) quiet(falconer::runsusie(x))))[["elapsed"]]
    r$t_fast_coloc <- system.time(C2 <- lapply(seq_len(nrow(prs)), function(k) {
      x <- quiet(falconer::coloc.susie(S2[[prs[k, 1]]], S2[[prs[k, 2]]]))
      if (is.list(x) && !is.data.table(x)) cbind(trait1 = paste0("trait", prs[k, 1]), trait2 = paste0("trait", prs[k, 2]), x$summary) else NULL
    }))[["elapsed"]]
    fast <- rbindlist(C2)
    Z <- d$Z; rownames(Z) <- snp
    r$t_batch_susie <- system.time(S3 <- quiet(falconer::runsusie_multi(Z, d$R, d$N)))[["elapsed"]]
    r$t_batch_coloc <- system.time(M <- falconer::coloc_susie_multi(S3))[["elapsed"]]
    r$n_pairs <- nrow(M)
  }
  if (opt$only == "both") {
    key <- c("trait1", "trait2", "idx1", "idx2")
    # rows are "identical" if the same credible-set pairs are reported with the same lead
    # variants; "equivalent" if lead variants that differ are in perfect LD with each other
    # (exactly tied Bayes factors; see README, "Ties")
    cmp <- function(a, b) {
      if (nrow(a) != nrow(b)) return(c(Inf, 0, 0))
      if (nrow(a) == 0) return(c(0, 1, 1))
      setkeyv(a, key); setkeyv(b, key)
      same_idx <- identical(a$idx1, b$idx1) && identical(a$idx2, b$idx2)
      eqv <- function(x, y) all(x == y | abs(d$R[cbind(x, y)]) > 1 - 1e-9)
      c(max(abs(as.matrix(a[, paste0("PP.H", 0:4, ".abf"), with = FALSE]) - as.matrix(b[, paste0("PP.H", 0:4, ".abf"), with = FALSE]))),
        same_idx && identical(a$hit1, b$hit1) && identical(a$hit2, b$hit2),
        same_idx && eqv(a$hit1, b$hit1) && eqv(a$hit2, b$hit2))
    }
    c1 <- cmp(copy(ref), copy(fast)); c2 <- cmp(copy(ref), copy(M))
    r$rows_ref <- nrow(ref); r$maxdiff_dropin <- c1[1]; r$same_dropin <- c1[2]; r$equiv_dropin <- c1[3]; r$maxdiff_batch <- c2[1]; r$same_batch <- c2[2]; r$equiv_batch <- c2[3]
  }
  rows[[length(rows) + 1]] <- as.data.frame(r)
  cat(paste(names(r), sapply(r, function(x) if (is.numeric(x)) signif(x, 3) else x), sep = "=", collapse = " "), "\n")
}
tab <- rbindlist(rows, fill = TRUE)
fwrite(tab, opt$out, sep = "\t")
if (opt$only == "both")
  cat(sprintf("\n%d loci: reference %.1fs (susie %.1f + coloc %.1f); drop-in %.1fs; batched %.1fs.  max |PP diff| drop-in %.1e, batched %.1e; rows identical: %d, equivalent: %d of %d loci\n",
              nrow(tab), sum(tab$t_ref_susie + tab$t_ref_coloc), sum(tab$t_ref_susie), sum(tab$t_ref_coloc),
              sum(tab$t_fast_susie + tab$t_fast_coloc), sum(tab$t_batch_susie + tab$t_batch_coloc),
              max(tab$maxdiff_dropin), max(tab$maxdiff_batch), sum(tab$same_batch == 1 & tab$same_dropin == 1), sum(tab$equiv_batch == 1 & tab$equiv_dropin == 1), nrow(tab)))
