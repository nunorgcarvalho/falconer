#!/usr/bin/env Rscript
# Export simulated loci (sim/simulate_loci.R) for the Python benchmark (bench_python.py), and
# time the R implementations on them in the same job: susieR and the R package falconer.
#
# usage: export_loci.R --loci DIR --out DIR2 [--max-traits 8] [--max-loci N] [--susieR TRUE]
# Writes per locus  <name>.X.bin (n x p), <name>.Z.bin (p x T), <name>.Y.bin (n x T),
# <name>.pip.bin (p x T: susieR's PIPs, or falconer's without susieR), <name>.meta.txt
# (n p T, then N), all column-major doubles; and DIR2/r_timings.tsv.
suppressMessages(library(falconer))
args <- commandArgs(TRUE)
opt <- list(loci = NULL, out = NULL, `max-traits` = "8", `max-loci` = "100000", susieR = "TRUE")
i <- 1
while (i <= length(args)) { opt[[sub("^--", "", args[i])]] <- args[i + 1]; i <- i + 2 }
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "locus_ld.R"))
ref <- isTRUE(as.logical(opt$susieR)) && requireNamespace("susieR", quietly = TRUE)
quiet <- function(e) suppressWarnings(suppressMessages(e))
dir.create(opt$out, showWarnings = FALSE, recursive = TRUE)
files <- head(sort(list.files(opt$loci, pattern = "^locus.*rds$", full.names = TRUE)), as.integer(opt$`max-loci`))
wb <- function(x, f) writeBin(as.double(x), f, size = 8)
rows <- list()
for (f in files) {
  d <- locus_ld(readRDS(f))
  nm <- sub("\\.rds$", "", basename(f))
  tt <- seq_len(min(ncol(d$Z), as.integer(opt$`max-traits`)))
  X <- d$X; storage.mode(X) <- "double"
  P <- matrix(0, ncol(X), length(tt))
  for (t in tt) {
    r <- list(locus = nm, p = ncol(X), n = nrow(X), trait = t)
    if (ref) r$t_susieR <- system.time(a <- quiet(susieR::susie_rss(d$Z[, t], d$R, n = d$N[t], L = 10)))[["elapsed"]]
    r$t_falconer_rss <- system.time(b <- quiet(falconer::susie_rss(d$Z[, t], d$R, n = d$N[t], L = 10)))[["elapsed"]]
    r$t_falconer_factor <- system.time(quiet(falconer::susie_rss(d$Z[, t], X = X, n = d$N[t], L = 10)))[["elapsed"]]
    r$t_falconer_indiv <- system.time(quiet(falconer::susie(X, d$Y[, t], L = 10)))[["elapsed"]]
    r$niter <- b$niter; r$ncs <- length(b$sets$cs)
    P[, t] <- if (ref) a$pip else b$pip
    rows[[length(rows) + 1]] <- as.data.frame(r)
  }
  tb <- system.time(quiet(falconer::susie_rss(d$Z[, tt, drop = FALSE], d$R, n = d$N[tt], L = 10)))[["elapsed"]]
  for (j in (length(rows) - length(tt) + 1):length(rows)) rows[[j]]$t_falconer_batch <- tb / length(tt)
  wb(X, file.path(opt$out, paste0(nm, ".X.bin"))); wb(d$Z[, tt], file.path(opt$out, paste0(nm, ".Z.bin")))
  wb(d$Y[, tt], file.path(opt$out, paste0(nm, ".Y.bin"))); wb(P, file.path(opt$out, paste0(nm, ".pip.bin")))
  writeLines(c(paste(nrow(X), ncol(X), length(tt)), paste(sprintf("%.0f", d$N[tt]), collapse = " ")),
             file.path(opt$out, paste0(nm, ".meta.txt")))
  cat(sprintf("%s p=%d exported\n", nm, ncol(X)))
}
write.table(do.call(rbind, rows), file.path(opt$out, "r_timings.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat("PIP reference:", if (ref) paste("susieR", as.character(packageVersion("susieR"))) else "falconer (R)", "\n")
