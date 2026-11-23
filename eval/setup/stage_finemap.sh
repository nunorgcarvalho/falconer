#!/bin/bash
# Stage the inputs of tasks 09_susie and 10_coloc into $EVAL/data/finemap and the simulation
# truth into tasks/{09_susie,10_coloc}/truth.   Run inside a job (R, a few minutes, < 8 GB):
#   sbatch -p short -n 1 -c 4 --mem 16G -t 30:00 -o $EVAL/logs/stage_finemap.%j.out $EVAL/setup/stage_finemap.sh
#
# Provenance.  Every locus is a window of consecutive common (MAF >= 1%) SNPs of the 1000
# Genomes Phase 3 European panel distributed with LDSC ($FALCONER_REF/LDSC/REF/1000G.EUR.QC.<chr>,
# 489 individuals), simulated by finemap/sim/simulate_loci.R: 8 traits per locus, 0-5 causal
# variants per trait (drawn partly from a pool shared between the traits of the locus), GWAS
# z-scores for a sample of N = 50k-500k whose LD equals the LD of the simulation genotypes
# (z = sqrt(N) R b + noise with covariance R), per-variant non-centrality 25-400.
#
#   set   group     loci                         simulation (seed)                      genotypes given to the tools
#   dev   insample  chr6_001-006, chr11_001-006  $FM/finemap/work/loci/std (seed = chr)   the 489 simulation genotypes (LD exact)
#   test  insample  chr16_001-006                $FM/finemap/work/loci/std (seed 16)      the 489 simulation genotypes
#   test  refpanel  ref_chr3_001-006             made here: chr 3, seed 9003              a random half (244) of the panel: LD mismatch
#   test  n3000     n3000_chr6_001-002,          $FM/finemap/work/loci/synth (seeds 16,   3,000 mosaic individuals (segments copied from
#                   n3000_chr16_001-002          116; --n-synth 3000)                     the panel), the simulation genotypes
#   p = 1000, 2000, 5000 variants (n3000: 2000, 5000).
#   multi t100      many_chr21_001 (p 2000),     $FM/finemap/work/loci/many (seed 21,     the 489 simulation genotypes
#                   many_chr21_002 (p 5000)      --traits 200): the first 100 traits of each
#   multi t400      many_chr20_001 (p 2000)      made here: chr 20, seed 9020,            the 489 simulation genotypes
#                                                --traits 400 (task 09 only)
#
# usage: stage_finemap.sh ["dev test multi"]     (default: all sets; a set is rewritten in place)
#
# Written per locus (data/finemap/<set>/<locus>/):
#   geno.{bed,bim,fam}  PLINK genotypes of the LD panel (2 bits per genotype; no missing calls)
#   zscores.tsv.gz      SNP, trait1 .. trait8
#   traits.tsv          trait, N
# and per set: loci.tsv (locus, group, chr, bp_from, bp_to, n_variants, n_panel, n_traits).
# Truth (tasks/*/truth/<set>/): causal.tsv, pairs.tsv, ldclass.tsv.gz (groups of variants with
# identical genotypes in the given panel, up to swapping the alleles), loci.tsv.
set -eu
# the evaluation directory: $EVAL if set, else the parent of the directory of this script (sbatch runs a copy of the script, so ask SLURM where the original is)
[ -n "$EVAL" ] || { _s=$([ -n "$SLURM_JOB_ID" ] && scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=\([^ ]*\).*/\1/p'); export EVAL=$(cd "$(dirname "${_s:-$0}")/.." && pwd); }
[ -f "$EVAL/env/cluster.sh" ] || { echo "set EVAL to the evaluation directory" >&2; exit 1; }
source "$EVAL/env/cluster.sh"; source "$EVAL/env/finemap.sh"; use_R_finemap
SETS=${1:-"dev test multi"}
D=${DATA:?}/finemap; mkdir -p "$D/sim" "$D/tmp" "$EVAL/tools/finemap/kernels"; export TMPDIR=$D/tmp
# 1. the loci that did not exist yet (test / refpanel): chromosome 3, new seed
if [ ! -s "$D/sim/refpanel_chr3/locus006.rds" ]; then
  R_LIBS=$FM_SIM_RLIB:$R_LIBS Rscript "$SUITE/finemap/sim/simulate_loci.R" --bfile $FALCONER_REF/LDSC/REF/1000G.EUR.QC.3 \
      --out "$D/sim/refpanel_chr3" --n-loci 6 --p 1000,2000,5000 --traits 8 --seed 9003
fi
if [ ! -s "$D/sim/many_chr20/locus001.rds" ]; then
  R_LIBS=$FM_SIM_RLIB:$R_LIBS Rscript "$SUITE/finemap/sim/simulate_loci.R" --bfile $FALCONER_REF/LDSC/REF/1000G.EUR.QC.20 \
      --out "$D/sim/many_chr20" --n-loci 1 --p 2000 --traits 400 --seed 9020
fi
# 2. export to plain files
cat > "$D/tmp/export.R" <<'EOR'
suppressMessages(library(data.table))
a <- commandArgs(TRUE); D <- a[1]; EVAL <- a[2]; L <- a[3]; sets <- strsplit(a[4], " +")[[1]]
write_bed <- function(X, prefix, bim, ids) {
  n <- nrow(X); p <- ncol(X)
  code <- matrix(c(3L, 2L, 0L)[X + 1L], n, p)          # copies of A1: 0 -> 11, 1 -> 10, 2 -> 00
  if (n %% 4) code <- rbind(code, matrix(0L, 4 - n %% 4, p))
  i <- seq(1, nrow(code), by = 4)
  b <- code[i, , drop = FALSE] + 4L * code[i + 1, , drop = FALSE] + 16L * code[i + 2, , drop = FALSE] + 64L * code[i + 3, , drop = FALSE]
  con <- file(paste0(prefix, ".bed"), "wb"); writeBin(as.raw(c(0x6c, 0x1b, 0x01)), con); writeBin(as.raw(b), con); close(con)
  fwrite(bim[, c("chr", "snp", "cm", "bp", "a1", "a2")], paste0(prefix, ".bim"), sep = "\t", col.names = FALSE)
  fwrite(data.table(ids, ids, 0, 0, 0, -9), paste0(prefix, ".fam"), sep = " ", col.names = FALSE)
}
# groups of variants with identical genotype vectors up to swapping the alleles (exact:
# integer projections of the canonical orientation)
ldclass <- function(X) {
  first <- apply(X != 1, 2, function(v) which(v)[1])
  flip <- X[cbind(first, seq_len(ncol(X)))] == 2
  Xc <- X; Xc[, flip] <- 2 - Xc[, flip]
  set.seed(1); r <- matrix(sample.int(1e6, nrow(X) * 2, TRUE), ncol = 2)
  k <- crossprod(Xc, r); key <- paste(k[, 1], k[, 2])
  match(key, unique(key))
}
spec <- rbind(
  data.table(set = "dev", group = "insample", locus = sprintf("chr6_%03d", 1:6), rds = sprintf("%s/std/chr6/locus%03d.rds", L, 1:6), panel = "all"),
  data.table(set = "dev", group = "insample", locus = sprintf("chr11_%03d", 1:6), rds = sprintf("%s/std/chr11/locus%03d.rds", L, 1:6), panel = "all"),
  data.table(set = "test", group = "insample", locus = sprintf("chr16_%03d", 1:6), rds = sprintf("%s/std/chr16/locus%03d.rds", L, 1:6), panel = "all"),
  data.table(set = "test", group = "refpanel", locus = sprintf("ref_chr3_%03d", 1:6), rds = sprintf("%s/sim/refpanel_chr3/locus%03d.rds", D, 1:6), panel = "half"),
  data.table(set = "test", group = "n3000", locus = sprintf("n3000_chr6_%03d", 1:2), rds = sprintf("%s/synth/chr6/locus%03d.rds", L, 1:2), panel = "all"),
  data.table(set = "test", group = "n3000", locus = sprintf("n3000_chr16_%03d", 1:2), rds = sprintf("%s/synth/chr16/locus%03d.rds", L, 1:2), panel = "all"),
  data.table(set = "multi", group = "t100", locus = sprintf("many_chr21_%03d", 1:2), rds = sprintf("%s/many/chr21/locus%03d.rds", L, 1:2), panel = "all"),
  data.table(set = "multi", group = "t400", locus = "many_chr20_001", rds = sprintf("%s/sim/many_chr20/locus001.rds", D), panel = "all"))
spec$ntraits <- ifelse(spec$group == "t100", 100L, NA)             # keep the first ntraits traits (NA: all)
pair_groups <- c("insample", "refpanel", "n3000", "t100")          # task 10 uses these groups (t400: task 09 only)
for (s in intersect(unique(spec$set), sets)) {
  loci <- list(); causal <- list(); pairs <- list(); cls <- list()
  for (k in which(spec$set == s)) {
    d <- readRDS(spec$rds[k]); loc <- spec$locus[k]
    if (!is.na(spec$ntraits[k])) { tt <- seq_len(spec$ntraits[k]); d$Z <- d$Z[, tt, drop = FALSE]; d$N <- d$N[tt]; d$truth <- d$truth[tt] }
    X <- d$X; storage.mode(X) <- "double"
    stopifnot(all(X == round(X)), all(X >= 0 & X <= 2))
    ids <- if (is.null(rownames(X))) sprintf("ind%04d", seq_len(nrow(X))) else rownames(X)
    full_class <- ldclass(X)
    rows <- if (spec$panel[k] == "half") d$half else seq_len(nrow(X))
    Xp <- X[rows, , drop = FALSE]
    keep <- which(apply(Xp, 2, function(v) any(v != v[1])))      # polymorphic in the given panel
    snp <- as.character(d$bim$snp)
    stopifnot(!anyDuplicated(snp))
    out <- file.path(D, s, loc); dir.create(out, recursive = TRUE, showWarnings = FALSE)
    write_bed(Xp[, keep, drop = FALSE], file.path(out, "geno"), as.data.table(d$bim)[keep], ids[rows])
    traits <- paste0("trait", seq_len(ncol(d$Z)))
    z <- as.data.table(d$Z[keep, , drop = FALSE]); setnames(z, traits)
    fwrite(cbind(SNP = snp[keep], z), file.path(out, "zscores.tsv.gz"), sep = "\t")
    fwrite(data.table(trait = traits, N = sprintf("%.0f", d$N)), file.path(out, "traits.tsv"), sep = "\t")
    loci[[loc]] <- data.table(locus = loc, group = spec$group[k], chr = d$chr, bp_from = min(d$bim$bp[keep]), bp_to = max(d$bim$bp[keep]),
                              n_variants = length(keep), n_panel = length(rows), n_traits = length(traits))
    cls[[loc]] <- data.table(locus = loc, SNP = snp[keep], ldclass = ldclass(Xp[, keep, drop = FALSE]))
    for (t in seq_along(traits)) {
      cz <- d$truth[[t]]$causal
      if (length(cz)) causal[[paste(loc, t)]] <- data.table(locus = loc, group = spec$group[k], trait = traits[t], SNP = snp[cz], in_data = as.integer(cz %in% keep))
    }
    pr <- t(combn(length(traits), 2))
    if (spec$group[k] %in% pair_groups) pairs[[loc]] <- rbindlist(lapply(seq_len(nrow(pr)), function(i) {
      c1 <- d$truth[[pr[i, 1]]]$causal; c2 <- d$truth[[pr[i, 2]]]$causal
      ns <- length(intersect(full_class[c1], full_class[c2]))      # same variant, or indistinguishable (identical genotypes)
      data.table(locus = loc, group = spec$group[k], trait1 = traits[pr[i, 1]], trait2 = traits[pr[i, 2]], n_causal1 = length(c1), n_causal2 = length(c2),
                 n_shared = ns, n_shared_same_variant = length(intersect(c1, c2)),
                 class = if (ns > 0) "shared" else if (length(c1) && length(c2)) "distinct" else if (length(c1) || length(c2)) "one" else "none")
    }))
    cat(s, loc, "p =", length(keep), "of", ncol(X), " panel n =", length(rows), "\n")
  }
  loci <- rbindlist(loci)
  fwrite(loci, file.path(D, s, "loci.tsv"), sep = "\t")
  for (task in c("09_susie", "10_coloc")) {
    td <- file.path(EVAL, "tasks", task, "truth", s); dir.create(td, recursive = TRUE, showWarnings = FALSE)
    use <- if (task == "10_coloc") loci$locus[loci$group %in% pair_groups] else loci$locus
    fwrite(loci[locus %in% use], file.path(td, "loci.tsv"), sep = "\t")
    x <- rbindlist(cls); fwrite(x[locus %in% use], file.path(td, "ldclass.tsv.gz"), sep = "\t")
    x <- rbindlist(causal); fwrite(x[locus %in% use], file.path(td, "causal.tsv"), sep = "\t")
    if (task == "10_coloc") fwrite(rbindlist(pairs), file.path(td, "pairs.tsv"), sep = "\t")
  }
}
ip <- installed.packages(lib.loc = .libPaths()[1])
v <- sapply(c("susieR", "coloc"), function(p) { x <- packageDescription(p); paste(p, x$Version, x$RemoteRepo, x$RemoteSha, x$Packaged) })
if (!file.exists(file.path(EVAL, "tools", "finemap", "VERSIONS.txt"))) writeLines(c(R.version.string, v, "", "all packages in the library:", paste(ip[, "Package"], ip[, "Version"])), file.path(EVAL, "tools", "finemap", "VERSIONS.txt"))
EOR
Rscript "$D/tmp/export.R" "$D" "$EVAL" "$FM/finemap/work/loci" "$SETS"
# 3. ours: build the suite's C kernels outside the frozen copy (same flags as falconer/build.py)
[ -s "$FM_KERNELS/_susie.so" ] || ( use_py312
  cc -O3 -ffp-contract=off -fopenmp -fPIC -shared -std=gnu11 "$SUITE/falconer/_susie.c" -o "$FM_KERNELS/_susie.so" -lm
  cc -O3 -ffp-contract=off -fPIC -shared -std=gnu11 "$SUITE/falconer/_geno.c" -o "$FM_KERNELS/_geno.so" -lm
  cc --version | head -1 >> "$EVAL/tools/finemap/VERSIONS.txt" )
du -sh "$D" "$D"/*; ls -la "$FM_KERNELS"
