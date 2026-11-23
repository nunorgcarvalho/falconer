# LDpred2 (bigsnpr) and lassosum2 on one chromosome of the benchmark data, timed.
# Different estimators from PRS-CS: this is a cost comparison on the same inputs, not an
# equivalence test.   Rscript ldpred2_chr.R BFILE SUMSTATS N_GWAS WORKDIR NCORES
args <- commandArgs(trailingOnly = TRUE)
bfile <- args[1]; sst <- args[2]; N <- as.numeric(args[3]); work <- args[4]; ncores <- as.integer(args[5])
suppressMessages({library(bigsnpr); library(data.table)})
options(bigstatsr.check.parallel.blas = FALSE)   # BLAS is pinned to one thread by the job script
dir.create(work, showWarnings = FALSE, recursive = TRUE)
tm <- function(label, expr) {
  t0 <- proc.time()[["elapsed"]]; v <- force(expr); dt <- proc.time()[["elapsed"]] - t0
  cat(sprintf("TIME\t%s\t%.1f\n", label, dt)); invisible(v)
}
bk <- file.path(work, basename(bfile))
if (!file.exists(paste0(bk, ".rds"))) snp_readBed2(paste0(bfile, ".bed"), backingfile = bk)
obj <- snp_attach(paste0(bk, ".rds"))
G <- snp_fastImputeSimple(obj$genotypes, method = "mean2", ncores = ncores)
map <- setNames(obj$map[, c(1, 2, 3, 4, 5, 6)], c("chr", "rsid", "cm", "pos", "a1", "a0"))
ss <- fread(sst)
setnames(ss, c("rsid", "a1", "a0", "beta", "beta_se"))
ss$n_eff <- N
ss <- merge(ss, map[, c("rsid", "chr", "pos")], by = "rsid")
df <- snp_match(as.data.frame(ss), map, join_by_pos = FALSE)
cat(sprintf("%d SNPs matched\n", nrow(df)))
ind <- df[["_NUM_ID_"]]
corr0 <- tm("LD matrix (snp_cor, 3 cM window)", snp_cor(G, ind.col = ind, size = 3 / 1000, infos.pos = map$cm[ind], ncores = ncores))
corr <- as_SFBM(corr0, tempfile(tmpdir = work), compact = TRUE)
ldsc <- snp_ldsc(Matrix::colSums(corr0^2), nrow(df), chi2 = (df$beta / df$beta_se)^2, sample_size = df$n_eff, blocks = NULL)
h2 <- max(ldsc[["h2"]], 1e-4)
cat(sprintf("LDSC h2 (this chromosome) = %.4f\n", h2))
b_inf <- tm("LDpred2-inf", snp_ldpred2_inf(corr, df, h2 = h2))
auto1 <- tm("LDpred2-auto, 1 chain, 1 core (burn-in 500 + 200 iterations)",
            snp_ldpred2_auto(corr, df, h2_init = h2, vec_p_init = 0.01, burn_in = 500, num_iter = 200, ncores = 1))
auto30 <- tm(sprintf("LDpred2-auto, 30 chains, %d cores (burn-in 500 + 200 iterations)", ncores),
             snp_ldpred2_auto(corr, df, h2_init = h2, vec_p_init = seq_log(1e-4, 0.2, length.out = 30),
                              burn_in = 500, num_iter = 200, ncores = ncores, allow_jump_sign = FALSE, shrink_corr = 0.95))
ls2 <- tm(sprintf("lassosum2, default grid (%d cores)", ncores), snp_lassosum2(corr, df, ncores = ncores))
ok30 <- sum(sapply(auto30, function(a) all(is.finite(a$beta_est))))
cat(sprintf("LDpred2-auto: single chain finite: %s (h2 %.4f, p %.4g); %d of 30 chains finite\n",
            all(is.finite(auto1[[1]]$beta_est)), auto1[[1]]$h2_est, auto1[[1]]$p_est, ok30))
cat(sprintf("peak memory (R): %.0f MB\n", sum(gc()[, 6])))
