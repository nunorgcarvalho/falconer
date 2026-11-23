/* Minimal PLINK .bed reader: genotype dosages (copies of A1) for selected SNPs. */
#include <R.h>
#include <Rinternals.h>
#include <stdio.h>
#include <stdlib.h>

/* path, n (individuals in .fam), snps (1-based indices in .bim) -> n x length(snps) double
 * matrix, NA for missing calls */
SEXP fm_read_bed(SEXP path_, SEXP n_, SEXP snps_)
{
    const char *path = CHAR(STRING_ELT(path_, 0));
    const int n = asInteger(n_), k = length(snps_);
    const int *snps = INTEGER(snps_);
    const size_t bps = ((size_t)n + 3) / 4;
    FILE *f = fopen(path, "rb");
    if (!f) error("cannot open %s", path);
    unsigned char magic[3];
    if (fread(magic, 1, 3, f) != 3 || magic[0] != 0x6c || magic[1] != 0x1b || magic[2] != 0x01) {
        fclose(f);
        error("%s is not a SNP-major PLINK .bed file", path);
    }
    SEXP out = PROTECT(allocMatrix(REALSXP, n, k));
    double *o = REAL(out);
    unsigned char *buf = (unsigned char *)R_alloc(bps, 1);
    const double code[4] = { 2.0, NA_REAL, 1.0, 0.0 };
    for (int j = 0; j < k; j++) {
        if (fseeko(f, (off_t)3 + (off_t)(snps[j] - 1) * (off_t)bps, SEEK_SET) != 0 ||
            fread(buf, 1, bps, f) != bps) {
            fclose(f);
            error("read error in %s (SNP %d)", path, snps[j]);
        }
        double *col = o + (size_t)j * n;
        for (int i = 0; i < n; i++) col[i] = code[(buf[i >> 2] >> ((i & 3) * 2)) & 3];
    }
    fclose(f);
    UNPROTECT(1);
    return out;
}
