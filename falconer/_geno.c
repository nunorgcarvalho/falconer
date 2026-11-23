/*
 * falconer genotype kernel (plain C): PLINK 2-bit genotypes -> dosage / standardised
 * double matrices for selected SNPs and individuals.  The one .bed decoder used by the
 * suite's Python tools outside the LD Score kernel (which works on packed bytes).
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* dosage = copies of A1 (first .bim allele): 00 -> 2, 01 -> missing, 10 -> 1, 11 -> 0 */
static const double DOS[4] = {2.0, -1.0, 1.0, 0.0};

/*
 * packed: m x bps bytes (SNP-major .bed without the 3 magic bytes)
 * rows:   optional subset/order of individuals (NULL = all n_all), n = number used
 * X:      p x n doubles, row k = standardised genotypes of SNP cols[k]
 * mode -1: raw dosage, missing = -1;
 * mode 0: raw dosage (missing -> mean); 1: centred; 2: centred and divided by the
 *         sample s.d. (n - 1), i.e. R's scale().  Monomorphic SNPs give NaN in mode 2
 *         (as in R) unless zero_mono is set, then 0.
 * mean/sd (length p, may be NULL) receive the column means and s.d.
 */
void fsg_std_cols(const uint8_t *packed, int64_t bps, int64_t n_all, const int64_t *rows,
                 int64_t n, const int64_t *cols, int64_t p, int mode, int zero_mono,
                 double *X, double *mean, double *sd, const uint8_t *flip) {
    /* The arithmetic mirrors R: colMeans() and sum() accumulate in long double and round
     * the result to double; read_plink(impute = "avg") fills missing calls with the mean of
     * the observed ones and scale() then re-computes the mean over all n values. */
    for (int64_t k = 0; k < p; k++) {
        const uint8_t *src = packed + cols[k] * bps;
        double *x = X + k * n;
        long double s = 0.0L;
        int64_t nn = 0;
        int fl = flip ? flip[k] : 0;
        for (int64_t i = 0; i < n; i++) {
            int64_t r = rows ? rows[i] : i;
            double g = DOS[(src[r >> 2] >> ((r & 3) * 2)) & 3];
            if (fl && g >= 0) g = 2.0 - g;      /* allele order swapped (A1 <-> A2) */
            x[i] = g;
            if (g >= 0) { s += g; nn++; }
        }
        double mu = nn > 0 ? (double)(s / (long double)nn) : NAN;
        if (mode < 0) {                 /* raw dosages, missing left as -1 */
            if (mean) mean[k] = mu;
            if (sd) sd[k] = NAN;
            continue;
        }
        if (nn < n) {
            s = 0.0L;
            for (int64_t i = 0; i < n; i++) { if (x[i] < 0) x[i] = mu; s += x[i]; }
            mu = (double)(s / (long double)n);
        }
        long double ss = 0.0L;
        for (int64_t i = 0; i < n; i++) {
            double c = x[i] - mu;
            ss += c * c;
            if (mode >= 1) x[i] = c;
        }
        double sdev = n > 1 ? sqrt((double)ss / (double)(n - 1)) : NAN;
        if (mode == 2) {
            if (sdev > 0) { for (int64_t i = 0; i < n; i++) x[i] /= sdev; }
            else { double v = zero_mono ? 0.0 : NAN; for (int64_t i = 0; i < n; i++) x[i] = v; }
        }
        if (mean) mean[k] = mu;
        if (sd) sd[k] = sdev;
    }
}
