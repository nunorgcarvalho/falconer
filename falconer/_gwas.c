/*
 * falconer GWAS kernel (plain C, OpenMP over SNPs): PLINK 2-bit genotypes -> dosages of a
 * run of consecutive SNPs for selected individuals, missing calls mean-imputed, centred
 * within groups of consecutive individuals (one group: the overall mean; families: the
 * family means), in one pass per SNP.  The regressions themselves are a matrix product in
 * NumPy (falconer/gwas.py).
 */
#include <stdint.h>
#include <math.h>

/* dosage = copies of A1 (first .bim allele): 00 -> 2, 01 -> missing, 10 -> 1, 11 -> 0 */
static const double DOS[4] = {2.0, -1.0, 1.0, 0.0};

/*
 * packed: m x bps bytes (SNP-major .bed without the 3 magic bytes)
 * rows:   individuals used, in the order wanted (NULL: all n of the file, in file order)
 * col0, p: SNPs col0 .. col0 + p - 1
 * starts: G + 1 offsets into the rows: group g is rows starts[g] .. starts[g + 1] - 1
 * X:      p x n doubles; row k = SNP col0 + k, missing calls replaced by the mean of the
 *         observed calls of the rows used, then each group's mean subtracted
 * sum, nobs: sum of the observed dosages and their number, per SNP
 * ss:     sum of squares of row k of X
 */
void fsg_gwas_center(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                     int64_t col0, int64_t p, const int64_t *starts, int64_t G,
                     double *X, double *sum, int64_t *nobs, double *ss, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 4)
    for (int64_t k = 0; k < p; k++) {
        const uint8_t *src = packed + (col0 + k) * bps;
        double *x = X + k * n;
        double s = 0.0;
        int64_t nn = 0;
        if (rows) {
            for (int64_t i = 0; i < n; i++) {
                int64_t r = rows[i];
                double g = DOS[(src[r >> 2] >> ((r & 3) * 2)) & 3];
                x[i] = g;
                if (g >= 0) { s += g; nn++; }
            }
        } else {
            int64_t full = n >> 2;
            for (int64_t b = 0; b < full; b++) {
                unsigned c = src[b];
                for (int j = 0; j < 4; j++) {
                    double g = DOS[(c >> (2 * j)) & 3];
                    x[4 * b + j] = g;
                    if (g >= 0) { s += g; nn++; }
                }
            }
            for (int64_t i = 4 * full; i < n; i++) {
                double g = DOS[(src[i >> 2] >> ((i & 3) * 2)) & 3];
                x[i] = g;
                if (g >= 0) { s += g; nn++; }
            }
        }
        if (nn < n) {
            double mu = nn > 0 ? s / (double)nn : 0.0;
            for (int64_t i = 0; i < n; i++) if (x[i] < 0) x[i] = mu;
        }
        double q = 0.0;
        for (int64_t g = 0; g < G; g++) {
            int64_t lo = starts[g], hi = starts[g + 1];
            double t = 0.0;
            for (int64_t i = lo; i < hi; i++) t += x[i];
            double mg = hi > lo ? t / (double)(hi - lo) : 0.0;
            for (int64_t i = lo; i < hi; i++) { double c = x[i] - mg; x[i] = c; q += c * c; }
        }
        sum[k] = s;
        nobs[k] = nn;
        ss[k] = q;
    }
}
