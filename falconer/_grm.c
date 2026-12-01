/*
 * falconer GRM kernel (plain C, OpenMP): the pieces of K = Z Z' / D around the BLAS product.
 *
 *   fsg_grm_counts   genotype-code counts per SNP over the individuals used (frequencies,
 *                    missingness)
 *   fsg_grm_decode   PLINK 2-bit genotypes -> float32 values through a per-SNP table of the
 *                    four codes: standardized genotypes (missing -> 0), missingness
 *                    indicators, raw dosages ... (one SNP per row, individuals along it)
 *   fsg_grm_addtile  add a tile of the product, columns j0..j0+T-1 and rows j0..n-1, into a
 *                    lower triangle packed column by column (float or double accumulator)
 *   fsg_grm_rows     packed columns -> rows i0..i1-1 of the lower triangle (GCTA's order)
 *   fsg_grm_pairwise G <- G * D / N with N = D - r_i - r_k + M_ik (GCTA's per-pair number of
 *                    SNPs called in both)
 *
 * Packed storage: column j holds rows j..n-1 and starts at j*n - j*(j-1)/2 (the body of an
 * MPH .grm.bin, falconer greml's GRMSet).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline int64_t colstart(int64_t j, int64_t n) { return j * n - j * (j - 1) / 2; }

/* cnt: p x 4 counts of the codes 00, 01 (missing), 10, 11 of SNPs cols[k] over rows (NULL:
 * the first n individuals in file order). */
void fsg_grm_counts(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                    const int64_t *cols, int64_t p, int64_t *cnt, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    #pragma omp parallel for schedule(dynamic, 16) num_threads(nthreads)
    for (int64_t k = 0; k < p; k++) {
        const uint8_t *src = packed + cols[k] * bps;
        int64_t c[4] = {0, 0, 0, 0};
        if (rows) {
            for (int64_t i = 0; i < n; i++) c[(src[rows[i] >> 2] >> ((rows[i] & 3) * 2)) & 3]++;
        } else {
            int64_t full = n >> 2;
            for (int64_t b = 0; b < full; b++) {
                uint8_t v = src[b];
                c[v & 3]++; c[(v >> 2) & 3]++; c[(v >> 4) & 3]++; c[v >> 6]++;
            }
            for (int64_t i = full << 2; i < n; i++) c[(src[i >> 2] >> ((i & 3) * 2)) & 3]++;
        }
        memcpy(cnt + 4 * k, c, sizeof c);
    }
}

/* Z: p rows of n floats (row stride ldz); Z[k, i] = lut[4k + code of individual rows[i] at
 * SNP cols[k]]. */
void fsg_grm_decode(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                    const int64_t *cols, int64_t p, const float *lut, float *Z, int64_t ldz,
                    int nthreads) {
    if (nthreads < 1) nthreads = 1;
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nthreads)
    for (int64_t k = 0; k < p; k++) {
        const uint8_t *src = packed + cols[k] * bps;
        const float *t = lut + 4 * k;
        float *z = Z + k * ldz;
        if (rows) {
            for (int64_t i = 0; i < n; i++) z[i] = t[(src[rows[i] >> 2] >> ((rows[i] & 3) * 2)) & 3];
        } else {
            /* one table entry per byte: the four individuals it holds */
            float q[256][4];
            for (int b = 0; b < 256; b++)
                for (int u = 0; u < 4; u++) q[b][u] = t[(b >> (2 * u)) & 3];
            int64_t full = n >> 2;
            for (int64_t b = 0; b < full; b++) memcpy(z + 4 * b, q[src[b]], 4 * sizeof(float));
            for (int64_t i = full << 2; i < n; i++) z[i] = t[(src[i >> 2] >> ((i & 3) * 2)) & 3];
        }
    }
}

/* tile: T rows of length n - j0 (row stride ldt); row c is column j0 + c of the product over
 * rows j0..n-1.  acc (packed, n) += its lower part: column j = j0 + c, rows j..n-1. */
void fsg_grm_addtile_f(float *acc, int64_t n, int64_t j0, int64_t T, const float *tile,
                       int64_t ldt, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int64_t c = 0; c < T; c++) {
        int64_t j = j0 + c;
        float *a = acc + colstart(j, n);
        const float *t = tile + c * ldt + c;
        int64_t len = n - j;
        for (int64_t i = 0; i < len; i++) a[i] += t[i];
    }
}

void fsg_grm_addtile_d(double *acc, int64_t n, int64_t j0, int64_t T, const float *tile,
                       int64_t ldt, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int64_t c = 0; c < T; c++) {
        int64_t j = j0 + c;
        double *a = acc + colstart(j, n);
        const float *t = tile + c * ldt + c;
        int64_t len = n - j;
        for (int64_t i = 0; i < len; i++) a[i] += (double)t[i];
    }
}

/* out: rows i0..i1-1 of the lower triangle, row by row (row i: columns 0..i), times scale. */
void fsg_grm_rows(const float *G, int64_t n, int64_t i0, int64_t i1, double scale, float *out,
                  int nthreads) {
    if (nthreads < 1) nthreads = 1;
    #pragma omp parallel for schedule(dynamic, 64) num_threads(nthreads)
    for (int64_t i = i0; i < i1; i++) {
        float *o = out + (i * (i + 1) / 2 - i0 * (i0 + 1) / 2);
        for (int64_t j = 0; j <= i; j++) o[j] = (float)(G[colstart(j, n) + i - j] * scale);
    }
}

/* GCTA's missing-data convention: N_ik = D - r_i - r_k + M_ik is the (weighted) number of
 * SNPs called in both i and k; G_ik <- G_ik * D / N_ik, and N into Nout (packed, may be
 * NULL).  Returns the number of pairs with N <= 0 (left at 0). */
int64_t fsg_grm_pairwise(float *G, const float *M, const double *r, int64_t n, double D,
                         float *Nout, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    int64_t bad = 0;
    #pragma omp parallel for schedule(dynamic, 64) reduction(+:bad) num_threads(nthreads)
    for (int64_t j = 0; j < n; j++) {
        int64_t o = colstart(j, n);
        for (int64_t i = j; i < n; i++) {
            double N = i == j ? D - r[i] : D - r[i] - r[j] + (double)M[o + i - j];
            if (Nout) Nout[o + i - j] = (float)N;
            if (N > 0.5e-6 * D) G[o + i - j] = (float)((double)G[o + i - j] * D / N);
            else { G[o + i - j] = 0.0f; bad++; }
        }
    }
    return bad;
}
