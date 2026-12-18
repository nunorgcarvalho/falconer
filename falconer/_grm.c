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

typedef void (*fsg_sgemm_fn)(const char *, const char *, const int *, const int *, const int *,
                             const float *, const float *, const int *, const float *, const int *,
                             const float *, float *, const int *);
typedef void (*fsg_ssyrk_fn)(const char *, const char *, const int *, const int *,
                             const float *, const float *, const int *,
                             const float *, float *, const int *);

static fsg_sgemm_fn g_sgemm = NULL;
static fsg_ssyrk_fn g_ssyrk = NULL;

void fsg_grm_set_blas(void *sgemm_ptr, void *ssyrk_ptr) {
    g_sgemm = (fsg_sgemm_fn)sgemm_ptr;
    g_ssyrk = (fsg_ssyrk_fn)ssyrk_ptr;
}

static inline int64_t colstart(int64_t j, int64_t n) { return j * n - j * (j - 1) / 2; }

/* Compute lower-triangle tile of Z' Z for columns j0..j0+T-1, rows j0..n-1:
 *   Z is (p, n) C-contiguous (Fortran (n, p) with lda = ldz).
 *   tile is (T, n - j0) C-contiguous (Fortran (n - j0, T) with ldc = ldt = n - j0).
 * Diagonal T x T block uses ssyrk('L', 'N', ...) (half the FLOPs of sgemm);
 * off-diagonal (n - j0 - T) x T block uses sgemm('N', 'T', ...).
 * Returns 1 if BLAS was used, 0 if BLAS pointers are not registered. */
int fsg_grm_sym_tile(const float *Z, int64_t ldz, int64_t p, int64_t n,
                     int64_t j0, int64_t T, float *tile, int64_t ldt) {
    if (!g_ssyrk || !g_sgemm) return 0;
    if (p <= 0 || T <= 0) return 1;
    int t_i = (int)T, p_i = (int)p, ldz_i = (int)ldz, ldt_i = (int)ldt;
    float one = 1.0f, zero = 0.0f;
    char uplo = 'L', trN = 'N', trT = 'T';
    g_ssyrk(&uplo, &trN, &t_i, &p_i, &one, Z + j0, &ldz_i, &zero, tile, &ldt_i);
    int64_t rem = n - j0 - T;
    if (rem > 0) {
        int rem_i = (int)rem;
        g_sgemm(&trN, &trT, &rem_i, &t_i, &p_i, &one,
                Z + j0 + T, &ldz_i, Z + j0, &ldz_i, &zero, tile + T, &ldt_i);
    }
    return 1;
}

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

/* Fused RDR lower-triangle scatter for the cross-term identity:
 *   acc_o += lower(to), acc_p += lower(tp), acc_op += lower((ts - to) - tp).
 * Never reads the upper triangle of diagonal tiles (safe with ssyrk). */
void fsg_grm_addtile_rdr_f(float *acc_o, float *acc_p, float *acc_op,
                           int64_t n, int64_t j0, int64_t T,
                           const float *to, const float *tp, const float *ts,
                           int64_t ldt, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int64_t c = 0; c < T; c++) {
        int64_t j = j0 + c;
        int64_t off = colstart(j, n);
        int64_t len = n - j;
        float *ao = acc_o + off;
        float *ap = acc_p + off;
        float *ax = acc_op + off;
        const float *ro = to + c * ldt + c;
        const float *rp = tp + c * ldt + c;
        const float *rs = ts + c * ldt + c;
        for (int64_t i = 0; i < len; i++) {
            float vo = ro[i], vp = rp[i];
            ao[i] += vo;
            ap[i] += vp;
            ax[i] += (rs[i] - vo) - vp;
        }
    }
}

void fsg_grm_addtile_rdr_d(double *acc_o, double *acc_p, double *acc_op,
                           int64_t n, int64_t j0, int64_t T,
                           const float *to, const float *tp, const float *ts,
                           int64_t ldt, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int64_t c = 0; c < T; c++) {
        int64_t j = j0 + c;
        int64_t off = colstart(j, n);
        int64_t len = n - j;
        double *ao = acc_o + off;
        double *ap = acc_p + off;
        double *ax = acc_op + off;
        const float *ro = to + c * ldt + c;
        const float *rp = tp + c * ldt + c;
        const float *rs = ts + c * ldt + c;
        for (int64_t i = 0; i < len; i++) {
            float vo = ro[i], vp = rp[i];
            ao[i] += (double)vo;
            ap[i] += (double)vp;
            ax[i] += (double)((rs[i] - vo) - vp);
        }
    }
}

/* Sum called dosages and counts per SNP for target-indexed float32 matrix X (row stride ldx).
 * cols (len p) may be NULL for 0..p-1; use_idx (len u) may be NULL for 0..u-1.
 * w (len u) holds offspring multiplicity of each target.  Missing: !(v >= 0.0f). */
void fsg_target_called_f32(const float *X, int64_t ldx, const int64_t *cols, int64_t p,
                           const int64_t *use_idx, const int64_t *w, int64_t u,
                           double *s_out, int64_t *nobs_out, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    #pragma omp parallel for schedule(dynamic, 16) num_threads(nthreads)
    for (int64_t k = 0; k < p; k++) {
        const float *row = X + (cols ? cols[k] : k) * ldx;
        double s = 0.0;
        int64_t no = 0;
        if (use_idx) {
            for (int64_t j = 0; j < u; j++) {
                float v = row[use_idx[j]];
                if (v >= 0.0f) {
                    int64_t wj = w[j];
                    s += (double)v * (double)wj;
                    no += wj;
                }
            }
        } else {
            for (int64_t j = 0; j < u; j++) {
                float v = row[j];
                if (v >= 0.0f) {
                    int64_t wj = w[j];
                    s += (double)v * (double)wj;
                    no += wj;
                }
            }
        }
        s_out[k] = s;
        nobs_out[k] = no;
    }
}

/* Same for uint16 fixed-point target sums (v * 4 / 65534, 65535 = missing). */
void fsg_target_called_u16(const uint16_t *X, int64_t ldx, const int64_t *cols, int64_t p,
                           const int64_t *use_idx, const int64_t *w, int64_t u,
                           double *s_out, int64_t *nobs_out, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    const float u16_scale = (float)(65534.0 / 4.0);
    #pragma omp parallel for schedule(dynamic, 16) num_threads(nthreads)
    for (int64_t k = 0; k < p; k++) {
        const uint16_t *row = X + (cols ? cols[k] : k) * ldx;
        double s = 0.0;
        int64_t no = 0;
        if (use_idx) {
            for (int64_t j = 0; j < u; j++) {
                uint16_t uv = row[use_idx[j]];
                if (uv != 65535u) {
                    int64_t wj = w[j];
                    s += (double)((float)uv / u16_scale) * (double)wj;
                    no += wj;
                }
            }
        } else {
            for (int64_t j = 0; j < u; j++) {
                uint16_t uv = row[j];
                if (uv != 65535u) {
                    int64_t wj = w[j];
                    s += (double)((float)uv / u16_scale) * (double)wj;
                    no += wj;
                }
            }
        }
        s_out[k] = s;
        nobs_out[k] = no;
    }
}

/* Standardize and gather float32 target sums into out[k, i] (p x n, row stride ldout).
 * cols (len p) may be NULL for 0..p-1; tc (len n) may be NULL for identity 0..n-1.
 * lut is (p, 3) float32 [center, scale, missing_val].
 * If Zo != NULL and Zs != NULL, fuses Zs[k, i] = Zo[k, i] + out[k, i] in the same pass. */
void fsg_target_decode_f32(const float *X, int64_t ldx, const int64_t *cols, int64_t p,
                           const int64_t *tc, int64_t n, const float *lut,
                           float *out, int64_t ldout,
                           const float *Zo, int64_t ldzo, float *Zs, int64_t ldzs,
                           int nthreads) {
    if (nthreads < 1) nthreads = 1;
    int fuse = (Zo != NULL && Zs != NULL);
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nthreads)
    for (int64_t k = 0; k < p; k++) {
        const float *src = X + (cols ? cols[k] : k) * ldx;
        float *dst = out + k * ldout;
        float c = lut[3 * k];
        float sc = lut[3 * k + 1];
        float mv = lut[3 * k + 2];
        if (fuse) {
            const float *zo = Zo + k * ldzo;
            float *zs = Zs + k * ldzs;
            if (tc) {
                for (int64_t i = 0; i < n; i++) {
                    float v = src[tc[i]];
                    float z = (v >= 0.0f) ? (v - c) * sc : mv;
                    dst[i] = z;
                    zs[i] = zo[i] + z;
                }
            } else {
                for (int64_t i = 0; i < n; i++) {
                    float v = src[i];
                    float z = (v >= 0.0f) ? (v - c) * sc : mv;
                    dst[i] = z;
                    zs[i] = zo[i] + z;
                }
            }
        } else {
            if (tc) {
                for (int64_t i = 0; i < n; i++) {
                    float v = src[tc[i]];
                    dst[i] = (v >= 0.0f) ? (v - c) * sc : mv;
                }
            } else {
                for (int64_t i = 0; i < n; i++) {
                    float v = src[i];
                    dst[i] = (v >= 0.0f) ? (v - c) * sc : mv;
                }
            }
        }
    }
}

/* Same for uint16 fixed-point target sums (v * 4 / 65534, 65535 = missing). */
void fsg_target_decode_u16(const uint16_t *X, int64_t ldx, const int64_t *cols, int64_t p,
                           const int64_t *tc, int64_t n, const float *lut,
                           float *out, int64_t ldout,
                           const float *Zo, int64_t ldzo, float *Zs, int64_t ldzs,
                           int nthreads) {
    if (nthreads < 1) nthreads = 1;
    int fuse = (Zo != NULL && Zs != NULL);
    const float u16_scale = (float)(65534.0 / 4.0);
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nthreads)
    for (int64_t k = 0; k < p; k++) {
        const uint16_t *src = X + (cols ? cols[k] : k) * ldx;
        float *dst = out + k * ldout;
        float c = lut[3 * k];
        float sc = lut[3 * k + 1];
        float mv = lut[3 * k + 2];
        if (fuse) {
            const float *zo = Zo + k * ldzo;
            float *zs = Zs + k * ldzs;
            if (tc) {
                for (int64_t i = 0; i < n; i++) {
                    uint16_t uv = src[tc[i]];
                    float z = (uv != 65535u) ? (((float)uv / u16_scale) - c) * sc : mv;
                    dst[i] = z;
                    zs[i] = zo[i] + z;
                }
            } else {
                for (int64_t i = 0; i < n; i++) {
                    uint16_t uv = src[i];
                    float z = (uv != 65535u) ? (((float)uv / u16_scale) - c) * sc : mv;
                    dst[i] = z;
                    zs[i] = zo[i] + z;
                }
            }
        } else {
            if (tc) {
                for (int64_t i = 0; i < n; i++) {
                    uint16_t uv = src[tc[i]];
                    dst[i] = (uv != 65535u) ? (((float)uv / u16_scale) - c) * sc : mv;
                }
            } else {
                for (int64_t i = 0; i < n; i++) {
                    uint16_t uv = src[i];
                    dst[i] = (uv != 65535u) ? (((float)uv / u16_scale) - c) * sc : mv;
                }
            }
        }
    }
}

/* OpenMP elementwise float32 addition: C[i] = A[i] + B[i]. */
void fsg_add_f32(const float *A, const float *B, float *C, int64_t len, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int64_t i = 0; i < len; i++) C[i] = A[i] + B[i];
}
