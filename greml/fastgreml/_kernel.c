/*
 * fastgreml compute kernel: operations on symmetric matrices kept in packed storage.
 *
 * A GRM of n individuals is held as its lower triangle, column by column
 * (column j holds rows j..n-1; this is exactly the layout of an MPH .grm.bin
 * file after its 8-byte header), in single precision: 2 n^2 bytes per GRM.
 * Dense work matrices (H, its inverse) are n x n, column-major, lower triangle.
 *
 * Everything here is memory-bound streaming work that BLAS has no good routine for
 * (BLAS packed routines are neither threaded nor vectorised):
 *   - H = sum_k c_k G_k (+ diagonal), all K matrices in one sweep
 *   - G x for a few vectors (packed symmetric mat-vec), threaded
 *   - unpacking column tiles so that many-vector products can go through sgemm
 *   - sum_ij A_ij G_ij (traces of products)
 *   - gathering a sub-/re-ordered GRM
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline int64_t col_off(int64_t n, int64_t j) { return j * n - j * (j - 1) / 2; }

int fg_max_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

/* H[j.., j] = sum_k coef[k] * G_k[j.., j]  (+ dadd[j] on the diagonal), lower triangle.
 * One pass over all K matrices; each destination column stays in cache while the K
 * sources stream through it.  H is an n x n block of a column-major matrix with leading
 * dimension ld (so the result can be written straight into a block of the multi-trait
 * matrix), float or double.  With full != 0 the upper triangle of the block is filled as
 * well (cross-trait blocks are needed in full), by a cache-blocked transposition.
 * With dsc != NULL the combination is scaled to d_i d_j sum_k c_k G_k,ij before the
 * diagonal is added (weighted models are solved in the scaled form D A D + I). */
#define DEF_LINCOMB(NAME, T)                                                              \
    void NAME(const float *const *G, const double *coef, int K, int64_t n, T *H,          \
              int64_t ld, int full, const double *dadd, const double *dsc, int nthreads) {\
        _Pragma("omp parallel for schedule(dynamic, 16) num_threads(nthreads)")           \
        for (int64_t j = 0; j < n; j++) {                                                 \
            const int64_t len = n - j, off = col_off(n, j);                               \
            T *restrict h = H + j * ld + j;                                               \
            {                                                                             \
                const float *restrict g = G[0] + off;                                     \
                const T c = (T)coef[0];                                                   \
                for (int64_t i = 0; i < len; i++) h[i] = c * (T)g[i];                     \
            }                                                                             \
            for (int k = 1; k < K; k++) {                                                 \
                const float *restrict g = G[k] + off;                                     \
                const T c = (T)coef[k];                                                   \
                if (c == 0) continue;                                                     \
                for (int64_t i = 0; i < len; i++) h[i] += c * (T)g[i];                    \
            }                                                                             \
            if (dsc) {                                                                    \
                const T dj = (T)dsc[j];                                                   \
                const double *restrict dd = dsc + j;                                      \
                for (int64_t i = 0; i < len; i++) h[i] *= dj * (T)dd[i];                  \
            }                                                                             \
            if (dadd) h[0] += (T)dadd[j];                                                 \
        }                                                                                 \
        if (!full) return;                                                                \
        const int64_t B = 64;                                                             \
        _Pragma("omp parallel for schedule(dynamic, 4) num_threads(nthreads)")            \
        for (int64_t j0 = 0; j0 < n; j0 += B) {                                           \
            const int64_t j1 = j0 + B < n ? j0 + B : n;                                   \
            for (int64_t i0 = 0; i0 < j1; i0 += B) {                                      \
                const int64_t i1 = i0 + B < j1 ? i0 + B : j1;                             \
                for (int64_t j = j0; j < j1; j++) {                                       \
                    const int64_t top = i1 < j ? i1 : j;                                  \
                    for (int64_t i = i0; i < top; i++) H[j * ld + i] = H[i * ld + j];     \
                }                                                                         \
            }                                                                             \
        }                                                                                 \
    }
DEF_LINCOMB(fg_lincomb_f, float)
DEF_LINCOMB(fg_lincomb_d, double)

/* same, for several output matrices at once (multi-trait blocks): H_b = sum_k coef[b*K+k] G_k */
void fg_lincomb_multi_f(const float *const *G, const double *coef, int K, int64_t n,
                        float *const *H, int nout, const double *dadd, int nthreads) {
    #pragma omp parallel for schedule(dynamic, 16) num_threads(nthreads)
    for (int64_t j = 0; j < n; j++) {
        const int64_t len = n - j, off = col_off(n, j);
        for (int b = 0; b < nout; b++) {
            float *restrict h = H[b] + j * n + j;
            const double *cb = coef + (size_t)b * K;
            memset(h, 0, sizeof(float) * (size_t)len);
            for (int k = 0; k < K; k++) {
                const float *restrict g = G[k] + off;
                const float c = (float)cb[k];
                if (c == 0) continue;
                for (int64_t i = 0; i < len; i++) h[i] += c * g[i];
            }
            if (dadd) h[0] += (float)dadd[(size_t)b * n + j];
        }
    }
}

/* Y (n x b, double, column-major) = scale * G * X for a packed symmetric G and a few
 * vectors X (n x b double).  Zero scratch when nthreads == 1; when nthreads > 1, chunks
 * vectors so thread-local scratch stays <= 64 MB (no nthreads * n * b * 8 blowup). */
int fg_symv(const float *G, int64_t n, const double *X, int b, double scale, double *Y,
            int nthreads) {
#ifdef _OPENMP
    if (nthreads <= 0) nthreads = omp_get_max_threads();
#else
    nthreads = 1;
#endif
    if (n <= 0 || b <= 0) return 0;
    if (nthreads == 1) {
        memset(Y, 0, sizeof(double) * (size_t)n * (size_t)b);
        for (int64_t j = 0; j < n; j++) {
            const float *restrict g = G + col_off(n, j);
            const int64_t len = n - j;
            for (int v = 0; v < b; v++) {
                const double *restrict x = X + (size_t)v * n;
                double *restrict a = Y + (size_t)v * n;
                const double xj = x[j];
                double s = (double)g[0] * xj;
                for (int64_t i = 1; i < len; i++) {
                    const double gij = (double)g[i];
                    a[j + i] += gij * xj;
                    s += gij * x[j + i];
                }
                a[j] += s;
            }
        }
        if (scale != 1.0) {
            for (size_t k = 0; k < (size_t)n * (size_t)b; k++) Y[k] *= scale;
        }
        return 0;
    }
    size_t max_bytes = 64ULL << 20;
    size_t per_vec = (size_t)nthreads * (size_t)n * sizeof(double);
    int vb_max = (per_vec > 0 && max_bytes >= per_vec) ? (int)(max_bytes / per_vec) : 1;
    if (vb_max > 8) vb_max = 8;
    if (vb_max > b) vb_max = b;
    double *buf = malloc((size_t)nthreads * (size_t)n * (size_t)vb_max * sizeof(double));
    if (!buf) return -1;
    for (int v0 = 0; v0 < b; v0 += vb_max) {
        int vb = b - v0 < vb_max ? b - v0 : vb_max;
        memset(buf, 0, (size_t)nthreads * (size_t)n * (size_t)vb * sizeof(double));
        #pragma omp parallel num_threads(nthreads)
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            double *restrict acc = buf + (size_t)tid * (size_t)n * (size_t)vb;
            #pragma omp for schedule(dynamic, 32)
            for (int64_t j = 0; j < n; j++) {
                const float *restrict g = G + col_off(n, j);
                const int64_t len = n - j;
                for (int v = 0; v < vb; v++) {
                    const double *restrict x = X + (size_t)(v0 + v) * n;
                    double *restrict a = acc + (size_t)v * n;
                    const double xj = x[j];
                    double s = (double)g[0] * xj;
                    for (int64_t i = 1; i < len; i++) {
                        const double gij = (double)g[i];
                        a[j + i] += gij * xj;
                        s += gij * x[j + i];
                    }
                    a[j] += s;
                }
            }
        }
        for (int v = 0; v < vb; v++) {
            double *restrict y = Y + (size_t)(v0 + v) * n;
            for (int64_t i = 0; i < n; i++) {
                double s = 0.0;
                for (int t = 0; t < nthreads; t++)
                    s += buf[((size_t)t * vb + (size_t)v) * (size_t)n + (size_t)i];
                y[i] = scale * s;
            }
        }
    }
    free(buf);
    return 0;
}

/* T ((n - j0) x (j1 - j0), column-major, float32) = strictly lower-triangle tile of
 *   sum_k coef[k] * G_k   (scaled by dsc[i] * dsc[j] when dsc != NULL),
 * with zeros on and above the diagonal.  Fuses all K packed GRMs in one sweep so
 * tiled sgemm needs no dense n x n matrix H. */
void fg_unpack_lincomb_tile(const float *const *G, const double *coef, int K, int64_t n,
                            int64_t j0, int64_t j1, const double *dsc, float *T, int nthreads) {
    const int64_t rows = n - j0;
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int64_t j = j0; j < j1; j++) {
        float *restrict t = T + (size_t)(j - j0) * (size_t)rows;
        const int64_t top = j - j0 + 1;
        memset(t, 0, sizeof(float) * (size_t)top);
        const int64_t len = n - j - 1;
        if (len <= 0) continue;
        float *restrict dst = t + top;
        const int64_t off = col_off(n, j) + 1;
        int first = 1;
        for (int k = 0; k < K; k++) {
            const float c = (float)coef[k];
            if (c == 0.0f) continue;
            const float *restrict g = G[k] + off;
            if (first) {
                for (int64_t i = 0; i < len; i++) dst[i] = c * g[i];
                first = 0;
            } else {
                for (int64_t i = 0; i < len; i++) dst[i] += c * g[i];
            }
        }
        if (first) {
            memset(dst, 0, sizeof(float) * (size_t)len);
        } else if (dsc) {
            const float dj = (float)dsc[j];
            const double *restrict dd = dsc + j + 1;
            for (int64_t i = 0; i < len; i++) dst[i] *= dj * (float)dd[i];
        }
    }
}

/* Y (n x b, float32, column-major) = (D (sum_k coef[k] G_k) D + diag(dadd)) * X,
 * fused over all K packed GRMs in one streaming sweep, without allocating dense H.
 * Uses double accumulators in bounded <= 64 MB scratch (single thread: 1 x n x vb). */
int fg_lincomb_symv_f(const float *const *G, const double *coef, int K, int64_t n,
                      const float *X, int b, const double *dadd, const double *dsc,
                      float *Y, int nthreads) {
#ifdef _OPENMP
    if (nthreads <= 0) nthreads = omp_get_max_threads();
#else
    nthreads = 1;
#endif
    if (n <= 0 || b <= 0) return 0;
    const int64_t CH = 2048;
    size_t max_bytes = 64ULL << 20;
    size_t per_vec = (size_t)nthreads * (size_t)n * sizeof(double);
    int vb_max = (per_vec > 0 && max_bytes >= per_vec) ? (int)(max_bytes / per_vec) : 1;
    if (vb_max > 8) vb_max = 8;
    if (vb_max > b) vb_max = b;
    double *buf = malloc((size_t)nthreads * (size_t)n * (size_t)vb_max * sizeof(double));
    if (!buf) return -1;
    for (int v0 = 0; v0 < b; v0 += vb_max) {
        int vb = b - v0 < vb_max ? b - v0 : vb_max;
        memset(buf, 0, (size_t)nthreads * (size_t)n * (size_t)vb * sizeof(double));
        #pragma omp parallel num_threads(nthreads)
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            double *restrict acc = buf + (size_t)tid * (size_t)n * (size_t)vb;
            float hbuf[2048];
            #pragma omp for schedule(dynamic, 16)
            for (int64_t j = 0; j < n; j++) {
                const int64_t off = col_off(n, j);
                const int64_t len = n - j - 1;
                const double dj = dsc ? dsc[j] : 1.0;
                double diag = 0.0;
                for (int k = 0; k < K; k++) {
                    if (coef[k] != 0.0) diag += coef[k] * (double)G[k][off];
                }
                if (dsc) diag *= dj * dj;
                if (dadd) diag += dadd[j];
                double s_row[8];
                for (int v = 0; v < vb; v++) {
                    s_row[v] = diag * (double)X[(size_t)(v0 + v) * n + (size_t)j];
                }
                for (int64_t i0 = 0; i0 < len; i0 += CH) {
                    const int64_t m = len - i0 < CH ? len - i0 : CH;
                    const int64_t base = off + 1 + i0;
                    int first = 1;
                    for (int k = 0; k < K; k++) {
                        const float c = (float)coef[k];
                        if (c == 0.0f) continue;
                        const float *restrict g = G[k] + base;
                        if (first) {
                            for (int64_t i = 0; i < m; i++) hbuf[i] = c * g[i];
                            first = 0;
                        } else {
                            for (int64_t i = 0; i < m; i++) hbuf[i] += c * g[i];
                        }
                    }
                    if (first) continue;
                    if (dsc) {
                        const float djf = (float)dj;
                        const double *restrict dd = dsc + j + 1 + i0;
                        for (int64_t i = 0; i < m; i++) hbuf[i] *= djf * (float)dd[i];
                    }
                    const int64_t r0 = j + 1 + i0;
                    for (int v = 0; v < vb; v++) {
                        const float *restrict x = X + (size_t)(v0 + v) * n;
                        double *restrict a = acc + (size_t)v * n + r0;
                        const double xj = (double)x[j];
                        const float *restrict xr = x + r0;
                        double sv = s_row[v];
                        for (int64_t i = 0; i < m; i++) {
                            const double hij = (double)hbuf[i];
                            a[i] += hij * xj;
                            sv += hij * (double)xr[i];
                        }
                        s_row[v] = sv;
                    }
                }
                for (int v = 0; v < vb; v++) {
                    acc[(size_t)v * n + (size_t)j] += s_row[v];
                }
            }
        }
        for (int v = 0; v < vb; v++) {
            float *restrict y = Y + (size_t)(v0 + v) * n;
            for (int64_t i = 0; i < n; i++) {
                double s = 0.0;
                for (int t = 0; t < nthreads; t++)
                    s += buf[((size_t)t * vb + (size_t)v) * (size_t)n + (size_t)i];
                y[i] = (float)s;
            }
        }
    }
    free(buf);
    return 0;
}

/* T ((n - j0) x (j1 - j0), column-major) = rows j0..n-1 of columns j0..j1-1 of the lower
 * triangle (zeros above the diagonal), so that products with many vectors can use sgemm */
void fg_unpack_tile(const float *G, int64_t n, int64_t j0, int64_t j1, float *T, int nthreads) {
    const int64_t rows = n - j0;
    #pragma omp parallel for schedule(static) num_threads(nthreads)
    for (int64_t j = j0; j < j1; j++) {
        float *t = T + (size_t)(j - j0) * rows;
        const int64_t top = j - j0;
        if (top > 0) memset(t, 0, sizeof(float) * (size_t)top);
        memcpy(t + top, G + col_off(n, j), sizeof(float) * (size_t)(n - j));
    }
}

/* sum_ij A_ij G_ij for a symmetric n x n block A (column-major with leading dimension
 * ld, lower triangle valid) and packed G */
#define DEF_TRDOT(NAME, T)                                                                \
    double NAME(const T *A, int64_t ld, const float *G, int64_t n, int nthreads) {        \
        double tot = 0;                                                                   \
        _Pragma("omp parallel for schedule(dynamic, 16) reduction(+:tot) num_threads(nthreads)") \
        for (int64_t j = 0; j < n; j++) {                                                 \
            const T *restrict a = A + j * ld + j;                                         \
            const float *restrict g = G + col_off(n, j);                                  \
            const int64_t len = n - j;                                                    \
            double s = 0;                                                                 \
            for (int64_t i = 1; i < len; i++) s += (double)a[i] * (double)g[i];           \
            tot += 2.0 * s + (double)a[0] * (double)g[0];                                 \
        }                                                                                 \
        return tot;                                                                       \
    }
DEF_TRDOT(fg_trdot_f, float)
DEF_TRDOT(fg_trdot_d, double)

void fg_diag(const float *G, int64_t n, double scale, double *d) {
    for (int64_t j = 0; j < n; j++) d[j] = scale * (double)G[col_off(n, j)];
}

/* out (packed, m individuals) = G[idx, idx] for a packed G of n individuals */
void fg_subset(const float *G, int64_t n, const int64_t *idx, int64_t m, float *out, int nthreads) {
    #pragma omp parallel for schedule(dynamic, 16) num_threads(nthreads)
    for (int64_t j = 0; j < m; j++) {
        float *o = out + col_off(m, j);
        const int64_t b = idx[j];
        for (int64_t i = j; i < m; i++) {
            const int64_t a = idx[i];
            o[i - j] = a >= b ? G[col_off(n, b) + (a - b)] : G[col_off(n, a) + (b - a)];
        }
    }
}

/* sum_ab M_ab G_ab for a general (non-symmetric) n x n column-major block M and packed
 * symmetric G: used for the cross-trait blocks of the inverse in multi-trait models */
#define DEF_TRDOT_GEN(NAME, T)                                                            \
    double NAME(const T *M, int64_t ldm, const float *G, int64_t n, int nthreads) {       \
        double tot = 0;                                                                   \
        _Pragma("omp parallel for schedule(dynamic, 16) reduction(+:tot) num_threads(nthreads)") \
        for (int64_t j = 0; j < n; j++) {                                                 \
            const float *restrict g = G + col_off(n, j);                                  \
            const T *restrict mc = M + j * ldm; /* column j */                            \
            double s = (double)mc[j] * (double)g[0];                                      \
            for (int64_t i = j + 1; i < n; i++)                                           \
                s += (double)g[i - j] * ((double)mc[i] + (double)M[i * ldm + j]);         \
            tot += s;                                                                     \
        }                                                                                 \
        return tot;                                                                       \
    }
DEF_TRDOT_GEN(fg_trdot_gen_f, float)
DEF_TRDOT_GEN(fg_trdot_gen_d, double)

/*
 * S[a*K + b] = sum_ij G_a,ij * G_b,ij  (= tr(G_a G_b)) for all pairs, in ONE sweep over
 * the matrices: each column is cut into chunks that stay in cache while the K(K+1)/2
 * dot products among the K chunks are taken.  Memory traffic is that of reading every
 * GRM once; a naive pairwise loop would read them K times.
 * With w != NULL each term is weighted by (w_i + w_j)/2, which gives tr(G_a W G_b) for
 * W = diag(w) (needed by the control variates of weighted models), or, with wprod != 0,
 * by w_i w_j, which gives tr(G_a W G_b W) (pair weights of the moment starting values).
 */
int fg_gram(const float *const *G, int K, int64_t n, const double *w, int wprod, double *S, int nthreads) {
#ifdef _OPENMP
    if (nthreads <= 0) nthreads = omp_get_max_threads();
#else
    nthreads = 1;
#endif
    const int64_t CH = 2048;
    double *acc = calloc((size_t)nthreads * K * K, sizeof(double));
    if (!acc) return -1;
    #pragma omp parallel num_threads(nthreads)
    {
#ifdef _OPENMP
        double *restrict A = acc + (size_t)omp_get_thread_num() * K * K;
#else
        double *restrict A = acc;
#endif
        #pragma omp for schedule(dynamic, 8)
        for (int64_t j = 0; j < n; j++) {
            const int64_t off = col_off(n, j), len = n - j;
            const double wj = w ? w[j] : 1.0;
            for (int a = 0; a < K; a++)      /* diagonal entries count once, not twice */
                for (int b = 0; b <= a; b++)
                    A[a * K + b] -= (wprod ? wj * wj : wj) * (double)G[a][off] * (double)G[b][off];
            for (int64_t i0 = 0; i0 < len; i0 += CH) {
                const int64_t m = len - i0 < CH ? len - i0 : CH;
                float ww[2048], xw[2048];
                if (w && wprod) for (int64_t i = 0; i < m; i++) ww[i] = (float)(wj * w[j + i0 + i]);
                else if (w) for (int64_t i = 0; i < m; i++) ww[i] = (float)(0.5 * (wj + w[j + i0 + i]));
                for (int a = 0; a < K; a++) {
                    const float *restrict x = G[a] + off + i0;
                    if (w) {
                        for (int64_t i = 0; i < m; i++) xw[i] = x[i] * ww[i];
                        x = xw;
                    }
                    for (int b = 0; b <= a; b++) {
                        const float *restrict y = G[b] + off + i0;
                        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                        int64_t i = 0;
                        for (; i + 4 <= m; i += 4) {
                            s0 += x[i] * y[i]; s1 += x[i + 1] * y[i + 1];
                            s2 += x[i + 2] * y[i + 2]; s3 += x[i + 3] * y[i + 3];
                        }
                        for (; i < m; i++) s0 += x[i] * y[i];
                        A[a * K + b] += 2.0 * ((double)s0 + (double)s1 + (double)s2 + (double)s3);
                    }
                }
            }
        }
    }
    for (int a = 0; a < K; a++)
        for (int b = 0; b <= a; b++) {
            double s = 0;
            for (int t = 0; t < nthreads; t++) s += acc[(size_t)t * K * K + a * K + b];
            S[a * K + b] = S[b * K + a] = s;
        }
    free(acc);
    return 0;
}

/* out (n x m, column-major) = columns idx[0..m-1] of the full symmetric matrix */
void fg_cols(const float *G, int64_t n, const int64_t *idx, int64_t m, float *out, int nthreads) {
    #pragma omp parallel for schedule(dynamic, 4) num_threads(nthreads)
    for (int64_t c = 0; c < m; c++) {
        const int64_t j = idx[c];
        float *o = out + (size_t)c * n;
        for (int64_t i = 0; i < j; i++) o[i] = G[col_off(n, i) + (j - i)];   /* row j of earlier columns */
        memcpy(o + j, G + col_off(n, j), sizeof(float) * (size_t)(n - j));   /* column j itself */
    }
}
