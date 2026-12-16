/*
 * falconer unified 2-bit PLINK .bed matrix-free operators (plain C, OpenMP, BLAS-3).
 *
 * Operates directly on SNP-major 2-bit packed .bed bytes (m x bps, bps = ceil(n_all / 4);
 * 2-bit codes for copies of A1: 00 -> 2, 01 -> missing, 10 -> 1, 11 -> 0):
 *
 *   fsg_bed_set_blas       register Fortran LP64 sgemm / dgemm function pointers
 *   fsg_bed_counts         fast LUT 2-bit code counts per SNP (rows == NULL or subset)
 *   fsg_bed_decode_f64     LUT decode (p, n) row-major float64
 *   fsg_bed_decode_f32     LUT decode (p, n) row-major float32
 *   fsg_bed_decode_cols_f64  cache-tiled LUT decode (n, p) individual-major float64
 *   fsg_bed_missing_csr    SWAR 64-bit sparse missing-index list (CSR offsets + indices)
 *   fsg_bed_missing_sum_f64  SWAR 64-bit sum of V rows at missing genotype calls per SNP
 *   fsg_bed_zt_v_f64/f32   individual-tiled (IB=4096) Z^T V with float64 accumulation
 *   fsg_bed_z_u_f64/f32    individual-tiled (IB=4096) Z U   with float64 accumulation
 *   fsg_bed_z_zt_v_f64/f32 fused single-pass sum_b Z_b diag(w_b) (Z_b^T V) directly from
 *                          SNP-major .bed bytes (zero transpose; powers PCA and BOLT-REML)
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) && defined(__has_attribute)
#if __has_attribute(target_clones)
#define FSG_CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#endif
#endif
#ifndef FSG_CLONES
#define FSG_CLONES
#endif

#define BED_IB 4096   /* individual tile (multiple of 4; 64 x 4096 x 8 B = 2 MB L2 tile) */
#define BED_SB 64     /* SNP slab size */

typedef void (*fsg_sgemm_fn)(const char *, const char *, const int *, const int *, const int *,
                             const float *, const float *, const int *, const float *, const int *,
                             const float *, float *, const int *);
typedef void (*fsg_dgemm_fn)(const char *, const char *, const int *, const int *, const int *,
                             const double *, const double *, const int *, const double *, const int *,
                             const double *, double *, const int *);

static fsg_sgemm_fn g_sgemm = NULL;
static fsg_dgemm_fn g_dgemm = NULL;

void fsg_bed_set_blas(void *sgemm_ptr, void *dgemm_ptr) {
    g_sgemm = (fsg_sgemm_fn)sgemm_ptr;
    g_dgemm = (fsg_dgemm_fn)dgemm_ptr;
}

/* Raw dosage per 2-bit code (missing = 0): 00 -> 2, 01 -> 0, 10 -> 1, 11 -> 0 */
static const double RAW_DOS_F64[4] = {2.0, 0.0, 1.0, 0.0};
static const float  RAW_DOS_F32[4] = {2.0f, 0.0f, 1.0f, 0.0f};

static double RAW_BLUT_F64[256][4];
static float  RAW_BLUT_F32[256][4];
static uint64_t CNT_LUT[256];
static int g_luts_ready = 0;

static void init_luts(void) {
    if (g_luts_ready) return;
    for (unsigned b = 0; b < 256; b++) {
        uint64_t c = 0;
        for (int k = 0; k < 4; k++) {
            unsigned code = (b >> (2 * k)) & 3u;
            RAW_BLUT_F64[b][k] = RAW_DOS_F64[code];
            RAW_BLUT_F32[b][k] = RAW_DOS_F32[code];
            c += (uint64_t)1 << (16 * code);
        }
        CNT_LUT[b] = c;
    }
    g_luts_ready = 1;
}

/* Row-major GEMM helpers using registered Fortran LP64 BLAS (with safe fallback loops).
 * C (M x N) = alpha * op(A) * op(B) + beta * C, all row-major. */
static void rm_dgemm(int transA, int transB, int64_t M, int64_t N, int64_t K,
                     double alpha, const double *A, int64_t lda,
                     const double *B, int64_t ldb,
                     double beta, double *C, int64_t ldc) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        if (beta == 0.0) {
            for (int64_t i = 0; i < M; i++) memset(C + i * ldc, 0, sizeof(double) * (size_t)N);
        } else if (beta != 1.0) {
            for (int64_t i = 0; i < M; i++)
                for (int64_t j = 0; j < N; j++) C[i * ldc + j] *= beta;
        }
        return;
    }
    if (g_dgemm) {
        const char ta = transB ? 'T' : 'N';
        const char tb = transA ? 'T' : 'N';
        int ni = (int)N, mi = (int)M, ki = (int)K;
        int ldbi = (int)ldb, ldai = (int)lda, ldci = (int)ldc;
        g_dgemm(&ta, &tb, &ni, &mi, &ki, &alpha, B, &ldbi, A, &ldai, &beta, C, &ldci);
        return;
    }
    /* Portable fallback */
    for (int64_t i = 0; i < M; i++) {
        double *ci = C + i * ldc;
        if (beta == 0.0) memset(ci, 0, sizeof(double) * (size_t)N);
        else if (beta != 1.0) { for (int64_t j = 0; j < N; j++) ci[j] *= beta; }
    }
    if (!transA && !transB) {
        for (int64_t i = 0; i < M; i++)
            for (int64_t k = 0; k < K; k++) {
                double a = alpha * A[i * lda + k];
                const double *bk = B + k * ldb;
                double *ci = C + i * ldc;
                for (int64_t j = 0; j < N; j++) ci[j] += a * bk[j];
            }
    } else if (transA && !transB) {
        for (int64_t k = 0; k < K; k++)
            for (int64_t i = 0; i < M; i++) {
                double a = alpha * A[k * lda + i];
                const double *bk = B + k * ldb;
                double *ci = C + i * ldc;
                for (int64_t j = 0; j < N; j++) ci[j] += a * bk[j];
            }
    } else if (!transA && transB) {
        for (int64_t i = 0; i < M; i++)
            for (int64_t j = 0; j < N; j++) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; k++) acc += A[i * lda + k] * B[j * ldb + k];
                C[i * ldc + j] += alpha * acc;
            }
    } else {
        for (int64_t i = 0; i < M; i++)
            for (int64_t j = 0; j < N; j++) {
                double acc = 0.0;
                for (int64_t k = 0; k < K; k++) acc += A[k * lda + i] * B[j * ldb + k];
                C[i * ldc + j] += alpha * acc;
            }
    }
}

static void rm_sgemm(int transA, int transB, int64_t M, int64_t N, int64_t K,
                     float alpha, const float *A, int64_t lda,
                     const float *B, int64_t ldb,
                     float beta, float *C, int64_t ldc) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        if (beta == 0.0f) {
            for (int64_t i = 0; i < M; i++) memset(C + i * ldc, 0, sizeof(float) * (size_t)N);
        } else if (beta != 1.0f) {
            for (int64_t i = 0; i < M; i++)
                for (int64_t j = 0; j < N; j++) C[i * ldc + j] *= beta;
        }
        return;
    }
    if (g_sgemm) {
        const char ta = transB ? 'T' : 'N';
        const char tb = transA ? 'T' : 'N';
        int ni = (int)N, mi = (int)M, ki = (int)K;
        int ldbi = (int)ldb, ldai = (int)lda, ldci = (int)ldc;
        g_sgemm(&ta, &tb, &ni, &mi, &ki, &alpha, B, &ldbi, A, &ldai, &beta, C, &ldci);
        return;
    }
    for (int64_t i = 0; i < M; i++) {
        float *ci = C + i * ldc;
        if (beta == 0.0f) memset(ci, 0, sizeof(float) * (size_t)N);
        else if (beta != 1.0f) { for (int64_t j = 0; j < N; j++) ci[j] *= beta; }
    }
    if (!transA && !transB) {
        for (int64_t i = 0; i < M; i++)
            for (int64_t k = 0; k < K; k++) {
                float a = alpha * A[i * lda + k];
                const float *bk = B + k * ldb;
                float *ci = C + i * ldc;
                for (int64_t j = 0; j < N; j++) ci[j] += a * bk[j];
            }
    } else if (transA && !transB) {
        for (int64_t k = 0; k < K; k++)
            for (int64_t i = 0; i < M; i++) {
                float a = alpha * A[k * lda + i];
                const float *bk = B + k * ldb;
                float *ci = C + i * ldc;
                for (int64_t j = 0; j < N; j++) ci[j] += a * bk[j];
            }
    } else {
        for (int64_t i = 0; i < M; i++)
            for (int64_t j = 0; j < N; j++) {
                float acc = 0.0f;
                for (int64_t k = 0; k < K; k++) {
                    float av = transA ? A[k * lda + i] : A[i * lda + k];
                    float bv = transB ? B[j * ldb + k] : B[k * ldb + j];
                    acc += av * bv;
                }
                C[i * ldc + j] += alpha * acc;
            }
    }
}

/* =========================================================================
 * Fast LUT tile decoders (SNP-major .bed -> (sb x ib) row-major tile)
 * ========================================================================= */
static inline void prep_row_gather(const int64_t *rows, int64_t i0, int64_t ib,
                                   int64_t *rbyte, uint8_t *rsh) {
    const int64_t *r = rows + i0;
    for (int64_t i = 0; i < ib; i++) {
        rbyte[i] = r[i] >> 2;
        rsh[i] = (uint8_t)((r[i] & 3) * 2);
    }
}

FSG_CLONES static void decode_tile_f64(
        const uint8_t *packed, int64_t bps, const int64_t *rows,
        const int64_t *rbyte, const uint8_t *rsh,
        int64_t i0, int64_t ib, const int64_t *cols, int64_t col0,
        int64_t s0, int64_t sb, const double *lut, double *out, int64_t ldx) {
    int64_t q0 = i0 >> 2;
    int64_t full = ib >> 2;
    for (int64_t s = 0; s < sb; s++) {
        int64_t k = s0 + s;
        int64_t snp = cols ? cols[k] : (col0 + k);
        const uint8_t *src = packed + snp * bps;
        double *dst = out + s * ldx;
        if (!lut) {
            if (!rows) {
                const uint8_t *p = src + q0;
                for (int64_t q = 0; q < full; q++) {
                    memcpy(dst + 4 * q, RAW_BLUT_F64[p[q]], 4 * sizeof(double));
                }
                for (int64_t j = full * 4; j < ib; j++) {
                    int64_t idx = i0 + j;
                    dst[j] = RAW_DOS_F64[(src[idx >> 2] >> ((idx & 3) * 2)) & 3];
                }
            } else {
                int64_t i = 0;
                for (; i + 3 < ib; i += 4) {
                    dst[i]     = RAW_DOS_F64[(src[rbyte[i]]     >> rsh[i])     & 3];
                    dst[i + 1] = RAW_DOS_F64[(src[rbyte[i + 1]] >> rsh[i + 1]) & 3];
                    dst[i + 2] = RAW_DOS_F64[(src[rbyte[i + 2]] >> rsh[i + 2]) & 3];
                    dst[i + 3] = RAW_DOS_F64[(src[rbyte[i + 3]] >> rsh[i + 3]) & 3];
                }
                for (; i < ib; i++) dst[i] = RAW_DOS_F64[(src[rbyte[i]] >> rsh[i]) & 3];
            }
        } else {
            const double *t = lut + 4 * k;
            if (t[0] == 0.0 && t[1] == 0.0 && t[2] == 0.0 && t[3] == 0.0) {
                memset(dst, 0, sizeof(double) * (size_t)ib);
                continue;
            }
            if (!rows) {
                const uint8_t *p = src + q0;
                double nlut[16][2];
                for (int c1 = 0; c1 < 4; c1++)
                    for (int c0 = 0; c0 < 4; c0++) {
                        nlut[c1 * 4 + c0][0] = t[c0];
                        nlut[c1 * 4 + c0][1] = t[c1];
                    }
                if (full >= 256) {
                    double blut[256][4];
                    for (int hi = 0; hi < 16; hi++) {
                        double h0 = nlut[hi][0], h1 = nlut[hi][1];
                        for (int lo = 0; lo < 16; lo++) {
                            int b = (hi << 4) | lo;
                            blut[b][0] = nlut[lo][0];
                            blut[b][1] = nlut[lo][1];
                            blut[b][2] = h0;
                            blut[b][3] = h1;
                        }
                    }
                    for (int64_t q = 0; q < full; q++) {
                        memcpy(dst + 4 * q, blut[p[q]], 4 * sizeof(double));
                    }
                } else {
                    for (int64_t q = 0; q < full; q++) {
                        unsigned b = p[q];
                        dst[4 * q]     = nlut[b & 15][0];
                        dst[4 * q + 1] = nlut[b & 15][1];
                        dst[4 * q + 2] = nlut[b >> 4][0];
                        dst[4 * q + 3] = nlut[b >> 4][1];
                    }
                }
                for (int64_t j = full * 4; j < ib; j++) {
                    int64_t idx = i0 + j;
                    dst[j] = t[(src[idx >> 2] >> ((idx & 3) * 2)) & 3];
                }
            } else {
                int64_t i = 0;
                for (; i + 3 < ib; i += 4) {
                    dst[i]     = t[(src[rbyte[i]]     >> rsh[i])     & 3];
                    dst[i + 1] = t[(src[rbyte[i + 1]] >> rsh[i + 1]) & 3];
                    dst[i + 2] = t[(src[rbyte[i + 2]] >> rsh[i + 2]) & 3];
                    dst[i + 3] = t[(src[rbyte[i + 3]] >> rsh[i + 3]) & 3];
                }
                for (; i < ib; i++) dst[i] = t[(src[rbyte[i]] >> rsh[i]) & 3];
            }
        }
    }
}

FSG_CLONES static void decode_tile_f32(
        const uint8_t *packed, int64_t bps, const int64_t *rows,
        const int64_t *rbyte, const uint8_t *rsh,
        int64_t i0, int64_t ib, const int64_t *cols, int64_t col0,
        int64_t s0, int64_t sb, const float *lut, float *out, int64_t ldx) {
    int64_t q0 = i0 >> 2;
    int64_t full = ib >> 2;
    for (int64_t s = 0; s < sb; s++) {
        int64_t k = s0 + s;
        int64_t snp = cols ? cols[k] : (col0 + k);
        const uint8_t *src = packed + snp * bps;
        float *dst = out + s * ldx;
        if (!lut) {
            if (!rows) {
                const uint8_t *p = src + q0;
                for (int64_t q = 0; q < full; q++) {
                    memcpy(dst + 4 * q, RAW_BLUT_F32[p[q]], 4 * sizeof(float));
                }
                for (int64_t j = full * 4; j < ib; j++) {
                    int64_t idx = i0 + j;
                    dst[j] = RAW_DOS_F32[(src[idx >> 2] >> ((idx & 3) * 2)) & 3];
                }
            } else {
                int64_t i = 0;
                for (; i + 3 < ib; i += 4) {
                    dst[i]     = RAW_DOS_F32[(src[rbyte[i]]     >> rsh[i])     & 3];
                    dst[i + 1] = RAW_DOS_F32[(src[rbyte[i + 1]] >> rsh[i + 1]) & 3];
                    dst[i + 2] = RAW_DOS_F32[(src[rbyte[i + 2]] >> rsh[i + 2]) & 3];
                    dst[i + 3] = RAW_DOS_F32[(src[rbyte[i + 3]] >> rsh[i + 3]) & 3];
                }
                for (; i < ib; i++) dst[i] = RAW_DOS_F32[(src[rbyte[i]] >> rsh[i]) & 3];
            }
        } else {
            const float *t = lut + 4 * k;
            if (t[0] == 0.0f && t[1] == 0.0f && t[2] == 0.0f && t[3] == 0.0f) {
                memset(dst, 0, sizeof(float) * (size_t)ib);
                continue;
            }
            if (!rows) {
                const uint8_t *p = src + q0;
                float nlut[16][2];
                for (int c1 = 0; c1 < 4; c1++)
                    for (int c0 = 0; c0 < 4; c0++) {
                        nlut[c1 * 4 + c0][0] = t[c0];
                        nlut[c1 * 4 + c0][1] = t[c1];
                    }
                if (full >= 256) {
                    float blut[256][4];
                    for (int hi = 0; hi < 16; hi++) {
                        float h0 = nlut[hi][0], h1 = nlut[hi][1];
                        for (int lo = 0; lo < 16; lo++) {
                            int b = (hi << 4) | lo;
                            blut[b][0] = nlut[lo][0];
                            blut[b][1] = nlut[lo][1];
                            blut[b][2] = h0;
                            blut[b][3] = h1;
                        }
                    }
                    for (int64_t q = 0; q < full; q++) {
                        memcpy(dst + 4 * q, blut[p[q]], 4 * sizeof(float));
                    }
                } else {
                    for (int64_t q = 0; q < full; q++) {
                        unsigned b = p[q];
                        dst[4 * q]     = nlut[b & 15][0];
                        dst[4 * q + 1] = nlut[b & 15][1];
                        dst[4 * q + 2] = nlut[b >> 4][0];
                        dst[4 * q + 3] = nlut[b >> 4][1];
                    }
                }
                for (int64_t j = full * 4; j < ib; j++) {
                    int64_t idx = i0 + j;
                    dst[j] = t[(src[idx >> 2] >> ((idx & 3) * 2)) & 3];
                }
            } else {
                int64_t i = 0;
                for (; i + 3 < ib; i += 4) {
                    dst[i]     = t[(src[rbyte[i]]     >> rsh[i])     & 3];
                    dst[i + 1] = t[(src[rbyte[i + 1]] >> rsh[i + 1]) & 3];
                    dst[i + 2] = t[(src[rbyte[i + 2]] >> rsh[i + 2]) & 3];
                    dst[i + 3] = t[(src[rbyte[i + 3]] >> rsh[i + 3]) & 3];
                }
                for (; i < ib; i++) dst[i] = t[(src[rbyte[i]] >> rsh[i]) & 3];
            }
        }
    }
}

/* =========================================================================
 * 1. Code counts per SNP
 * ========================================================================= */
void fsg_bed_counts(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                    const int64_t *cols, int64_t col0, int64_t p, int64_t *cnt, int nthreads) {
    init_luts();
    if (nthreads < 1) nthreads = 1;
    int64_t *rbyte = NULL;
    uint8_t *rsh = NULL;
    if (rows && n > 0) {
        rbyte = (int64_t *)malloc(sizeof(int64_t) * (size_t)n);
        rsh = (uint8_t *)malloc(sizeof(uint8_t) * (size_t)n);
        prep_row_gather(rows, 0, n, rbyte, rsh);
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t k = 0; k < p; k++) {
        int64_t snp = cols ? cols[k] : (col0 + k);
        const uint8_t *src = packed + snp * bps;
        int64_t c[4] = {0, 0, 0, 0};
        if (rows) {
            int64_t i = 0;
            for (; i + 3 < n; i += 4) {
                c[(src[rbyte[i]]     >> rsh[i])     & 3]++;
                c[(src[rbyte[i + 1]] >> rsh[i + 1]) & 3]++;
                c[(src[rbyte[i + 2]] >> rsh[i + 2]) & 3]++;
                c[(src[rbyte[i + 3]] >> rsh[i + 3]) & 3]++;
            }
            for (; i < n; i++) c[(src[rbyte[i]] >> rsh[i]) & 3]++;
        } else {
            int64_t full = n >> 2;
            for (int64_t q0 = 0; q0 < full; q0 += 16000) {
                int64_t q1 = q0 + 16000 < full ? q0 + 16000 : full;
                uint64_t a = 0, b = 0;
                int64_t q = q0;
                for (; q + 1 < q1; q += 2) { a += CNT_LUT[src[q]]; b += CNT_LUT[src[q + 1]]; }
                if (q < q1) a += CNT_LUT[src[q]];
                for (int u = 0; u < 4; u++)
                    c[u] += (int64_t)((a >> (16 * u)) & 0xffff) + (int64_t)((b >> (16 * u)) & 0xffff);
            }
            for (int64_t j = full * 4; j < n; j++) c[(src[j >> 2] >> ((j & 3) * 2)) & 3]++;
        }
        memcpy(cnt + 4 * k, c, sizeof(c));
    }
    free(rbyte);
    free(rsh);
}

/* =========================================================================
 * 2. LUT decode helpers
 * ========================================================================= */
void fsg_bed_decode_f64(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                        const int64_t *cols, int64_t col0, int64_t p,
                        const double *lut, double *out, int64_t ldx, int nthreads) {
    init_luts();
    if (nthreads < 1) nthreads = 1;
    if (p <= 0 || n <= 0) return;
    int64_t *rbyte = NULL;
    uint8_t *rsh = NULL;
    if (rows) {
        rbyte = (int64_t *)malloc(sizeof(int64_t) * (size_t)n);
        rsh = (uint8_t *)malloc(sizeof(uint8_t) * (size_t)n);
        prep_row_gather(rows, 0, n, rbyte, rsh);
    }
    int64_t nslabs = (p + BED_SB - 1) / BED_SB;
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t sl = 0; sl < nslabs; sl++) {
        int64_t s0 = sl * BED_SB;
        int64_t sb = p - s0 < BED_SB ? p - s0 : BED_SB;
        decode_tile_f64(packed, bps, rows, rbyte, rsh, 0, n, cols, col0, s0, sb, lut,
                        out + s0 * ldx, ldx);
    }
    free(rbyte);
    free(rsh);
}

void fsg_bed_decode_f32(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                        const int64_t *cols, int64_t col0, int64_t p,
                        const float *lut, float *out, int64_t ldx, int nthreads) {
    init_luts();
    if (nthreads < 1) nthreads = 1;
    if (p <= 0 || n <= 0) return;
    int64_t *rbyte = NULL;
    uint8_t *rsh = NULL;
    if (rows) {
        rbyte = (int64_t *)malloc(sizeof(int64_t) * (size_t)n);
        rsh = (uint8_t *)malloc(sizeof(uint8_t) * (size_t)n);
        prep_row_gather(rows, 0, n, rbyte, rsh);
    }
    int64_t nslabs = (p + BED_SB - 1) / BED_SB;
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t sl = 0; sl < nslabs; sl++) {
        int64_t s0 = sl * BED_SB;
        int64_t sb = p - s0 < BED_SB ? p - s0 : BED_SB;
        decode_tile_f32(packed, bps, rows, rbyte, rsh, 0, n, cols, col0, s0, sb, lut,
                        out + s0 * ldx, ldx);
    }
    free(rbyte);
    free(rsh);
}

/* Individual-major (n, p) decode directly from SNP-major .bed (for Standardized.block / gram) */
void fsg_bed_decode_cols_f64(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                             const int64_t *cols, int64_t col0, int64_t p,
                             const double *lut, double *out, int64_t ldo, int nthreads) {
    init_luts();
    if (nthreads < 1) nthreads = 1;
    if (p <= 0 || n <= 0) return;
    int64_t ib_step = BED_IB;
    if (n < (int64_t)nthreads * BED_IB && nthreads > 1) {
        ib_step = ((n + nthreads - 1) / nthreads + 3) & ~3LL;
        if (ib_step < 64) ib_step = 64;
    }
    int64_t nt_i = (n + ib_step - 1) / ib_step;
    #pragma omp parallel num_threads(nthreads)
    {
        double *tile = (double *)malloc(sizeof(double) * (size_t)BED_SB * (size_t)ib_step);
        int64_t *rbyte = rows ? (int64_t *)malloc(sizeof(int64_t) * (size_t)ib_step) : NULL;
        uint8_t *rsh = rows ? (uint8_t *)malloc(sizeof(uint8_t) * (size_t)ib_step) : NULL;
        #pragma omp for schedule(static)
        for (int64_t ti = 0; ti < nt_i; ti++) {
            int64_t i0 = ti * ib_step;
            int64_t ib = n - i0 < ib_step ? n - i0 : ib_step;
            if (rows) prep_row_gather(rows, i0, ib, rbyte, rsh);
            for (int64_t s0 = 0; s0 < p; s0 += BED_SB) {
                int64_t sb = p - s0 < BED_SB ? p - s0 : BED_SB;
                decode_tile_f64(packed, bps, rows, rbyte, rsh, i0, ib, cols, col0, s0, sb,
                                lut, tile, ib);
                /* Cache-friendly 16x16 blocked transpose tile (sb x ib) -> out[i0:i0+ib, s0:s0+sb] */
                for (int64_t ii = 0; ii < ib; ii += 16) {
                    int64_t ii1 = ii + 16 < ib ? ii + 16 : ib;
                    for (int64_t ss = 0; ss < sb; ss += 16) {
                        int64_t ss1 = ss + 16 < sb ? ss + 16 : sb;
                        for (int64_t i = ii; i < ii1; i++) {
                            double *dst = out + (i0 + i) * ldo + s0;
                            for (int64_t s = ss; s < ss1; s++) dst[s] = tile[s * ib + i];
                        }
                    }
                }
            }
        }
        free(rsh);
        free(rbyte);
        free(tile);
    }
}

/* =========================================================================
 * 3. SWAR 64-bit sparse missing-index lists & missing-row sums
 * ========================================================================= */
static inline unsigned missing_mask_u8(unsigned b) {
    unsigned x = b ^ 0x55u;
    return ~(x | (x >> 1)) & 0x55u;
}

static inline uint64_t missing_mask_u64(uint64_t w) {
    uint64_t x = w ^ 0x5555555555555555ULL;
    return ~(x | (x >> 1)) & 0x5555555555555555ULL;
}

/* Fill CSR missing indices for each SNP k in 0..p-1.
 * Caller supplies offsets[0..p] (prefix sum of per-SNP missing counts, e.g. from fsg_bed_counts)
 * and indices array of size offsets[p]. */
void fsg_bed_missing_indices(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                             const int64_t *cols, int64_t col0, int64_t p,
                             const int64_t *offsets, int32_t *indices, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    int64_t *rbyte = NULL;
    uint8_t *rsh = NULL;
    if (rows && n > 0) {
        rbyte = (int64_t *)malloc(sizeof(int64_t) * (size_t)n);
        rsh = (uint8_t *)malloc(sizeof(uint8_t) * (size_t)n);
        prep_row_gather(rows, 0, n, rbyte, rsh);
    }
    #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 32)
    for (int64_t k = 0; k < p; k++) {
        int64_t pos = offsets[k];
        int64_t end = offsets[k + 1];
        if (pos == end) continue;
        int64_t snp = cols ? cols[k] : (col0 + k);
        const uint8_t *src = packed + snp * bps;
        if (rows) {
            for (int64_t i = 0; i < n; i++) {
                if (((src[rbyte[i]] >> rsh[i]) & 3) == 1) {
                    if (pos < end) indices[pos++] = (int32_t)i;
                }
            }
        } else {
            int64_t full_bytes = n >> 2;
            int64_t q = 0;
            for (; q + 8 <= full_bytes; q += 8) {
                uint64_t w;
                memcpy(&w, src + q, 8);
                uint64_t mm = missing_mask_u64(w);
                while (mm) {
                    int bit = __builtin_ctzll(mm);
                    mm &= mm - 1;
                    int64_t idx = (q << 2) + (bit >> 1);
                    if (pos < end) indices[pos++] = (int32_t)idx;
                }
            }
            for (; q < full_bytes; q++) {
                unsigned mm = missing_mask_u8(src[q]);
                for (int b = 0; mm; b++, mm >>= 2) {
                    if ((mm & 1u) && pos < end) indices[pos++] = (int32_t)((q << 2) + b);
                }
            }
            for (int64_t i = full_bytes << 2; i < n; i++) {
                if (((src[i >> 2] >> ((i & 3) * 2)) & 3) == 1) {
                    if (pos < end) indices[pos++] = (int32_t)i;
                }
            }
        }
    }
    free(rbyte);
    free(rsh);
}

/* out[k, :] = sum_{i: code(k, i) == 1} V[i, :]  (p x L float64).
 * Uses 64-bit SWAR to skip 32 non-missing individuals per check, and skips SNPs with nmiss[k]==0. */
FSG_CLONES void fsg_bed_missing_sum_f64(
        const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
        const int64_t *cols, int64_t col0, int64_t p, const int64_t *nmiss,
        const double *V, int64_t L, double *out, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    if (p <= 0 || L <= 0) return;
    int64_t *rbyte = NULL;
    uint8_t *rsh = NULL;
    if (rows && n > 0) {
        rbyte = (int64_t *)malloc(sizeof(int64_t) * (size_t)n);
        rsh = (uint8_t *)malloc(sizeof(uint8_t) * (size_t)n);
        prep_row_gather(rows, 0, n, rbyte, rsh);
    }
    #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 32)
    for (int64_t k = 0; k < p; k++) {
        double *ok = out + k * L;
        memset(ok, 0, sizeof(double) * (size_t)L);
        if (nmiss && nmiss[k] == 0) continue;
        int64_t snp = cols ? cols[k] : (col0 + k);
        const uint8_t *src = packed + snp * bps;
        if (rows) {
            for (int64_t i = 0; i < n; i++) {
                if (((src[rbyte[i]] >> rsh[i]) & 3) == 1) {
                    const double *vi = V + i * L;
                    for (int64_t j = 0; j < L; j++) ok[j] += vi[j];
                }
            }
        } else {
            int64_t full_bytes = n >> 2;
            int64_t q = 0;
            for (; q + 8 <= full_bytes; q += 8) {
                uint64_t w;
                memcpy(&w, src + q, 8);
                uint64_t mm = missing_mask_u64(w);
                while (mm) {
                    int bit = __builtin_ctzll(mm);
                    mm &= mm - 1;
                    const double *vi = V + ((q << 2) + (bit >> 1)) * L;
                    for (int64_t j = 0; j < L; j++) ok[j] += vi[j];
                }
            }
            for (; q < full_bytes; q++) {
                unsigned mm = missing_mask_u8(src[q]);
                for (int b = 0; mm; b++, mm >>= 2) {
                    if (mm & 1u) {
                        const double *vi = V + ((q << 2) + b) * L;
                        for (int64_t j = 0; j < L; j++) ok[j] += vi[j];
                    }
                }
            }
            for (int64_t i = full_bytes << 2; i < n; i++) {
                if (((src[i >> 2] >> ((i & 3) * 2)) & 3) == 1) {
                    const double *vi = V + i * L;
                    for (int64_t j = 0; j < L; j++) ok[j] += vi[j];
                }
            }
        }
    }
    free(rbyte);
    free(rsh);
}

/* =========================================================================
 * 4. Individual-tiled Z^T V  (out: p x L float64, V: n x L float64)
 * ========================================================================= */
void fsg_bed_zt_v_f64(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                      const int64_t *cols, int64_t col0, int64_t p, const double *lut,
                      const double *V, int64_t L, double *out, int nthreads) {
    init_luts();
    if (nthreads < 1) nthreads = 1;
    if (p <= 0 || L <= 0) return;
    if (n <= 0) {
        memset(out, 0, sizeof(double) * (size_t)p * (size_t)L);
        return;
    }
    int64_t ib_max = n < BED_IB ? n : BED_IB;
    int64_t nslabs = (p + BED_SB - 1) / BED_SB;
    #pragma omp parallel num_threads(nthreads)
    {
        double *tile = (double *)malloc(sizeof(double) * (size_t)BED_SB * (size_t)ib_max);
        int64_t *rbyte = rows ? (int64_t *)malloc(sizeof(int64_t) * (size_t)ib_max) : NULL;
        uint8_t *rsh = rows ? (uint8_t *)malloc(sizeof(uint8_t) * (size_t)ib_max) : NULL;
        #pragma omp for schedule(dynamic, 1)
        for (int64_t sl = 0; sl < nslabs; sl++) {
            int64_t s0 = sl * BED_SB;
            int64_t sb = p - s0 < BED_SB ? p - s0 : BED_SB;
            double *dst = out + s0 * L;
            for (int64_t i0 = 0; i0 < n; i0 += BED_IB) {
                int64_t ib = n - i0 < BED_IB ? n - i0 : BED_IB;
                if (rows) prep_row_gather(rows, i0, ib, rbyte, rsh);
                decode_tile_f64(packed, bps, rows, rbyte, rsh, i0, ib, cols, col0, s0, sb,
                                lut, tile, ib);
                rm_dgemm(0, 0, sb, L, ib, 1.0, tile, ib, V + i0 * L, L,
                         i0 == 0 ? 0.0 : 1.0, dst, L);
            }
        }
        free(rsh);
        free(rbyte);
        free(tile);
    }
}

void fsg_bed_zt_v_f32(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                      const int64_t *cols, int64_t col0, int64_t p, const float *lut,
                      const double *V, int64_t L, double *out, int nthreads) {
    init_luts();
    if (nthreads < 1) nthreads = 1;
    if (p <= 0 || L <= 0) return;
    if (n <= 0) {
        memset(out, 0, sizeof(double) * (size_t)p * (size_t)L);
        return;
    }
    int64_t ib_max = n < BED_IB ? n : BED_IB;
    int64_t nslabs = (p + BED_SB - 1) / BED_SB;
    #pragma omp parallel num_threads(nthreads)
    {
        float *tile = (float *)malloc(sizeof(float) * (size_t)BED_SB * (size_t)ib_max);
        float *vbuf = (float *)malloc(sizeof(float) * (size_t)ib_max * (size_t)L);
        float *wbuf = (float *)malloc(sizeof(float) * (size_t)BED_SB * (size_t)L);
        int64_t *rbyte = rows ? (int64_t *)malloc(sizeof(int64_t) * (size_t)ib_max) : NULL;
        uint8_t *rsh = rows ? (uint8_t *)malloc(sizeof(uint8_t) * (size_t)ib_max) : NULL;
        #pragma omp for schedule(dynamic, 1)
        for (int64_t sl = 0; sl < nslabs; sl++) {
            int64_t s0 = sl * BED_SB;
            int64_t sb = p - s0 < BED_SB ? p - s0 : BED_SB;
            double *dst = out + s0 * L;
            memset(dst, 0, sizeof(double) * (size_t)sb * (size_t)L);
            for (int64_t i0 = 0; i0 < n; i0 += BED_IB) {
                int64_t ib = n - i0 < BED_IB ? n - i0 : BED_IB;
                if (rows) prep_row_gather(rows, i0, ib, rbyte, rsh);
                decode_tile_f32(packed, bps, rows, rbyte, rsh, i0, ib, cols, col0, s0, sb,
                                lut, tile, ib);
                const double *vs = V + i0 * L;
                int64_t nv = ib * L;
                for (int64_t j = 0; j < nv; j++) vbuf[j] = (float)vs[j];
                rm_sgemm(0, 0, sb, L, ib, 1.0f, tile, ib, vbuf, L, 0.0f, wbuf, L);
                int64_t nw = sb * L;
                for (int64_t j = 0; j < nw; j++) dst[j] += (double)wbuf[j];
            }
        }
        free(rsh);
        free(rbyte);
        free(wbuf);
        free(vbuf);
        free(tile);
    }
}

/* =========================================================================
 * 5. Individual-tiled Z U  (out: n x L float64 = beta * out + Z U, U: p x L)
 * ========================================================================= */
void fsg_bed_z_u_f64(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                     const int64_t *cols, int64_t col0, int64_t p, const double *lut,
                     const double *U, int64_t L, double beta, double *out, int nthreads) {
    init_luts();
    if (nthreads < 1) nthreads = 1;
    if (n <= 0 || L <= 0) return;
    if (p <= 0) {
        if (beta == 0.0) memset(out, 0, sizeof(double) * (size_t)n * (size_t)L);
        else if (beta != 1.0) {
            int64_t tot = n * L;
            for (int64_t j = 0; j < tot; j++) out[j] *= beta;
        }
        return;
    }
    int64_t ib_step = BED_IB;
    if (n < (int64_t)nthreads * BED_IB && nthreads > 1) {
        ib_step = ((n + nthreads - 1) / nthreads + 3) & ~3LL;
        if (ib_step < 64) ib_step = 64;
    }
    int64_t nt_i = (n + ib_step - 1) / ib_step;
    #pragma omp parallel num_threads(nthreads)
    {
        double *tile = (double *)malloc(sizeof(double) * (size_t)BED_SB * (size_t)ib_step);
        int64_t *rbyte = rows ? (int64_t *)malloc(sizeof(int64_t) * (size_t)ib_step) : NULL;
        uint8_t *rsh = rows ? (uint8_t *)malloc(sizeof(uint8_t) * (size_t)ib_step) : NULL;
        #pragma omp for schedule(static)
        for (int64_t ti = 0; ti < nt_i; ti++) {
            int64_t i0 = ti * ib_step;
            int64_t ib = n - i0 < ib_step ? n - i0 : ib_step;
            if (rows) prep_row_gather(rows, i0, ib, rbyte, rsh);
            double *dst = out + i0 * L;
            for (int64_t s0 = 0; s0 < p; s0 += BED_SB) {
                int64_t sb = p - s0 < BED_SB ? p - s0 : BED_SB;
                decode_tile_f64(packed, bps, rows, rbyte, rsh, i0, ib, cols, col0, s0, sb,
                                lut, tile, ib);
                rm_dgemm(1, 0, ib, L, sb, 1.0, tile, ib, U + s0 * L, L,
                         s0 == 0 ? beta : 1.0, dst, L);
            }
        }
        free(rsh);
        free(rbyte);
        free(tile);
    }
}

void fsg_bed_z_u_f32(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                     const int64_t *cols, int64_t col0, int64_t p, const float *lut,
                     const double *U, int64_t L, double beta, double *out, int nthreads) {
    init_luts();
    if (nthreads < 1) nthreads = 1;
    if (n <= 0 || L <= 0) return;
    if (p <= 0) {
        if (beta == 0.0) memset(out, 0, sizeof(double) * (size_t)n * (size_t)L);
        else if (beta != 1.0) {
            int64_t tot = n * L;
            for (int64_t j = 0; j < tot; j++) out[j] *= beta;
        }
        return;
    }
    int64_t ib_step = BED_IB;
    if (n < (int64_t)nthreads * BED_IB && nthreads > 1) {
        ib_step = ((n + nthreads - 1) / nthreads + 3) & ~3LL;
        if (ib_step < 64) ib_step = 64;
    }
    int64_t nt_i = (n + ib_step - 1) / ib_step;
    #pragma omp parallel num_threads(nthreads)
    {
        float *tile = (float *)malloc(sizeof(float) * (size_t)BED_SB * (size_t)ib_step);
        float *ubuf = (float *)malloc(sizeof(float) * (size_t)BED_SB * (size_t)L);
        float *obuf = (float *)malloc(sizeof(float) * (size_t)ib_step * (size_t)L);
        int64_t *rbyte = rows ? (int64_t *)malloc(sizeof(int64_t) * (size_t)ib_step) : NULL;
        uint8_t *rsh = rows ? (uint8_t *)malloc(sizeof(uint8_t) * (size_t)ib_step) : NULL;
        #pragma omp for schedule(static)
        for (int64_t ti = 0; ti < nt_i; ti++) {
            int64_t i0 = ti * ib_step;
            int64_t ib = n - i0 < ib_step ? n - i0 : ib_step;
            if (rows) prep_row_gather(rows, i0, ib, rbyte, rsh);
            double *dst = out + i0 * L;
            int64_t no = ib * L;
            if (beta == 0.0) memset(dst, 0, sizeof(double) * (size_t)no);
            else if (beta != 1.0) { for (int64_t j = 0; j < no; j++) dst[j] *= beta; }
            for (int64_t s0 = 0; s0 < p; s0 += BED_SB) {
                int64_t sb = p - s0 < BED_SB ? p - s0 : BED_SB;
                decode_tile_f32(packed, bps, rows, rbyte, rsh, i0, ib, cols, col0, s0, sb,
                                lut, tile, ib);
                const double *us = U + s0 * L;
                int64_t nu = sb * L;
                for (int64_t j = 0; j < nu; j++) ubuf[j] = (float)us[j];
                rm_sgemm(1, 0, ib, L, sb, 1.0f, tile, ib, ubuf, L, 0.0f, obuf, L);
                for (int64_t j = 0; j < no; j++) dst[j] += (double)obuf[j];
            }
        }
        free(rsh);
        free(rbyte);
        free(obuf);
        free(ubuf);
        free(tile);
    }
}

/* =========================================================================
 * 6. Fused single-pass Z (diag(weights) (Z^T V)) directly from SNP-major .bed
 *
 * Computes: out (n x L) = beta * out + scale * sum_b Z_b diag(w_b) (Z_b^T V)
 * Optionally writes Z^T V (unscaled) to W_out (p x L) if W_out != NULL.
 *
 * Zero transpose: each SNP slab's packed bytes (SB * n / 4, e.g. 64 * 100k = 6.4 MB
 * at n = 400k) stay L3-resident between W = Z_b^T V and out += Z_b W.
 * When n <= BED_IB, each slab is decoded ONCE and reused immediately for both GEMMs!
 * ========================================================================= */
void fsg_bed_z_zt_v_f64(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                        const int64_t *cols, int64_t col0, int64_t p, const double *lut,
                        const double *weights, double scale,
                        const double *V, int64_t L, double beta,
                        double *out, double *W_out, int nthreads) {
    init_luts();
    if (nthreads < 1) nthreads = 1;
    if (n <= 0 || L <= 0) return;
    int64_t tot = n * L;
    if (beta == 0.0) memset(out, 0, sizeof(double) * (size_t)tot);
    else if (beta != 1.0) { for (int64_t j = 0; j < tot; j++) out[j] *= beta; }
    if (p <= 0) return;

    /* Small-n fast path (n <= BED_IB): decode each SNP slab ONCE and run both GEMMs! */
    if (n <= BED_IB) {
        int64_t nslabs = (p + BED_SB - 1) / BED_SB;
        int64_t *rbyte = NULL;
        uint8_t *rsh = NULL;
        if (rows) {
            rbyte = (int64_t *)malloc(sizeof(int64_t) * (size_t)n);
            rsh = (uint8_t *)malloc(sizeof(uint8_t) * (size_t)n);
            prep_row_gather(rows, 0, n, rbyte, rsh);
        }
        if (nthreads == 1 || nslabs == 1) {
            double *tile = (double *)malloc(sizeof(double) * (size_t)BED_SB * (size_t)n);
            double *W = (double *)malloc(sizeof(double) * (size_t)BED_SB * (size_t)L);
            for (int64_t sl = 0; sl < nslabs; sl++) {
                int64_t s0 = sl * BED_SB;
                int64_t sb = p - s0 < BED_SB ? p - s0 : BED_SB;
                decode_tile_f64(packed, bps, rows, rbyte, rsh, 0, n, cols, col0, s0, sb,
                                lut, tile, n);
                rm_dgemm(0, 0, sb, L, n, 1.0, tile, n, V, L, 0.0, W, L);
                if (W_out) memcpy(W_out + s0 * L, W, sizeof(double) * (size_t)sb * (size_t)L);
                if (weights) {
                    for (int64_t s = 0; s < sb; s++) {
                        double sw = scale * weights[s0 + s];
                        for (int64_t j = 0; j < L; j++) W[s * L + j] *= sw;
                    }
                    rm_dgemm(1, 0, n, L, sb, 1.0, tile, n, W, L, 1.0, out, L);
                } else {
                    rm_dgemm(1, 0, n, L, sb, scale, tile, n, W, L, 1.0, out, L);
                }
            }
            free(W);
            free(tile);
        } else {
            #pragma omp parallel num_threads(nthreads)
            {
                double *tile = (double *)malloc(sizeof(double) * (size_t)BED_SB * (size_t)n);
                double *W = (double *)malloc(sizeof(double) * (size_t)BED_SB * (size_t)L);
                double *opriv = (double *)calloc((size_t)tot, sizeof(double));
                #pragma omp for schedule(dynamic, 1)
                for (int64_t sl = 0; sl < nslabs; sl++) {
                    int64_t s0 = sl * BED_SB;
                    int64_t sb = p - s0 < BED_SB ? p - s0 : BED_SB;
                    decode_tile_f64(packed, bps, rows, rbyte, rsh, 0, n, cols, col0, s0, sb,
                                    lut, tile, n);
                    rm_dgemm(0, 0, sb, L, n, 1.0, tile, n, V, L, 0.0, W, L);
                    if (W_out) memcpy(W_out + s0 * L, W, sizeof(double) * (size_t)sb * (size_t)L);
                    if (weights) {
                        for (int64_t s = 0; s < sb; s++) {
                            double sw = scale * weights[s0 + s];
                            for (int64_t j = 0; j < L; j++) W[s * L + j] *= sw;
                        }
                        rm_dgemm(1, 0, n, L, sb, 1.0, tile, n, W, L, 1.0, opriv, L);
                    } else {
                        rm_dgemm(1, 0, n, L, sb, scale, tile, n, W, L, 1.0, opriv, L);
                    }
                }
                #pragma omp critical
                {
                    for (int64_t j = 0; j < tot; j++) out[j] += opriv[j];
                }
                free(opriv);
                free(W);
                free(tile);
            }
        }
        free(rsh);
        free(rbyte);
        return;
    }

    /* Large-n path (n > BED_IB): zero per-thread n x L duplication!
     * Outer loop over SNP slabs keeps packed slab bytes in L3; threads split individual tiles. */
    int64_t ib_step = BED_IB;
    if (n < (int64_t)nthreads * BED_IB && nthreads > 1) {
        ib_step = ((n + nthreads - 1) / nthreads + 3) & ~3LL;
        if (ib_step < 256) ib_step = 256;
    }
    int64_t nt_i = (n + ib_step - 1) / ib_step;
    double *W_shared = (double *)malloc(sizeof(double) * (size_t)BED_SB * (size_t)L);

    #pragma omp parallel num_threads(nthreads)
    {
        double *tile = (double *)malloc(sizeof(double) * (size_t)BED_SB * (size_t)ib_step);
        double *W_priv = (double *)malloc(sizeof(double) * (size_t)BED_SB * (size_t)L);
        int64_t *rbyte = rows ? (int64_t *)malloc(sizeof(int64_t) * (size_t)ib_step) : NULL;
        uint8_t *rsh = rows ? (uint8_t *)malloc(sizeof(uint8_t) * (size_t)ib_step) : NULL;

        for (int64_t s0 = 0; s0 < p; s0 += BED_SB) {
            int64_t sb = p - s0 < BED_SB ? p - s0 : BED_SB;
            int64_t nw = sb * L;
            #pragma omp single
            {
                memset(W_shared, 0, sizeof(double) * (size_t)nw);
            }
            memset(W_priv, 0, sizeof(double) * (size_t)nw);
            /* Pass A: W = Z_slab^T V */
            #pragma omp for schedule(static) nowait
            for (int64_t ti = 0; ti < nt_i; ti++) {
                int64_t i0 = ti * ib_step;
                int64_t ib = n - i0 < ib_step ? n - i0 : ib_step;
                if (rows) prep_row_gather(rows, i0, ib, rbyte, rsh);
                decode_tile_f64(packed, bps, rows, rbyte, rsh, i0, ib, cols, col0, s0, sb,
                                lut, tile, ib);
                rm_dgemm(0, 0, sb, L, ib, 1.0, tile, ib, V + i0 * L, L, 1.0, W_priv, L);
            }
            #pragma omp critical
            {
                for (int64_t j = 0; j < nw; j++) W_shared[j] += W_priv[j];
            }
            #pragma omp barrier
            #pragma omp single
            {
                if (W_out) memcpy(W_out + s0 * L, W_shared, sizeof(double) * (size_t)nw);
                if (weights) {
                    for (int64_t s = 0; s < sb; s++) {
                        double sw = scale * weights[s0 + s];
                        for (int64_t j = 0; j < L; j++) W_shared[s * L + j] *= sw;
                    }
                } else if (scale != 1.0) {
                    for (int64_t j = 0; j < nw; j++) W_shared[j] *= scale;
                }
            }
            /* Pass B: out += Z_slab W_shared (packed slab still L3-hot; disjoint output rows) */
            #pragma omp for schedule(static)
            for (int64_t ti = 0; ti < nt_i; ti++) {
                int64_t i0 = ti * ib_step;
                int64_t ib = n - i0 < ib_step ? n - i0 : ib_step;
                if (rows) prep_row_gather(rows, i0, ib, rbyte, rsh);
                decode_tile_f64(packed, bps, rows, rbyte, rsh, i0, ib, cols, col0, s0, sb,
                                lut, tile, ib);
                rm_dgemm(1, 0, ib, L, sb, 1.0, tile, ib, W_shared, L, 1.0, out + i0 * L, L);
            }
        }
        free(rsh);
        free(rbyte);
        free(W_priv);
        free(tile);
    }
    free(W_shared);
}

void fsg_bed_z_zt_v_f32(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                        const int64_t *cols, int64_t col0, int64_t p, const float *lut,
                        const double *weights, double scale,
                        const double *V, int64_t L, double beta,
                        double *out, double *W_out, int nthreads) {
    init_luts();
    if (nthreads < 1) nthreads = 1;
    if (n <= 0 || L <= 0) return;
    int64_t tot = n * L;
    if (beta == 0.0) memset(out, 0, sizeof(double) * (size_t)tot);
    else if (beta != 1.0) { for (int64_t j = 0; j < tot; j++) out[j] *= beta; }
    if (p <= 0) return;

    int64_t ib_step = BED_IB;
    if (n < (int64_t)nthreads * BED_IB && nthreads > 1) {
        ib_step = ((n + nthreads - 1) / nthreads + 3) & ~3LL;
        if (ib_step < 256) ib_step = 256;
    }
    if (ib_step > n) ib_step = n;
    int64_t nt_i = (n + ib_step - 1) / ib_step;
    double *W_shared = (double *)malloc(sizeof(double) * (size_t)BED_SB * (size_t)L);
    float *W_f32 = (float *)malloc(sizeof(float) * (size_t)BED_SB * (size_t)L);

    #pragma omp parallel num_threads(nthreads)
    {
        float *tile = (float *)malloc(sizeof(float) * (size_t)BED_SB * (size_t)ib_step);
        float *vbuf = (float *)malloc(sizeof(float) * (size_t)ib_step * (size_t)L);
        float *wbuf = (float *)malloc(sizeof(float) * (size_t)BED_SB * (size_t)L);
        float *obuf = (float *)malloc(sizeof(float) * (size_t)ib_step * (size_t)L);
        double *W_priv = (double *)malloc(sizeof(double) * (size_t)BED_SB * (size_t)L);
        int64_t *rbyte = rows ? (int64_t *)malloc(sizeof(int64_t) * (size_t)ib_step) : NULL;
        uint8_t *rsh = rows ? (uint8_t *)malloc(sizeof(uint8_t) * (size_t)ib_step) : NULL;

        for (int64_t s0 = 0; s0 < p; s0 += BED_SB) {
            int64_t sb = p - s0 < BED_SB ? p - s0 : BED_SB;
            int64_t nw = sb * L;
            #pragma omp single
            {
                memset(W_shared, 0, sizeof(double) * (size_t)nw);
            }
            memset(W_priv, 0, sizeof(double) * (size_t)nw);
            #pragma omp for schedule(static) nowait
            for (int64_t ti = 0; ti < nt_i; ti++) {
                int64_t i0 = ti * ib_step;
                int64_t ib = n - i0 < ib_step ? n - i0 : ib_step;
                if (rows) prep_row_gather(rows, i0, ib, rbyte, rsh);
                decode_tile_f32(packed, bps, rows, rbyte, rsh, i0, ib, cols, col0, s0, sb,
                                lut, tile, ib);
                const double *vs = V + i0 * L;
                int64_t nv = ib * L;
                for (int64_t j = 0; j < nv; j++) vbuf[j] = (float)vs[j];
                rm_sgemm(0, 0, sb, L, ib, 1.0f, tile, ib, vbuf, L, 0.0f, wbuf, L);
                for (int64_t j = 0; j < nw; j++) W_priv[j] += (double)wbuf[j];
            }
            #pragma omp critical
            {
                for (int64_t j = 0; j < nw; j++) W_shared[j] += W_priv[j];
            }
            #pragma omp barrier
            #pragma omp single
            {
                if (W_out) memcpy(W_out + s0 * L, W_shared, sizeof(double) * (size_t)nw);
                if (weights) {
                    for (int64_t s = 0; s < sb; s++) {
                        double sw = scale * weights[s0 + s];
                        for (int64_t j = 0; j < L; j++) W_f32[s * L + j] = (float)(W_shared[s * L + j] * sw);
                    }
                } else {
                    for (int64_t j = 0; j < nw; j++) W_f32[j] = (float)(W_shared[j] * scale);
                }
            }
            #pragma omp for schedule(static)
            for (int64_t ti = 0; ti < nt_i; ti++) {
                int64_t i0 = ti * ib_step;
                int64_t ib = n - i0 < ib_step ? n - i0 : ib_step;
                if (rows) prep_row_gather(rows, i0, ib, rbyte, rsh);
                if (nt_i > 1 || nthreads > 1) {
                    decode_tile_f32(packed, bps, rows, rbyte, rsh, i0, ib, cols, col0, s0, sb,
                                    lut, tile, ib);
                }
                rm_sgemm(1, 0, ib, L, sb, 1.0f, tile, ib, W_f32, L, 0.0f, obuf, L);
                double *dst = out + i0 * L;
                int64_t no = ib * L;
                for (int64_t j = 0; j < no; j++) dst[j] += (double)obuf[j];
            }
        }
        free(rsh);
        free(rbyte);
        free(W_priv);
        free(obuf);
        free(wbuf);
        free(vbuf);
        free(tile);
    }
    free(W_f32);
    free(W_shared);
}
