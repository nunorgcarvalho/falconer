/*
 * falconer: SuSiE iterative Bayesian stepwise selection (IBSS) on sufficient statistics, for
 * one or many traits that share the same predictors, and credible-set purity.  Plain C: the
 * Python front end (falconer/susie.py) calls it through ctypes, the R package
 * (finemap/falconer) includes this file in its glue code.
 *
 * The model, updates and stopping rule are those of susieR 2.0 (default Gaussian-prior
 * path: susie / susie_ss / susie_rss).  What is organised differently:
 *
 *  1. One matrix product per changed effect.  susieR removes effect l from the fitted
 *     values with a product XtX %*% b_l, and adds it back with a second product after the
 *     update; the objective then needs XtX %*% b_l for every effect again (B %*% XtX) plus
 *     XtX %*% sum(b).  Here C_l = XtX b_l is kept for every effect, so removing an effect is
 *     a subtraction, the objective needs no products at all, and the only product per
 *     effect update is the one for the NEW b_l.
 *  2. No product for null effects.  An effect whose prior variance is estimated as zero has
 *     b_l = 0, so C_l = 0 without touching the matrix.  With L = 10 and 1-3 real signals most
 *     effects are null.
 *  3. The predictor matrix is used in place: XtX = mult * G A G (G diagonal) for a symmetric
 *     A (only its lower triangle is read), or XtX = mult * G (X - 1 c')'(X - 1 c') G for a
 *     factor X.  Nothing of size p x p (or n x p) is copied or rescaled.
 *  4. Many traits in lock-step.  Traits that share A run their IBSS iterations together:
 *     the single-effect regressions of all traits are done in parallel, and their products
 *     are computed in one pass over the matrix for all traits.
 *
 * Ties.  Variants in perfect LD have identical rows in XtX, and SuSiE gives them exactly
 * equal posterior weights; credible sets then break the tie by variant order.  The products
 * here keep that property: every output element is a dot product accumulated in the same
 * fixed order (dot8), so identical rows give bit-identical results.  (BLAS dsymv / dgemm
 * are faster per product but treat rows differently depending on their position; they are
 * available with fast = 1 where the build provides BLAS, i.e. from R.)
 *
 * Build-time hooks (defined by the R glue before including this file):
 *   FSG_ALLOC(n)   memory released by the host when the call ends (R_alloc); default: an
 *                  arena freed on return
 *   FSG_TICK()     called once per IBSS iteration (R_CheckUserInterrupt)
 *   FSG_BLAS       F77_CALL(dsymv / dgemv / dgemm) are available
 */
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifndef FCONE
#define FCONE
#endif
#include "_vexp.h"

#ifndef FSG_ALLOC
#define FSG_OWN_ARENA
typedef struct fsg_blk { struct fsg_blk *next; } fsg_blk;
typedef struct { fsg_blk *head; int failed; } fsg_arena;
static void *arena_alloc(fsg_arena *a, size_t n)
{
    fsg_blk *b = (fsg_blk *)malloc(sizeof(fsg_blk) + 16 + (n ? n : 1));
    if (!b) { a->failed = 1; return NULL; }
    b->next = a->head;
    a->head = b;
    return (char *)b + 16;                      /* sizeof(fsg_blk) <= 16: keeps 16-byte alignment */
}
static void arena_free(fsg_arena *a)
{
    while (a->head) { fsg_blk *b = a->head; a->head = b->next; free(b); }
}
#define FSG_ALLOC(n) arena_alloc(&arena, (n))
#endif
#ifndef FSG_TICK
#define FSG_TICK()
#endif

/* ------------------------------------------------------------------ */
/* linear operator                                                      */
/* ------------------------------------------------------------------ */
/*
 * Tie-preserving products.
 *
 * Every output element is  y_i = sum_k a_ik v_k  accumulated in ONE fixed order: eight
 * partial sums, lane (k mod 8) receiving its terms in increasing k, combined at the end as
 * ((s0+s4)+(s2+s6))+((s1+s5)+(s3+s7)); multiplications and additions are never fused.
 * Two kernels implement exactly this order and therefore give bit-identical results:
 *
 *   tdots    y = t(A) v, one dot product per column of A; threads over columns.
 *   symdots  y = A v for symmetric A reading only the lower triangle (half the memory
 *            traffic): column j contributes a_ij v_j to lane (j mod 8) of every row i > j
 *            (an axpy), and row j is then completed with the terms k >= j from the same
 *            column, continuing the same eight partial sums.
 *
 * symdots is used on one thread, tdots with several; the fit does not depend on which.
 * The loop bodies are plain C, instantiated for SSE2 / AVX2 / AVX-512 (without FMA, so all
 * three give the same bits) and selected at run time.
 */
#define COMB8(s) (((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7])))

/* continue eight lane sums with terms x[i]*r[i], i = from..n-1 (lane = i mod 8) */
static void lanes8_c(const double *x, const double *r, int from, int n, double *s)
{
    double a[8];                                   /* local sums: kept in registers */
    for (int k = 0; k < 8; k++) a[k] = s[k];
    int i = from;
    for (; i < n && (i & 7); i++) a[i & 7] += x[i] * r[i];
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; k++) a[k] += x[i + k] * r[i + k];
    for (; i < n; i++) a[i & 7] += x[i] * r[i];
    for (int k = 0; k < 8; k++) s[k] = a[k];
}
/*
 * Four dot products at once: s[8 c + k] = lane k of sum x[c][i] * r[c][i].  Each dot product
 * is the same sequence of operations as in lanes8 (so the same bits); interleaving them lets
 * the additions of different dot products overlap instead of waiting for one another (one
 * 8-wide accumulator per dot product is a single dependency chain, limited by the latency of
 * the addition, not by how fast the data can be read).
 */
static void lanes8x4_c(const double *const *x, const double *const *r, int n, double *s)
{
    const double *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3], *r0 = r[0], *r1 = r[1], *r2 = r[2], *r3 = r[3];
    double a[8] = { 0 }, b[8] = { 0 }, c[8] = { 0 }, d[8] = { 0 };
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 8; k++) a[k] += x0[i + k] * r0[i + k];
        for (int k = 0; k < 8; k++) b[k] += x1[i + k] * r1[i + k];
        for (int k = 0; k < 8; k++) c[k] += x2[i + k] * r2[i + k];
        for (int k = 0; k < 8; k++) d[k] += x3[i + k] * r3[i + k];
    }
    for (; i < n; i++) {
        a[i & 7] += x0[i] * r0[i]; b[i & 7] += x1[i] * r1[i];
        c[i & 7] += x2[i] * r2[i]; d[i & 7] += x3[i] * r3[i];
    }
    for (int k = 0; k < 8; k++) { s[k] = a[k]; s[8 + k] = b[k]; s[16 + k] = c[k]; s[24 + k] = d[k]; }
}
/* y[i] += a * x[i] */
static void axpy_c(double *restrict y, const double *restrict x, double a, int n)
{
    for (int i = 0; i < n; i++) y[i] += x[i] * a;
}
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
/* same operations as the C versions (separate multiply and add), 8 or 4 at a time */
__attribute__((target("avx512f"))) static void lanes8_512(const double *x, const double *r, int from, int n, double *s)
{
    int i = from;
    for (; i < n && (i & 7); i++) s[i & 7] += x[i] * r[i];
    __m512d v = _mm512_loadu_pd(s);
    for (; i + 8 <= n; i += 8) v = _mm512_add_pd(v, _mm512_mul_pd(_mm512_loadu_pd(x + i), _mm512_loadu_pd(r + i)));
    _mm512_storeu_pd(s, v);
    for (; i < n; i++) s[i & 7] += x[i] * r[i];
}
__attribute__((target("avx512f"))) static void lanes8x4_512(const double *const *x, const double *const *r, int n, double *s)
{
    const double *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3], *r0 = r[0], *r1 = r[1], *r2 = r[2], *r3 = r[3];
    __m512d v0 = _mm512_setzero_pd(), v1 = v0, v2 = v0, v3 = v0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        v0 = _mm512_add_pd(v0, _mm512_mul_pd(_mm512_loadu_pd(x0 + i), _mm512_loadu_pd(r0 + i)));
        v1 = _mm512_add_pd(v1, _mm512_mul_pd(_mm512_loadu_pd(x1 + i), _mm512_loadu_pd(r1 + i)));
        v2 = _mm512_add_pd(v2, _mm512_mul_pd(_mm512_loadu_pd(x2 + i), _mm512_loadu_pd(r2 + i)));
        v3 = _mm512_add_pd(v3, _mm512_mul_pd(_mm512_loadu_pd(x3 + i), _mm512_loadu_pd(r3 + i)));
    }
    _mm512_storeu_pd(s, v0); _mm512_storeu_pd(s + 8, v1); _mm512_storeu_pd(s + 16, v2); _mm512_storeu_pd(s + 24, v3);
    for (; i < n; i++) {
        s[i & 7] += x0[i] * r0[i]; s[8 + (i & 7)] += x1[i] * r1[i];
        s[16 + (i & 7)] += x2[i] * r2[i]; s[24 + (i & 7)] += x3[i] * r3[i];
    }
}
__attribute__((target("avx512f"))) static void axpy_512(double *restrict y, const double *restrict x, double a, int n)
{
    const __m512d va = _mm512_set1_pd(a);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm512_storeu_pd(y + i, _mm512_add_pd(_mm512_loadu_pd(y + i), _mm512_mul_pd(_mm512_loadu_pd(x + i), va)));
    for (; i < n; i++) y[i] += x[i] * a;
}
__attribute__((target("avx2"))) static void lanes8_256(const double *x, const double *r, int from, int n, double *s)
{
    int i = from;
    for (; i < n && (i & 7); i++) s[i & 7] += x[i] * r[i];
    __m256d v0 = _mm256_loadu_pd(s), v1 = _mm256_loadu_pd(s + 4);
    for (; i + 8 <= n; i += 8) {
        v0 = _mm256_add_pd(v0, _mm256_mul_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(r + i)));
        v1 = _mm256_add_pd(v1, _mm256_mul_pd(_mm256_loadu_pd(x + i + 4), _mm256_loadu_pd(r + i + 4)));
    }
    _mm256_storeu_pd(s, v0);
    _mm256_storeu_pd(s + 4, v1);
    for (; i < n; i++) s[i & 7] += x[i] * r[i];
}
__attribute__((target("avx2"))) static void lanes8x4_256(const double *const *x, const double *const *r, int n, double *s)
{
    const double *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3], *r0 = r[0], *r1 = r[1], *r2 = r[2], *r3 = r[3];
    __m256d a0 = _mm256_setzero_pd(), b0 = a0, a1 = a0, b1 = a0, a2 = a0, b2 = a0, a3 = a0, b3 = a0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_loadu_pd(x0 + i), _mm256_loadu_pd(r0 + i)));
        b0 = _mm256_add_pd(b0, _mm256_mul_pd(_mm256_loadu_pd(x0 + i + 4), _mm256_loadu_pd(r0 + i + 4)));
        a1 = _mm256_add_pd(a1, _mm256_mul_pd(_mm256_loadu_pd(x1 + i), _mm256_loadu_pd(r1 + i)));
        b1 = _mm256_add_pd(b1, _mm256_mul_pd(_mm256_loadu_pd(x1 + i + 4), _mm256_loadu_pd(r1 + i + 4)));
        a2 = _mm256_add_pd(a2, _mm256_mul_pd(_mm256_loadu_pd(x2 + i), _mm256_loadu_pd(r2 + i)));
        b2 = _mm256_add_pd(b2, _mm256_mul_pd(_mm256_loadu_pd(x2 + i + 4), _mm256_loadu_pd(r2 + i + 4)));
        a3 = _mm256_add_pd(a3, _mm256_mul_pd(_mm256_loadu_pd(x3 + i), _mm256_loadu_pd(r3 + i)));
        b3 = _mm256_add_pd(b3, _mm256_mul_pd(_mm256_loadu_pd(x3 + i + 4), _mm256_loadu_pd(r3 + i + 4)));
    }
    _mm256_storeu_pd(s, a0); _mm256_storeu_pd(s + 4, b0); _mm256_storeu_pd(s + 8, a1); _mm256_storeu_pd(s + 12, b1);
    _mm256_storeu_pd(s + 16, a2); _mm256_storeu_pd(s + 20, b2); _mm256_storeu_pd(s + 24, a3); _mm256_storeu_pd(s + 28, b3);
    for (; i < n; i++) {
        s[i & 7] += x0[i] * r0[i]; s[8 + (i & 7)] += x1[i] * r1[i];
        s[16 + (i & 7)] += x2[i] * r2[i]; s[24 + (i & 7)] += x3[i] * r3[i];
    }
}
__attribute__((target("avx2"))) static void axpy_256(double *restrict y, const double *restrict x, double a, int n)
{
    const __m256d va = _mm256_set1_pd(a);
    int i = 0;
    for (; i + 4 <= n; i += 4)
        _mm256_storeu_pd(y + i, _mm256_add_pd(_mm256_loadu_pd(y + i), _mm256_mul_pd(_mm256_loadu_pd(x + i), va)));
    for (; i < n; i++) y[i] += x[i] * a;
}
#endif
typedef void (*lanes8_fn)(const double *, const double *, int, int, double *);
typedef void (*axpy_fn)(double *restrict, const double *restrict, double, int);
typedef void (*lanes8x4_fn)(const double *const *, const double *const *, int, double *);
static lanes8_fn k_lanes8 = NULL;
static lanes8x4_fn k_lanes8x4 = NULL;
static axpy_fn k_axpy = NULL;
static void kern_init(void)
{
    if (k_lanes8) return;
    lanes8_fn l = lanes8_c;
    lanes8x4_fn l4 = lanes8x4_c;
    axpy_fn a = axpy_c;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx512f")) { l = lanes8_512; l4 = lanes8x4_512; a = axpy_512; }
    else if (__builtin_cpu_supports("avx2")) { l = lanes8_256; l4 = lanes8x4_256; a = axpy_256; }
#endif
    k_axpy = a;
    k_lanes8x4 = l4;
    k_lanes8 = l;
}
static double dot8(const double *x, const double *r, int n)
{
    double s[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    k_lanes8(x, r, 0, n, s);
    return COMB8(s);
}
/* dot products of columns j0..j1-1 with the T right-hand sides, four at a time: one column
 * with four right-hand sides, or (fewer than four right-hand sides) four columns with one.
 * A last incomplete group is shifted back to overlap the previous one. */
static void tdots_cols(const double *A, int n, int j0, int j1, int m, const double *S, int T, double *W)
{
    double s[32];
    const double *x[4], *r[4];
    if (T >= 4) {
        for (int j = j0; j < j1; j++) {
            x[0] = x[1] = x[2] = x[3] = A + (size_t)j * n;
            for (int t = 0; t < T; t += 4) {
                const int t0 = t + 4 <= T ? t : T - 4;
                for (int c = 0; c < 4; c++) r[c] = S + (size_t)(t0 + c) * n;
                k_lanes8x4(x, r, n, s);
                for (int c = 0; c < 4; c++) W[j + (size_t)(t0 + c) * m] = COMB8((s + 8 * c));
            }
        }
    } else if (j1 - j0 >= 4) {
        for (int j = j0; j < j1; j += 4) {
            const int jj = j + 4 <= j1 ? j : j1 - 4;
            for (int c = 0; c < 4; c++) x[c] = A + (size_t)(jj + c) * n;
            for (int t = 0; t < T; t++) {
                r[0] = r[1] = r[2] = r[3] = S + (size_t)t * n;
                k_lanes8x4(x, r, n, s);
                for (int c = 0; c < 4; c++) W[jj + c + (size_t)t * m] = COMB8((s + 8 * c));
            }
        }
    } else {
        for (int j = j0; j < j1; j++) {
            const double *a = A + (size_t)j * n;
            for (int t = 0; t < T; t++) W[j + (size_t)t * m] = dot8(a, S + (size_t)t * n, n);
        }
    }
}

/* W (m x T) = t(A) S for A (n x m), S (n x T); threads over blocks of columns of A, so a
 * column is read once for all T right-hand sides */
static void tdots(const double *A, int n, int m, const double *S, int T, double *W, int nthreads)
{
    const int B = 64, nb = (m + B - 1) / B;
    kern_init();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthreads) if ((double)n * m * T > 4e6 && nthreads > 1)
#endif
    for (int b = 0; b < nb; b++)
        tdots_cols(A, n, b * B, (b + 1) * B < m ? (b + 1) * B : m, m, S, T, W);
}

/* U (n x T) = A S for A (n x m), S (m x T): column-by-column accumulation in a fixed order
 * (independent of the number of threads, which split the rows) */
static void xs_mult(const double *A, int n, int m, const double *S, int T, double *U, int nthreads)
{
    kern_init();
    memset(U, 0, (size_t)n * T * sizeof(double));
    int nb = nthreads > 1 && (double)n * m * T > 4e6 ? nthreads : 1;
    if (nb > n / 64) nb = n / 64 > 0 ? n / 64 : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nb) if (nb > 1)
#endif
    for (int b = 0; b < nb; b++) {
        const int i0 = (int)((long)n * b / nb), i1 = (int)((long)n * (b + 1) / nb);
        for (int t = 0; t < T; t++)
            for (int j = 0; j < m; j++)
                k_axpy(U + (size_t)t * n + i0, A + (size_t)j * n + i0, S[j + (size_t)t * m], i1 - i0);
    }
}

/* W (p x T) = A S for symmetric A, lower triangle only, single thread.
 * acc: 8 p min(T, 4) doubles of scratch. */
static void symdots(const double *A, int p, const double *S, int T, double *W, double *acc)
{
    const int TB = 4;                                   /* right-hand sides per pass over A */
    kern_init();
    for (int t0 = 0; t0 < T; t0 += TB) {
        const int tn = T - t0 < TB ? T - t0 : TB;
        memset(acc, 0, (size_t)8 * p * tn * sizeof(double));
        for (int j = 0; j < p; j++) {
            const double *col = A + (size_t)j * p;
            for (int t = 0; t < tn; t++) {
                const double *s = S + (size_t)(t0 + t) * p;
                double *at = acc + (size_t)t * 8 * p;
                /* a_ij v_j into lane (j mod 8) of every row i > j */
                k_axpy(at + (size_t)(j & 7) * p + j + 1, col + j + 1, s[j], p - j - 1);
                /* row j: its eight lane sums hold the terms k < j; add k >= j from column j */
                double l8[8];
                for (int k = 0; k < 8; k++) l8[k] = at[(size_t)k * p + j];
                k_lanes8(col, s, j, p, l8);
                W[j + (size_t)(t0 + t) * p] = COMB8(l8);
            }
        }
    }
}


typedef struct {
    int type;           /* 0: symmetric pd x pd, 1: factor n x pd */
    int fast;           /* 1: BLAS dsymv / dgemm products (not tie-preserving) */
    int nthreads;
    int p;              /* variables seen by the model (pd, or pd + 1 with a null column) */
    int pd;             /* columns of A */
    int n;              /* rows of the factor */
    const double *A;
    const double *mult; /* per-trait multiplier (length T) */
    const double *g;    /* per-column scale: length pd (shared), pd x T (per trait) or NULL */
    int g_per_trait;
    const double *cm;   /* per-column centre (length pd, factor only) or NULL */
    double *acc;        /* scratch of symdots: 8 pd min(T, 4) doubles */
} fm_op;

/* out (p x T) = Op V (p x T); column c belongs to trait trait[c] (selects its scale and
 * multiplier).  work: 2 pd T + n T doubles. */
static void op_apply(const fm_op *op, const double *V, int T, const int *trait, double *out, double *work)
{
    const int pd = op->pd, p = op->p, n = op->n;
#ifdef FSG_BLAS
    int one = 1;
    double zero = 0.0, onef = 1.0;
    const int fast = op->fast;
#else
    const int fast = 0;
#endif
    double *S = work, *W = work + (size_t)pd * T, *U = W + (size_t)pd * T;
    for (int t = 0; t < T; t++) {
        const double *v = V + (size_t)t * p;
        double *s = S + (size_t)t * pd;
        const double *g = op->g ? op->g + (op->g_per_trait ? (size_t)trait[t] * pd : 0) : NULL;
        if (g) for (int j = 0; j < pd; j++) s[j] = v[j] * g[j];
        else memcpy(s, v, (size_t)pd * sizeof(double));
    }
    if (op->type == 0) {
        if (!fast) {
            /* A symmetric: A S = t(A) S.  Same bits either way (see "Tie-preserving products") */
            if (op->nthreads > 1) tdots(op->A, pd, pd, S, T, W, op->nthreads);
            else symdots(op->A, pd, S, T, W, op->acc);
        }
#ifdef FSG_BLAS
        else if (T < 4)
            /* few right-hand sides: one dsymv each (reads the lower triangle); many: one
             * dgemm.  The crossover reflects dgemm's fixed cost of packing A. */
            for (int t = 0; t < T; t++)
                F77_CALL(dsymv)("L", &pd, &onef, op->A, &pd, S + (size_t)t * pd, &one, &zero,
                                W + (size_t)t * pd, &one FCONE);
        else
            F77_CALL(dgemm)("N", "N", &pd, &T, &pd, &onef, op->A, &pd, S, &pd, &zero, W, &pd FCONE FCONE);
#endif
    } else {
        if (!fast)
            xs_mult(op->A, n, pd, S, T, U, op->nthreads);
#ifdef FSG_BLAS
        else if (T == 1)
            F77_CALL(dgemv)("N", &n, &pd, &onef, op->A, &n, S, &one, &zero, U, &one FCONE);
        else
            F77_CALL(dgemm)("N", "N", &n, &T, &pd, &onef, op->A, &n, S, &pd, &zero, U, &n FCONE FCONE);
#endif
        if (op->cm)
            for (int t = 0; t < T; t++) {
                const double *s = S + (size_t)t * pd;
                double *u = U + (size_t)t * n, c = 0.0;
                for (int j = 0; j < pd; j++) c += op->cm[j] * s[j];
                for (int i = 0; i < n; i++) u[i] -= c;
            }
        if (!fast)
            tdots(op->A, n, pd, U, T, W, op->nthreads);
#ifdef FSG_BLAS
        else if (T == 1)
            F77_CALL(dgemv)("T", &n, &pd, &onef, op->A, &n, U, &one, &zero, W, &one FCONE);
        else
            F77_CALL(dgemm)("T", "N", &pd, &T, &n, &onef, op->A, &n, U, &n, &zero, W, &pd FCONE FCONE);
#endif
        if (op->cm)
            for (int t = 0; t < T; t++) {
                const double *u = U + (size_t)t * n;
                double *w = W + (size_t)t * pd, su = 0.0;
                for (int i = 0; i < n; i++) su += u[i];
                for (int j = 0; j < pd; j++) w[j] -= op->cm[j] * su;
            }
    }
    for (int t = 0; t < T; t++) {
        const double *w = W + (size_t)t * pd;
        double *o = out + (size_t)t * p;
        const double *g = op->g ? op->g + (op->g_per_trait ? (size_t)trait[t] * pd : 0) : NULL;
        const double m = op->mult[trait[t]];
        if (g) for (int j = 0; j < pd; j++) o[j] = m * (w[j] * g[j]);
        else for (int j = 0; j < pd; j++) o[j] = m * w[j];
        for (int j = pd; j < p; j++) o[j] = 0.0;
    }
}

/* ------------------------------------------------------------------ */
/* single-effect regression                                             */
/* ------------------------------------------------------------------ */
typedef struct {
    int p;
    const double *bh2;   /* betahat^2 */
    const double *sh;    /* shat2 */
    const double *lpi;   /* log(pi + sqrt(eps)) */
    const unsigned char *noinfo;
    int uniform;         /* all shat2 equal and no no-info variables */
    double bh2max;       /* max betahat^2 (uniform path) */
    const double *lpis;  /* lpi - max(lpi) (uniform path) */
    double lpimax;
    double *lpo;         /* scratch p */
    int nev;
} ser_ctx;

/*
 * log Bayes factor of the single-effect model at prior variance V:
 *   lbf_j = -1/2 log(1 + V/s_j) + 1/2 bhat_j^2 V / (s_j (V + s_j)),
 *   lbf_model = log sum_j (pi_j + sqrt(eps)) exp(lbf_j)        (susieR's stabilised form)
 * Optionally returns lbf_j and the posterior weights alpha_j.
 */
static double ser_lbf_model(double V, ser_ctx *c, double *lbf_out, double *alpha_out)
{
    const int p = c->p;
    double *lpo = c->lpo, mx = -INFINITY;
    c->nev++;
    if (c->uniform) {
        /* all s_j equal: lbf_j = c0 + k bhat_j^2.  The log-sum-exp is taken relative to the
         * upper bound c0 + k max(bhat^2) + max(lpi), so one fused pass suffices. */
        double s = c->sh[0];
        if (!(s > 0.0)) s = DBL_MIN;          /* guard s = 0 only: an absolute floor breaks small-scale y */
        const double c0 = -0.5 * log(1.0 + V / s), k = 0.5 * V / (s * (V + s));
        if (!lbf_out && !alpha_out)
            return log(fm_sumexp_lin(c->bh2, c->lpis, p, k, c->bh2max)) + c0 + k * c->bh2max + c->lpimax;
        if (lbf_out)
            for (int j = 0; j < p; j++) lbf_out[j] = c0 + k * c->bh2[j];
        for (int j = 0; j < p; j++) {
            const double v = c0 + k * c->bh2[j] + c->lpi[j];
            lpo[j] = v;
            if (v > mx) mx = v;
        }
    } else {
        for (int j = 0; j < p; j++) {
            double lbf = 0.0;
            if (!c->noinfo[j]) {
                double s = c->sh[j];
                if (!(s > 0.0)) s = DBL_MIN;
                lbf = -0.5 * log(1.0 + V / s) + 0.5 * c->bh2[j] * V / (s * (V + s));
            }
            if (lbf_out) lbf_out[j] = lbf;
            const double v = lbf + c->lpi[j];
            lpo[j] = v;
            if (v > mx) mx = v;
        }
    }
    if (alpha_out) {
        const double s0 = fm_expv(lpo, p, mx, alpha_out), inv = 1.0 / s0;
        for (int j = 0; j < p; j++) alpha_out[j] *= inv;
        return log(s0) + mx;
    }
    return log(fm_sumexp(lpo, p, mx)) + mx;
}

static double ser_neg(double x, void *info)
{
    return -ser_lbf_model(exp(x), (ser_ctx *)info, NULL, NULL);
}

/* Brent's minimiser exactly as R's optimize() (stats/src/optimize.c: Brent_fmin). */
static double brent_fmin(double ax, double bx, double (*f)(double, void *), void *info, double tol)
{
    const double c = (3. - sqrt(5.)) * .5;
    double a, b, d, e, p, q, r, u, v, w, x;
    double t2, fu, fv, fw, fx, xm, eps, tol1, tol3;
    eps = DBL_EPSILON;
    tol1 = eps + 1.;
    eps = sqrt(eps);
    a = ax; b = bx;
    v = a + c * (b - a);
    w = v; x = v;
    d = 0.; e = 0.;
    fx = (*f)(x, info);
    fv = fx; fw = fx;
    tol3 = tol / 3.;
    for (;;) {
        xm = (a + b) * .5;
        tol1 = eps * fabs(x) + tol3;
        t2 = tol1 * 2.;
        if (fabs(x - xm) <= t2 - (b - a) * .5) break;
        p = 0.; q = 0.; r = 0.;
        if (fabs(e) > tol1) {
            r = (x - w) * (fx - fv);
            q = (x - v) * (fx - fw);
            p = (x - v) * q - (x - w) * r;
            q = (q - r) * 2.;
            if (q > 0.) p = -p; else q = -q;
            r = e;
            e = d;
        }
        if (fabs(p) >= fabs(q * .5 * r) || p <= q * (a - x) || p >= q * (b - x)) {
            if (x < xm) e = b - x; else e = a - x;
            d = c * e;
        } else {
            d = p / q;
            u = x + d;
            if (u - a < t2 || b - u < t2) {
                d = tol1;
                if (x >= xm) d = -d;
            }
        }
        if (fabs(d) >= tol1) u = x + d;
        else if (d > 0.) u = x + tol1;
        else u = x - tol1;
        fu = (*f)(u, info);
        if (fu <= fx) {
            if (u < x) b = x; else a = x;
            v = w; w = x; x = u;
            fv = fw; fw = fx; fx = fu;
        } else {
            if (u < x) a = u; else b = u;
            if (fu <= fw || w == x) {
                v = w; fv = fw;
                w = u; fw = fu;
            } else if (fu <= fv || v == x || v == w) {
                v = u; fv = fu;
            }
        }
    }
    return x;
}

/* ------------------------------------------------------------------ */
/* per-trait state                                                      */
/* ------------------------------------------------------------------ */
enum { PRIOR_NONE = 0, PRIOR_OPTIM = 1, PRIOR_EM = 2, PRIOR_SIMPLE = 3 };

typedef struct {
    int p, L;
    const double *Xty, *d, *pi, *lpi, *lpis;
    double lpimax;
    double yty, n;
    int est_prior, est_sigma, max_iter;
    double sig_lo, sig_hi, check_null, tol;
    /* state (row-major L x p) */
    double *alpha, *mu, *mu2, *lbfv, *C;
    double *V, *lbf, *KL, *XtXr, *elbo;
    double sigma2;
    int niter, converged, active;
    long nprod, nser_eval;
    /* scratch */
    double *wo, *bh, *bh2, *sh, *lpo;
    unsigned char *noinfo;
} fm_fit;

/* Update effect l of one trait.  Writes the new b_l = alpha * mu into bout and returns
 * 1 if it is non-zero (a product with the predictor matrix is then needed). */
static int ser_update(fm_fit *f, int l, double *bout)
{
    const int p = f->p;
    double *alpha = f->alpha + (size_t)l * p, *mu = f->mu + (size_t)l * p, *mu2 = f->mu2 + (size_t)l * p;
    double *lbfv = f->lbfv + (size_t)l * p;
    const double *Cl = f->C + (size_t)l * p;
    const double sigma2 = f->sigma2;
    int uniform = 1;
    for (int j = 0; j < p; j++) {
        const double wo = f->XtXr[j] - Cl[j];           /* fitted values without effect l */
        const double r = f->Xty[j] - wo;
        const double bh = (1.0 / f->d[j]) * r, sh = sigma2 / f->d[j];
        f->wo[j] = wo;
        f->bh[j] = bh;
        f->sh[j] = sh;
        f->bh2[j] = bh * bh;
        f->noinfo[j] = !(isfinite(bh) && isfinite(sh));
        /* "uniform": all s_j equal up to rounding (standardised predictors have
         * d_j = n - 1 for every j, computed with a few ulps of noise) */
        if (f->noinfo[j] || fabs(sh - f->sh[0]) > 8.0 * DBL_EPSILON * f->sh[0]) uniform = 0;
    }
    double bh2max = 0.0;
    if (uniform) for (int j = 0; j < p; j++) if (f->bh2[j] > bh2max) bh2max = f->bh2[j];
    ser_ctx c = { p, f->bh2, f->sh, f->lpi, f->noinfo, uniform, bh2max, f->lpis, f->lpimax, f->lpo, 0 };
    double V = f->V[l];
    if (f->est_prior == PRIOR_OPTIM) {
        /* optim(method = "Brent", lower = -30, upper = 15): optimize() with tol = sqrt(eps) */
        const double xo = brent_fmin(-30.0, 15.0, ser_neg, &c, sqrt(DBL_EPSILON));
        double Vnew = exp(xo);
        if (ser_neg(xo, &c) > -ser_lbf_model(V, &c, NULL, NULL)) Vnew = V;
        V = Vnew;
    }
    if (f->est_prior == PRIOR_OPTIM || f->est_prior == PRIOR_SIMPLE) {
        if (ser_lbf_model(0.0, &c, NULL, NULL) + f->check_null >= ser_lbf_model(V, &c, NULL, NULL)) V = 0.0;
    }
    const double lbf_model = ser_lbf_model(V, &c, lbfv, alpha);
    double e0 = 0.0, em = 0.0;
    int nz = 0;
    for (int j = 0; j < p; j++) {
        double pm = 0.0, pv = 0.0;
        if (!f->noinfo[j]) {
            const double s = f->sh[j];
            pv = V * s / (V + s);
            pm = pv / s * f->bh[j];
        }
        const double m2 = pv + pm * pm, a = alpha[j];
        mu[j] = pm;
        mu2[j] = m2;
        const double eb = a * pm, eb2 = a * m2;
        bout[j] = eb;
        if (eb != 0.0) nz = 1;
        em += eb2;
        if (isfinite(f->sh[j])) e0 += (-2.0 * eb * f->bh[j] + eb2) / f->sh[j];
    }
    f->lbf[l] = lbf_model;
    f->KL[l] = -lbf_model + (-0.5 * e0);
    if (f->est_prior == PRIOR_EM) V = em;
    f->V[l] = V;
    f->nser_eval += c.nev;
    return nz;
}

/* expected residual sum of squares (get_ER2.ss) from the cached products */
static double fit_ER2(const fm_fit *f)
{
    const int p = f->p, L = f->L;
    double t1 = 0.0, t2 = 0.0, t3 = 0.0, t4 = 0.0;
    for (int j = 0; j < p; j++) {
        double bb = 0.0, xb2 = 0.0, eb2 = 0.0;
        for (int l = 0; l < L; l++) {
            const size_t k = (size_t)l * p + j;
            const double a = f->alpha[k], b = a * f->mu[k];
            bb += b;
            xb2 += b * f->C[k];
            eb2 += a * f->mu2[k];
        }
        t1 += bb * f->Xty[j];
        t2 += bb * f->XtXr[j];
        t3 += xb2;
        t4 += f->d[j] * eb2;
    }
    return f->yty - 2.0 * t1 + t2 - t3 + t4;
}
/* ------------------------------------------------------------------ */
/* entry point                                                          */
/* ------------------------------------------------------------------ */
/*
 * Arrays are "trait-major": everything of trait t is contiguous.
 *
 * A        : pd x pd symmetric (type 0; only the lower triangle of the column-major
 *            layout is read), or nrow x pd column-major factor (type 1)
 * mult     : T;   g : NULL, pd (g_per_trait = 0) or T x pd;   cm : NULL or pd
 * Xty, d   : T x p;   pi : p;   yty, n, sig_lo, sig_hi : T
 * warm     : NULL, or T flags: alpha / mu / mu2 of trait t hold a starting point
 * alpha, mu, mu2, lbfv : T x L x p (out; in when warm)
 * V        : T x L (in: starting prior variances, out: estimates);  lbf, KL : T x L (out)
 * sigma2   : T (in / out);  XtXr : T x p (out);  elbo : T x max_iter (out, niter[t] used)
 * converged: 1 converged, 0 not, -1 the objective became non-finite, -2 negative residual
 *            variance estimate
 * na       : value stored for quantities that were never computed
 * Returns 0, 1 (dimension mismatch) or 2 (out of memory).
 */
int fsg_susie_ibss(const double *A, int type, int nrow, int pd, int p, int L, int T,
                   const double *mult, const double *g, int g_per_trait, const double *cm,
                   const double *Xty, const double *d, const double *pi,
                   const double *yty, const double *n, const double *sig_lo, const double *sig_hi,
                   int est_prior, int est_sigma, int max_iter, double tol, double check_null,
                   int nthreads, int fast, double na, const int *warm,
                   double *alpha, double *mu, double *mu2, double *lbfv,
                   double *V, double *lbf, double *KL, double *sigma2, double *XtXr, double *elbo,
                   int *niter, int *converged, double *nprod, double *nser)
{
#ifdef FSG_OWN_ARENA
    fsg_arena arena = { NULL, 0 };
#endif
    fm_op op;
    if ((type == 0 && nrow != pd) || (pd != p && pd != p - 1) || L < 1 || T < 1) return 1;
#ifdef _OPENMP
    if (nthreads < 1) nthreads = omp_get_max_threads();
#else
    nthreads = 1;
#endif
    op.type = type; op.fast = fast; op.nthreads = nthreads;
    op.p = p; op.pd = pd; op.n = nrow;
    op.A = A; op.mult = mult; op.g = g; op.g_per_trait = (g != NULL && g_per_trait); op.cm = cm;
    const size_t Lp = (size_t)L * p;
    const double seps = sqrt(DBL_EPSILON);
    double *lpi = (double *)FSG_ALLOC((size_t)p * sizeof(double));
    double *lpis = (double *)FSG_ALLOC((size_t)p * sizeof(double));
    fm_fit *fits = (fm_fit *)FSG_ALLOC((size_t)T * sizeof(fm_fit));
    double *C = (double *)FSG_ALLOC(Lp * T * sizeof(double));
    double *el = (double *)FSG_ALLOC((size_t)(max_iter + 1) * T * sizeof(double));
    double *scr = (double *)FSG_ALLOC((size_t)5 * p * T * sizeof(double));
    unsigned char *noinfo = (unsigned char *)FSG_ALLOC((size_t)p * T);
    double *B = (double *)FSG_ALLOC((size_t)p * T * sizeof(double));
    double *RB = (double *)FSG_ALLOC((size_t)p * T * sizeof(double));
    double *work = (double *)FSG_ALLOC((size_t)(2 * pd + (type == 1 ? nrow : 0)) * T * sizeof(double));
    int *need = (int *)FSG_ALLOC((size_t)T * sizeof(int)), *col = (int *)FSG_ALLOC((size_t)T * sizeof(int));
    op.acc = (double *)FSG_ALLOC((size_t)8 * pd * (T < 4 ? T : 4) * sizeof(double));
#ifdef FSG_OWN_ARENA
    if (arena.failed) { arena_free(&arena); return 2; }
#endif
    double lpimax = -INFINITY;
    for (int j = 0; j < p; j++) { lpi[j] = log(pi[j] + seps); if (lpi[j] > lpimax) lpimax = lpi[j]; }
    for (int j = 0; j < p; j++) lpis[j] = lpi[j] - lpimax;

    for (int t = 0; t < T; t++) {
        fm_fit *f = &fits[t];
        memset(f, 0, sizeof(fm_fit));
        f->p = p; f->L = L;
        f->Xty = Xty + (size_t)t * p;
        f->d = d + (size_t)t * p;
        f->pi = pi; f->lpi = lpi; f->lpis = lpis; f->lpimax = lpimax;
        f->yty = yty[t]; f->n = n[t];
        f->est_prior = est_prior; f->est_sigma = est_sigma; f->max_iter = max_iter;
        f->sig_lo = sig_lo[t]; f->sig_hi = sig_hi[t];
        f->check_null = check_null; f->tol = tol;
        f->sigma2 = sigma2[t];
        f->alpha = alpha + t * Lp; f->mu = mu + t * Lp; f->mu2 = mu2 + t * Lp; f->lbfv = lbfv + t * Lp;
        f->C = C + t * Lp;
        f->V = V + (size_t)t * L; f->lbf = lbf + (size_t)t * L; f->KL = KL + (size_t)t * L;
        f->XtXr = XtXr + (size_t)t * p;
        f->elbo = el + (size_t)t * (max_iter + 1);
        f->wo = scr + (size_t)(5 * t) * p; f->bh = f->wo + p; f->bh2 = f->bh + p; f->sh = f->bh2 + p; f->lpo = f->sh + p;
        f->noinfo = noinfo + (size_t)t * p;
        const int w = warm && warm[t];
        for (size_t k = 0; k < Lp; k++) {
            if (!w) { f->alpha[k] = 1.0 / p; f->mu[k] = 0.0; f->mu2[k] = 0.0; }
            f->lbfv[k] = na; f->C[k] = 0.0;
        }
        for (int l = 0; l < L; l++) { f->lbf[l] = na; f->KL[l] = na; }
        memset(f->XtXr, 0, (size_t)p * sizeof(double));
        f->active = 1;
    }

    /* warm start: products for the initial effects */
    if (warm) {
        for (int l = 0; l < L; l++) {
            int k = 0;
            for (int t = 0; t < T; t++) {
                if (!warm[t]) continue;
                fm_fit *f = &fits[t];
                int nz = 0;
                double *b = B + (size_t)k * p;
                for (int j = 0; j < p; j++) {
                    b[j] = f->alpha[(size_t)l * p + j] * f->mu[(size_t)l * p + j];
                    if (b[j] != 0.0) nz = 1;
                }
                if (nz) col[k++] = t;
            }
            if (k > 0) {
                op_apply(&op, B, k, col, RB, work);
                for (int c = 0; c < k; c++) {
                    fm_fit *f = &fits[col[c]];
                    memcpy(f->C + (size_t)l * p, RB + (size_t)c * p, (size_t)p * sizeof(double));
                    for (int j = 0; j < p; j++) f->XtXr[j] += RB[(size_t)c * p + j];
                    f->nprod++;
                }
            }
        }
    }

    int nactive = T;
    for (int iter = 1; iter <= max_iter && nactive > 0; iter++) {
        for (int l = 0; l < L; l++) {
            /* single-effect regressions of all active traits (independent) */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads) if (nactive > 1)
#endif
            for (int t = 0; t < T; t++) {
                if (!fits[t].active) { need[t] = -1; continue; }
                need[t] = ser_update(&fits[t], l, RB + (size_t)t * p);   /* RB as per-trait scratch for b */
            }
            int k = 0;
            for (int t = 0; t < T; t++)
                if (need[t] == 1) {
                    memcpy(B + (size_t)k * p, RB + (size_t)t * p, (size_t)p * sizeof(double));
                    col[k++] = t;
                }
            if (k > 0) op_apply(&op, B, k, col, RB, work);
            k = 0;
            for (int t = 0; t < T; t++) {
                fm_fit *f = &fits[t];
                if (need[t] < 0) continue;
                double *Cl = f->C + (size_t)l * p;
                if (need[t] == 1) {
                    const double *rb = RB + (size_t)k * p;
                    for (int j = 0; j < p; j++) { Cl[j] = rb[j]; f->XtXr[j] = f->wo[j] + rb[j]; }
                    f->nprod++;
                    k++;
                } else {
                    for (int j = 0; j < p; j++) { Cl[j] = 0.0; f->XtXr[j] = f->wo[j] + 0.0; }
                }
            }
        }
        for (int t = 0; t < T; t++) {
            fm_fit *f = &fits[t];
            if (!f->active) continue;
            const double er2 = fit_ER2(f);
            double kl = 0.0;
            for (int l = 0; l < L; l++) if (!isnan(f->KL[l])) kl += f->KL[l];
            const double elbo_t = -f->n / 2.0 * log(2.0 * M_PI * f->sigma2) - 1.0 / (2.0 * f->sigma2) * er2 - kl;
            f->elbo[iter] = elbo_t;
            f->niter = iter;
            if (iter > 1) {
                const double diff = elbo_t - f->elbo[iter - 1];
                f->converged = (diff >= 0.0 && diff < f->tol);
                if (!isfinite(diff)) f->converged = -1;      /* caller reports */
            }
            if (f->converged) { f->active = 0; nactive--; continue; }
            if (f->est_sigma) {
                double s2 = er2 / f->n;
                if (s2 < 0) { f->converged = -2; f->active = 0; nactive--; continue; }
                if (s2 < f->sig_lo) s2 = f->sig_lo;
                if (s2 > f->sig_hi) s2 = f->sig_hi;
                f->sigma2 = s2;
            }
        }
        FSG_TICK();
    }

    for (int t = 0; t < T; t++) {
        const fm_fit *f = &fits[t];
        sigma2[t] = f->sigma2;
        niter[t] = f->niter;
        converged[t] = f->converged;
        if (nprod) nprod[t] = (double)f->nprod;
        if (nser) nser[t] = (double)f->nser_eval;
        for (int i = 0; i < max_iter; i++) elbo[(size_t)t * max_iter + i] = i < f->niter ? f->elbo[i + 1] : na;
    }
#ifdef FSG_OWN_ARENA
    arena_free(&arena);
#endif
    return 0;
}

/* is a square matrix exactly symmetric?  Tiled so that A[i,j] and A[j,i] are both in
 * cache, threaded over tile columns, early exit. */
int fsg_is_symmetric(const double *A, int n)
{
    const int B = 32;
    int bad = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (n > 1000)
#endif
    for (int jb = 0; jb < n; jb += B) {
        if (bad) continue;
        const int je = jb + B < n ? jb + B : n;
        int df = 0;
        for (int ib = jb; ib < n && !df; ib += B) {
            const int ie = ib + B < n ? ib + B : n;
            for (int i = ib; i < ie; i++) {
                const double *row = A + (size_t)i * n;          /* A[j, i], contiguous in j */
                for (int j = jb; j < je && j < i; j++) df |= (A[i + (size_t)j * n] != row[j]);
            }
        }
        if (df) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
            bad = 1;
        }
    }
    return !bad;
}

/* partial sort: x[k] gets the value it would have after sorting, smaller values before it */
static void fsg_psort(double *x, int n, int k)
{
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const double v = x[k];
        int i = lo, j = hi;
        while (i <= j) {
            while (x[i] < v) i++;
            while (v < x[j]) j--;
            if (i <= j) { const double w = x[i]; x[i++] = x[j]; x[j--] = w; }
        }
        if (j < k) lo = i;
        if (k < i) hi = j;
    }
}

/*
 * Purity of a credible set from a covariance / cross-product matrix mult * A (n x n):
 * out = min, mean and median of |A_ij| / sqrt(A_ii A_jj) over pairs i < j of `pos`
 * (0-based, k entries), evaluated in the same order of operations as cov2cor of
 * A[pos, pos].  Nothing is copied out of A.  If `thresh` is finite the scan stops at the
 * first pair below it and returns (value, na, na): such a set fails the minimum-correlation
 * filter, so its purity is never reported.  Returns 0, or 2 when out of memory.
 */
int fsg_purity_sym(const double *A, int n, const int *pos, int k, double thresh, int squared,
                   double mult, double na, double *o)
{
    if (k < 2) { o[0] = o[1] = o[2] = 1.0; return 0; }
    const size_t m = (size_t)k * (k - 1) / 2;
    double *dinv = (double *)malloc((size_t)k * sizeof(double));
    if (!dinv) return 2;
    for (int a = 0; a < k; a++) {
        const double dd = sqrt(mult * A[pos[a] + (size_t)pos[a] * n]);
        dinv[a] = dd == 0 ? 0.0 : 1.0 / dd;
    }
    if (isfinite(thresh)) {                        /* pass 1: is the set pure at all? */
        for (int b = 1; b < k; b++) {
            const double *col = A + (size_t)pos[b] * n;
            for (int a = 0; a < b; a++) {
                double v = fabs(mult * col[pos[a]] * dinv[a] * dinv[b]);
                if (squared) v *= v;
                if (v < thresh) { o[0] = v; o[1] = o[2] = na; free(dinv); return 0; }
            }
        }
    }
    double *val = (double *)malloc(m * sizeof(double));
    if (!val) { free(dinv); return 2; }
    double mn = INFINITY, sum = 0.0;
    size_t c = 0;
    for (int b = 1; b < k; b++) {                  /* upper triangle in column order */
        const double *col = A + (size_t)pos[b] * n;
        for (int a = 0; a < b; a++) {
            double v = fabs(mult * col[pos[a]] * dinv[a] * dinv[b]);
            if (squared) v *= v;
            val[c++] = v;
            if (v < mn) mn = v;
            sum += v;
        }
    }
    o[0] = mn;
    o[1] = sum / (double)m;
    fsg_psort(val, (int)m, (int)(m / 2));
    if (m % 2 == 1) o[2] = val[m / 2];
    else {
        const double hi = val[m / 2];
        double lo = val[0];
        for (size_t i = 1; i < m / 2; i++) if (val[i] > lo) lo = val[i];
        o[2] = (lo + hi) / 2.0;
    }
    free(val);
    free(dinv);
    return 0;
}

/*
 * Purity screen on a genotype matrix X (n x m column-major): correlations of three anchor
 * columns of `pos` (first, middle, last; 0-based, k entries) with all the others, stopping
 * at the first |r| (or r^2) below `thresh`.  Returns 1 and that value in *value, or 0 if
 * none was found.  A credible set with any pair below the minimum-correlation threshold is
 * discarded and its purity is never reported, so finding one such pair is all that is
 * needed for diffuse sets (which would otherwise require standardising and
 * cross-multiplying thousands of columns).
 */
int fsg_purity_screen_x(const double *X, int n, const int *pos, int k, double thresh, int squared,
                        double *value)
{
    double *ones = (double *)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    if (!ones) return 0;
    kern_init();
    for (int i = 0; i < n; i++) ones[i] = 1.0;
    const int anchors[3] = { 0, k / 2, k - 1 };
    for (int q = 0; q < 3; q++) {
        const int a = anchors[q];
        if (q > 0 && a == anchors[q - 1]) continue;
        const double *xa = X + (size_t)pos[a] * n;
        const double ma = dot8(xa, ones, n) / n, ca = dot8(xa, xa, n) - n * ma * ma;
        for (int b = k - 1; b >= 0; b--) {
            if (b == a) continue;
            const double *xb = X + (size_t)pos[b] * n;
            const double mb = dot8(xb, ones, n) / n, cb = dot8(xb, xb, n) - n * mb * mb;
            double r = (ca > 0 && cb > 0) ? fabs((dot8(xa, xb, n) - n * ma * mb) / sqrt(ca * cb)) : 0.0;
            if (squared) r *= r;
            if (r < thresh) { free(ones); *value = r; return 1; }
        }
    }
    free(ones);
    return 0;
}

/* W (m x T) = t(A) S and A S for symmetric A with the tie-preserving kernels (tests) */
void fsg_tdots(const double *A, int n, int m, const double *S, int T, double *W, int nthreads) { tdots(A, n, m, S, T, W, nthreads); }
int fsg_symdots(const double *A, int p, const double *S, int T, double *W)
{
    double *acc = (double *)malloc((size_t)8 * p * (T < 4 ? T : 4) * sizeof(double));
    if (!acc) return 2;
    symdots(A, p, S, T, W, acc);
    free(acc);
    return 0;
}

/* vectorised exp (tests) */
void fsg_vexp(const double *x, double *out, int n) { fm_vexp(x, out, n); }
