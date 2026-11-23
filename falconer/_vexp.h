/*
 * Vectorised exp() for the Bayes-factor sums (single-effect regression, coloc).
 *
 *   exp(x) = 2^k e^r,  k = round(x / ln 2),  r = x - k ln 2  (|r| <= 0.347),
 *   e^r by a degree-13 Taylor polynomial (truncation error < 1e-17 relative).
 * Arguments are <= ~0 here (terms of a log-sum-exp relative to an upper bound); below
 * -708 the result is 0.  Maximum relative error vs libm: 2.2e-16 (tests/selfcheck.R).
 *
 * x86-64: AVX-512 and AVX2+FMA intrinsics, selected at run time.  Elsewhere (and as the
 * x86 fallback) a plain-C loop that compilers vectorise on their own (NEON on arm64).
 *
 * Every element is computed by the same sequence of IEEE operations whatever its position
 * in the array (vector tails go through the vector code on a padded copy; the portable
 * version uses explicit fma()), so equal inputs always give bit-identical outputs.  SuSiE
 * credible sets and ColocBoost break exact ties between variants in perfect LD by index,
 * and this keeps those ties exact.
 */
#ifndef FM_VEXP_H
#define FM_VEXP_H
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define FM_INLINE static inline __attribute__((always_inline))
#else
#define FM_INLINE static inline
#endif

#define FM_EXP_COEFS                                                                        \
    { 1.0 / 6227020800.0, 1.0 / 479001600.0, 1.0 / 39916800.0, 1.0 / 3628800.0,             \
      1.0 / 362880.0, 1.0 / 40320.0, 1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0,    \
      1.0 / 6.0, 0.5, 1.0, 1.0 }
#define FM_INV_LN2 1.4426950408889634074
#define FM_LN2_HI 6.93147180369123816490e-01
#define FM_LN2_LO 1.90821492927058770002e-10

FM_INLINE double fm_exp1(double x)
{
    static const double c[14] = FM_EXP_COEFS;
    const double shift = 6755399441055744.0; /* 1.5 * 2^52 */
    const double xc = x < -708.0 ? -708.0 : x;
    double kd = fma(xc, FM_INV_LN2, shift);
    int64_t ki;
    memcpy(&ki, &kd, sizeof ki);
    kd -= shift;
    const double r = fma(-kd, FM_LN2_LO, fma(-kd, FM_LN2_HI, xc));
    double q = c[0];
    for (int i = 1; i < 14; i++) q = fma(q, r, c[i]);
    const uint64_t sb = ((uint64_t)ki << 52) + 0x3ff0000000000000ULL;
    double sc;
    memcpy(&sc, &sb, sizeof sc);
    return x < -708.0 ? 0.0 : q * sc;
}

static void fm_vexp_generic(const double *x, double *out, int n)
{
    for (int i = 0; i < n; i++) out[i] = fm_exp1(x[i]);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>

__attribute__((target("avx2,fma"))) static void fm_vexp_avx2(const double *x, double *out, int n)
{
    static const double c[14] = FM_EXP_COEFS;
    const __m256d lo = _mm256_set1_pd(-708.0), il2 = _mm256_set1_pd(FM_INV_LN2),
                  l2h = _mm256_set1_pd(FM_LN2_HI), l2l = _mm256_set1_pd(FM_LN2_LO);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d xv = _mm256_loadu_pd(x + i), xc = _mm256_max_pd(xv, lo);
        const __m256d kd = _mm256_round_pd(_mm256_mul_pd(xc, il2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256d r = _mm256_fnmadd_pd(kd, l2h, xc);
        r = _mm256_fnmadd_pd(kd, l2l, r);
        __m256d q = _mm256_set1_pd(c[0]);
        for (int j = 1; j < 14; j++) q = _mm256_fmadd_pd(q, r, _mm256_set1_pd(c[j]));
        const __m256i k64 = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(kd));
        const __m256d sc = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(k64, _mm256_set1_epi64x(1023)), 52));
        const __m256d e = _mm256_and_pd(_mm256_mul_pd(q, sc), _mm256_cmp_pd(xv, lo, _CMP_GE_OQ));
        _mm256_storeu_pd(out + i, e);
    }
    if (i < n) {                       /* tail through the same vector code */
        double tx[4] = { 0, 0, 0, 0 }, to[4];
        for (int j = i; j < n; j++) tx[j - i] = x[j];
        fm_vexp_avx2(tx, to, 4);
        for (int j = i; j < n; j++) out[j] = to[j - i];
    }
}

__attribute__((target("avx512f,avx512dq"))) static void fm_vexp_avx512(const double *x, double *out, int n)
{
    static const double c[14] = FM_EXP_COEFS;
    const __m512d lo = _mm512_set1_pd(-708.0), il2 = _mm512_set1_pd(FM_INV_LN2),
                  l2h = _mm512_set1_pd(FM_LN2_HI), l2l = _mm512_set1_pd(FM_LN2_LO);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m512d xv = _mm512_loadu_pd(x + i), xc = _mm512_max_pd(xv, lo);
        const __m512d kd = _mm512_roundscale_pd(_mm512_mul_pd(xc, il2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512d r = _mm512_fnmadd_pd(kd, l2h, xc);
        r = _mm512_fnmadd_pd(kd, l2l, r);
        __m512d q = _mm512_set1_pd(c[0]);
        for (int j = 1; j < 14; j++) q = _mm512_fmadd_pd(q, r, _mm512_set1_pd(c[j]));
        const __m512d e = _mm512_scalef_pd(q, kd);
        _mm512_storeu_pd(out + i, _mm512_maskz_mov_pd(_mm512_cmp_pd_mask(xv, lo, _CMP_GE_OQ), e));
    }
    if (i < n) {                       /* tail through the same vector code */
        double tx[8] = { 0, 0, 0, 0, 0, 0, 0, 0 }, to[8];
        for (int j = i; j < n; j++) tx[j - i] = x[j];
        fm_vexp_avx512(tx, to, 8);
        for (int j = i; j < n; j++) out[j] = to[j - i];
    }
}

static void fm_vexp(const double *x, double *out, int n)
{
    static int isa = -1;
    if (isa < 0)
        isa = (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq")) ? 2
              : (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
    if (isa == 2) fm_vexp_avx512(x, out, n);
    else if (isa == 1) fm_vexp_avx2(x, out, n);
    else fm_vexp_generic(x, out, n);
}
#else
#define fm_vexp fm_vexp_generic
#endif

#define FM_CHUNK 512

static inline double fm_sum8(const double *x, int n)
{
    double s[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; k++) s[k] += x[i + k];
    for (int k = 0; i < n; i++, k++) s[k] += x[i];
    return ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
}

/* sum_j exp(a[j] - mx) */
static double fm_sumexp(const double *a, int p, double mx)
{
    double t[FM_CHUNK], s = 0.0;
    for (int j0 = 0; j0 < p; j0 += FM_CHUNK) {
        const int m = p - j0 < FM_CHUNK ? p - j0 : FM_CHUNK;
        for (int j = 0; j < m; j++) t[j] = a[j0 + j] - mx;
        fm_vexp(t, t, m);
        s += fm_sum8(t, m);
    }
    return s;
}
/* out[j] = exp(a[j] - mx); returns the sum */
static double fm_expv(const double *a, int p, double mx, double *out)
{
    double t[FM_CHUNK], s = 0.0;
    for (int j0 = 0; j0 < p; j0 += FM_CHUNK) {
        const int m = p - j0 < FM_CHUNK ? p - j0 : FM_CHUNK;
        for (int j = 0; j < m; j++) t[j] = a[j0 + j] - mx;
        fm_vexp(t, out + j0, m);
        s += fm_sum8(out + j0, m);
    }
    return s;
}
/* sum_j exp(k * (u[j] - umax) + w[j])   (uniform-variance single-effect model) */
static double fm_sumexp_lin(const double *u, const double *w, int p, double k, double umax)
{
    double t[FM_CHUNK], s = 0.0;
    for (int j0 = 0; j0 < p; j0 += FM_CHUNK) {
        const int m = p - j0 < FM_CHUNK ? p - j0 : FM_CHUNK;
        for (int j = 0; j < m; j++) t[j] = k * (u[j0 + j] - umax) + w[j0 + j];
        fm_vexp(t, t, m);
        s += fm_sum8(t, m);
    }
    return s;
}
/* log sum_k exp(a[k] + b[k]) */
static double fm_pair_logsumexp(const double *a, const double *b, int p)
{
    double t[FM_CHUNK], s = 0.0, m4[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    int k = 0;
    for (; k + 4 <= p; k += 4)
        for (int q = 0; q < 4; q++) { const double v = a[k + q] + b[k + q]; if (v > m4[q]) m4[q] = v; }
    for (; k < p; k++) { const double v = a[k] + b[k]; if (v > m4[0]) m4[0] = v; }
    double mx = m4[0] > m4[1] ? m4[0] : m4[1];
    const double m2 = m4[2] > m4[3] ? m4[2] : m4[3];
    if (m2 > mx) mx = m2;
    if (!(mx > -INFINITY) || !(mx < INFINITY)) return mx;
    for (int j0 = 0; j0 < p; j0 += FM_CHUNK) {
        const int m = p - j0 < FM_CHUNK ? p - j0 : FM_CHUNK;
        for (int j = 0; j < m; j++) t[j] = a[j0 + j] + b[j0 + j] - mx;
        fm_vexp(t, t, m);
        s += fm_sum8(t, m);
    }
    return mx + log(s);
}

#endif
