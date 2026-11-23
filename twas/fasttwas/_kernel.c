/*
 * fasttwas compute kernel (plain C, optional OpenMP; no BLAS, no -march flags).
 *
 *  (genotype decoding and standardisation: falconer/_geno.c)
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* vector helpers of the suite's shared core (el_dot, el_mul, el_axpy_*) */
#include "../../falconer/_vec.h"
#define FT_CLONES FSG_CLONES

int ft_max_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

/* ------------------------------------------------------------------ */
/* FOCUS: posterior over causal gene sets                               */
/* ------------------------------------------------------------------ */
static inline double logaddexp_(double x, double y) {
    if (x == y) return x + 0.69314718055994530942;
    double t = x - y;
    if (t > 0) return x + log1p(exp(-t));
    if (t <= 0) return y + log1p(exp(t));
    return x + y; /* NaN */
}

/* log Bayes factor of the gene set idx (size k) in one population:
 *   -1/2 log det(I + c R_S) + 1/2 c z_S' (I + c R_S)^-1 z_S,   c = prior_chisq / k
 * (what FOCUS computes through an SVD of R_S), by a k x k Cholesky. */
static int set_bf(const double *R, const double *z, int64_t m, const int64_t *idx, int k,
                  double pc, double *L, double *y, double *bf) {
    const double c = pc / (double)k;
    for (int a = 0; a < k; a++) {
        for (int b = 0; b <= a; b++) {
            double v = c * R[idx[a] * m + idx[b]] + (a == b ? 1.0 : 0.0);
            for (int t = 0; t < b; t++) v -= L[a * k + t] * L[b * k + t];
            if (a == b) {
                if (!(v > 0)) return 1;
                L[a * k + a] = sqrt(v);
            } else {
                L[a * k + b] = v / L[b * k + b];
            }
        }
    }
    double logdet = 0.0, quad = 0.0;
    for (int a = 0; a < k; a++) {
        double v = z[idx[a]];
        for (int t = 0; t < a; t++) v -= L[a * k + t] * y[t];
        y[a] = v / L[a * k + a];
        quad += y[a] * y[a];
        logdet += log(L[a * k + a]);
    }
    *bf = -logdet + 0.5 * c * quad;
    return 0;
}

/*
 * Posterior inclusion probabilities by enumeration of all gene sets of size 1..kmax,
 * in the order of pyfocus (sizes ascending, sets in lexicographic order), for each
 * population and -- with several populations -- for the multi-ancestry model in which
 * the sets' Bayes factors multiply across populations.
 * R: npop x m x m predicted-expression correlations; Z: npop x m TWAS z-scores;
 * pips: n_an x m, null: n_an, n_an = npop (==1) or npop + 1.  Returns 0 on success.
 */
int ft_focus_pips(int64_t m, int64_t npop, const double *R, const double *Z, const double *pc,
                  double prb, int kmax, double *pips, double *null) {
    const int64_t n_an = npop == 1 ? 1 : npop + 1;
    if (kmax > m) kmax = (int)m;
    if (kmax < 1 || kmax > 64) return 2;
    double *pt = calloc((size_t)(n_an * m), sizeof(double));
    double *marg = malloc(sizeof(double) * n_an), *bf = malloc(sizeof(double) * npop);
    double *L = malloc(sizeof(double) * kmax * kmax), *y = malloc(sizeof(double) * kmax);
    int64_t *idx = malloc(sizeof(int64_t) * kmax);
    if (!pt || !marg || !bf || !L || !y || !idx) { free(pt); free(marg); free(bf); free(L); free(y); free(idx); return 3; }
    const double lp = log(prb), lq = log(1.0 - prb);
    const double nul = (double)m * lq;
    for (int64_t a = 0; a < n_an; a++) marg[a] = nul;
    int rc = 0;
    for (int k = 1; k <= kmax && !rc; k++) {
        for (int t = 0; t < k; t++) idx[t] = t;
        const double prior = (double)k * lp + (double)(m - k) * lq;
        for (;;) {
            for (int64_t j = 0; j < npop; j++)
                if (set_bf(R + j * m * m, Z + j * m, m, idx, k, pc[j], L, y, &bf[j])) { rc = 1; break; }
            if (rc) break;
            for (int64_t a = 0; a < n_an; a++) {
                double local;
                if (a == npop) { /* multi-ancestry */
                    local = 0.0;
                    for (int64_t j = 0; j < npop; j++) local += (j == 0) ? bf[j] + prior : bf[j];
                } else {
                    local = bf[a] + prior;
                }
                marg[a] = logaddexp_(local, marg[a]);
                double *p = pt + a * m;
                for (int t = 0; t < k; t++)
                    p[idx[t]] = (p[idx[t]] == 0.0) ? local : logaddexp_(p[idx[t]], local);
            }
            /* next combination */
            int t = k - 1;
            while (t >= 0 && idx[t] == m - k + t) t--;
            if (t < 0) break;
            idx[t]++;
            for (int u = t + 1; u < k; u++) idx[u] = idx[u - 1] + 1;
        }
    }
    if (!rc)
        for (int64_t a = 0; a < n_an; a++) {
            for (int64_t i = 0; i < m; i++) pips[a * m + i] = exp(pt[a * m + i] - marg[a]);
            null[a] = exp(nul - marg[a]);
        }
    free(pt); free(marg); free(bf); free(L); free(y); free(idx);
    return rc;
}


/* ------------------------------------------------------------------ */
/* BSLMM: GEMMA -bslmm 1 (Zhou, Carbonetto & Stephens 2013)             */
/* ------------------------------------------------------------------ */
/*
 * GSL-compatible random numbers.  GEMMA draws from gsl_rng_mt19937 through
 * gsl_rng_uniform(_pos/_int), gsl_ran_gaussian (polar Box-Muller), gsl_ran_gamma
 * (Marsaglia-Tsang on the ziggurat normal) and gsl_ran_discrete (Walker alias).  These are
 * re-implemented call for call, so that a chain started from the same seed consumes the
 * same stream and takes the same decisions.
 */
#include "_gausszig.h"

typedef struct { uint32_t mt[624]; uint32_t out[624]; int mti; } grng_t;

static void grng_set(grng_t *r, unsigned long s) {
    if (s == 0) s = 4357;
    r->mt[0] = (uint32_t)(s & 0xffffffffUL);
    for (int i = 1; i < 624; i++)
        r->mt[i] = (uint32_t)(1812433253UL * (r->mt[i - 1] ^ (r->mt[i - 1] >> 30)) + (unsigned long)i);
    r->mti = 624;
}

/* next 624 words of the generator, tempered into out[] (both loops vectorise) */
FT_CLONES static void grng_refill(grng_t *r) {
    uint32_t *restrict mt = r->mt;
    uint32_t *restrict out = r->out;
    int kk;
    for (kk = 0; kk < 624 - 397; kk++) {
        uint32_t y = (mt[kk] & 0x80000000U) | (mt[kk + 1] & 0x7fffffffU);
        mt[kk] = mt[kk + 397] ^ (y >> 1) ^ ((0U - (y & 1U)) & 0x9908b0dfU);
    }
    for (; kk < 623; kk++) {
        uint32_t y = (mt[kk] & 0x80000000U) | (mt[kk + 1] & 0x7fffffffU);
        mt[kk] = mt[kk + (397 - 624)] ^ (y >> 1) ^ ((0U - (y & 1U)) & 0x9908b0dfU);
    }
    {
        uint32_t y = (mt[623] & 0x80000000U) | (mt[0] & 0x7fffffffU);
        mt[623] = mt[396] ^ (y >> 1) ^ ((0U - (y & 1U)) & 0x9908b0dfU);
    }
    for (kk = 0; kk < 624; kk++) {
        uint32_t k = mt[kk];
        k ^= (k >> 11);
        k ^= (k << 7) & 0x9d2c5680U;
        k ^= (k << 15) & 0xefc60000U;
        k ^= (k >> 18);
        out[kk] = k;
    }
    r->mti = 0;
}

static inline uint32_t grng_get(grng_t *r) {
    if (r->mti >= 624) grng_refill(r);
    return r->out[r->mti++];
}

static inline double grng_uniform(grng_t *r) { return grng_get(r) / 4294967296.0; }

static inline double grng_uniform_pos(grng_t *r) {
    double x;
    do { x = grng_get(r) / 4294967296.0; } while (x == 0);
    return x;
}

static inline unsigned long grng_uniform_int(grng_t *r, unsigned long n) {
    unsigned long scale = 0xffffffffUL / n, k;
    do { k = ((unsigned long)grng_get(r)) / scale; } while (k >= n);
    return k;
}

static inline double grng_gauss(grng_t *r) {
    double x, y, r2;
    do {
        x = -1 + 2 * grng_uniform_pos(r);
        y = -1 + 2 * grng_uniform_pos(r);
        r2 = x * x + y * y;
    } while (r2 > 1.0 || r2 == 0);
    return y * sqrt(-2.0 * log(r2) / r2);
}

/* Advance the stream by n gaussian draws whose values are not needed.  The polar method
 * accepts a pair (x, y) = (-1 + 2u1, -1 + 2u2) when 0 < x^2 + y^2 <= 1; with u = a / 2^32,
 * x = (a - 2^31) / 2^31 exactly, so the test is done on integers (blocks of 16 pairs, which
 * the compiler vectorises); pairs within rounding distance of the unit circle, zero words
 * and the last few draws are decided one by one exactly as GSL does. */
static void grng_skip_gauss_slow(grng_t *r, int64_t *n, int64_t max_pairs) {
    while (*n > 0 && max_pairs-- > 0) {
        double x = -1 + 2 * grng_uniform_pos(r);
        double y = -1 + 2 * grng_uniform_pos(r);
        double r2 = x * x + y * y;
        if (!(r2 > 1.0 || r2 == 0)) (*n)--;
    }
}

FT_CLONES static int grng_count16(const uint32_t *restrict w, int *restrict bad_out) {
    const uint64_t one = 1ULL << 62;
    int cnt = 0, bad = 0;
    for (int j = 0; j < 16; j++) {
        uint32_t a = w[2 * j], b = w[2 * j + 1];
        uint32_t ax = a >= 0x80000000U ? a - 0x80000000U : 0x80000000U - a;
        uint32_t ay = b >= 0x80000000U ? b - 0x80000000U : 0x80000000U - b;
        uint64_t q = (uint64_t)ax * ax + (uint64_t)ay * ay;
        cnt += (q + 8192 < one);
        bad |= (a == 0) | (b == 0) | (q == 0) | ((q + 8192 >= one) & (q <= one + 8192));
    }
    *bad_out = bad;
    return cnt;
}

static void grng_skip_gauss(grng_t *r, int64_t n) {
    while (n > 0) {
        if (r->mti >= 624) grng_refill(r);
        if (624 - r->mti >= 32 && n > 16) {
            int bad;
            int cnt = grng_count16(r->out + r->mti, &bad);
            if (!bad) { r->mti += 32; n -= cnt; continue; }
            grng_skip_gauss_slow(r, &n, 16);
            continue;
        }
        grng_skip_gauss_slow(r, &n, 1);
    }
}

static double grng_gauss_zig(grng_t *r) {
    unsigned long i, j;
    int sign;
    double x, y;
    for (;;) {
        unsigned long k = grng_get(r);
        i = (k & 0xFF);
        j = (k >> 8) & 0xFFFFFF;
        sign = (i & 0x80) ? +1 : -1;
        i &= 0x7f;
        x = j * zig_wtab[i];
        if (j < zig_ktab[i]) break;
        if (i < 127) {
            double y0 = zig_ytab[i], y1 = zig_ytab[i + 1];
            double U1 = grng_uniform(r);
            y = y1 + (y0 - y1) * U1;
        } else {
            double U1 = 1.0 - grng_uniform(r);
            double U2 = grng_uniform(r);
            x = 3.44428647676 - log(U1) / 3.44428647676;
            y = exp(-3.44428647676 * (x - 0.5 * 3.44428647676)) * U2;
        }
        if (y < exp(-0.5 * x * x)) break;
    }
    return sign * x;
}

static double grng_gamma(grng_t *r, double a, double b) {
    if (a < 1) {
        double u = grng_uniform_pos(r);
        return grng_gamma(r, 1.0 + a, b) * pow(u, 1.0 / a);
    }
    double x, v, u;
    double d = a - 1.0 / 3.0;
    double c = (1.0 / 3.0) / sqrt(d);
    for (;;) {
        do {
            x = grng_gauss_zig(r);
            v = 1.0 + c * x;
        } while (v <= 0);
        v = v * v * v;
        u = grng_uniform_pos(r);
        if (u < 1 - 0.0331 * x * x * x * x) break;
        if (log(u) < 0.5 * x * x + d * (1 - v + log(v))) break;
    }
    return b * d * v;
}

/* gsl_ran_discrete_preproc (KNUTH_CONVENTION = 1) */
static void discrete_preproc(int64_t K, const double *P, double *F, int64_t *A) {
    double *E = (double *)malloc(sizeof(double) * (size_t)K);
    int64_t *bigs = (int64_t *)malloc(sizeof(int64_t) * (size_t)K);
    int64_t *smalls = (int64_t *)malloc(sizeof(int64_t) * (size_t)K);
    int64_t nb = 0, ns = 0;
    double tot = 0.0, mean = 1.0 / (double)K;
    for (int64_t k = 0; k < K; k++) tot += P[k];
    for (int64_t k = 0; k < K; k++) E[k] = P[k] / tot;
    for (int64_t k = 0; k < K; k++) { if (E[k] < mean) smalls[ns++] = k; else bigs[nb++] = k; }
    while (ns > 0) {
        int64_t s = smalls[--ns];
        if (nb == 0) { A[s] = s; F[s] = 1.0; continue; }
        int64_t b = bigs[--nb];
        A[s] = b;
        F[s] = (double)K * E[s];
        double d = mean - E[s];
        E[s] += d;
        E[b] -= d;
        if (E[b] < mean) smalls[ns++] = b;
        else if (E[b] > mean) bigs[nb++] = b;
        else { A[b] = b; F[b] = 1.0; }
    }
    while (nb > 0) { int64_t b = bigs[--nb]; A[b] = b; F[b] = 1.0; }
    for (int64_t k = 0; k < K; k++) { F[k] += (double)k; F[k] /= (double)K; }
    free(E); free(bigs); free(smalls);
}

static inline int64_t discrete_draw(grng_t *r, int64_t K, const double *F, const int64_t *A) {
    double u = grng_uniform(r);
    int64_t c = (int64_t)(u * (double)K);
    double f = F[c];
    if (f == 1.0) return c;
    return u < f ? c : A[c];
}

/* ---- per-SNP likelihood-ratio statistics (GEMMA MatrixCalcLR): ranking of the SNPs ---- */
typedef struct {
    int64_t n;
    const double *ev, *w, *x, *y;   /* eigenvalues, U'1, U'x (NULL under H0), U'y */
    double *hi, *py, *t;
} mlpar_t;

/* log-likelihood (order 0), + first derivative (1), + second derivative (2) w.r.t. lambda */
static void ml_eval(const mlpar_t *q, double l, int order, double *f, double *d1, double *d2) {
    int64_t n = q->n;
    const double *ev = q->ev, *w = q->w, *x = q->x, *y = q->y;
    double *hi = q->hi, *py = q->py, *t = q->t;
    double logdet = 0.0, trH = 0.0, trHH = 0.0;
    double ww = 0, wx = 0, xx = 0, wy = 0, xy = 0;
    for (int64_t i = 0; i < n; i++) {
        double v = l * ev[i] + 1.0;
        double h = 1.0 / v;
        hi[i] = h;
        logdet += log(fabs(v));
        trH += h;
        trHH += h * h;
        ww += w[i] * w[i] * h;
        wy += w[i] * y[i] * h;
        if (x) { wx += w[i] * x[i] * h; xx += x[i] * x[i] * h; xy += x[i] * y[i] * h; }
    }
    /* P v = Hi v - Hi W (W'Hi W)^-1 W'Hi v,  W = [w] or [w x] */
    double g11, g12, g22;   /* inverse of W'HiW */
    if (x) { double det = ww * xx - wx * wx; g11 = xx / det; g12 = -wx / det; g22 = ww / det; }
    else { g11 = 1.0 / ww; g12 = g22 = 0.0; }
    double c1 = g11 * wy + g12 * xy, c2 = x ? g12 * wy + g22 * xy : 0.0;
    double Pyy = 0.0, PPyy = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double v = hi[i] * (y[i] - c1 * w[i] - (x ? c2 * x[i] : 0.0));
        py[i] = v;
        Pyy += y[i] * v;
        PPyy += v * v;
    }
    double nn = (double)n;
    if (Pyy == 0.0) Pyy = 0.00000001;
    if (f) *f = 0.5 * nn * (log(nn) - log(2 * M_PI) - 1.0) - 0.5 * logdet - 0.5 * nn * log(Pyy);
    if (order >= 1) {
        double trHiK = (nn - trH) / l;
        double yPKPy = (Pyy - PPyy) / l;
        *d1 = -0.5 * trHiK + 0.5 * nn * yPKPy / Pyy;
        if (order >= 2) {
            double a1 = 0, a2 = 0;
            for (int64_t i = 0; i < n; i++) { a1 += w[i] * hi[i] * py[i]; if (x) a2 += x[i] * hi[i] * py[i]; }
            double e1 = g11 * a1 + g12 * a2, e2 = x ? g12 * a1 + g22 * a2 : 0.0;
            double PPPyy = 0.0;
            for (int64_t i = 0; i < n; i++)
                PPPyy += py[i] * hi[i] * (py[i] - e1 * w[i] - (x ? e2 * x[i] : 0.0));
            double trHiKHiK = (nn + trHH - 2 * trH) / (l * l);
            double yPKPKPy = (Pyy + PPPyy - 2.0 * PPyy) / (l * l);
            *d2 = 0.5 * trHiKHiK - 0.5 * nn * (2.0 * yPKPKPy * Pyy - yPKPy * yPKPy) / (Pyy * Pyy);
        }
    }
    (void)t;
}

static double ml_dev1(const mlpar_t *q, double l) { double d; ml_eval(q, l, 1, NULL, &d, NULL); return d; }
static double ml_f(const mlpar_t *q, double l) { double f; ml_eval(q, l, 0, &f, NULL, NULL); return f; }

/* gsl_root_fsolver_brent, iterated until the bracket is within 10% (as GEMMA's CalcLambda) */
static int ml_brent(const mlpar_t *q, double lo, double hi, double *root_out) {
    double a = lo, b = hi, fa = ml_dev1(q, a), fb = ml_dev1(q, b);
    double c = b, fc = fb, d = b - a, e = b - a, root = 0.5 * (a + b);
    double x_lower = lo, x_upper = hi;
    for (int it = 0; it < 100; it++) {
        int ac_equal = 0;
        if ((fb < 0 && fc < 0) || (fb > 0 && fc > 0)) { ac_equal = 1; c = a; fc = fa; d = b - a; e = b - a; }
        if (fabs(fc) < fabs(fb)) { ac_equal = 1; a = b; b = c; c = a; fa = fb; fb = fc; fc = fa; }
        double tol = 0.5 * 2.2204460492503131e-16 * fabs(b);
        double m = 0.5 * (c - b);
        if (fb == 0) { root = b; x_lower = b; x_upper = b; }
        else if (fabs(m) <= tol) { root = b; if (b < c) { x_lower = b; x_upper = c; } else { x_lower = c; x_upper = b; } }
        else {
            if (fabs(e) < tol || fabs(fa) <= fabs(fb)) { d = m; e = m; }
            else {
                double p, qq, r, s = fb / fa;
                if (ac_equal) { p = 2 * m * s; qq = 1 - s; }
                else { qq = fa / fc; r = fb / fc; p = s * (2 * m * qq * (qq - r) - (b - a) * (r - 1)); qq = (qq - 1) * (r - 1) * (s - 1); }
                if (p > 0) qq = -qq; else p = -p;
                double m1 = 3 * m * qq - fabs(tol * qq), m2 = fabs(e * qq);
                if (2 * p < (m1 < m2 ? m1 : m2)) { e = d; d = p / qq; } else { d = m; e = m; }
            }
            a = b; fa = fb;
            if (fabs(d) > tol) b += d; else b += (m > 0 ? +tol : -tol);
            fb = ml_dev1(q, b);
            root = b;
            if ((fb < 0 && fc < 0) || (fb > 0 && fc > 0)) c = a;
            if (b < c) { x_lower = b; x_upper = c; } else { x_lower = c; x_upper = b; }
        }
        double min_abs = ((x_lower > 0 && x_upper > 0) || (x_lower < 0 && x_upper < 0)) ?
            (fabs(x_lower) < fabs(x_upper) ? fabs(x_lower) : fabs(x_upper)) : 0.0;
        if (fabs(x_upper - x_lower) < 0.1 * min_abs) { *root_out = root; return 1; }
    }
    *root_out = root;
    return 0;
}

/* GEMMA CalcLambda('L', ...): maximum-likelihood lambda and its log-likelihood */
static double ml_calc_lambda(const mlpar_t *q, double l_min, double l_max, int n_region, double *logf_out) {
    double logf = NAN, lambda = NAN;
    double interval = log(l_max / l_min) / (double)n_region;
    double lo[64], hi[64];
    int nb = 0;
    for (int i = 0; i < n_region; i++) {
        double ll = l_min * exp(interval * i), lh = l_min * exp(interval * (i + 1.0));
        if (ml_dev1(q, ll) * ml_dev1(q, lh) <= 0 && nb < 64) { lo[nb] = ll; hi[nb] = lh; nb++; }
    }
    if (nb == 0) {
        double fl = ml_f(q, l_min), fh = ml_f(q, l_max);
        if (fl >= fh) { lambda = l_min; logf = fl; } else { lambda = l_max; logf = fh; }
        *logf_out = logf;
        return lambda;
    }
    for (int i = 0; i < nb; i++) {
        double l;
        if (!ml_brent(q, lo[i], hi[i], &l)) break;
        double f, d, l_temp = l;
        int ok = 0, it = 0;
        ml_eval(q, l, 2, NULL, &f, &d);
        for (;;) {
            it++;
            if (d == 0.0) { *logf_out = NAN; return NAN; }
            double nw = l - f / d;
            ml_eval(q, nw, 2, NULL, &f, &d);
            if (!(isfinite(f) && isfinite(d))) { *logf_out = NAN; return NAN; }
            l_temp = l; l = nw;
            ok = (fabs(l - l_temp) < 1e-5 * fabs(l)) || l == l_temp;
            if (ok || it >= 100 || !(l > l_min && l < l_max)) break;
        }
        if (!ok) { *logf_out = NAN; return NAN; }
        l = l_temp;
        if (l < l_min) l = l_min;
        if (l > l_max) l = l_max;
        double fl = ml_f(q, l);
        if (i == 0 || logf < fl) { logf = fl; lambda = l; }
    }
    double fl = ml_f(q, l_min), fh = ml_f(q, l_max);
    if (fl > logf) { lambda = l_min; logf = fl; }
    if (fh > logf) { lambda = l_max; logf = fh; }
    *logf_out = logf;
    return lambda;
}

/* lr[j] = logL(H1: SNP j as fixed effect) - logL(H0), each maximised over lambda */
void ft_gemma_lr(int64_t n, int64_t p, const double *UtX, const double *Uty, const double *Utw,
                 const double *ev, double *lr, int gemma_range) {
    mlpar_t q;
    q.n = n; q.ev = ev; q.w = Utw; q.y = Uty; q.x = NULL;
    q.hi = (double *)malloc(sizeof(double) * (size_t)n);
    q.py = (double *)malloc(sizeof(double) * (size_t)n);
    q.t = NULL;
    /* gemma_range = 1 reproduces GEMMA: its BSLMM passes h_min = 0 and h_max = 1 as the search
     * range of lambda (BSLMM::CopyFromParam: l_min = cPar.h_min; l_max = cPar.h_max).  With
     * l_min = 0 the grid of CalcLambda degenerates (0 * exp(inf) = NaN), no bracket is found,
     * and the "maximum" is the larger of the log-likelihoods at lambda = 0 and lambda = 1, so
     * the SNPs are ranked by that statistic.  gemma_range = 0 uses the intended range
     * [1e-5, 1e5], i.e. the maximum-likelihood ratio. */
    double l0, l1;
    double lmin = gemma_range ? 0.0 : 1e-5, lmax = gemma_range ? 1.0 : 1e5;
    ml_calc_lambda(&q, lmin, lmax, 10, &l0);
    for (int64_t j = 0; j < p; j++) {
        q.x = UtX + j * n;
        ml_calc_lambda(&q, lmin, lmax, 10, &l1);
        lr[j] = l1 - l0;
    }
    free(q.hi); free(q.py);
}

/* ---- the sampler ---- */
typedef struct {
    int64_t n, ns;
    const double *UtX, *Uty, *ev;
    double *uy2, *wt, *tbuf, *Z, *O, *xty, *bhat, *sw, *v;
    double trace_G, ev_max, pyy0;
    int64_t nr;                     /* rows with a non-zero eigenvalue (they come first) */
    int fast;                       /* 1: no draws that only feed unused outputs; beta = its mean */
    grng_t *rng;
} bs_t;

typedef struct { double h, rho, logp; int64_t n_gamma; } hyp_t;

/* Optional BLAS / LAPACK routines (Fortran interfaces, e.g. scipy's): used for the k x k
 * matrix of large models, where an optimised dsyrk / dpotrf beats the plain loops. */
typedef void (*dsyrk_fn)(char *, char *, int *, int *, double *, double *, int *, double *, double *, int *);
typedef void (*dpotrf_fn)(char *, int *, double *, int *, int *);
static dsyrk_fn ft_dsyrk = NULL;
static dpotrf_fn ft_dpotrf = NULL;
void ft_set_lapack(void *dsyrk, void *dpotrf) { ft_dsyrk = (dsyrk_fn)dsyrk; ft_dpotrf = (dpotrf_fn)dpotrf; }
#define BS_BLAS_MIN_K 24

/* weights 1 / (1 + ev_i * sb2), y'Hi y and log det H = sum_i log(1 + ev_i * sb2); the
 * logarithm is taken of products of as many terms as cannot overflow */
FT_CLONES static void bs_wt(const double *restrict ev, double sb2, double *restrict t, double *restrict wt, int64_t n) {
    for (int64_t i = 0; i < n; i++) { t[i] = ev[i] * sb2 + 1.0; wt[i] = 1.0 / t[i]; }
}

static double bs_weights(const bs_t *s, double sb2, double *Pyy_out) {
    int64_t n = s->nr;              /* rows with eigenvalue 0 have weight 1 */
    double *t = s->tbuf;
    bs_wt(s->ev, sb2, t, s->wt, n);
    *Pyy_out = el_dot(s->wt, s->uy2, n) + s->pyy0;
    double tmax = s->ev_max * sb2 + 1.0;
    int64_t chunk = tmax < 1e4 ? 64 : (tmax < 1e9 ? 32 : (tmax < 1e18 ? 16 : (tmax < 1e37 ? 8 : 1)));
    if (!(tmax == tmax)) chunk = 1;
    double acc = 0.0;
    for (int64_t i = 0; i < n; i += chunk) {
        int64_t e = i + chunk < n ? i + chunk : n;
        double p0 = 1.0, p1 = 1.0, p2 = 1.0, p3 = 1.0;
        int64_t k = i;
        for (; k + 4 <= e; k += 4) { p0 *= t[k]; p1 *= t[k + 1]; p2 *= t[k + 2]; p3 *= t[k + 3]; }
        for (; k < e; k++) p0 *= t[k];
        acc += log((p0 * p1) * (p2 * p3));
    }
    return acc;
}

/* log posterior of (h, rho, pi, gamma) with a draw of beta | gamma (GEMMA CalcPosterior).
 * rank2pos-mapped SNP indices of the gamma set are in pos[0..k).  Returns 0, or 1 if the
 * Cholesky factorisation failed. */
static double bs_posterior(bs_t *s, const hyp_t *c, const int64_t *pos, double *beta) {
    int64_t n = s->n, k = c->n_gamma;
    double nn = (double)n, ns = (double)s->ns;
    double sb2 = c->h * (1.0 - c->rho) / (s->trace_G * (1 - c->h));
    double Pyy, logdet_H, logpost;
    logdet_H = bs_weights(s, sb2, &Pyy);
    if (!s->fast) grng_skip_gauss(s->rng, n);
    if (k == 0 || c->rho == 0) {
        if (!s->fast) (void)grng_gamma(s->rng, nn / 2.0, 2.0 / Pyy);
        for (int64_t a = 0; a < k; a++) beta[a] = 0.0;
        logpost = -0.5 * logdet_H - 0.5 * nn * log(Pyy);
    } else {
        double sa2 = c->h * c->rho / (s->trace_G * (1 - c->h) * exp(c->logp) * ns);
        double *O = s->O, *Z = s->Z;
        int64_t nr = s->nr;
        double logdet_O = 0.0;
        if (k >= BS_BLAS_MIN_K && ft_dsyrk && ft_dpotrf) {
            /* O = I + sa2 * (X sqrt(Hi)) (X sqrt(Hi))'  by dsyrk, Cholesky by dpotrf */
            for (int64_t i = 0; i < nr; i++) { s->sw[i] = sqrt(s->wt[i]); s->v[i] = s->sw[i] * s->Uty[i]; }
            for (int64_t a = 0; a < k; a++) {
                double *za = Z + a * nr;
                el_mul(za, s->UtX + pos[a] * n, s->sw, nr);
                s->xty[a] = el_dot(za, s->v, nr);
            }
            int ki = (int)k, ni = (int)nr, info = 0;
            double zero = 0.0, alpha = sa2;
            ft_dsyrk("U", "T", &ki, &ni, &alpha, Z, &ni, &zero, O, &ki);
            for (int64_t a = 0; a < k; a++) O[a * k + a] += 1.0;
            ft_dpotrf("U", &ki, O, &ki, &info);
            for (int64_t a = 0; a < k; a++) logdet_O += log(O[a * k + a]);
            if (info != 0) logdet_O = NAN;
        } else {
            for (int64_t a = 0; a < k; a++) {
                const double *xa = s->UtX + pos[a] * n;
                double *za = Z + a * nr;
                el_mul(za, xa, s->wt, nr);
                s->xty[a] = el_dot(za, s->Uty, nr);
            }
            for (int64_t a = 0; a < k; a++) {
                const double *za = Z + a * nr;
                for (int64_t b = 0; b <= a; b++)
                    O[a * k + b] = sa2 * el_dot(za, s->UtX + pos[b] * n, nr) + (a == b ? 1.0 : 0.0);
            }
            /* Cholesky O = L L' (lower triangle, in place) */
            for (int64_t a = 0; a < k; a++) {
                for (int64_t b = 0; b <= a; b++) {
                    double v = O[a * k + b];
                    for (int64_t t = 0; t < b; t++) v -= O[a * k + t] * O[b * k + t];
                    if (a == b) O[a * k + a] = sqrt(v);
                    else O[a * k + b] = v / O[b * k + b];
                }
                logdet_O += log(O[a * k + a]);
            }
        }
        logdet_O *= 2.0;
        double *bh = s->bhat;
        for (int64_t a = 0; a < k; a++) {             /* L u = xty */
            double v = s->xty[a];
            for (int64_t t = 0; t < a; t++) v -= O[a * k + t] * bh[t];
            bh[a] = v / O[a * k + a];
        }
        for (int64_t a = k - 1; a >= 0; a--) {         /* L' x = u */
            double v = bh[a];
            for (int64_t t = a + 1; t < k; t++) v -= O[t * k + a] * bh[t];
            bh[a] = v / O[a * k + a];
        }
        double d = 0.0;
        for (int64_t a = 0; a < k; a++) { bh[a] *= sa2; d += s->xty[a] * bh[a]; }
        Pyy -= d;
        if (s->fast) {              /* Rao-Blackwellised: keep E[beta | gamma, h, rho, y] */
            for (int64_t a = 0; a < k; a++) beta[a] = bh[a];
            logpost = -0.5 * logdet_H - 0.5 * logdet_O - 0.5 * nn * log(Pyy);
            logpost += ((double)k - 1.0) * c->logp + (ns - (double)k) * log(1.0 - exp(c->logp));
            return logpost;
        }
        double tau = grng_gamma(s->rng, nn / 2.0, 2.0 / Pyy);
        for (int64_t a = 0; a < k; a++) beta[a] = grng_gauss(s->rng);
        for (int64_t a = k - 1; a >= 0; a--) {         /* L' x = z */
            double v = beta[a];
            for (int64_t t = a + 1; t < k; t++) v -= O[t * k + a] * beta[t];
            beta[a] = v / O[a * k + a];
        }
        double sc = sqrt(sa2 / tau);
        for (int64_t a = 0; a < k; a++) beta[a] = beta[a] * sc + bh[a];
        logpost = -0.5 * logdet_H - 0.5 * logdet_O - 0.5 * nn * log(Pyy);
    }
    logpost += ((double)k - 1.0) * c->logp + (ns - (double)k) * log(1.0 - exp(c->logp));
    return logpost;
}

/*
 * ---- blocked BSLMM sampler (the default engine) ----
 *
 * Same model, priors and proposal distributions as GEMMA's BSLMM, but the Markov chain is
 * organised so that most steps are cheap.  GEMMA proposes (h, rho, pi, gamma) together and
 * therefore rebuilds and factorises the k x k matrix of the sparse model from scratch at
 * every iteration: O(n k^2 + k^3).  Here one sweep is
 *     1 x  Metropolis step on (h, rho)   full rebuild                   O(n k^2 + k^3)
 *     1 x  Metropolis step on pi         re-factorisation only          O(k^3)
 *     m x  Metropolis step on gamma      add / delete / swap one SNP    O(n k + k^2)
 * With (h, rho) fixed the weights 1/(1 + ev_i sb2) are fixed, so adding a SNP appends one
 * row to the Gram matrix G = X_g' D X_g and to its Cholesky factor, and deleting one is a
 * sequence of Givens rotations; the change of the log posterior of a deletion is available
 * without modifying anything (one triangular solve).  Each block is a valid Metropolis-
 * Hastings update of the same posterior, so the stationary distribution is unchanged.
 * The sparse effects are averaged as their conditional mean E[beta | gamma, h, rho, pi, y]
 * (Rao-Blackwellisation) instead of one random draw.
 */
typedef struct {
    int64_t k;
    int64_t *pos, *rank;
    double *G, *L, *xty, *u;        /* kc x kc row-major lower triangles; kc vectors */
    double uu, logdet;              /* u'u with L u = xty;  log det(I + sa2 G) */
} bm_t;

static void bm_alloc(bm_t *m, int64_t kc) {
    m->k = 0;
    m->pos = (int64_t *)malloc(sizeof(int64_t) * (size_t)kc);
    m->rank = (int64_t *)malloc(sizeof(int64_t) * (size_t)kc);
    m->G = (double *)malloc(sizeof(double) * (size_t)(kc * kc));
    m->L = (double *)malloc(sizeof(double) * (size_t)(kc * kc));
    m->xty = (double *)malloc(sizeof(double) * (size_t)kc);
    m->u = (double *)malloc(sizeof(double) * (size_t)kc);
    m->uu = 0.0; m->logdet = 0.0;
}
static void bm_free(bm_t *m) { free(m->pos); free(m->rank); free(m->G); free(m->L); free(m->xty); free(m->u); }

/* G = X_g' D X_g and xty = X_g' D y for the SNPs pos[0..k) at the weights s->wt */
static void bm_gram(bs_t *s, bm_t *m, int64_t kc) {
    int64_t k = m->k, n = s->n, nr = s->nr;
    if (k >= BS_BLAS_MIN_K && ft_dsyrk) {
        double *Z = s->Z;
        for (int64_t i = 0; i < nr; i++) { s->sw[i] = sqrt(s->wt[i]); s->v[i] = s->sw[i] * s->Uty[i]; }
        for (int64_t a = 0; a < k; a++) {
            el_mul(Z + a * nr, s->UtX + m->pos[a] * n, s->sw, nr);
            m->xty[a] = el_dot(Z + a * nr, s->v, nr);
        }
        int ki = (int)k, ni = (int)nr, ld = (int)kc;
        double zero = 0.0, one = 1.0;
        ft_dsyrk("U", "T", &ki, &ni, &one, Z, &ni, &zero, m->G, &ld);
    } else {
        double *z = s->Z;
        for (int64_t a = 0; a < k; a++) {
            el_mul(z, s->UtX + m->pos[a] * n, s->wt, nr);
            m->xty[a] = el_dot(z, s->Uty, nr);
            for (int64_t b = 0; b <= a; b++) m->G[a * kc + b] = el_dot(z, s->UtX + m->pos[b] * n, nr);
        }
    }
}

/* L = chol(I + sa2 G), u = L^-1 xty.  Returns 1 if the matrix is not positive definite. */
static int bm_chol(const double *G, const double *xty, int64_t k, int64_t kc, double sa2,
                   double *L, double *u, double *uu_out, double *logdet_out) {
    double logdet = 0.0, uu = 0.0;
    for (int64_t a = 0; a < k; a++) {
        for (int64_t b = 0; b < a; b++) L[a * kc + b] = sa2 * G[a * kc + b];
        L[a * kc + a] = sa2 * G[a * kc + a] + 1.0;
    }
    if (k >= BS_BLAS_MIN_K && ft_dpotrf) {
        int ki = (int)k, ld = (int)kc, info = 0;
        ft_dpotrf("U", &ki, L, &ld, &info);
        if (info != 0) return 1;
    } else {
        for (int64_t a = 0; a < k; a++)
            for (int64_t b = 0; b <= a; b++) {
                double v = L[a * kc + b];
                for (int64_t t = 0; t < b; t++) v -= L[a * kc + t] * L[b * kc + t];
                if (a == b) { if (!(v > 0)) return 1; L[a * kc + a] = sqrt(v); }
                else L[a * kc + b] = v / L[b * kc + b];
            }
    }
    for (int64_t a = 0; a < k; a++) {
        double v = xty[a];
        const double *la = L + a * kc;
        if (a >= 16) v -= el_dot(la, u, a);
        else for (int64_t t = 0; t < a; t++) v -= la[t] * u[t];
        u[a] = v / la[a];
        uu += u[a] * u[a];
        logdet += log(la[a]);
    }
    *uu_out = uu; *logdet_out = 2.0 * logdet;
    return 0;
}

/* remove model SNP c: Givens rotations restore the triangular factor, O((k - c)^2) */
static void bm_delete(bm_t *m, int64_t kc, int64_t c) {
    int64_t k = m->k;
    double *L = m->L, *G = m->G, *u = m->u;
    for (int64_t a = c; a + 1 < k; a++) {
        memcpy(L + a * kc, L + (a + 1) * kc, sizeof(double) * (size_t)(a + 2));
        memcpy(G + a * kc, G + (a + 1) * kc, sizeof(double) * (size_t)c);
        memmove(G + a * kc + c, G + (a + 1) * kc + c + 1, sizeof(double) * (size_t)(a + 1 - c));
        m->xty[a] = m->xty[a + 1]; m->pos[a] = m->pos[a + 1]; m->rank[a] = m->rank[a + 1];
    }
    for (int64_t j = c; j + 1 < k; j++) {
        double a_ = L[j * kc + j], b_ = L[j * kc + j + 1];
        double r = sqrt(a_ * a_ + b_ * b_), cs = a_ / r, sn = b_ / r;
        L[j * kc + j] = r; L[j * kc + j + 1] = 0.0;
        for (int64_t i = j + 1; i + 1 < k; i++) {
            double x = L[i * kc + j], y = L[i * kc + j + 1];
            L[i * kc + j] = cs * x + sn * y; L[i * kc + j + 1] = cs * y - sn * x;
        }
        double x = u[j], y = u[j + 1];
        u[j] = cs * x + sn * y; u[j + 1] = cs * y - sn * x;
    }
    m->k = k - 1;
    double uu = 0.0, ld = 0.0;
    for (int64_t a = 0; a < k - 1; a++) { uu += u[a] * u[a]; ld += log(L[a * kc + a]); }
    m->uu = uu; m->logdet = 2.0 * ld;
}

/* change of (u'u, logdet) if model SNP c were removed (nothing is modified) */
static void bm_delete_eval(const bm_t *m, int64_t kc, int64_t c, double *w, double *uu_out, double *logdet_out) {
    int64_t k = m->k;
    const double *L = m->L;
    w[c] = 1.0 / L[c * kc + c];
    double ss = w[c] * w[c], bc = w[c] * m->u[c];
    for (int64_t a = c + 1; a < k; a++) {
        const double *la = L + a * kc;
        double v = 0.0;
        if (a - c >= 16) v = -el_dot(la + c, w + c, a - c);
        else for (int64_t t = c; t < a; t++) v -= la[t] * w[t];
        w[a] = v / la[a];
        ss += w[a] * w[a]; bc += w[a] * m->u[a];
    }
    *uu_out = m->uu - bc * bc / ss;
    *logdet_out = m->logdet + log(ss);
}

/* row of SNP pj against the model: g[a] = x_a' D x_j, g[k] = x_j' D x_j, l = new row of L.
 * Returns 1 if the extended matrix is not positive definite. */
static int bm_add_eval(bs_t *s, const bm_t *m, int64_t kc, int64_t pj, double sa2, double *g, double *l,
                       double *xty_out, double *uu_out, double *logdet_out) {
    int64_t k = m->k, n = s->n, nr = s->nr;
    double *z = s->v;
    el_mul(z, s->UtX + pj * n, s->wt, nr);
    double xty = el_dot(z, s->Uty, nr);
    for (int64_t a = 0; a < k; a++) g[a] = el_dot(z, s->UtX + m->pos[a] * n, nr);
    g[k] = el_dot(z, s->UtX + pj * n, nr);
    double ll = 0.0, lu = 0.0;
    for (int64_t a = 0; a < k; a++) {
        const double *la = m->L + a * kc;
        double v = sa2 * g[a];
        if (a >= 16) v -= el_dot(la, l, a);
        else for (int64_t t = 0; t < a; t++) v -= la[t] * l[t];
        l[a] = v / la[a];
        ll += l[a] * l[a]; lu += l[a] * m->u[a];
    }
    double d2 = 1.0 + sa2 * g[k] - ll;
    if (!(d2 > 1e-12)) return 1;
    l[k] = sqrt(d2);
    double un = (xty - lu) / l[k];
    l[k + 1] = un;
    *xty_out = xty;
    *uu_out = m->uu + un * un;
    *logdet_out = m->logdet + log(d2);
    return 0;
}

static void bm_add(bm_t *m, int64_t kc, int64_t pj, int64_t rj, const double *g, const double *l, double xty,
                   double uu, double logdet) {
    int64_t k = m->k;
    memcpy(m->G + k * kc, g, sizeof(double) * (size_t)(k + 1));
    memcpy(m->L + k * kc, l, sizeof(double) * (size_t)(k + 1));
    m->xty[k] = xty; m->u[k] = l[k + 1]; m->pos[k] = pj; m->rank[k] = rj;
    m->uu = uu; m->logdet = logdet;
    m->k = k + 1;
}

static void bm_copy(bm_t *d, const bm_t *m, int64_t kc) {
    int64_t k = m->k;
    d->k = k; d->uu = m->uu; d->logdet = m->logdet;
    for (int64_t a = 0; a < k; a++) {
        memcpy(d->G + a * kc, m->G + a * kc, sizeof(double) * (size_t)(a + 1));
        memcpy(d->L + a * kc, m->L + a * kc, sizeof(double) * (size_t)(a + 1));
    }
    memcpy(d->xty, m->xty, sizeof(double) * (size_t)k);
    memcpy(d->u, m->u, sizeof(double) * (size_t)k);
    memcpy(d->pos, m->pos, sizeof(int64_t) * (size_t)k);
    memcpy(d->rank, m->rank, sizeof(int64_t) * (size_t)k);
}

static inline double bm_logpost(double logdet_H, double Pyy0, double sa2, double uu, double logdet_O, int64_t k,
                                double logp, double nn, double ns) {
    double pyy = Pyy0 - sa2 * uu;
    if (!(pyy > 0)) return NAN;
    return -0.5 * logdet_H - 0.5 * logdet_O - 0.5 * nn * log(pyy)
        + ((double)k - 1.0) * logp + (ns - (double)k) * log(1.0 - exp(logp));
}

/*
 * sweeps: w_sweep burn-in + s_sweep recorded; n_gamma gamma-updates per sweep.
 * Output as ft_bslmm: alpha[ns], bsum[ns] (sum over recorded sweeps of E[beta_j gamma_j | .]),
 * cnt[ns], w, hyp[6] (means of h, rho, pi, |gamma|; acceptance rates of gamma and (h, rho)).
 * check != 0: every accepted gamma update is compared with a from-scratch evaluation and the
 * largest discrepancy of the log posterior is returned in hyp[5] (test hook).
 */
int ft_bslmm_block(int64_t n, int64_t ns, const double *UtX, const double *Uty, const double *ev,
                   double trace_G, double pve_null, const int64_t *rank2pos, int64_t n_sig,
                   uint64_t seed, int64_t w_sweep, int64_t s_sweep, int64_t n_gamma, int64_t s_max, int64_t nr,
                   double *alpha, double *bsum, double *cnt, int64_t *w_out, double *hyp, int check) {
    const double h_min = 0.0, h_max = 1.0, rho_min = 0.0, rho_max = 1.0, geo_mean = 2000.0;
    double nn = (double)n, nsd = (double)ns;
    double logp_min = -1.0 * log(nsd), logp_max = 0.0;
    double h_scale = 10.0 / sqrt(nn) < 1.0 ? 10.0 / sqrt(nn) : 1.0;
    double logp_scale = 5.0 / sqrt(nn) < 1.0 ? 5.0 / sqrt(nn) : 1.0;
    double d_h = (h_max - h_min) * h_scale, d_rho = (rho_max - rho_min) * h_scale;
    double d_logp = (logp_max - logp_min) * logp_scale < 0.1 ? (logp_max - logp_min) * logp_scale : 0.1;
    if (s_max > ns) s_max = ns;
    if (nr <= 0 || nr > n) nr = n;
    grng_t rng;
    grng_set(&rng, (unsigned long)seed);
    int64_t kc = (s_max > 10 ? s_max : 10) + 2;
    bs_t s;
    s.n = n; s.ns = ns; s.UtX = UtX; s.Uty = Uty; s.ev = ev; s.trace_G = trace_G; s.rng = &rng; s.nr = nr; s.fast = 1;
    s.uy2 = (double *)malloc(sizeof(double) * (size_t)n);
    double *wt_a = (double *)malloc(sizeof(double) * (size_t)n), *wt_b = (double *)malloc(sizeof(double) * (size_t)n);
    s.wt = wt_a;
    s.tbuf = (double *)malloc(sizeof(double) * (size_t)n);
    s.sw = (double *)malloc(sizeof(double) * (size_t)n);
    s.v = (double *)malloc(sizeof(double) * (size_t)n);
    s.Z = (double *)malloc(sizeof(double) * (size_t)(kc * n));
    s.O = NULL; s.xty = NULL; s.bhat = NULL;
    s.ev_max = 0.0;
    for (int64_t i = 0; i < n; i++) { if (ev[i] > s.ev_max) s.ev_max = ev[i]; s.uy2[i] = Uty[i] * Uty[i]; }
    s.pyy0 = 0.0;
    for (int64_t i = nr; i < n; i++) s.pyy0 += s.uy2[i];
    double *p_gamma = (double *)malloc(sizeof(double) * (size_t)ns);
    double *F = (double *)malloc(sizeof(double) * (size_t)ns);
    int64_t *A = (int64_t *)malloc(sizeof(int64_t) * (size_t)ns);
    char *in = (char *)calloc((size_t)ns, 1);
    double *g = (double *)malloc(sizeof(double) * (size_t)(kc + 2)), *l = (double *)malloc(sizeof(double) * (size_t)(kc + 2));
    double *bh = (double *)malloc(sizeof(double) * (size_t)kc);
    double *ap = (double *)calloc((size_t)n, sizeof(double));
    double *xb = (double *)malloc(sizeof(double) * (size_t)n);
    bm_t ma, mb, *cur = &ma, *tri = &mb;
    bm_alloc(&ma, kc); bm_alloc(&mb, kc);
    for (int64_t j = 0; j < ns; j++) { bsum[j] = 0.0; cnt[j] = 0.0; alpha[j] = 0.0; }
    {
        double tot = 0.0, pg = 1.0 / geo_mean;
        for (int64_t i = 0; i < ns; i++) {
            double geo = i == 0 ? pg : pg * pow(1 - pg, (double)(i + 1) - 1.0);
            p_gamma[i] = 0.7 * geo + 0.3 / nsd;
            tot += p_gamma[i];
        }
        for (int64_t i = 0; i < ns; i++) p_gamma[i] = p_gamma[i] / tot;
        discrete_preproc(ns, p_gamma, F, A);
    }
    /* initial state as GEMMA: the top-ranked SNPs, h from the null model, rho from their fit */
    double h, rho, logp;
    int64_t k0 = n_sig < 10 ? 10 : n_sig;
    if (k0 > s_max) k0 = s_max;
    cur->k = k0;
    for (int64_t i = 0; i < k0; i++) { cur->rank[i] = i; cur->pos[i] = rank2pos[i]; in[i] = 1; }
    logp = log((double)k0 / nsd);
    h = pve_null;
    if (logp == 0) logp = -0.000001;
    if (h == 0) h = 0.1;
    {
        double sa2 = trace_G != 0 ? h / (trace_G * (1 - h) * exp(logp) * nsd) : h / ((1 - h) * exp(logp) * nsd);
        if (sa2 == 0) sa2 = 0.025;
        for (int64_t i = 0; i < nr; i++) s.wt[i] = 1.0;
        bm_gram(&s, cur, kc);
        double uu, ld, vy = 0.0;
        rho = 1.0;
        if (bm_chol(cur->G, cur->xty, k0, kc, sa2, cur->L, cur->u, &uu, &ld) == 0) {
            for (int64_t i = 0; i < n; i++) vy += s.uy2[i];
            rho = (sa2 * uu / vy) / h;                 /* PVE of the ridge fit / h */
        }
    }
    if (!(rho <= 1.0)) rho = 1.0;
    if (rho < rho_min) rho = rho_min;
    if (h > h_max) h = h_max;
    if (logp < logp_min) logp = logp_min;
    if (logp > logp_max) logp = logp_max;
#define SB2(h_, rho_) ((h_) * (1.0 - (rho_)) / (trace_G * (1 - (h_))))
#define SA2(h_, rho_, lp_) ((h_) * (rho_) / (trace_G * (1 - (h_)) * exp(lp_) * nsd))
    double Pyy0, logdet_H = bs_weights(&s, SB2(h, rho), &Pyy0);
    double sa2 = SA2(h, rho, logp);
    bm_gram(&s, cur, kc);
    if (bm_chol(cur->G, cur->xty, cur->k, kc, sa2, cur->L, cur->u, &cur->uu, &cur->logdet)) { cur->uu = 0; cur->logdet = 0; }
    double lp_cur = bm_logpost(logdet_H, Pyy0, sa2, cur->uu, cur->logdet, cur->k, logp, nn, nsd);
    int64_t total = w_sweep + s_sweep, w = 0, acc_g = 0, try_g = 0, acc_h = 0, acc_p = 0;
    double sh = 0, srho = 0, spi = 0, sng = 0, maxerr = 0.0;
    int btrace = getenv("FASTTWAS_BSLMM_TRACE") != NULL;
    const double gamma_frac = 0.5;
    for (int64_t t = 0; t < total; t++) {
        /* --- (h, rho) --- */
        {
            double hn = h + (grng_uniform(&rng) - 0.5) * d_h, rn = rho + (grng_uniform(&rng) - 0.5) * d_rho;
            if (hn < h_min) hn = 2 * h_min - hn;
            if (hn > h_max) hn = 2 * h_max - hn;
            if (rn < rho_min) rn = 2 * rho_min - rn;
            if (rn > rho_max) rn = 2 * rho_max - rn;
            double *wt_cur = s.wt, *wt_new = s.wt == wt_a ? wt_b : wt_a;
            s.wt = wt_new;
            double Pn, ldn = bs_weights(&s, SB2(hn, rn), &Pn), san = SA2(hn, rn, logp), lpn = NAN;
            tri->k = cur->k;
            memcpy(tri->pos, cur->pos, sizeof(int64_t) * (size_t)cur->k);
            memcpy(tri->rank, cur->rank, sizeof(int64_t) * (size_t)cur->k);
            bm_gram(&s, tri, kc);
            if (bm_chol(tri->G, tri->xty, tri->k, kc, san, tri->L, tri->u, &tri->uu, &tri->logdet) == 0)
                lpn = bm_logpost(ldn, Pn, san, tri->uu, tri->logdet, tri->k, logp, nn, nsd);
            double logMH = lpn - lp_cur;
            if (logMH == logMH && (logMH > 0 || log(grng_uniform(&rng)) < logMH)) {
                bm_t *x = cur; cur = tri; tri = x;
                h = hn; rho = rn; sa2 = san; Pyy0 = Pn; logdet_H = ldn; lp_cur = lpn;
                acc_h++;
            } else s.wt = wt_cur;
        }
        /* --- pi ---  The conditional of log(pi) given a model of k SNPs has a width of about
         * 1/sqrt(k): GEMMA's step (at most 0.1, sized for its joint proposals) would need tens
         * of thousands of updates to cross the range, so the step is scaled to the model. */
        for (int rep = 0; rep < 2; rep++) {
            double d_lp = 4.0 / sqrt((double)cur->k + 1.0);
            if (d_lp > logp_max - logp_min) d_lp = logp_max - logp_min;
            if (d_lp < d_logp) d_lp = d_logp;
            double ln = logp + (grng_uniform(&rng) - 0.5) * d_lp;
            if (ln < logp_min) ln = 2 * logp_min - ln;
            if (ln > logp_max) ln = 2 * logp_max - ln;
            double san = SA2(h, rho, ln), uu, ld, lpn = NAN;
            if (bm_chol(cur->G, cur->xty, cur->k, kc, san, tri->L, tri->u, &uu, &ld) == 0)
                lpn = bm_logpost(logdet_H, Pyy0, san, uu, ld, cur->k, ln, nn, nsd);
            double logMH = (ln - logp) + lpn - lp_cur;
            if (logMH == logMH && (logMH > 0 || log(grng_uniform(&rng)) < logMH)) {
                double *x = cur->L; cur->L = tri->L; tri->L = x;
                x = cur->u; cur->u = tri->u; tri->u = x;
                cur->uu = uu; cur->logdet = ld; logp = ln; sa2 = san; lp_cur = lpn;
                acc_p++;
            }
        }
        /* --- gamma --- */
        /* More updates where models are large: a model of k SNPs needs O(k) single-SNP updates
         * to change appreciably, and they cost O(n k + k^2) against the O(n k^2 + k^3) of the
         * (h, rho) update.  The count is set from pi (the expected model size ns * pi), which
         * is held fixed during these updates - NOT from the current model size, which would
         * make the number of steps depend on the state being updated and bias the chain. */
        int64_t n_upd = (int64_t)(nsd * exp(logp) * gamma_frac);
        if (n_upd < n_gamma) n_upd = n_gamma;
        for (int64_t it = 0; it < n_upd; it++) {
            int64_t k = cur->k;
            double unif = grng_uniform(&rng);
            int flag;
            if (unif < 0.40 && k < s_max) flag = 1;
            else if (unif >= 0.40 && unif < 0.80 && k > 0) flag = 2;
            else if (unif >= 0.80 && k > 0 && k < ns) flag = 3;
            else continue;
            try_g++;
            double prob_total = 1.0, logq, uu, ld, xty, lpn;
            for (int64_t j = 0; j < k; j++) prob_total -= p_gamma[cur->rank[j]];
            if (flag == 1) {
                int64_t r_add;
                do { r_add = discrete_draw(&rng, ns, F, A); } while (in[r_add]);
                logq = -log(p_gamma[r_add] / prob_total) - log((double)(k + 1));
                if (bm_add_eval(&s, cur, kc, rank2pos[r_add], sa2, g, l, &xty, &uu, &ld)) continue;
                lpn = bm_logpost(logdet_H, Pyy0, sa2, uu, ld, k + 1, logp, nn, nsd);
                double logMH = logq + lpn - lp_cur;
                if (!(logMH == logMH) || !(logMH > 0 || log(grng_uniform(&rng)) < logMH)) continue;
                bm_add(cur, kc, rank2pos[r_add], r_add, g, l, xty, uu, ld);
                in[r_add] = 1;
            } else if (flag == 2) {
                int64_t col = (int64_t)grng_uniform_int(&rng, (unsigned long)k);
                int64_t r_remove = cur->rank[col];
                logq = log(p_gamma[r_remove] / (prob_total + p_gamma[r_remove])) + log((double)k);
                bm_delete_eval(cur, kc, col, g, &uu, &ld);
                lpn = bm_logpost(logdet_H, Pyy0, sa2, uu, ld, k - 1, logp, nn, nsd);
                double logMH = logq + lpn - lp_cur;
                if (!(logMH == logMH) || !(logMH > 0 || log(grng_uniform(&rng)) < logMH)) continue;
                bm_delete(cur, kc, col);
                in[r_remove] = 0;
            } else {
                int64_t col = (int64_t)grng_uniform_int(&rng, (unsigned long)k);
                int64_t r_remove = cur->rank[col], r_add;
                do { r_add = discrete_draw(&rng, ns, F, A); } while (in[r_add]);
                logq = log(p_gamma[r_remove] / (prob_total + p_gamma[r_remove] - p_gamma[r_add]))
                    - log(p_gamma[r_add] / prob_total);
                bm_copy(tri, cur, kc);
                bm_delete(tri, kc, col);
                if (bm_add_eval(&s, tri, kc, rank2pos[r_add], sa2, g, l, &xty, &uu, &ld)) continue;
                lpn = bm_logpost(logdet_H, Pyy0, sa2, uu, ld, k, logp, nn, nsd);
                double logMH = logq + lpn - lp_cur;
                if (!(logMH == logMH) || !(logMH > 0 || log(grng_uniform(&rng)) < logMH)) continue;
                bm_add(tri, kc, rank2pos[r_add], r_add, g, l, xty, uu, ld);
                bm_t *x = cur; cur = tri; tri = x;
                in[r_remove] = 0; in[r_add] = 1;
            }
            lp_cur = lpn;
            acc_g++;
            if (check) {                                  /* from-scratch evaluation of the new state */
                tri->k = cur->k;
                memcpy(tri->pos, cur->pos, sizeof(int64_t) * (size_t)cur->k);
                bm_gram(&s, tri, kc);
                double uu2 = 0, ld2 = 0;
                bm_chol(tri->G, tri->xty, tri->k, kc, sa2, tri->L, tri->u, &uu2, &ld2);
                double e = fabs(bm_logpost(logdet_H, Pyy0, sa2, uu2, ld2, tri->k, logp, nn, nsd) - lp_cur);
                if (e > maxerr || e != e) maxerr = e;
            }
        }
        /* numerical hygiene: rebuild the factor from G now and then */
        if ((t & 31) == 31) {
            double uu, ld;
            if (bm_chol(cur->G, cur->xty, cur->k, kc, sa2, tri->L, tri->u, &uu, &ld) == 0) {
                double *x = cur->L; cur->L = tri->L; tri->L = x;
                x = cur->u; cur->u = tri->u; tri->u = x;
                cur->uu = uu; cur->logdet = ld;
                lp_cur = bm_logpost(logdet_H, Pyy0, sa2, uu, ld, cur->k, logp, nn, nsd);
            }
        }
        if (btrace && t % 100 == 0) fprintf(stderr, "sweep %lld k %lld h %.3f rho %.3f logp %.3f lp %.3f\n", (long long)t, (long long)cur->k, h, rho, logp, lp_cur);
        if (t < w_sweep) continue;
        /* --- record: E[beta | gamma, h, rho, pi, y] = sa2 L^-T u, and the polygenic part --- */
        {
            int64_t k = cur->k;
            for (int64_t a = k - 1; a >= 0; a--) {
                double v = cur->u[a];
                for (int64_t b = a + 1; b < k; b++) v -= cur->L[b * kc + a] * bh[b];
                bh[a] = v / cur->L[a * kc + a];
            }
            double sb2 = SB2(h, rho);
            if (k > 0 && sa2 > 0) {
                memset(xb, 0, sizeof(double) * (size_t)nr);
                for (int64_t a = 0; a < k; a++) {
                    double b = sa2 * bh[a];
                    bsum[cur->pos[a]] += b;
                    cnt[cur->pos[a]] += 1.0;
                    el_axpy_add(xb, UtX + cur->pos[a] * n, b, nr);
                }
                for (int64_t i = 0; i < nr; i++) ap[i] += (Uty[i] - xb[i]) * s.wt[i] * sb2;
            } else {
                for (int64_t i = 0; i < nr; i++) ap[i] += Uty[i] * s.wt[i] * sb2;
            }
            sh += h; srho += rho; spi += exp(logp); sng += (double)k;
            w++;
        }
    }
    if (w > 0) {
        for (int64_t i = 0; i < nr; i++) ap[i] *= 1.0 / (double)w;
        for (int64_t j = 0; j < ns; j++) alpha[j] = el_dot(UtX + j * n, ap, nr) * (1.0 / nsd);
    }
    *w_out = w;
    if (hyp) {
        hyp[0] = w ? sh / w : NAN; hyp[1] = w ? srho / w : NAN; hyp[2] = w ? spi / w : NAN;
        hyp[3] = w ? sng / w : NAN; hyp[4] = try_g ? (double)acc_g / (double)try_g : 0.0;
        hyp[5] = check ? maxerr : (double)acc_h / (double)(total > 0 ? total : 1);
        if (getenv("FASTTWAS_BSLMM_TRACE")) fprintf(stderr, "block: accept gamma %.3f hrho %.3f pi %.3f\n", hyp[4], (double)acc_h / (double)total, (double)acc_p / (2.0 * (double)total));
    }
#undef SB2
#undef SA2
    free(s.uy2); free(wt_a); free(wt_b); free(s.tbuf); free(s.sw); free(s.v); free(s.Z);
    free(p_gamma); free(F); free(A); free(in); free(g); free(l); free(bh); free(ap); free(xb);
    bm_free(&ma); bm_free(&mb);
    return 0;
}

/* test hook: a fixed sequence of draws, to be compared with libgsl (bench/test_gslrng.py) */
void ft_grng_test(uint64_t seed, double *out) {
    grng_t r;
    grng_set(&r, (unsigned long)seed);
    int k = 0;
    for (int i = 0; i < 5; i++) out[k++] = grng_uniform(&r);
    for (int i = 0; i < 5; i++) out[k++] = grng_gauss(&r);
    grng_skip_gauss(&r, 1000);
    out[k++] = grng_uniform(&r);
    for (int i = 0; i < 5; i++) out[k++] = grng_gamma(&r, 200.0, 0.01);
    for (int i = 0; i < 5; i++) out[k++] = (double)grng_uniform_int(&r, 20);
    for (int i = 0; i < 5; i++) out[k++] = grng_gauss_zig(&r);
    double P[50], F[50]; int64_t A[50];
    for (int i = 0; i < 50; i++) P[i] = 0.7 * (0.0005 * pow(1 - 0.0005, (double)i)) + 0.3 / 50.0;
    discrete_preproc(50, P, F, A);
    for (int i = 0; i < 10; i++) out[k++] = (double)discrete_draw(&r, 50, F, A);
    out[k++] = grng_gamma(&r, 0.5, 2.0);
    out[k++] = grng_uniform(&r);
}
