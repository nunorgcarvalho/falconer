/*
 * fastprscs kernel: the PRS-CS Gibbs sampler (Ge et al. 2019).
 *
 * Supports two exact execution modes:
 *
 *   1. Fast exact mode (default, fast_la > 0 and legacy_rng == 0):
 *      - PSD LD block projection via LAPACK dsyevd, retaining exact positive factor
 *        B = Q_+ Lambda_+^{1/2} (D = B B') for rank-deficient blocks (rank < 0.7 m).
 *      - Exact Bhattacharya-Woodbury sampling in O(m r^2 + r^3/3) using float32 ssyrk/spotrf
 *        on M = I_r + (Psi^{1/2} B)' (Psi^{1/2} B) (eigenvalues >= 1) and float64 vector
 *        recovery whenever rank < 0.7 m (and m >= 32).
 *      - Symmetric diagonal scaling S = Psi^{1/2} D Psi^{1/2} + I_m (eigenvalues >= 1) with
 *        blocked float32 Cholesky (spotrf/strsm/ssyrk) and float64 fallback for full-rank blocks.
 *      - Closed-form Michael-Schucany-Haas Inverse Gaussian sampler for default a = 1.0
 *        (p = +1/2 => 1/psi_j ~ IG), keeping exact Devroye GIG for a != 1.0.
 *      - Deterministic parallel per-block / per-chunk xoshiro256++ RNG (thread-count
 *        independent) and LPT task scheduling (largest actual-cost blocks first).
 *      - Exact Rao-Blackwellized conditional-mean averaging (zero-cost MC variance reduction).
 *
 *   2. Legacy exact mode (fast_la == 0 or legacy_rng != 0):
 *      - Reproduces PRScs.py / mcmc_gtb.py / gigrnd.py operation for operation (MT19937,
 *        Devroye GIG, dpotrf('U')/dtrtrs, dgemv/ddot quadratic form) so --linalg=exact
 *        stays bit-identical to the reference implementation.
 */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ------------------------------------------------------------------ BLAS / LAPACK */

typedef void (*potrf_fn)(char *, int *, double *, int *, int *);
typedef void (*trtrs_fn)(char *, char *, char *, int *, int *, double *, int *, double *, int *, int *);
typedef void (*trsm_fn)(char *, char *, char *, char *, int *, int *, double *, double *, int *, double *, int *);
typedef void (*syrk_fn)(char *, char *, int *, int *, double *, double *, int *, double *, double *, int *);
typedef void (*gemv_f_fn)(char *, int *, int *, double *, double *, int *, double *, int *, double *,
                          double *, int *);
typedef double (*dot_f_fn)(int *, double *, int *, double *, int *);
typedef void (*gemv_c64_fn)(int, int, int64_t, int64_t, double, const double *, int64_t, const double *,
                            int64_t, double, double *, int64_t);
typedef double (*dot_c64_fn)(int64_t, const double *, int64_t, const double *, int64_t);
typedef void (*gemv_c32_fn)(int, int, int, int, double, const double *, int, const double *, int, double,
                            double *, int);
typedef double (*dot_c32_fn)(int, const double *, int, const double *, int);

/* float32 LAPACK / BLAS3 + dsyevd */
typedef void (*spotrf_fn)(char *, int *, float *, int *, int *);
typedef void (*strtrs_fn)(char *, char *, char *, int *, int *, float *, int *, float *, int *, int *);
typedef void (*strsm_fn)(char *, char *, char *, char *, int *, int *, float *, float *, int *, float *, int *);
typedef void (*ssyrk_fn)(char *, char *, int *, int *, float *, float *, int *, float *, float *, int *);
typedef void (*syevd_fn)(char *, char *, int *, double *, int *, double *, double *, int *, int *, int *, int *);

static potrf_fn L_potrf;
static trtrs_fn L_trtrs;
static trsm_fn L_trsm;
static syrk_fn L_syrk;
static void *L_gemv, *L_dot;
static int L_mode;          /* 0: Fortran dgemv_/ddot_ (LP64); 1: cblas, 64-bit ints; 2: cblas, 32-bit ints */

static spotrf_fn L_spotrf;
static strtrs_fn L_strtrs;
static strsm_fn L_strsm;
static ssyrk_fn L_ssyrk;
static syevd_fn L_syevd;
static gemv_f_fn L_dgemv_f;

void fp_set_lapack(void *potrf, void *trtrs, void *gemv, void *dot, int mode) {
    L_potrf = (potrf_fn)potrf;
    L_trtrs = (trtrs_fn)trtrs;
    L_gemv = gemv;
    L_dot = dot;
    L_mode = mode;
}

void fp_set_blas3(void *trsm, void *syrk) {
    L_trsm = (trsm_fn)trsm;
    L_syrk = (syrk_fn)syrk;
}

void fp_set_fast_la(void *spotrf, void *strtrs, void *strsm, void *ssyrk, void *dsyevd, void *dgemv_f) {
    L_spotrf = (spotrf_fn)spotrf;
    L_strtrs = (strtrs_fn)strtrs;
    L_strsm = (strsm_fn)strsm;
    L_ssyrk = (ssyrk_fn)ssyrk;
    L_syevd = (syevd_fn)dsyevd;
    L_dgemv_f = (gemv_f_fn)dgemv_f;
}

/* Right-looking blocked lower Cholesky A = L L' in float64 */
static int chol_lower(double *A, int m, int nb) {
    char Lo = 'L', R = 'R', T = 'T', N = 'N';
    int info = 0;
    double one = 1.0, mone = -1.0;
    if (nb <= 0 || m <= nb + nb / 2 || !L_trsm || !L_syrk) {
        L_potrf(&Lo, &m, A, &m, &info);
        return info;
    }
    for (int k = 0; k < m; k += nb) {
        int kb = m - k < nb + nb / 2 ? m - k : nb;
        double *Akk = A + k + (size_t)k * m;
        L_potrf(&Lo, &kb, Akk, &m, &info);
        if (info != 0) return info + k;
        int r = m - k - kb;
        if (r <= 0) break;
        double *P = Akk + kb, *Tr = A + (k + kb) + (size_t)(k + kb) * m;
        L_trsm(&R, &Lo, &T, &N, &r, &kb, &one, Akk, &m, P, &m);
        L_syrk(&Lo, &N, &r, &kb, &mone, P, &m, &one, Tr, &m);
        if (kb != nb) break;
    }
    return 0;
}

/* Right-looking blocked lower Cholesky A = L L' in float32 */
static int chol_lower_f32(float *A, int m, int nb) {
    char Lo = 'L', R = 'R', T = 'T', N = 'N';
    int info = 0;
    float one = 1.0f, mone = -1.0f;
    if (nb <= 0 || m <= nb + nb / 2 || !L_strsm || !L_ssyrk) {
        L_spotrf(&Lo, &m, A, &m, &info);
        return info;
    }
    for (int k = 0; k < m; k += nb) {
        int kb = m - k < nb + nb / 2 ? m - k : nb;
        float *Akk = A + k + (size_t)k * m;
        L_spotrf(&Lo, &kb, Akk, &m, &info);
        if (info != 0) return info + k;
        int r = m - k - kb;
        if (r <= 0) break;
        float *P = Akk + kb, *Tr = A + (k + kb) + (size_t)(k + kb) * m;
        L_strsm(&R, &Lo, &T, &N, &r, &kb, &one, Akk, &m, P, &m);
        L_ssyrk(&Lo, &N, &r, &kb, &mone, P, &m, &one, Tr, &m);
        if (kb != nb) break;
    }
    return 0;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

double fp_bench_chol(int m, const double *A, double *W, int reps, int variant, int nb) {
    double best = 1e300;
    for (int r = 0; r < reps; r++) {
        memcpy(W, A, (size_t)m * m * sizeof(double));
        char U = 'U', Lo = 'L';
        int info = 0;
        const double t0 = now_s();
        if (variant == 0) L_potrf(&U, &m, W, &m, &info);
        else if (variant == 1) L_potrf(&Lo, &m, W, &m, &info);
        else info = chol_lower(W, m, nb);
        const double t = now_s() - t0;
        if (t < best) best = t;
        if (info != 0) return -1.0;
    }
    return best;
}

static void la_gemv(int64_t m, const double *a, const double *x, double *y) {
    if (L_mode == 1) {
        ((gemv_c64_fn)L_gemv)(101 /* RowMajor */, 112 /* Trans */, m, m, 1.0, a, m, x, 1, 0.0, y, 1);
    } else if (L_mode == 2) {
        ((gemv_c32_fn)L_gemv)(101, 112, (int)m, (int)m, 1.0, a, (int)m, x, 1, 0.0, y, 1);
    } else {
        char tr = 'N';
        int mi = (int)m, one = 1;
        double al = 1.0, be = 0.0;
        ((gemv_f_fn)L_gemv)(&tr, &mi, &mi, &al, (double *)a, &mi, (double *)x, &one, &be, y, &one);
    }
}

static double la_dot(int64_t m, const double *x, const double *y) {
    if (L_mode == 1) return ((dot_c64_fn)L_dot)(m, x, 1, y, 1);
    if (L_mode == 2) return ((dot_c32_fn)L_dot)((int)m, x, 1, y, 1);
    int mi = (int)m, one = 1;
    return ((dot_f_fn)L_dot)(&mi, (double *)x, &one, (double *)y, &one);
}

/* ------------------------------------------------------------------ xoshiro256++ fast RNG */

typedef struct {
    uint64_t s[4];
    int has_gauss;
    double gauss;
} xrng_t;

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void xrng_seed(xrng_t *r, uint64_t seed) {
    uint64_t st = seed;
    r->s[0] = splitmix64(&st);
    r->s[1] = splitmix64(&st);
    r->s[2] = splitmix64(&st);
    r->s[3] = splitmix64(&st);
    r->has_gauss = 0;
    r->gauss = 0.0;
}

static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t xrng_next(xrng_t *r) {
    const uint64_t result = rotl64(r->s[0] + r->s[3], 23) + r->s[0];
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl64(r->s[3], 45);
    return result;
}

static inline double xrng_double(xrng_t *r) {
    return (double)(xrng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

static inline double xrng_gauss(xrng_t *r) {
    if (r->has_gauss) {
        const double temp = r->gauss;
        r->has_gauss = 0;
        return temp;
    }
    double x1, x2, r2;
    do {
        x1 = 2.0 * xrng_double(r) - 1.0;
        x2 = 2.0 * xrng_double(r) - 1.0;
        r2 = x1 * x1 + x2 * x2;
    } while (r2 >= 1.0 || r2 == 0.0);
    const double f = sqrt(-2.0 * log(r2) / r2);
    r->gauss = f * x1;
    r->has_gauss = 1;
    return f * x2;
}

static inline double xrng_std_exp(xrng_t *r) {
    return -log(1.0 - xrng_double(r));
}

static double xrng_std_gamma(xrng_t *r, double shape) {
    if (shape == 1.0) return xrng_std_exp(r);
    if (shape == 0.0) return 0.0;
    if (shape < 1.0) {
        for (;;) {
            const double U = xrng_double(r);
            const double V = xrng_std_exp(r);
            if (U <= 1.0 - shape) {
                const double X = pow(U, 1.0 / shape);
                if (X <= V) return X;
            } else {
                const double Y = -log((1.0 - U) / shape);
                const double X = pow(1.0 - shape + shape * Y, 1.0 / shape);
                if (X <= V + Y) return X;
            }
        }
    }
    const double b = shape - 1.0 / 3.0;
    const double c = 1.0 / sqrt(9.0 * b);
    for (;;) {
        double X, V;
        do {
            X = xrng_gauss(r);
            V = 1.0 + c * X;
        } while (V <= 0.0);
        V = V * V * V;
        const double U = xrng_double(r);
        const double X2 = X * X;
        if (U < 1.0 - 0.0331 * X2 * X2) return b * V;
        if (log(U) < 0.5 * X2 + b * (1.0 - V + log(V))) return b * V;
    }
}

/*
 * Exact closed-form Michael-Schucany-Haas (1976) sampler for GIG(p = +1/2, a, b),
 * which is PRS-CS's default a_prior = 1.0:
 *   f(x) propto x^{-1/2} exp(-0.5 (a x + b / x))  <=>  Z = 1/X ~ IG(mu = sqrt(a/b), lam = a).
 * Rationalized form avoids catastrophic cancellation when b is tiny and smoothly
 * attains the exact Gamma(1/2, rate=a/2) limit as b -> 0+.
 */
static inline double gig_p05_draw(double a, double b, xrng_t *r) {
    const double v = xrng_gauss(r);
    const double t = 0.5 * v * v;
    const double s = sqrt(a * b);
    const double u = s + t + sqrt(t * (t + 2.0 * s));
    const double U = xrng_double(r);
    return (U * (u + s) <= u) ? (u / a) : (b / u);
}

void fp_gig_p05_fill(uint64_t seed, const double *a, const double *b, int64_t n, double *out) {
    xrng_t r;
    xrng_seed(&r, seed);
    for (int64_t i = 0; i < n; i++) out[i] = gig_p05_draw(a[i], b[i], &r);
}

/* ------------------------------------------------------------------ MT19937 (NumPy legacy) */

#define MT_N 624
#define MT_M 397

typedef struct {
    uint32_t key[MT_N];
    int32_t pos;
    int32_t has_gauss;
    double gauss;
} rng_t;

static void mt_gen(rng_t *s) {
    uint32_t y;
    int i;
    for (i = 0; i < MT_N - MT_M; i++) {
        y = (s->key[i] & 0x80000000U) | (s->key[i + 1] & 0x7fffffffU);
        s->key[i] = s->key[i + MT_M] ^ (y >> 1) ^ (-(y & 1) & 0x9908b0dfU);
    }
    for (; i < MT_N - 1; i++) {
        y = (s->key[i] & 0x80000000U) | (s->key[i + 1] & 0x7fffffffU);
        s->key[i] = s->key[i + (MT_M - MT_N)] ^ (y >> 1) ^ (-(y & 1) & 0x9908b0dfU);
    }
    y = (s->key[MT_N - 1] & 0x80000000U) | (s->key[0] & 0x7fffffffU);
    s->key[MT_N - 1] = s->key[MT_M - 1] ^ (y >> 1) ^ (-(y & 1) & 0x9908b0dfU);
    s->pos = 0;
}

static inline uint32_t mt_next(rng_t *s) {
    if (__builtin_expect(s->pos == MT_N, 0)) mt_gen(s);
    uint32_t y = s->key[s->pos++];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680U;
    y ^= (y << 15) & 0xefc60000U;
    y ^= (y >> 18);
    return y;
}

static inline double rng_double(rng_t *s) {
    int32_t a = mt_next(s) >> 5, b = mt_next(s) >> 6;
    return (a * 67108864.0 + b) / 9007199254740992.0;
}

static double rng_gauss(rng_t *s) {
    if (s->has_gauss) {
        const double temp = s->gauss;
        s->has_gauss = 0;
        s->gauss = 0.0;
        return temp;
    } else {
        double f, x1, x2, r2;
        do {
            x1 = 2.0 * rng_double(s) - 1.0;
            x2 = 2.0 * rng_double(s) - 1.0;
            r2 = x1 * x1 + x2 * x2;
        } while (r2 >= 1.0 || r2 == 0.0);
        f = sqrt(-2.0 * log(r2) / r2);
        s->gauss = f * x1;
        s->has_gauss = 1;
        return f * x2;
    }
}

static double rng_std_exp(rng_t *s) { return -log(1.0 - rng_double(s)); }

static double rng_std_gamma(rng_t *s, double shape) {
    double b, c, U, V, X, Y;
    if (shape == 1.0) {
        return rng_std_exp(s);
    } else if (shape == 0.0) {
        return 0.0;
    } else if (shape < 1.0) {
        for (;;) {
            U = rng_double(s);
            V = rng_std_exp(s);
            if (U <= 1.0 - shape) {
                X = pow(U, 1. / shape);
                if (X <= V) return X;
            } else {
                Y = -log((1 - U) / shape);
                X = pow(1.0 - shape + shape * Y, 1. / shape);
                if (X <= (V + Y)) return X;
            }
        }
    } else {
        b = shape - 1. / 3.;
        c = 1. / sqrt(9 * b);
        for (;;) {
            do {
                X = rng_gauss(s);
                V = 1.0 + c * X;
            } while (V <= 0.0);
            V = V * V * V;
            U = rng_double(s);
            if (U < 1.0 - 0.0331 * (X * X) * (X * X)) return (b * V);
            if (log(U) < 0.5 * X * X + b * (1. - V + log(V))) return (b * V);
        }
    }
}

void fp_rng_fill(rng_t *s, int what, double shape, int64_t n, double *out) {
    for (int64_t i = 0; i < n; i++)
        out[i] = what == 0 ? rng_double(s) : what == 1 ? rng_gauss(s) : rng_std_gamma(s, shape);
}

/* ------------------------------------------------------------------ GIG sampler (Devroye) */

typedef struct {
    double cosh1, exp1, coshm1, expm1;
    double lam, lam2;
    int swap;
} gigc_t;

static void gig_const(gigc_t *g, double p) {
    g->cosh1 = cosh(1.0);
    g->exp1 = exp(1.0);
    g->coshm1 = cosh(-1.0);
    g->expm1 = exp(-1.0);
    g->swap = p < 0;
    g->lam = p < 0 ? -p : p;
    g->lam2 = g->lam * g->lam;
}

typedef struct {
    double alpha, t, sv, eta, zeta, theta, xi, p, r, td, sd, q, c1, c2, fin1, fin2;
} gigs_t;

/* Below this b (a Gamma draw that underflowed, or b = 0) the rejection constants are 0/0 and
 * every draw was NaN; GIG is continuous in b, so b is floored here (the b -> 0 limit is a
 * Gamma for p > 0 and a point mass at 0 for p < 0, both matched by the floored sampler). */
#define GIG_B_MIN 1e-300

static inline void gig_setup(const gigc_t *g, double a, double b, gigs_t *o) {
    if (!(b > GIG_B_MIN)) b = GIG_B_MIN;
    const double lam = g->lam;
    const double omega = sqrt(a * b);
    const double alpha = sqrt(omega * omega + g->lam2) - lam;
    double x, t, sv;

    x = -(-alpha * (g->cosh1 - 1.0) - lam * (g->exp1 - 1.0 - 1.0));
    if (x >= 0.5 && x <= 2.0) t = 1.0;
    else if (x > 2.0) t = (alpha == 0 && lam == 0) ? 1.0 : sqrt(2.0 / (alpha + lam));
    else t = (alpha == 0 && lam == 0) ? 1.0 : log(4.0 / (alpha + 2.0 * lam));

    x = -(-alpha * (g->coshm1 - 1.0) - lam * (g->expm1 - (-1.0) - 1.0));
    if (x >= 0.5 && x <= 2.0) sv = 1.0;
    else if (x > 2.0) sv = (alpha == 0 && lam == 0) ? 1.0 : sqrt(4.0 / (alpha * g->cosh1 + lam));
    else {
        if (alpha == 0 && lam == 0) sv = 1.0;
        else if (alpha == 0) sv = 1.0 / lam;
        else {
            const double l2 = log(1.0 + 1.0 / alpha + sqrt(1.0 / (alpha * alpha) + 2.0 / alpha));
            if (lam == 0) sv = l2;
            else {
                const double l1 = 1.0 / lam;
                sv = l2 < l1 ? l2 : l1;
            }
        }
    }

    double ct, et, st, cs, es, ss;
    if (t == 1.0) { ct = g->cosh1; et = g->exp1; } else { ct = cosh(t); et = exp(t); }
    st = sinh(t);
    const double ms = -sv;
    if (sv == 1.0) { cs = g->coshm1; es = g->expm1; } else { cs = cosh(ms); es = exp(ms); }
    ss = sinh(ms);
    const double eta = -(-alpha * (ct - 1.0) - lam * (et - t - 1.0));
    const double zeta = -(-alpha * st - lam * (et - 1.0));
    const double theta = -(-alpha * (cs - 1.0) - lam * (es - ms - 1.0));
    const double xi = -alpha * ss - lam * (es - 1.0);

    const double p = 1.0 / xi;
    const double r = 1.0 / zeta;
    const double td = t - r * eta;
    const double sd = sv - p * theta;
    const double q = td + sd;
    o->alpha = alpha; o->t = t; o->sv = sv; o->eta = eta; o->zeta = zeta; o->theta = theta; o->xi = xi;
    o->p = p; o->r = r; o->td = td; o->sd = sd; o->q = q;
    o->c1 = q / (p + q + r);
    o->c2 = (q + r) / (p + q + r);
    o->fin1 = lam / omega + sqrt(1.0 + g->lam2 / (omega * omega));
    o->fin2 = sqrt(a / b);
}

static inline double gig_sample(const gigc_t *g, const gigs_t *o, rng_t *s, int64_t *trials) {
    const double lam = g->lam, alpha = o->alpha, t = o->t, sv = o->sv;
    const double eta = o->eta, zeta = o->zeta, theta = o->theta, xi = o->xi;
    const double p = o->p, r = o->r, td = o->td, sd = o->sd, q = o->q, c1 = o->c1, c2 = o->c2;
    double rnd, ernd;
    int64_t nt = 0;
    for (;;) {
        const double U = rng_double(s);
        const double V = rng_double(s);
        const double W = rng_double(s);
        nt++;
        if (U < c1) rnd = -sd + q * V;
        else if (U < c2) rnd = td - r * log(V);
        else rnd = -sd + p * log(V);

        double gv;
        if (rnd >= -sd && rnd <= td) gv = 1.0;
        else if (rnd > td) gv = exp(-eta - zeta * (rnd - t));
        else gv = exp(-theta + xi * (rnd + sv));
        ernd = exp(rnd);
        if (W * gv <= exp(-alpha * (cosh(rnd) - 1.0) - lam * (ernd - rnd - 1.0))) break;
    }
    *trials += nt;
    rnd = ernd * o->fin1;
    if (g->swap) rnd = 1.0 / rnd;
    return rnd / o->fin2;
}

static inline double gig_draw_xrng(const gigc_t *g, double a, double b, xrng_t *s, int64_t *trials) {
    gigs_t o;
    gig_setup(g, a, b, &o);
    const double lam = g->lam, alpha = o.alpha, t = o.t, sv = o.sv;
    const double eta = o.eta, zeta = o.zeta, theta = o.theta, xi = o.xi;
    const double p = o.p, r = o.r, td = o.td, sd = o.sd, q = o.q, c1 = o.c1, c2 = o.c2;
    double rnd, ernd;
    int64_t nt = 0;
    for (;;) {
        const double U = xrng_double(s);
        const double V = xrng_double(s);
        const double W = xrng_double(s);
        nt++;
        if (U < c1) rnd = -sd + q * V;
        else if (U < c2) rnd = td - r * log(V);
        else rnd = -sd + p * log(V);

        double gv;
        if (rnd >= -sd && rnd <= td) gv = 1.0;
        else if (rnd > td) gv = exp(-eta - zeta * (rnd - t));
        else gv = exp(-theta + xi * (rnd + sv));
        ernd = exp(rnd);
        if (W * gv <= exp(-alpha * (cosh(rnd) - 1.0) - lam * (ernd - rnd - 1.0))) break;
    }
    *trials += nt;
    rnd = ernd * o.fin1;
    if (g->swap) rnd = 1.0 / rnd;
    return rnd / o.fin2;
}

static inline double gig_draw(const gigc_t *g, double a, double b, rng_t *s) {
    gigs_t o;
    int64_t nt = 0;
    gig_setup(g, a, b, &o);
    return gig_sample(g, &o, s, &nt);
}

void fp_gig_fill(rng_t *s, double p, const double *a, const double *b, int64_t n, double *out) {
    gigc_t g;
    gig_const(&g, p);
    for (int64_t i = 0; i < n; i++) out[i] = gig_draw(&g, a[i], b[i], s);
}

/* ------------------------------------------------------------------ LD blocks */

typedef struct {
    int64_t m;
    int64_t rank;
    double *D;            /* m x m, row-major float64 (owned by Python; NULL if released for low-rank Woodbury) */
    double *diag0;        /* its diagonal */
    float *Df;            /* m x m, row-major float32 (for full-rank scaled spotrf; NULL if Woodbury) */
    double *Bd;           /* m x rank, column-major float64 positive factor (owned by C; NULL if full-rank) */
    float *Bf;            /* m x rank, column-major float32 positive factor (owned by C; NULL if full-rank) */
    double *d_res;        /* m, float64 diagonal residual max(0, diag(D) - rowSums(B^2)) (owned by C; NULL if 0) */
    pthread_mutex_t mu;
} ldblk_t;

void *fp_ld_new_lr(int64_t m, double *D, void *B_take, void *dres_take, int64_t rank, int want_f32) {
    ldblk_t *b = (ldblk_t *)calloc(1, sizeof(ldblk_t));
    b->m = m;
    b->rank = rank;
    b->D = D;
    b->diag0 = (double *)malloc((size_t)(m > 0 ? m : 1) * sizeof(double));
    if (B_take != NULL && rank > 0 && rank < m) {
        b->Bd = (double *)B_take;
        b->d_res = (double *)dres_take;
        size_t mr = (size_t)m * (size_t)rank;
        b->Bf = (float *)malloc(mr * sizeof(float));
        for (size_t i = 0; i < mr; i++) b->Bf[i] = (float)b->Bd[i];
        if (D != NULL) {
            for (int64_t i = 0; i < m; i++) b->diag0[i] = D[i * m + i];
        } else {
            for (int64_t i = 0; i < m; i++) b->diag0[i] = b->d_res ? b->d_res[i] : 0.0;
            for (int64_t j = 0; j < rank; j++) {
                const double *bj = b->Bd + (size_t)j * (size_t)m;
                for (int64_t i = 0; i < m; i++) b->diag0[i] += bj[i] * bj[i];
            }
        }
    } else {
        if (B_take != NULL) free(B_take);
        if (dres_take != NULL) free(dres_take);
        if (D != NULL) {
            for (int64_t i = 0; i < m; i++) b->diag0[i] = D[i * m + i];
        }
        if (want_f32 && m > 0 && D != NULL) {
            size_t mm = (size_t)m * (size_t)m;
            b->Df = (float *)malloc(mm * sizeof(float));
            for (size_t i = 0; i < mm; i++) b->Df[i] = (float)D[i];
        }
    }
    pthread_mutex_init(&b->mu, NULL);
    return b;
}

void *fp_ld_new_ex(int64_t m, double *D, void *B_take, int64_t rank, int want_f32) {
    return fp_ld_new_lr(m, D, B_take, NULL, rank, want_f32);
}

void *fp_ld_new(int64_t m, double *D) {
    return fp_ld_new_lr(m, D, NULL, NULL, m, 1);
}

void fp_ld_free(void *h) {
    ldblk_t *b = (ldblk_t *)h;
    pthread_mutex_destroy(&b->mu);
    free(b->diag0);
    free(b->Df);
    free(b->Bd);
    free(b->Bf);
    free(b->d_res);
    free(b);
}

/* ------------------------------------------------------------------ chains */

typedef struct {
    int64_t p, n_blk;
    int64_t *bs;                  /* n_blk + 1 offsets */
    ldblk_t **ld;
    const double *beta_mrg;
    double a, b, n;
    int phi_updt;
    int64_t n_iter, n_burnin, thin;
    double n_div;
    int64_t n_store;
    rng_t rng;                    /* legacy MT19937 stream */
    xrng_t chain_rng;             /* fast chain-level RNG (sigma, phi) */
    xrng_t *blk_rng;              /* per-block deterministic RNG */
    xrng_t *chunk_rng;            /* per-chunk deterministic RNG */
    gigc_t gc;
    /* state */
    double *beta, *mu, *psi, *delta, *z, *gdelta, *quadk, *s1k, *s2k;
    double *chunk_sum_delta;
    int64_t *chunk_gig_trials;
    double sigma, phi, g_sigma, e_w, g_phi;
    int64_t itr, pp;
    /* outputs */
    double *beta_est, *psi_est, *beta_pst;
    double sigma_est, phi_est;
    /* scheduling */
    int64_t ntask, *tk0, *tk1;
    int64_t pending;
    int stage;                    /* 0: block tasks; 1: GIG/delta+psi chunks */
    gigs_t *gs;
    int64_t nchunk;
    int err;
    int64_t err_blk, err_info;
    int64_t n_gig, n_gig_trials;
    int verbose;
    int64_t id;
    int fast_la;                  /* 0: legacy exact; >0: fast Phase 0+1 (block size nb) */
    int rao_blackwell;            /* 1: accumulate conditional mean mu into beta_est */
    int legacy_rng;               /* 1: serial MT19937 + Devroye; 0: parallel xoshiro256++ + MSH IG */
} chain_t;

#define GIG_CHUNK 2048

static int cmp_cost(const void *x, const void *y) {
    const double *a = (const double *)x, *b = (const double *)y;
    return a[0] < b[0] ? 1 : a[0] > b[0] ? -1 : (a[1] > b[1]) - (a[1] < b[1]);
}

static uint64_t hash_mt_key(const uint32_t *key, int pos) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)(uint32_t)pos;
    for (int i = 0; i < MT_N; i++) {
        h ^= (uint64_t)key[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

void *fp_chain_new(int64_t p, int64_t n_blk, const int64_t *bs, void **ld, const double *beta_mrg,
                   double a, double b, double phi, int phi_updt, double n,
                   int64_t n_iter, int64_t n_burnin, int64_t thin, double n_div, int64_t n_store,
                   const uint32_t *key, int pos, int has_gauss, double gauss,
                   double *beta_est, double *psi_est, double *beta_pst) {
    chain_t *c = (chain_t *)calloc(1, sizeof(chain_t));
    c->p = p; c->n_blk = n_blk;
    c->bs = (int64_t *)malloc((size_t)(n_blk + 1) * sizeof(int64_t));
    memcpy(c->bs, bs, (size_t)(n_blk + 1) * sizeof(int64_t));
    c->ld = (ldblk_t **)malloc((size_t)(n_blk + 1) * sizeof(ldblk_t *));
    for (int64_t k = 0; k < n_blk; k++) c->ld[k] = (ldblk_t *)ld[k];
    c->beta_mrg = beta_mrg;
    c->a = a; c->b = b; c->n = n; c->phi = phi; c->phi_updt = phi_updt;
    c->n_iter = n_iter; c->n_burnin = n_burnin; c->thin = thin; c->n_div = n_div; c->n_store = n_store;
    memcpy(c->rng.key, key, sizeof(c->rng.key));
    c->rng.pos = pos; c->rng.has_gauss = has_gauss; c->rng.gauss = gauss;
    gig_const(&c->gc, a - 0.5);

    size_t pp = (size_t)(p > 0 ? p : 1);
    c->beta = (double *)calloc(pp, sizeof(double));
    c->mu = (double *)calloc(pp, sizeof(double));
    c->psi = (double *)malloc(pp * sizeof(double));
    c->delta = (double *)calloc(pp, sizeof(double));
    c->z = (double *)calloc(pp, sizeof(double));
    c->gdelta = (double *)calloc(pp, sizeof(double));
    c->quadk = (double *)calloc((size_t)(n_blk + 1), sizeof(double));
    c->s1k = (double *)calloc((size_t)(n_blk + 1), sizeof(double));
    c->s2k = (double *)calloc((size_t)(n_blk + 1), sizeof(double));
    c->gs = (gigs_t *)malloc(pp * sizeof(gigs_t));
    c->nchunk = (p + GIG_CHUNK - 1) / GIG_CHUNK;
    if (c->nchunk < 1) c->nchunk = 1;
    c->chunk_sum_delta = (double *)calloc((size_t)c->nchunk, sizeof(double));
    c->chunk_gig_trials = (int64_t *)calloc((size_t)c->nchunk, sizeof(int64_t));

    /* deterministic independent per-block and per-chunk xoshiro256++ streams */
    uint64_t seed0 = hash_mt_key(key, pos);
    xrng_seed(&c->chain_rng, splitmix64(&seed0));
    c->blk_rng = (xrng_t *)malloc((size_t)(n_blk + 1) * sizeof(xrng_t));
    for (int64_t k = 0; k < n_blk; k++) xrng_seed(&c->blk_rng[k], splitmix64(&seed0));
    c->chunk_rng = (xrng_t *)malloc((size_t)c->nchunk * sizeof(xrng_t));
    for (int64_t ci = 0; ci < c->nchunk; ci++) xrng_seed(&c->chunk_rng[ci], splitmix64(&seed0));

    for (int64_t j = 0; j < p; j++) c->psi[j] = 1.0;
    c->sigma = 1.0;
    c->beta_est = beta_est; c->psi_est = psi_est; c->beta_pst = beta_pst;
    c->itr = 1;
    c->legacy_rng = 1; /* default until fast_la/legacy_rng configured */

    /* LPT scheduling: group small consecutive blocks, order by actual computational cost */
    double *tc = (double *)malloc((size_t)(n_blk + 1) * 3 * sizeof(double));
    int64_t nt = 0, k0 = 0;
    double acc = 0.0;
    for (int64_t k = 0; k < n_blk; k++) {
        double m = (double)(bs[k + 1] - bs[k]);
        ldblk_t *L = c->ld[k];
        double cost;
        if (L && L->Bf != NULL) {
            double r = (double)L->rank;
            cost = 3.0 * m * r * r + r * r * r + 60.0 * m * r + 2000.0;
        } else {
            cost = m * m * m + 60.0 * m * m + 2000.0;
        }
        acc += cost;
        if (acc >= 4.0e6 || k == n_blk - 1) {
            tc[3 * nt] = acc; tc[3 * nt + 1] = (double)k0; tc[3 * nt + 2] = (double)(k + 1);
            nt++; k0 = k + 1; acc = 0.0;
        }
    }
    qsort(tc, (size_t)nt, 3 * sizeof(double), cmp_cost);
    c->ntask = nt;
    c->tk0 = (int64_t *)malloc((size_t)(nt + 1) * sizeof(int64_t));
    c->tk1 = (int64_t *)malloc((size_t)(nt + 1) * sizeof(int64_t));
    for (int64_t i = 0; i < nt; i++) { c->tk0[i] = (int64_t)tc[3 * i + 1]; c->tk1[i] = (int64_t)tc[3 * i + 2]; }
    free(tc);
    return c;
}

void fp_chain_free(void *h) {
    chain_t *c = (chain_t *)h;
    free(c->bs); free(c->ld); free(c->beta); free(c->mu); free(c->psi); free(c->delta);
    free(c->z); free(c->gdelta); free(c->quadk); free(c->s1k); free(c->s2k);
    free(c->chunk_sum_delta); free(c->chunk_gig_trials);
    free(c->blk_rng); free(c->chunk_rng);
    free(c->gs); free(c->tk0); free(c->tk1); free(c);
}

double *fp_chain_ptr(void *h, int what) {
    chain_t *c = (chain_t *)h;
    switch (what) {
        case 0: return c->beta;
        case 1: return c->psi;
        case 2: return c->delta;
        case 3: return c->z;
        case 4: return c->gdelta;
        case 5: return c->quadk;
    }
    return NULL;
}

void fp_chain_get(void *h, double *out) {
    chain_t *c = (chain_t *)h;
    out[0] = c->sigma_est; out[1] = c->phi_est; out[2] = c->sigma; out[3] = c->phi;
    out[4] = (double)c->err; out[5] = (double)c->err_blk; out[6] = (double)c->err_info;
    out[7] = (double)c->n_gig; out[8] = (double)c->n_gig_trials; out[9] = (double)c->itr;
    out[10] = (double)c->pp;
}

void fp_chain_rng(void *h, int set, uint32_t *key, int32_t *st) {
    chain_t *c = (chain_t *)h;
    if (set) { memcpy(c->rng.key, key, sizeof(c->rng.key)); c->rng.pos = st[0]; }
    else { memcpy(key, c->rng.key, sizeof(c->rng.key)); st[0] = c->rng.pos; st[1] = c->rng.has_gauss; }
}

void fp_chain_set(void *h, int what, double v) {
    chain_t *c = (chain_t *)h;
    if (what == 0) c->g_sigma = v;
    else if (what == 1) c->e_w = v;
    else if (what == 2) c->g_phi = v;
    else if (what == 3) c->verbose = (int)v;
    else if (what == 4) c->id = (int64_t)v;
    else if (what == 5) c->fast_la = (int)v;
    else if (what == 6) c->rao_blackwell = (int)v;
    else if (what == 7) c->legacy_rng = (int)v;
}

/* ------------------------------------------------------------------ one block */

typedef struct {
    double *F, *t, *y, *sp_d, *psi_eff, *u1, *u2, *vr;
    float *Ff, *Mf, *tf, *sp_f;
} work_t;

static void work_alloc(work_t *w, int64_t mmax) {
    size_t m = (size_t)(mmax > 0 ? mmax : 1);
    w->F = (double *)malloc(m * m * sizeof(double));
    w->t = (double *)malloc(2 * m * sizeof(double));
    w->y = (double *)malloc(m * sizeof(double));
    w->sp_d = (double *)malloc(m * sizeof(double));
    w->psi_eff = (double *)malloc(m * sizeof(double));
    w->u1 = (double *)malloc(m * sizeof(double));
    w->u2 = (double *)malloc(m * sizeof(double));
    w->vr = (double *)malloc(m * sizeof(double));
    w->Ff = (float *)malloc(m * m * sizeof(float));
    w->Mf = (float *)malloc(m * m * sizeof(float));
    w->tf = (float *)malloc(2 * m * sizeof(float));
    w->sp_f = (float *)malloc(m * sizeof(float));
}

static void work_free(work_t *w) {
    free(w->F); free(w->t); free(w->y); free(w->sp_d); free(w->psi_eff);
    free(w->u1); free(w->u2); free(w->vr);
    free(w->Ff); free(w->Mf); free(w->tf); free(w->sp_f);
}

/* Float64 lower Cholesky update (also fallback if float32 ever fails, and used with legacy_rng) */
static int do_block_fast_f64(chain_t *c, int64_t k, work_t *w, double sc, int want_rb, int use_blk_rng) {
    ldblk_t *L = c->ld[k];
    const int64_t m = L->m, off = c->bs[k];
    const double *D = L->D, *d0 = L->diag0;
    const double *psi = c->psi + off;
    const double *bm = c->beta_mrg + off;
    double *beta = c->beta + off;
    double *F = w->F, *t = w->t;

    if (D == NULL) { c->err = 1; c->err_blk = k; c->err_info = -1; return 1; }   /* low-rank only */
    for (int64_t j = 0; j < m; j++) {
        memcpy(F + j + j * m, D + j * m + j, (size_t)(m - j) * sizeof(double));
        F[j + j * m] = d0[j] + 1.0 / psi[j];
    }
    char Lo = 'L', T = 'T', N = 'N';
    int mi = (int)m, one = 1, info = chol_lower(F, mi, c->fast_la > 0 ? c->fast_la : 64);
    if (info != 0) { c->err = 1; c->err_blk = k; c->err_info = info; return 1; }
    memcpy(t, bm, (size_t)m * sizeof(double));
    L_trtrs(&Lo, &N, &N, &mi, &one, F, &mi, t, &mi, &info);
    if (info != 0) { c->err = 2; c->err_blk = k; c->err_info = info; return 1; }
    if (want_rb) {
        memcpy(t + m, t, (size_t)m * sizeof(double));
    }
    double q = 0.0;
    if (use_blk_rng) {
        xrng_t *xr = &c->blk_rng[k];
        for (int64_t i = 0; i < m; i++) {
            t[i] = t[i] + sc * xrng_gauss(xr);
            q += t[i] * t[i];
        }
    } else {
        const double *z = c->z + off;
        for (int64_t i = 0; i < m; i++) {
            t[i] = t[i] + sc * z[i];
            q += t[i] * t[i];
        }
    }
    int nrhs = want_rb ? 2 : 1;
    L_trtrs(&Lo, &T, &N, &mi, &nrhs, F, &mi, t, &mi, &info);
    if (info != 0) { c->err = 2; c->err_blk = k; c->err_info = info; return 1; }
    memcpy(beta, t, (size_t)m * sizeof(double));
    if (want_rb) memcpy(c->mu + off, t + m, (size_t)m * sizeof(double));
    c->quadk[k] = q;
    double s1 = 0.0, s2 = 0.0;
    for (int64_t i = 0; i < m; i++) {
        s1 += beta[i] * bm[i];
        s2 += beta[i] * beta[i] / psi[i];
    }
    c->s1k[k] = s1;
    c->s2k[k] = s2;
    return 0;
}

/*
 * Full-rank block: symmetric diagonal scaling S = Psi^{1/2} D Psi^{1/2} + I_m (eigenvalues >= 1,
 * well-conditioned in float32!) + blocked float32 Cholesky (spotrf/strsm/ssyrk).
 *   A = Psi^{-1/2} L_S L_S' Psi^{-1/2}
 *   t0 = L_S^{-1} (Psi^{1/2} beta_mrg),  t = t0 + sc * z
 *   beta = Psi^{1/2} L_S^{-T} t,  mu = Psi^{1/2} L_S^{-T} t0,  q = ||t||_2^2.
 */
static int do_block_scaled_f32(chain_t *c, int64_t k, work_t *w, double sc, int want_rb) {
    ldblk_t *L = c->ld[k];
    const int64_t m = L->m, off = c->bs[k];
    const float *Df = L->Df;
    const double *psi = c->psi + off;
    const double *bm = c->beta_mrg + off;
    double *beta = c->beta + off;
    double *sp_d = w->sp_d;
    float *sp_f = w->sp_f, *Ff = w->Ff, *tf = w->tf;

    for (int64_t i = 0; i < m; i++) {
        double s = sqrt(psi[i]);
        sp_d[i] = s;
        sp_f[i] = (float)s;
    }
    for (int64_t j = 0; j < m; j++) {
        const float sj = sp_f[j];
        const float *Dj = Df + j * m;
        float *Fj = Ff + j * m;
        Fj[j] = sj * sj * Dj[j] + 1.0f;
        for (int64_t i = j + 1; i < m; i++)
            Fj[i] = (sp_f[i] * sj) * Dj[i];
    }
    char Lo = 'L', T = 'T', N = 'N';
    int mi = (int)m, one = 1;
    int info = chol_lower_f32(Ff, mi, c->fast_la > 0 ? c->fast_la : 64);
    if (info != 0) {
        return do_block_fast_f64(c, k, w, sc, want_rb, 1);
    }
    for (int64_t i = 0; i < m; i++) tf[i] = (float)(sp_d[i] * bm[i]);
    L_strtrs(&Lo, &N, &N, &mi, &one, Ff, &mi, tf, &mi, &info);
    if (info != 0) {
        return do_block_fast_f64(c, k, w, sc, want_rb, 1);
    }
    if (want_rb) {
        memcpy(tf + m, tf, (size_t)m * sizeof(float));
    }
    xrng_t *xr = &c->blk_rng[k];
    double q = 0.0;
    for (int64_t i = 0; i < m; i++) {
        double ti = (double)tf[i] + sc * xrng_gauss(xr);
        tf[i] = (float)ti;
        q += ti * ti;
    }
    int nrhs = want_rb ? 2 : 1;
    L_strtrs(&Lo, &T, &N, &mi, &nrhs, Ff, &mi, tf, &mi, &info);
    if (info != 0) {
        return do_block_fast_f64(c, k, w, sc, want_rb, 1);
    }
    double s1 = 0.0, s2 = 0.0;
    for (int64_t i = 0; i < m; i++) {
        double bi = sp_d[i] * (double)tf[i];
        beta[i] = bi;
        s1 += bi * bm[i];
        /* (sp_d * tf)^2 / psi = tf^2, avoids 0/0 if psi is tiny */
        double v = (double)tf[i];
        s2 += v * v;
    }
    if (want_rb) {
        double *mu = c->mu + off;
        for (int64_t i = 0; i < m; i++) mu[i] = sp_d[i] * (double)tf[m + i];
    }
    c->quadk[k] = q;
    c->s1k[k] = s1;
    c->s2k[k] = s2;
    return 0;
}

/*
 * Low-rank + diagonal-residual exact Bhattacharya-Woodbury sampling:
 *   D_tilde = B B' + diag(d_res),  B: m x r (column-major), d_res >= 0 (NULL => 0).
 *   A = D_tilde + Psi^{-1} = Psi_eff^{-1} + B B',
 *   where psi_eff[i] = psi[i] / (1 + psi[i] * d_res[i]).
 *   M = I_r + W' W,  W = Psi_eff^{1/2} B  (float32 ssyrk + blocked spotrf; eigenvalues >= 1)
 *   mu  = Psi_eff (bm - B M^{-1} B' Psi_eff bm)
 *   eta = Psi_eff^{1/2} u1 - Psi_eff B M^{-1} (B' Psi_eff^{1/2} u1 + u2) ~ N(0, A^{-1})
 *   beta = mu + sc * eta
 *   q = ||B' beta||_2^2 + sum(beta^2 * d_res) + sum(beta^2 / psi),  s2 = sum(beta^2 / psi).
 * On non-RB iterations, mu and sc*eta are combined into a single r-dim solve.
 */
static int do_block_woodbury_f64(chain_t *c, int64_t k, work_t *w, double sc, int want_rb,
                                 const double *psi_eff, const double *sp_d,
                                 const double *u1, double *u2) {
    ldblk_t *L = c->ld[k];
    const int64_t m = L->m, r = L->rank, off = c->bs[k];
    const double *Bd = L->Bd, *dr = L->d_res;
    const double *psi = c->psi + off, *bm = c->beta_mrg + off;
    double *beta = c->beta + off;
    double *Md = w->F, *vr = w->vr, *ym = w->y;
    double *Wd = (double *)malloc((size_t)m * (size_t)r * sizeof(double));
    if (!Wd) { c->err = 1; c->err_blk = k; c->err_info = -1; return 1; }
    for (int64_t j = 0; j < r; j++) {
        const double *bj = Bd + j * m;
        double *wj = Wd + j * m;
        for (int64_t i = 0; i < m; i++) wj[i] = sp_d[i] * bj[i];
    }
    for (int64_t j = 0; j < r; j++) {
        memset(Md + j * r + j, 0, (size_t)(r - j) * sizeof(double));
        Md[j * r + j] = 1.0;
    }
    char Lo = 'L', Tr = 'T', No = 'N';
    int mi = (int)m, ri = (int)r, one = 1;
    double al = 1.0, be0 = 0.0, be1 = 1.0;
    L_syrk(&Lo, &Tr, &ri, &mi, &al, Wd, &mi, &al, Md, &ri);
    free(Wd);
    int info = chol_lower(Md, ri, c->fast_la > 0 ? c->fast_la : 64);
    if (info != 0) { c->err = 1; c->err_blk = k; c->err_info = info; return 1; }

    if (!want_rb) {
        double *g = w->t;
        for (int64_t i = 0; i < m; i++) g[i] = psi_eff[i] * bm[i] + sc * sp_d[i] * u1[i];
        for (int64_t j = 0; j < r; j++) vr[j] = sc * u2[j];
        L_dgemv_f(&Tr, &mi, &ri, &al, (double *)Bd, &mi, g, &one, &be1, vr, &one);
        L_trtrs(&Lo, &No, &No, &ri, &one, Md, &ri, vr, &ri, &info);
        if (info == 0) L_trtrs(&Lo, &Tr, &No, &ri, &one, Md, &ri, vr, &ri, &info);
        if (info != 0) { c->err = 2; c->err_blk = k; c->err_info = info; return 1; }
        L_dgemv_f(&No, &mi, &ri, &al, (double *)Bd, &mi, vr, &one, &be0, ym, &one);
        for (int64_t i = 0; i < m; i++) beta[i] = g[i] - psi_eff[i] * ym[i];
    } else {
        double *g_mu = w->t, *g_et = w->t + m;
        for (int64_t i = 0; i < m; i++) {
            g_mu[i] = psi_eff[i] * bm[i];
            g_et[i] = sp_d[i] * u1[i];
        }
        L_dgemv_f(&Tr, &mi, &ri, &al, (double *)Bd, &mi, g_mu, &one, &be0, vr, &one);
        L_dgemv_f(&Tr, &mi, &ri, &al, (double *)Bd, &mi, g_et, &one, &be1, u2, &one);
        L_trtrs(&Lo, &No, &No, &ri, &one, Md, &ri, vr, &ri, &info);
        if (info == 0) L_trtrs(&Lo, &Tr, &No, &ri, &one, Md, &ri, vr, &ri, &info);
        if (info == 0) L_trtrs(&Lo, &No, &No, &ri, &one, Md, &ri, u2, &ri, &info);
        if (info == 0) L_trtrs(&Lo, &Tr, &No, &ri, &one, Md, &ri, u2, &ri, &info);
        if (info != 0) { c->err = 2; c->err_blk = k; c->err_info = info; return 1; }
        L_dgemv_f(&No, &mi, &ri, &al, (double *)Bd, &mi, vr, &one, &be0, ym, &one);
        double *mu = c->mu + off;
        for (int64_t i = 0; i < m; i++) mu[i] = g_mu[i] - psi_eff[i] * ym[i];
        L_dgemv_f(&No, &mi, &ri, &al, (double *)Bd, &mi, u2, &one, &be0, ym, &one);
        for (int64_t i = 0; i < m; i++) beta[i] = mu[i] + sc * (g_et[i] - psi_eff[i] * ym[i]);
    }
    L_dgemv_f(&Tr, &mi, &ri, &al, (double *)Bd, &mi, beta, &one, &be0, vr, &one);
    double qb = 0.0, s1 = 0.0, s2 = 0.0, s_dr = 0.0;
    for (int64_t j = 0; j < r; j++) qb += vr[j] * vr[j];
    for (int64_t i = 0; i < m; i++) {
        s1 += beta[i] * bm[i];
        const double b2 = beta[i] * beta[i];
        s2 += b2 / psi[i];
        if (dr != NULL) s_dr += b2 * dr[i];
    }
    c->quadk[k] = qb + s2 + s_dr;
    c->s1k[k] = s1;
    c->s2k[k] = s2;
    return 0;
}

static int do_block_woodbury(chain_t *c, int64_t k, work_t *w, double sc, int want_rb) {
    ldblk_t *L = c->ld[k];
    const int64_t m = L->m, r = L->rank, off = c->bs[k];
    const float *Bf = L->Bf;
    const double *Bd = L->Bd, *dr = L->d_res;
    const double *psi = c->psi + off;
    const double *bm = c->beta_mrg + off;
    double *beta = c->beta + off;
    double *psi_eff = w->psi_eff, *sp_d = w->sp_d, *u1 = w->u1, *u2 = w->u2, *vr = w->vr, *ym = w->y;
    float *sp_f = w->sp_f, *Wf = w->Ff, *Mf = w->Mf, *rf = w->tf;

    if (dr != NULL) {
        for (int64_t i = 0; i < m; i++) {
            const double pe = psi[i] / (1.0 + psi[i] * dr[i]);
            psi_eff[i] = pe;
            const double s = sqrt(pe);
            sp_d[i] = s;
            sp_f[i] = (float)s;
        }
    } else {
        for (int64_t i = 0; i < m; i++) {
            psi_eff[i] = psi[i];
            const double s = sqrt(psi[i]);
            sp_d[i] = s;
            sp_f[i] = (float)s;
        }
    }
    /* W = Psi_eff^{1/2} B (column-major m x r, contiguous per column) */
    for (int64_t j = 0; j < r; j++) {
        const float *bj = Bf + j * m;
        float *wj = Wf + j * m;
        for (int64_t i = 0; i < m; i++) wj[i] = sp_f[i] * bj[i];
    }
    /* M = I_r + W' W (lower triangle, column-major r x r) */
    for (int64_t j = 0; j < r; j++) {
        memset(Mf + j * r + j, 0, (size_t)(r - j) * sizeof(float));
        Mf[j * r + j] = 1.0f;
    }
    char Lo = 'L', Tr = 'T', No = 'N';
    int mi = (int)m, ri = (int)r, one = 1;
    float one_f = 1.0f;
    L_ssyrk(&Lo, &Tr, &ri, &mi, &one_f, Wf, &mi, &one_f, Mf, &ri);

    xrng_t *xr = &c->blk_rng[k];
    for (int64_t i = 0; i < m; i++) u1[i] = xrng_gauss(xr);
    for (int64_t j = 0; j < r; j++) u2[j] = xrng_gauss(xr);

    int info = chol_lower_f32(Mf, ri, c->fast_la > 0 ? c->fast_la : 64);
    if (info != 0) {
        return do_block_woodbury_f64(c, k, w, sc, want_rb, psi_eff, sp_d, u1, u2);
    }

    double al = 1.0, be0 = 0.0, be1 = 1.0;
    if (!want_rb) {
        /* Combined single solve: g = Psi_eff * bm + sc * Psi_eff^{1/2} * u1 */
        double *g = w->t;
        for (int64_t i = 0; i < m; i++) g[i] = psi_eff[i] * bm[i] + sc * sp_d[i] * u1[i];
        /* vr = B' g + sc * u2 */
        for (int64_t j = 0; j < r; j++) vr[j] = sc * u2[j];
        L_dgemv_f(&Tr, &mi, &ri, &al, (double *)Bd, &mi, g, &one, &be1, vr, &one);
        for (int64_t j = 0; j < r; j++) rf[j] = (float)vr[j];
        L_strtrs(&Lo, &No, &No, &ri, &one, Mf, &ri, rf, &ri, &info);
        if (info == 0) L_strtrs(&Lo, &Tr, &No, &ri, &one, Mf, &ri, rf, &ri, &info);
        if (info != 0) return do_block_woodbury_f64(c, k, w, sc, want_rb, psi_eff, sp_d, u1, u2);
        for (int64_t j = 0; j < r; j++) vr[j] = (double)rf[j];
        /* ym = B * vr */
        L_dgemv_f(&No, &mi, &ri, &al, (double *)Bd, &mi, vr, &one, &be0, ym, &one);
        for (int64_t i = 0; i < m; i++) beta[i] = g[i] - psi_eff[i] * ym[i];
    } else {
        /* Separate solves for conditional mean mu and draw beta = mu + sc * eta (nrhs=2) */
        double *g_mu = w->t;
        double *g_et = w->t + m;
        for (int64_t i = 0; i < m; i++) {
            g_mu[i] = psi_eff[i] * bm[i];
            g_et[i] = sp_d[i] * u1[i];
        }
        /* col 0: B' (Psi_eff bm), col 1: B' (Psi_eff^{1/2} u1) + u2 */
        L_dgemv_f(&Tr, &mi, &ri, &al, (double *)Bd, &mi, g_mu, &one, &be0, vr, &one);
        for (int64_t j = 0; j < r; j++) rf[j] = (float)vr[j];
        /* accumulate into vr, not u2 itself: the float64 fallback below needs u2 unchanged */
        memcpy(vr, u2, (size_t)r * sizeof(double));
        L_dgemv_f(&Tr, &mi, &ri, &al, (double *)Bd, &mi, g_et, &one, &be1, vr, &one);
        for (int64_t j = 0; j < r; j++) rf[r + j] = (float)vr[j];
        int two = 2;
        L_strtrs(&Lo, &No, &No, &ri, &two, Mf, &ri, rf, &ri, &info);
        if (info == 0) L_strtrs(&Lo, &Tr, &No, &ri, &two, Mf, &ri, rf, &ri, &info);
        if (info != 0) return do_block_woodbury_f64(c, k, w, sc, want_rb, psi_eff, sp_d, u1, u2);
        /* mu = Psi_eff (bm - B u_mu) */
        for (int64_t j = 0; j < r; j++) vr[j] = (double)rf[j];
        L_dgemv_f(&No, &mi, &ri, &al, (double *)Bd, &mi, vr, &one, &be0, ym, &one);
        double *mu = c->mu + off;
        for (int64_t i = 0; i < m; i++) mu[i] = g_mu[i] - psi_eff[i] * ym[i];
        /* eta = Psi_eff^{1/2} u1 - Psi_eff (B u_eta); beta = mu + sc * eta */
        for (int64_t j = 0; j < r; j++) vr[j] = (double)rf[r + j];
        L_dgemv_f(&No, &mi, &ri, &al, (double *)Bd, &mi, vr, &one, &be0, ym, &one);
        for (int64_t i = 0; i < m; i++) beta[i] = mu[i] + sc * (g_et[i] - psi_eff[i] * ym[i]);
    }

    /* Exact quadratic form q = ||B' beta||_2^2 + sum(beta^2 * d_res) + sum(beta^2 / psi) */
    L_dgemv_f(&Tr, &mi, &ri, &al, (double *)Bd, &mi, beta, &one, &be0, vr, &one);
    double qb = 0.0;
    for (int64_t j = 0; j < r; j++) qb += vr[j] * vr[j];
    double s1 = 0.0, s2 = 0.0, s_dr = 0.0;
    for (int64_t i = 0; i < m; i++) {
        s1 += beta[i] * bm[i];
        const double b2 = beta[i] * beta[i];
        s2 += b2 / psi[i];
        if (dr != NULL) s_dr += b2 * dr[i];
    }
    c->quadk[k] = qb + s2 + s_dr;
    c->s1k[k] = s1;
    c->s2k[k] = s2;
    return 0;
}

static int do_block(chain_t *c, int64_t k, work_t *w, double sc) {
    if (c->fast_la) {
        const int want_rb = c->rao_blackwell && (c->itr > c->n_burnin && c->itr % c->thin == 0);
        if (!c->legacy_rng) {
            ldblk_t *L = c->ld[k];
            if (L->Bf != NULL && L_ssyrk && L_spotrf && L_strtrs && L_dgemv_f)
                return do_block_woodbury(c, k, w, sc, want_rb);
            if (L->Df != NULL && L_spotrf && L_strtrs)
                return do_block_scaled_f32(c, k, w, sc, want_rb);
            return do_block_fast_f64(c, k, w, sc, want_rb, 1);
        }
        return do_block_fast_f64(c, k, w, sc, want_rb, 0);
    }

    /* Legacy exact path (--linalg=exact): identical to PRScs.py */
    ldblk_t *L = c->ld[k];
    const int64_t m = L->m, off = c->bs[k];
    const double *D = L->D, *d0 = L->diag0;
    const double *psi = c->psi + off;
    double *beta = c->beta + off;
    const double *bm = c->beta_mrg + off, *z = c->z + off;

    double *F = w->F;
    enum { TB = 32 };
    for (int64_t j0 = 0; j0 < m; j0 += TB) {
        const int64_t j1 = j0 + TB < m ? j0 + TB : m;
        for (int64_t i0 = 0; i0 < j1; i0 += TB) {
            const int64_t i1 = i0 + TB < j1 ? i0 + TB : j1;
            for (int64_t i = i0; i < i1; i++) {
                const double *Di = D + i * m;
                for (int64_t j = (i + 1 > j0 ? i + 1 : j0); j < j1; j++) F[i + j * m] = Di[j];
            }
        }
    }
    for (int64_t j = 0; j < m; j++) F[j + j * m] = d0[j] + 1.0 / psi[j];

    char U = 'U', T = 'T', N = 'N';
    int mi = (int)m, one = 1, info = 0;
    L_potrf(&U, &mi, F, &mi, &info);
    if (info != 0) { c->err = 1; c->err_blk = k; c->err_info = info; return 1; }

    /* Rao-Blackwellization: the conditional mean mu = F^{-1} F^{-T} beta_mrg is solved with the
     * draw as a second right-hand side (it was left unset here, so RB returned zeros) */
    const int want_rb = c->rao_blackwell && (c->itr > c->n_burnin && c->itr % c->thin == 0);
    double *t = w->t;
    memcpy(t, bm, (size_t)m * sizeof(double));
    L_trtrs(&U, &T, &N, &mi, &one, F, &mi, t, &mi, &info);
    if (info != 0) { c->err = 2; c->err_blk = k; c->err_info = info; return 1; }
    if (want_rb) memcpy(t + m, t, (size_t)m * sizeof(double));
    for (int64_t i = 0; i < m; i++) t[i] = t[i] + sc * z[i];
    int nrhs = want_rb ? 2 : 1;
    L_trtrs(&U, &N, &N, &mi, &nrhs, F, &mi, t, &mi, &info);
    if (info != 0) { c->err = 2; c->err_blk = k; c->err_info = info; return 1; }
    memcpy(beta, t, (size_t)m * sizeof(double));
    if (want_rb) memcpy(c->mu + off, t + m, (size_t)m * sizeof(double));

    if (m == 1) {
        c->quadk[k] = (beta[0] * (d0[0] + 1.0 / psi[0])) * beta[0];
        return 0;
    }
    pthread_mutex_lock(&L->mu);
    double *Dw = L->D;
    for (int64_t j = 0; j < m; j++) Dw[j * m + j] = d0[j] + 1.0 / psi[j];
    la_gemv(m, Dw, beta, w->y);
    for (int64_t j = 0; j < m; j++) Dw[j * m + j] = d0[j];
    pthread_mutex_unlock(&L->mu);
    c->quadk[k] = la_dot(m, w->y, beta);
    return 0;
}

double fp_test_quad(int64_t m, const double *A, const double *x, double *y) {
    la_gemv(m, A, x, y);
    return la_dot(m, y, x);
}

/* ------------------------------------------------------------------ serial / chunk phases */

static void draw_normals(chain_t *c) {
    for (int64_t j = 0; j < c->p; j++) c->z[j] = rng_gauss(&c->rng);
}

/* Parallel chunk update of delta and psi in fast mode (no serial RNG bottleneck!) */
static void fast_delta_psi_chunk(chain_t *c, int64_t ci) {
    const int64_t j0 = ci * GIG_CHUNK;
    const int64_t j1 = j0 + GIG_CHUNK < c->p ? j0 + GIG_CHUNK : c->p;
    const double phi = c->phi, sh = c->a + c->b, n_over_sig = c->n / c->sigma;
    const int use_ig = (c->a == 1.0);
    const double *beta = c->beta;
    double *psi = c->psi, *delta = c->delta;
    xrng_t *xr = &c->chunk_rng[ci];
    const gigc_t *gc = &c->gc;
    double sd = 0.0;
    int64_t nt = 0;
    if (use_ig) {
        for (int64_t j = j0; j < j1; j++) {
            const double dj = xrng_std_gamma(xr, sh) / (psi[j] + phi);
            delta[j] = dj;
            sd += dj;
            const double v = gig_p05_draw(2.0 * dj, n_over_sig * (beta[j] * beta[j]), xr);
            psi[j] = v > 1.0 ? 1.0 : v;
        }
        nt = j1 - j0;
    } else {
        for (int64_t j = j0; j < j1; j++) {
            const double dj = xrng_std_gamma(xr, sh) / (psi[j] + phi);
            delta[j] = dj;
            sd += dj;
            const double v = gig_draw_xrng(gc, 2.0 * dj, n_over_sig * (beta[j] * beta[j]), xr, &nt);
            psi[j] = v > 1.0 ? 1.0 : v;
        }
    }
    c->chunk_sum_delta[ci] = sd;
    c->chunk_gig_trials[ci] = nt;
}

static void phase_a1(chain_t *c) {
    const int64_t p = c->p;
    const double n = c->n;
    const double *beta = c->beta, *bm = c->beta_mrg;
    double *psi = c->psi, *delta = c->delta;

    double quad = 0.0, s1 = 0.0, s2 = 0.0;
    for (int64_t k = 0; k < c->n_blk; k++) quad += c->quadk[k];
    for (int64_t j = 0; j < p; j++) s1 += beta[j] * bm[j];
    for (int64_t j = 0; j < p; j++) s2 += beta[j] * beta[j] / psi[j];
    const double e1 = n / 2.0 * (1.0 - 2.0 * s1 + quad);
    const double e2 = n / 2.0 * s2;
    const double err = e2 > e1 ? e2 : e1;
    c->sigma = 1.0 / ((1.0 / err) * c->g_sigma);

    const double phi = c->phi;
    for (int64_t j = 0; j < p; j++) delta[j] = (1.0 / (psi[j] + phi)) * c->gdelta[j];
}

static void gig_setup_range(chain_t *c, int64_t j0, int64_t j1) {
    const double n = c->n, sigma = c->sigma;
    const double *beta = c->beta, *delta = c->delta;
    const gigc_t *g = &c->gc;
    for (int64_t j = j0; j < j1; j++)
        gig_setup(g, 2.0 * delta[j], n * (beta[j] * beta[j]) / sigma, &c->gs[j]);
}

static void phase_a2(chain_t *c) {
    const int64_t p = c->p;
    const gigc_t *g = &c->gc;
    rng_t *s = &c->rng;
    double *psi = c->psi;
    int64_t nt = 0;
    for (int64_t j = 0; j < p; j++) {
        const double v = gig_sample(g, &c->gs[j], s, &nt);
        psi[j] = v > 1 ? 1.0 : v;
    }
    c->n_gig += p;
    c->n_gig_trials += nt;
}

static void phase_a(chain_t *c) {
    phase_a1(c);
    gig_setup_range(c, 0, c->p);
    phase_a2(c);
}

static void phase_b_accum(chain_t *c) {
    const int64_t p = c->p;
    if (c->itr > c->n_burnin && c->itr % c->thin == 0) {
        const double nd = c->n_div;
        const double *src = c->rao_blackwell ? c->mu : c->beta;
        for (int64_t j = 0; j < p; j++) c->beta_est[j] = c->beta_est[j] + src[j] / nd;
        for (int64_t j = 0; j < p; j++) c->psi_est[j] = c->psi_est[j] + c->psi[j] / nd;
        c->sigma_est = c->sigma_est + c->sigma / nd;
        c->phi_est = c->phi_est + c->phi / nd;
        if (c->beta_pst) {
            if (c->pp >= c->n_store) { if (!c->err) c->err = 3; }
            else for (int64_t j = 0; j < p; j++) c->beta_pst[j * c->n_store + c->pp] = c->beta[j];
        }
        c->pp++;
    }
}

static void phase_b(chain_t *c) {
    const int64_t p = c->p;
    if (c->phi_updt) {
        const double w = (1.0 / (c->phi + 1.0)) * c->e_w;
        double sd = 0.0;
        for (int64_t j = 0; j < p; j++) sd += c->delta[j];
        c->phi = (1.0 / (sd + w)) * c->g_phi;
    }
    phase_b_accum(c);
}

/* ------------------------------------------------------------------ thread pool */

typedef struct { int32_t chain; int32_t task; } item_t;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    item_t *q;
    int64_t qh, qt, qcap;
    int32_t *sq;
    int64_t sh, st, scap;
    int64_t active;
    chain_t **chains;
    int64_t mmax;
    int par;
} pool_t;

static void push_tasks(pool_t *P, int32_t ci) {
    chain_t *c = P->chains[ci];
    if (c->stage == 0) {
        c->pending = c->ntask;
        for (int64_t i = 0; i < c->ntask; i++) {
            item_t it = { ci, (int32_t)i };
            P->q[(P->qt++) % P->qcap] = it;
        }
    } else {
        c->pending = c->nchunk;
        for (int64_t i = 0; i < c->nchunk; i++) {
            item_t it = { ci, (int32_t)(-(i + 1)) };
            P->q[(P->qt++) % P->qcap] = it;
        }
    }
}

static void run_task(chain_t *c, int64_t ti, work_t *w) {
    const double sc = sqrt(c->sigma / c->n);
    for (int64_t k = c->tk0[ti]; k < c->tk1[ti]; k++) {
        if (c->err) break;
        do_block(c, k, w, sc);
    }
}

static int chain_serial(chain_t *c, int first, int par) {
    const int64_t p = c->p;
    const int fast_rng = (c->fast_la > 0 && !c->legacy_rng);

    if (first) {
        if (c->n_iter < 1) return 1;
        if (!fast_rng) draw_normals(c);
        c->stage = 0;
        return 0;
    }

    if (fast_rng) {
        if (c->stage == 0) {
            if (!c->err) {
                double quad = 0.0, s1 = 0.0, s2 = 0.0;
                for (int64_t k = 0; k < c->n_blk; k++) {
                    quad += c->quadk[k];
                    s1 += c->s1k[k];
                    s2 += c->s2k[k];
                }
                const double e1 = c->n / 2.0 * (1.0 - 2.0 * s1 + quad);
                const double e2 = c->n / 2.0 * s2;
                const double err = e2 > e1 ? e2 : e1;
                const double gs = xrng_std_gamma(&c->chain_rng, (c->n + (double)p) / 2.0);
                c->sigma = err / gs;
                if (par && c->nchunk > 1) {
                    c->stage = 1;
                    return 0;
                }
                for (int64_t ci = 0; ci < c->nchunk; ci++) fast_delta_psi_chunk(c, ci);
            }
        }
        c->stage = 0;
        if (!c->err) {
            double sd = 0.0;
            int64_t nt = 0;
            for (int64_t ci = 0; ci < c->nchunk; ci++) {
                sd += c->chunk_sum_delta[ci];
                nt += c->chunk_gig_trials[ci];
            }
            c->n_gig += p;
            c->n_gig_trials += nt;
            if (c->phi_updt) {
                const double ew = xrng_std_gamma(&c->chain_rng, 1.0);
                const double gp = xrng_std_gamma(&c->chain_rng, (double)p * c->b + 0.5);
                const double w = ew / (c->phi + 1.0);
                c->phi = gp / (sd + w);
            }
            phase_b_accum(c);
        }
        if (c->verbose && c->itr % 100 == 0) {
            if (c->verbose == 1) printf("--- iter-%lld ---\n", (long long)c->itr);
            else printf("--- [%lld] iter-%lld ---\n", (long long)c->id, (long long)c->itr);
            fflush(stdout);
        }
        if (c->err || c->itr >= c->n_iter) return 1;
        c->itr++;
        return 0;
    }

    /* Legacy exact serial transition */
    if (c->stage == 0) {
        if (!c->err) {
            c->g_sigma = rng_std_gamma(&c->rng, (c->n + (double)p) / 2.0);
            const double sh = c->a + c->b;
            for (int64_t j = 0; j < p; j++) c->gdelta[j] = rng_std_gamma(&c->rng, sh);
            phase_a1(c);
            if (par && c->nchunk > 1) { c->stage = 1; return 0; }
            gig_setup_range(c, 0, p);
        }
    }
    c->stage = 0;
    if (!c->err) {
        phase_a2(c);
        if (c->phi_updt) {
            c->e_w = rng_std_gamma(&c->rng, 1.0);
            c->g_phi = rng_std_gamma(&c->rng, (double)p * c->b + 0.5);
        }
        phase_b(c);
    }
    if (c->verbose && c->itr % 100 == 0) {
        if (c->verbose == 1) printf("--- iter-%lld ---\n", (long long)c->itr);
        else printf("--- [%lld] iter-%lld ---\n", (long long)c->id, (long long)c->itr);
        fflush(stdout);
    }
    if (c->err || c->itr >= c->n_iter) return 1;
    c->itr++;
    draw_normals(c);
    return 0;
}

static void *worker(void *arg) {
    pool_t *P = (pool_t *)arg;
    work_t w;
    work_alloc(&w, P->mmax);
    pthread_mutex_lock(&P->mu);
    for (;;) {
        if (P->active == 0) break;
        if (P->sh != P->st) {
            const int32_t ci = P->sq[(P->sh++) % P->scap];
            pthread_mutex_unlock(&P->mu);
            chain_t *c = P->chains[ci];
            int done = chain_serial(c, 0, P->par);
            while (!done && c->stage == 0 && c->ntask == 0) done = chain_serial(c, 0, P->par);
            pthread_mutex_lock(&P->mu);
            if (done) { P->active--; }
            else push_tasks(P, ci);
            pthread_cond_broadcast(&P->cv);
            continue;
        }
        if (P->qh != P->qt) {
            const item_t it = P->q[(P->qh++) % P->qcap];
            pthread_mutex_unlock(&P->mu);
            chain_t *c = P->chains[it.chain];
            if (it.task >= 0) {
                run_task(c, it.task, &w);
            } else {
                const int64_t ci = (int64_t)(-(it.task + 1));
                if (c->fast_la > 0 && !c->legacy_rng) {
                    fast_delta_psi_chunk(c, ci);
                } else {
                    const int64_t j0 = ci * GIG_CHUNK;
                    gig_setup_range(c, j0, j0 + GIG_CHUNK < c->p ? j0 + GIG_CHUNK : c->p);
                }
            }
            const int64_t left = __atomic_sub_fetch(&c->pending, 1, __ATOMIC_SEQ_CST);
            pthread_mutex_lock(&P->mu);
            if (left == 0) {
                P->sq[(P->st++) % P->scap] = it.chain;
                pthread_cond_signal(&P->cv);
            }
            continue;
        }
        pthread_cond_wait(&P->cv, &P->mu);
    }
    pthread_cond_broadcast(&P->cv);
    pthread_mutex_unlock(&P->mu);
    work_free(&w);
    return NULL;
}

int fp_run(void **handles, int64_t nchains, int nthreads) {
    pool_t P;
    memset(&P, 0, sizeof(P));
    pthread_mutex_init(&P.mu, NULL);
    pthread_cond_init(&P.cv, NULL);
    P.chains = (chain_t **)handles;
    int64_t tot = 0;
    for (int64_t i = 0; i < nchains; i++) {
        chain_t *c = P.chains[i];
        tot += c->ntask > c->nchunk ? c->ntask : c->nchunk;
        for (int64_t k = 0; k < c->n_blk; k++) if (c->ld[k]->m > P.mmax) P.mmax = c->ld[k]->m;
    }
    P.qcap = tot + 1;
    P.q = (item_t *)malloc((size_t)P.qcap * sizeof(item_t));
    P.scap = nchains + 1;
    P.sq = (int32_t *)malloc((size_t)P.scap * sizeof(int32_t));
    if (nthreads < 1) nthreads = 1;
    P.par = nthreads > 1 && !getenv("FASTPRSCS_SERIAL_GIG");
    for (int64_t i = 0; i < nchains; i++) {
        chain_t *c = P.chains[i];
        int done = chain_serial(c, 1, P.par);
        while (!done && c->stage == 0 && c->ntask == 0) done = chain_serial(c, 0, P.par);
        if (!done) { push_tasks(&P, (int32_t)i); P.active++; }
    }
    if (P.active > 0) {
        pthread_t *th = (pthread_t *)malloc((size_t)nthreads * sizeof(pthread_t));
        int started = 0;
        for (int i = 1; i < nthreads; i++)
            if (pthread_create(&th[started], NULL, worker, &P) == 0) started++;
        worker(&P);
        for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
        free(th);
    }
    int nerr = 0;
    for (int64_t i = 0; i < nchains; i++) nerr += P.chains[i]->err != 0;
    free(P.q); free(P.sq);
    pthread_mutex_destroy(&P.mu);
    pthread_cond_destroy(&P.cv);
    return nerr;
}

/* ------------------------------------------------------------------ LD-block projection (SVD & dsyevd) */

typedef void (*gesdd_fn)(char *, int *, int *, double *, int *, double *, double *, int *, double *, int *,
                         double *, int *, int *, int *);
typedef void (*gemm_c64_fn)(int, int, int, int64_t, int64_t, int64_t, double, const double *, int64_t,
                            const double *, int64_t, double, double *, int64_t);
typedef void (*gemm_c32_fn)(int, int, int, int, int, int, double, const double *, int, const double *, int,
                            double, double *, int);
static gesdd_fn L_gesdd;
static void *L_gemm;
static int L_gemm_mode;

void fp_set_psd(void *gesdd, void *gemm, int mode) {
    L_gesdd = (gesdd_fn)gesdd;
    L_gemm = gemm;
    L_gemm_mode = mode;
}

typedef struct {
    int64_t nb, next;
    double **ld;
    const int64_t *m, *lwork;
    int32_t *status;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    double used, budget;
} psd_t;

static double psd_need(int64_t m, int64_t lwork) {
    return 8.0 * (3.0 * (double)m * (double)m + (double)lwork + 9.0 * (double)m);
}

static void psd_one(double *ld, int64_t m, int64_t lwork, int32_t *status) {
    const size_t mm = (size_t)m * (size_t)m;
    for (size_t i = 0; i < mm; i++)
        if (!isfinite(ld[i])) { *status = -1; return; }
    double *a = (double *)malloc(mm * sizeof(double));
    double *u = (double *)malloc(mm * sizeof(double));
    double *vt = (double *)malloc(mm * sizeof(double));
    double *sv = (double *)malloc((size_t)m * sizeof(double));
    double *work = (double *)malloc((size_t)(lwork > 1 ? lwork : 1) * sizeof(double));
    int *iwork = (int *)malloc((size_t)(8 * m) * sizeof(int));
    for (int64_t i = 0; i < m; i++)
        for (int64_t j = 0; j < m; j++) a[i + j * m] = ld[i * m + j];
    char jobz = 'A';
    int mi = (int)m, lw = (int)lwork, info = 0;
    L_gesdd(&jobz, &mi, &mi, a, &mi, sv, u, &mi, vt, &mi, work, &lw, iwork, &info);
    if (info != 0) {
        *status = info > 0 ? info : -2;
    } else {
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < m; j++) a[i * m + j] = sv[i] * vt[i + j * m];
        if (L_gemm_mode == 1)
            ((gemm_c64_fn)L_gemm)(101, 111, 111, m, m, m, 1.0, vt, m, a, m, 0.0, u, m);
        else
            ((gemm_c32_fn)L_gemm)(101, 111, 111, (int)m, (int)m, (int)m, 1.0, vt, (int)m, a, (int)m, 0.0, u, (int)m);
        for (size_t i = 0; i < mm; i++) ld[i] = (ld[i] + u[i]) / 2;
        *status = 0;
    }
    free(a); free(u); free(vt); free(sv); free(work); free(iwork);
}

static void *psd_worker(void *arg) {
    psd_t *P = (psd_t *)arg;
    for (;;) {
        pthread_mutex_lock(&P->mu);
        if (P->next >= P->nb) { pthread_mutex_unlock(&P->mu); break; }
        const int64_t k = P->next;
        const double need = psd_need(P->m[k], P->lwork[k]);
        if (P->used > 0 && P->used + need > P->budget) {
            pthread_cond_wait(&P->cv, &P->mu);
            pthread_mutex_unlock(&P->mu);
            continue;
        }
        P->next++;
        P->used += need;
        pthread_mutex_unlock(&P->mu);
        psd_one(P->ld[k], P->m[k], P->lwork[k], &P->status[k]);
        pthread_mutex_lock(&P->mu);
        P->used -= need;
        pthread_cond_broadcast(&P->cv);
        pthread_mutex_unlock(&P->mu);
    }
    return NULL;
}

void fp_psd_blocks(int64_t nb, double **ld, const int64_t *m, const int64_t *lwork, int32_t *status,
                   int nthreads, double budget) {
    psd_t P;
    P.nb = nb; P.next = 0; P.ld = ld; P.m = m; P.lwork = lwork; P.status = status;
    P.used = 0.0; P.budget = budget;
    pthread_mutex_init(&P.mu, NULL);
    pthread_cond_init(&P.cv, NULL);
    if (nthreads < 1) nthreads = 1;
    if (nthreads > nb) nthreads = (int)(nb > 0 ? nb : 1);
    pthread_t *th = (pthread_t *)malloc((size_t)nthreads * sizeof(pthread_t));
    int started = 0;
    for (int i = 1; i < nthreads; i++)
        if (pthread_create(&th[started], NULL, psd_worker, &P) == 0) started++;
    psd_worker(&P);
    for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
    free(th);
    pthread_mutex_destroy(&P.mu);
    pthread_cond_destroy(&P.cv);
}

/*
 * Fast symmetric PSD projection + optional low-rank + exact-diagonal residual via LAPACK dsyevd:
 *   For symmetric R = Q Lambda Q', PSD projection is D = Q_+ Lambda_+ Q_+'.
 *   When var_keep < 1.0 (e.g. 0.995):
 *     Retain the smallest top-r eigenpairs explaining >= var_keep of sum(Lambda_+):
 *       B_r = Q_r Lambda_r^{1/2},   d_res[i] = max(0, diag(D)[i] - sum_t B_r[i, t]^2),
 *       D_tilde = B_r B_r' + diag(d_res)  (exact diagonal & trace preserved!).
 *   When reconstruct_D == 0 and Woodbury is used, skips dsyrk reconstruction of dense m x m D.
 */
typedef struct {
    int64_t nb, next;
    double **ld;
    const int64_t *m;
    void **B_out;
    void **dres_out;
    int64_t *rank_out;
    int32_t *status;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    double used, budget;
    double var_keep;
    int reconstruct_D;
} psde_t;

static double psde_need(int64_t m) {
    return 8.0 * (3.0 * (double)m * (double)m + 6.0 * (double)m);
}

static void psde_one(double *ld, int64_t m, void **B_out, void **dres_out, int64_t *rank_out,
                     int32_t *status, double var_keep, int reconstruct_D) {
    const size_t mm = (size_t)m * (size_t)m;
    for (size_t i = 0; i < mm; i++)
        if (!isfinite(ld[i])) { *status = -1; return; }
    if (dres_out) *dres_out = NULL;
    if (m == 1) {
        if (ld[0] < 0.0) ld[0] = 0.0;
        *rank_out = ld[0] > 0.0 ? 1 : 0;
        if (B_out) *B_out = NULL;
        *status = 0;
        return;
    }
    double *a = (double *)malloc(mm * sizeof(double));
    double *w = (double *)malloc((size_t)m * sizeof(double));
    for (int64_t j = 0; j < m; j++) {
        for (int64_t i = 0; i <= j; i++)
            a[i + j * m] = 0.5 * (ld[i * m + j] + ld[j * m + i]);
    }
    char jobz = 'V', uplo = 'U';
    int mi = (int)m, lwork = -1, liwork = -1, info = 0;
    double wkopt = 0.0;
    int iwkopt = 0;
    L_syevd(&jobz, &uplo, &mi, a, &mi, w, &wkopt, &lwork, &iwkopt, &liwork, &info);
    if (info != 0) {
        free(a); free(w);
        *status = info > 0 ? info : -2;
        return;
    }
    lwork = (int)wkopt + 1;
    liwork = iwkopt + 1;
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    int *iwork = (int *)malloc((size_t)liwork * sizeof(int));
    L_syevd(&jobz, &uplo, &mi, a, &mi, w, work, &lwork, iwork, &liwork, &info);
    free(work); free(iwork);
    if (info != 0) {
        free(a); free(w);
        *status = info > 0 ? info : -2;
        return;
    }
    const double lmax = w[m - 1] > 1.0 ? w[m - 1] : 1.0;
    const double tol = 1e-12 * lmax;
    int64_t k0_pos = 0;
    while (k0_pos < m && w[k0_pos] <= tol) k0_pos++;
    const int64_t r_pos = m - k0_pos;
    if (r_pos == 0) {
        *rank_out = 0;
        memset(ld, 0, mm * sizeof(double));
        if (B_out) *B_out = NULL;
        free(a); free(w);
        *status = 0;
        return;
    }

    int64_t k0 = k0_pos;
    if (var_keep < 1.0) {
        double s_pos = 0.0;
        for (int64_t j = k0_pos; j < m; j++) s_pos += w[j];
        const double target = var_keep * s_pos;
        double acc = 0.0;
        int64_t j = m - 1;
        while (j >= k0_pos) {
            acc += w[j];
            if (acc >= target) break;
            j--;
        }
        k0 = j < k0_pos ? k0_pos : j;
    }
    const int64_t r = m - k0;
    const int truncated = (k0 > k0_pos);
    *rank_out = r;

    double *B = (double *)malloc((size_t)m * (size_t)r * sizeof(double));
    for (int64_t j = 0; j < r; j++) {
        const double sw = sqrt(w[k0 + j]);
        const double *src = a + (size_t)(k0 + j) * m;
        double *dst = B + (size_t)j * m;
        for (int64_t i = 0; i < m; i++) dst[i] = sw * src[i];
    }

    double *dres = NULL;
    if (truncated) {
        /* Exact diagonal residual: d_res[i] = max(0, diag(D_psd)[i] - rowSums(B_r^2)[i])
         * = sum_{j=k0_pos}^{k0-1} w[j] Q[i, j]^2 >= 0, preserving exact diag(D_psd)! */
        dres = (double *)calloc((size_t)m, sizeof(double));
        for (int64_t j = k0_pos; j < k0; j++) {
            const double wj = w[j];
            const double *qj = a + (size_t)j * m;
            for (int64_t i = 0; i < m; i++) dres[i] += wj * qj[i] * qj[i];
        }
        for (int64_t i = 0; i < m; i++) if (dres[i] < 0.0) dres[i] = 0.0;
    }

    /* Woodbury costs m r^2 + r^3/3 vs m^3/3 for Cholesky: breakeven is r/m ~ 0.54. */
    const int use_wb = (B_out != NULL) && (
        (var_keep < 1.0) ? (20 * r < 11 * m && m >= 16) : (10 * r < 7 * m && m >= 32)
    );

    if (reconstruct_D || !use_wb) {
        /* Reconstruct D = B B' + diag(d_res) into ld */
        char Lo = 'L', No = 'N';
        int ri = (int)r;
        double one = 1.0, zero = 0.0;
        L_syrk(&Lo, &No, &mi, &ri, &one, B, &mi, &zero, ld, &mi);
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = i + 1; j < m; j++)
                ld[j * m + i] = ld[i * m + j];
        if (dres != NULL) {
            for (int64_t i = 0; i < m; i++) ld[i * m + i] += dres[i];
        }
    }

    if (use_wb) {
        *B_out = B;
        if (dres_out) *dres_out = dres;
        else free(dres);
    } else {
        free(B);
        free(dres);
        if (B_out) *B_out = NULL;
    }
    free(a); free(w);
    *status = 0;
}

static void *psde_worker(void *arg) {
    psde_t *P = (psde_t *)arg;
    for (;;) {
        pthread_mutex_lock(&P->mu);
        if (P->next >= P->nb) { pthread_mutex_unlock(&P->mu); break; }
        const int64_t k = P->next;
        const double need = psde_need(P->m[k]);
        if (P->used > 0 && P->used + need > P->budget) {
            pthread_cond_wait(&P->cv, &P->mu);
            pthread_mutex_unlock(&P->mu);
            continue;
        }
        P->next++;
        P->used += need;
        pthread_mutex_unlock(&P->mu);
        psde_one(P->ld[k], P->m[k],
                 P->B_out ? &P->B_out[k] : NULL,
                 P->dres_out ? &P->dres_out[k] : NULL,
                 &P->rank_out[k], &P->status[k],
                 P->var_keep, P->reconstruct_D);
        pthread_mutex_lock(&P->mu);
        P->used -= need;
        pthread_cond_broadcast(&P->cv);
        pthread_mutex_unlock(&P->mu);
    }
    return NULL;
}

void fp_psd_eigh_blocks_lr(int64_t nb, double **ld, const int64_t *m, void **B_out, void **dres_out,
                           int64_t *rank_out, int32_t *status, int nthreads, double budget,
                           double var_keep, int reconstruct_D) {
    psde_t P;
    P.nb = nb; P.next = 0; P.ld = ld; P.m = m; P.B_out = B_out; P.dres_out = dres_out;
    P.rank_out = rank_out; P.status = status;
    P.used = 0.0; P.budget = budget;
    P.var_keep = var_keep; P.reconstruct_D = reconstruct_D;
    pthread_mutex_init(&P.mu, NULL);
    pthread_cond_init(&P.cv, NULL);
    if (nthreads < 1) nthreads = 1;
    if (nthreads > nb) nthreads = (int)(nb > 0 ? nb : 1);
    pthread_t *th = (pthread_t *)malloc((size_t)nthreads * sizeof(pthread_t));
    int started = 0;
    for (int i = 1; i < nthreads; i++)
        if (pthread_create(&th[started], NULL, psde_worker, &P) == 0) started++;
    psde_worker(&P);
    for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
    free(th);
    pthread_mutex_destroy(&P.mu);
    pthread_cond_destroy(&P.cv);
}

void fp_psd_eigh_blocks(int64_t nb, double **ld, const int64_t *m, void **B_out, int64_t *rank_out,
                        int32_t *status, int nthreads, double budget) {
    fp_psd_eigh_blocks_lr(nb, ld, m, B_out, NULL, rank_out, status, nthreads, budget, 1.0, 1);
}

/* ---- Python-driven stepping (normals and gammas drawn by NumPy itself) ---- */

typedef struct { chain_t *c; int64_t next; work_t w; int64_t mmax; } step_t;

static void *step_worker(void *arg) {
    step_t *s = (step_t *)arg;
    work_t w;
    work_alloc(&w, s->mmax);
    for (;;) {
        const int64_t ti = __atomic_fetch_add(&s->next, 1, __ATOMIC_SEQ_CST);
        if (ti >= s->c->ntask) break;
        run_task(s->c, ti, &w);
    }
    work_free(&w);
    return NULL;
}

int fp_step_blocks(void *h, int nthreads) {
    step_t s;
    s.c = (chain_t *)h; s.next = 0; s.mmax = 0;
    for (int64_t k = 0; k < s.c->n_blk; k++) if (s.c->ld[k]->m > s.mmax) s.mmax = s.c->ld[k]->m;
    if (nthreads < 1) nthreads = 1;
    pthread_t *th = (pthread_t *)malloc((size_t)nthreads * sizeof(pthread_t));
    int started = 0;
    for (int i = 1; i < nthreads; i++)
        if (pthread_create(&th[started], NULL, step_worker, &s) == 0) started++;
    step_worker(&s);
    for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
    free(th);
    return s.c->err;
}

void fp_step_a(void *h) { phase_a((chain_t *)h); }

void fp_step_b(void *h) {
    chain_t *c = (chain_t *)h;
    phase_b(c);
    c->itr++;
}
