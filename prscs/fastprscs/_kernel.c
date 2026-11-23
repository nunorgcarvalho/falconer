/*
 * fastprscs kernel: the PRS-CS Gibbs sampler (Ge et al. 2019) with the arithmetic of the
 * reference implementation (PRScs.py / mcmc_gtb.py / gigrnd.py) reproduced operation for
 * operation, so that for a given --seed the posterior effect sizes are the ones PRS-CS
 * itself prints.
 *
 * What has to be identical, and how it is obtained here:
 *
 *   random stream   PRS-CS draws from NumPy's legacy global generator.  mt_* below continue
 *                   that MT19937 state; rng_gauss / rng_std_gamma are line-for-line copies of
 *                   NumPy's legacy_gauss / legacy_standard_gamma (Python checks at start-up
 *                   that they reproduce NumPy bit for bit on this machine, and otherwise
 *                   draws the normals and gammas with NumPy itself: see kernel.py).
 *   libm            gigrnd.py calls math.exp/log/cosh/sinh/pow/sqrt, i.e. the C library.  We
 *                   call the same functions with the same arguments at run time (never
 *                   constant-folded, never replaced by x*x, never fused into an FMA: the file
 *                   must be compiled with -ffp-contract=off and without -ffast-math).
 *   linear algebra  scipy.linalg.cholesky / solve_triangular are LAPACK dpotrf / dtrtrs and
 *                   np.dot is BLAS dgemv / ddot.  The very same routines of the very same
 *                   libraries are called through function pointers handed over from Python
 *                   (fp_set_lapack); only the Python-level copies around them are removed.
 *   summation order Python's built-in sum() over a column vector adds left to right; so do
 *                   the loops here.
 *
 * Everything else is scheduling: the blocks of an iteration are independent given psi and
 * sigma (their normal draws are taken from the stream first, in block order), and chains
 * (chromosomes, traits, phi values) are independent of one another, so a pool of threads
 * works through (chain, block) tasks; each chain's serial phase (sigma, delta, psi, phi)
 * runs on whichever thread finishes its last block.  The result does not depend on the
 * number of threads.
 */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ libm, unfolded */

/* Calls go through volatile pointers so that the compiler can neither evaluate them at
 * compile time (cosh(1.0) by MPFR is correctly rounded, the C library's need not be) nor
 * rewrite them (pow(x, 2.0) -> x * x), and uses exactly what CPython's math module uses. */
static double (*volatile m_exp)(double) = exp;
static double (*volatile m_log)(double) = log;
static double (*volatile m_cosh)(double) = cosh;
static double (*volatile m_sinh)(double) = sinh;
static double (*volatile m_pow)(double, double) = pow;

/* ------------------------------------------------------------------ BLAS / LAPACK */

typedef void (*potrf_fn)(char *, int *, double *, int *, int *);
typedef void (*trtrs_fn)(char *, char *, char *, int *, int *, double *, int *, double *, int *, int *);
typedef void (*gemv_f_fn)(char *, int *, int *, double *, double *, int *, double *, int *, double *,
                          double *, int *);
typedef double (*dot_f_fn)(int *, double *, int *, double *, int *);
typedef void (*gemv_c64_fn)(int, int, int64_t, int64_t, double, const double *, int64_t, const double *,
                            int64_t, double, double *, int64_t);
typedef double (*dot_c64_fn)(int64_t, const double *, int64_t, const double *, int64_t);
typedef void (*gemv_c32_fn)(int, int, int, int, double, const double *, int, const double *, int, double,
                            double *, int);
typedef double (*dot_c32_fn)(int, const double *, int, const double *, int);

static potrf_fn L_potrf;
static trtrs_fn L_trtrs;
static void *L_gemv, *L_dot;
static int L_mode;          /* 0: Fortran dgemv_/ddot_ (LP64); 1: cblas, 64-bit ints; 2: cblas, 32-bit ints */

void fp_set_lapack(void *potrf, void *trtrs, void *gemv, void *dot, int mode) {
    L_potrf = (potrf_fn)potrf;
    L_trtrs = (trtrs_fn)trtrs;
    L_gemv = gemv;
    L_dot = dot;
    L_mode = mode;
}

/* ---- optional: --linalg=fast (same algebra, different rounding; see README) ---- */
typedef void (*trsm_fn)(char *, char *, char *, char *, int *, int *, double *, double *, int *, double *, int *);
typedef void (*syrk_fn)(char *, char *, int *, int *, double *, double *, int *, double *, double *, int *);
static trsm_fn L_trsm;
static syrk_fn L_syrk;

void fp_set_blas3(void *trsm, void *syrk) {
    L_trsm = (trsm_fn)trsm;
    L_syrk = (syrk_fn)syrk;
}

/* Lower Cholesky A = L L' of the lower triangle of the column-major m x m matrix A, in place:
 * right-looking blocked (factor a diagonal block, triangular solve for the panel below it,
 * symmetric rank-k update of the rest).  OpenBLAS's own dpotrf recurses down to 32 x 32 blocks
 * and runs at a third of its dgemm speed for the 500-1500 SNP blocks PRS-CS has; this spends
 * the same flops in dsyrk/dtrsm calls on large panels. */
static int chol_lower(double *A, int m, int nb) {
    char Lo = 'L', R = 'R', T = 'T', N = 'N';
    int info = 0;
    double one = 1.0, mone = -1.0;
    if (nb <= 0 || m <= nb + nb / 2 || !L_trsm || !L_syrk) {
        L_potrf(&Lo, &m, A, &m, &info);
        return info;
    }
    for (int k = 0; k < m; k += nb) {
        int kb = m - k < nb + nb / 2 ? m - k : nb;      /* no thin last block */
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

/* timing helper for bench/chol_bench.py: best of `reps` factorisations of a copy of A.
 * variant 0: dpotrf('U'); 1: dpotrf('L'); 2: chol_lower with block size nb */
#include <time.h>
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

/* y = G x where G is the m x m buffer `a` read column-major, i.e. y_r = sum_c a[c*m + r] x_c.
 * This is what np.dot(row, A) asks of BLAS for a C-contiguous A (cblas_dgemv, RowMajor, Trans). */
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

/* random.random(): 53-bit double from two words */
static inline double rng_double(rng_t *s) {
    int32_t a = mt_next(s) >> 5, b = mt_next(s) >> 6;
    return (a * 67108864.0 + b) / 9007199254740992.0;
}

/* NumPy legacy_gauss (polar method, second value cached) */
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
        f = sqrt(-2.0 * m_log(r2) / r2);
        s->gauss = f * x1;
        s->has_gauss = 1;
        return f * x2;
    }
}

/* NumPy legacy_standard_exponential / legacy_standard_gamma */
static double rng_std_exp(rng_t *s) { return -m_log(1.0 - rng_double(s)); }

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
                X = m_pow(U, 1. / shape);
                if (X <= V) return X;
            } else {
                Y = -m_log((1 - U) / shape);
                X = m_pow(1.0 - shape + shape * Y, 1. / shape);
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
            if (m_log(U) < 0.5 * X * X + b * (1. - V + m_log(V))) return (b * V);
        }
    }
}

/* exported for the start-up check against NumPy and for tests */
void fp_rng_fill(rng_t *s, int what, double shape, int64_t n, double *out) {
    for (int64_t i = 0; i < n; i++)
        out[i] = what == 0 ? rng_double(s) : what == 1 ? rng_gauss(s) : rng_std_gamma(s, shape);
}

/* ------------------------------------------------------------------ GIG sampler (gigrnd.py) */

typedef struct {
    double cosh1, exp1, coshm1, expm1;   /* math.cosh(1.0), math.exp(1.0), cosh(-1.0), exp(-1.0) */
    double lam, lam2;                    /* |p|, math.pow(lam, 2) */
    int swap;
} gigc_t;

static void gig_const(gigc_t *g, double p) {
    volatile double one = 1.0, mone = -1.0, two = 2.0;
    g->cosh1 = m_cosh(one);
    g->exp1 = m_exp(one);
    g->coshm1 = m_cosh(mone);
    g->expm1 = m_exp(mone);
    g->swap = p < 0;
    g->lam = p < 0 ? -p : p;
    g->lam2 = m_pow(g->lam, two);
}

/* gigrnd(p, a, b); every expression keeps gigrnd.py's association.  Differences that cannot
 * change a value: exp(t), exp(-s) are evaluated once instead of twice; cosh/exp at +-1 come
 * from gig_const; of f1 and f2 only the one that g() selects is evaluated; exp(rnd) of the
 * accepted draw is reused for the back-transformation.
 *
 * The function is split in two.  gig_setup() is everything before the rejection loop plus the
 * factors of the back-transformation: it depends on (a, b) only, not on the random stream, so
 * the set-ups of all SNPs can be computed in parallel.  gig_sample() is the rejection loop,
 * which consumes the stream and therefore runs in SNP order on one thread. */
typedef struct {
    double alpha, t, sv, eta, zeta, theta, xi, p, r, td, sd, q, c1, c2, fin1, fin2;
} gigs_t;

static inline void gig_setup(const gigc_t *g, double a, double b, gigs_t *o) {
    const double lam = g->lam;
    volatile double two = 2.0;
    const double omega = sqrt(a * b);
    const double alpha = sqrt(m_pow(omega, two) + g->lam2) - lam;
    double x, t, sv;

    /* find t:  x = -psi(1.0, alpha, lam) */
    x = -(-alpha * (g->cosh1 - 1.0) - lam * (g->exp1 - 1.0 - 1.0));
    if (x >= 0.5 && x <= 2.0) t = 1.0;
    else if (x > 2.0) t = (alpha == 0 && lam == 0) ? 1.0 : sqrt(2.0 / (alpha + lam));
    else t = (alpha == 0 && lam == 0) ? 1.0 : m_log(4.0 / (alpha + 2.0 * lam));

    /* find s:  x = -psi(-1.0, alpha, lam) */
    x = -(-alpha * (g->coshm1 - 1.0) - lam * (g->expm1 - (-1.0) - 1.0));
    if (x >= 0.5 && x <= 2.0) sv = 1.0;
    else if (x > 2.0) sv = (alpha == 0 && lam == 0) ? 1.0 : sqrt(4.0 / (alpha * g->cosh1 + lam));
    else {
        if (alpha == 0 && lam == 0) sv = 1.0;
        else if (alpha == 0) sv = 1.0 / lam;
        else {
            const double l2 = m_log(1.0 + 1.0 / alpha + sqrt(1.0 / m_pow(alpha, two) + 2.0 / alpha));
            if (lam == 0) sv = l2;
            else {
                const double l1 = 1.0 / lam;
                sv = l2 < l1 ? l2 : l1;                       /* min(1.0/lam, log(...)) */
            }
        }
    }

    /* auxiliary parameters */
    double ct, et, st, cs, es, ss;
    if (t == 1.0) { ct = g->cosh1; et = g->exp1; } else { ct = m_cosh(t); et = m_exp(t); }
    st = m_sinh(t);
    const double ms = -sv;
    if (sv == 1.0) { cs = g->coshm1; es = g->expm1; } else { cs = m_cosh(ms); es = m_exp(ms); }
    ss = m_sinh(ms);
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
    /* back-transformation:  exp(rnd)*(lam/omega+sqrt(1+lam^2/omega^2)), then /sqrt(a/b) */
    o->fin1 = lam / omega + sqrt(1.0 + g->lam2 / m_pow(omega, two));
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
        else if (U < c2) rnd = td - r * m_log(V);
        else rnd = -sd + p * m_log(V);

        double gv;
        if (rnd >= -sd && rnd <= td) gv = 1.0;
        else if (rnd > td) gv = m_exp(-eta - zeta * (rnd - t));
        else gv = m_exp(-theta + xi * (rnd + sv));
        ernd = m_exp(rnd);
        if (W * gv <= m_exp(-alpha * (m_cosh(rnd) - 1.0) - lam * (ernd - rnd - 1.0))) break;
    }
    *trials += nt;
    rnd = ernd * o->fin1;
    if (g->swap) rnd = 1.0 / rnd;
    return rnd / o->fin2;
}

static inline double gig_draw(const gigc_t *g, double a, double b, rng_t *s) {
    gigs_t o;
    int64_t nt = 0;
    gig_setup(g, a, b, &o);
    return gig_sample(g, &o, s, &nt);
}

/* exported for tests: n draws of gigrnd(p, a[i], b[i]) from the given stream */
void fp_gig_fill(rng_t *s, double p, const double *a, const double *b, int64_t n, double *out) {
    gigc_t g;
    gig_const(&g, p);
    for (int64_t i = 0; i < n; i++) out[i] = gig_draw(&g, a[i], b[i], s);
}

/* ------------------------------------------------------------------ LD blocks */

typedef struct {
    int64_t m;
    double *D;            /* m x m, row-major, exactly the array PRS-CS holds in ld_blk[kk] */
    double *diag0;        /* its diagonal (D's own diagonal is patched while a quadratic form is taken) */
    pthread_mutex_t mu;   /* a block can be shared by several chains (traits, phi values) */
} ldblk_t;

void *fp_ld_new(int64_t m, double *D) {
    ldblk_t *b = (ldblk_t *)malloc(sizeof(ldblk_t));
    b->m = m;
    b->D = D;
    b->diag0 = (double *)malloc((size_t)(m > 0 ? m : 1) * sizeof(double));
    for (int64_t i = 0; i < m; i++) b->diag0[i] = D[i * m + i];
    pthread_mutex_init(&b->mu, NULL);
    return b;
}

void fp_ld_free(void *h) {
    ldblk_t *b = (ldblk_t *)h;
    pthread_mutex_destroy(&b->mu);
    free(b->diag0);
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
    double n_div;                 /* divisor of the posterior means (PRS-CS: n_pst) */
    int64_t n_store;              /* columns of beta_pst (0: not stored) */
    rng_t rng;
    gigc_t gc;
    /* state */
    double *beta, *psi, *delta, *z, *gdelta, *quadk;
    double sigma, phi, g_sigma, e_w, g_phi;
    int64_t itr, pp;
    /* outputs */
    double *beta_est, *psi_est, *beta_pst;
    double sigma_est, phi_est;
    /* scheduling */
    int64_t ntask, *tk0, *tk1;
    int64_t pending;
    int stage;                    /* 0: block tasks outstanding; 1: GIG set-up tasks outstanding */
    gigs_t *gs;                   /* per-SNP GIG set-ups of the current iteration */
    int64_t nchunk;
    int err;                      /* 0 ok; 1: dpotrf failed; 2: dtrtrs failed; 3: beta_pst overflow */
    int64_t err_blk, err_info;
    int64_t n_gig, n_gig_trials;  /* statistics */
    int verbose;
    int64_t id;
    int fast_la;                  /* 0: PRS-CS's own LAPACK/BLAS calls; >0: block size of chol_lower */
} chain_t;

#define GIG_CHUNK 2048            /* SNPs per GIG set-up task */

static int cmp_cost(const void *x, const void *y) {
    const double *a = (const double *)x, *b = (const double *)y;
    return a[0] < b[0] ? 1 : a[0] > b[0] ? -1 : (a[1] > b[1]) - (a[1] < b[1]);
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
    c->psi = (double *)malloc(pp * sizeof(double));
    c->delta = (double *)calloc(pp, sizeof(double));
    c->z = (double *)calloc(pp, sizeof(double));
    c->gdelta = (double *)calloc(pp, sizeof(double));
    c->quadk = (double *)calloc((size_t)(n_blk + 1), sizeof(double));
    c->gs = (gigs_t *)malloc(pp * sizeof(gigs_t));
    c->nchunk = (p + GIG_CHUNK - 1) / GIG_CHUNK;
    for (int64_t j = 0; j < p; j++) c->psi[j] = 1.0;
    c->sigma = 1.0;
    c->beta_est = beta_est; c->psi_est = psi_est; c->beta_pst = beta_pst;
    c->itr = 1;

    /* tasks: runs of consecutive blocks, small blocks grouped, most expensive first */
    double *tc = (double *)malloc((size_t)(n_blk + 1) * 3 * sizeof(double));
    int64_t nt = 0, k0 = 0;
    double acc = 0.0;
    for (int64_t k = 0; k < n_blk; k++) {
        double m = (double)(bs[k + 1] - bs[k]);
        acc += m * m * m + 60.0 * m * m + 2000.0;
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
    free(c->bs); free(c->ld); free(c->beta); free(c->psi); free(c->delta); free(c->z);
    free(c->gdelta); free(c->quadk); free(c->gs); free(c->tk0); free(c->tk1); free(c);
}

/* accessors for the Python-driven ("NumPy stream") mode and for tests */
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
}

/* ------------------------------------------------------------------ one block
 *
 * PRS-CS:   dinvt = ld_blk[kk] + np.diag(1.0/psi[idx_blk].T[0])
 *           dinvt_chol = linalg.cholesky(dinvt)                                  # dpotrf('U')
 *           beta_tmp = linalg.solve_triangular(dinvt_chol, beta_mrg[idx_blk], trans='T') \
 *                      + np.sqrt(sigma/n)*random.randn(len(idx_blk),1)           # dtrtrs('U','T')
 *           beta[idx_blk] = linalg.solve_triangular(dinvt_chol, beta_tmp, trans='N')   # dtrtrs('U','N')
 *           quad += np.dot(np.dot(beta[idx_blk].T, dinvt), beta[idx_blk])        # dgemv, ddot
 */
typedef struct {
    double *F, *t, *y;
} work_t;

/* --linalg=fast: the same update with a lower Cholesky factor L = U' of the same matrix
 * (L x = b and L' x = t are the two triangular solves) and the quadratic form as |U beta|^2,
 * which is the vector the second solve starts from.  Mathematically identical; the rounding
 * of individual operations differs, so results agree with PRS-CS to ~1e-10, not bit for bit. */
static int do_block_fast(chain_t *c, int64_t k, work_t *w, double sc) {
    ldblk_t *L = c->ld[k];
    const int64_t m = L->m, off = c->bs[k];
    const double *D = L->D, *d0 = L->diag0;
    const double *psi = c->psi + off;
    const double *bm = c->beta_mrg + off, *z = c->z + off;
    double *F = w->F, *t = w->t;
    /* column j of the lower triangle <- row j of D's upper triangle (contiguous) */
    for (int64_t j = 0; j < m; j++) {
        memcpy(F + j + j * m, D + j * m + j, (size_t)(m - j) * sizeof(double));
        F[j + j * m] = d0[j] + 1.0 / psi[j];
    }
    char Lo = 'L', T = 'T', N = 'N';
    int mi = (int)m, one = 1, info = chol_lower(F, mi, c->fast_la);
    if (info != 0) { c->err = 1; c->err_blk = k; c->err_info = info; return 1; }
    memcpy(t, bm, (size_t)m * sizeof(double));
    L_trtrs(&Lo, &N, &N, &mi, &one, F, &mi, t, &mi, &info);
    if (info != 0) { c->err = 2; c->err_blk = k; c->err_info = info; return 1; }
    double q = 0.0;
    for (int64_t i = 0; i < m; i++) { t[i] = t[i] + sc * z[i]; q += t[i] * t[i]; }
    L_trtrs(&Lo, &T, &N, &mi, &one, F, &mi, t, &mi, &info);
    if (info != 0) { c->err = 2; c->err_blk = k; c->err_info = info; return 1; }
    memcpy(c->beta + off, t, (size_t)m * sizeof(double));
    c->quadk[k] = q;
    return 0;
}

static int do_block(chain_t *c, int64_t k, work_t *w, double sc) {
    if (c->fast_la) return do_block_fast(c, k, w, sc);
    ldblk_t *L = c->ld[k];
    const int64_t m = L->m, off = c->bs[k];
    const double *D = L->D, *d0 = L->diag0;
    const double *psi = c->psi + off;
    double *beta = c->beta + off;
    const double *bm = c->beta_mrg + off, *z = c->z + off;

    /* F (column-major) <- upper triangle of D + diag(1/psi): the triangle dpotrf('U') reads
     * from scipy's Fortran-ordered copy.  D is not bit-symmetric (its positive-semidefinite
     * part is taken by an SVD), so the transposed elements must be read, in cache-sized tiles. */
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

    double *t = w->t;
    memcpy(t, bm, (size_t)m * sizeof(double));
    L_trtrs(&U, &T, &N, &mi, &one, F, &mi, t, &mi, &info);
    if (info != 0) { c->err = 2; c->err_blk = k; c->err_info = info; return 1; }
    for (int64_t i = 0; i < m; i++) t[i] = t[i] + sc * z[i];
    L_trtrs(&U, &N, &N, &mi, &one, F, &mi, t, &mi, &info);
    if (info != 0) { c->err = 2; c->err_blk = k; c->err_info = info; return 1; }
    memcpy(beta, t, (size_t)m * sizeof(double));

    if (m == 1) {                 /* np.dot of 1 x 1 arrays is a plain product */
        c->quadk[k] = (beta[0] * (d0[0] + 1.0 / psi[0])) * beta[0];
        return 0;
    }
    /* beta' (D + diag(1/psi)) beta with the same two BLAS calls as np.dot(np.dot(b.T, A), b):
     * the diagonal of the (shared) block is patched for the duration of the dgemv. */
    pthread_mutex_lock(&L->mu);
    double *Dw = L->D;
    for (int64_t j = 0; j < m; j++) Dw[j * m + j] = d0[j] + 1.0 / psi[j];
    la_gemv(m, Dw, beta, w->y);
    for (int64_t j = 0; j < m; j++) Dw[j * m + j] = d0[j];
    pthread_mutex_unlock(&L->mu);
    c->quadk[k] = la_dot(m, w->y, beta);
    return 0;
}

/* test helper: x' A x with the two BLAS calls above */
double fp_test_quad(int64_t m, const double *A, const double *x, double *y) {
    la_gemv(m, A, x, y);
    return la_dot(m, y, x);
}

/* ------------------------------------------------------------------ serial phases */

static void draw_normals(chain_t *c) {
    for (int64_t j = 0; j < c->p; j++) c->z[j] = rng_gauss(&c->rng);
}

/* sigma and delta (their gamma variates are in c->g_sigma, c->gdelta) */
static void phase_a1(chain_t *c) {
    const int64_t p = c->p;
    const double n = c->n;
    const double *beta = c->beta, *bm = c->beta_mrg;
    double *psi = c->psi, *delta = c->delta;

    double quad = 0.0, s1 = 0.0, s2 = 0.0;
    for (int64_t k = 0; k < c->n_blk; k++) quad += c->quadk[k];
    for (int64_t j = 0; j < p; j++) s1 += beta[j] * bm[j];              /* sum(beta*beta_mrg) */
    for (int64_t j = 0; j < p; j++) s2 += beta[j] * beta[j] / psi[j];   /* sum(beta**2/psi) */
    const double e1 = n / 2.0 * (1.0 - 2.0 * s1 + quad);
    const double e2 = n / 2.0 * s2;
    const double err = e2 > e1 ? e2 : e1;                               /* max(e1, e2) */
    c->sigma = 1.0 / ((1.0 / err) * c->g_sigma);                        /* 1.0/random.gamma((n+p)/2.0, 1.0/err) */

    const double phi = c->phi;
    for (int64_t j = 0; j < p; j++) delta[j] = (1.0 / (psi[j] + phi)) * c->gdelta[j];
}

/* GIG set-ups of SNPs [j0, j1): psi[jj] = gigrnd(a-0.5, 2.0*delta[jj], n*beta[jj]**2/sigma) */
static void gig_setup_range(chain_t *c, int64_t j0, int64_t j1) {
    const double n = c->n, sigma = c->sigma;
    const double *beta = c->beta, *delta = c->delta;
    const gigc_t *g = &c->gc;
    for (int64_t j = j0; j < j1; j++)
        gig_setup(g, 2.0 * delta[j], n * (beta[j] * beta[j]) / sigma, &c->gs[j]);
}

/* psi: the rejection loops consume the stream in SNP order */
static void phase_a2(chain_t *c) {
    const int64_t p = c->p;
    const gigc_t *g = &c->gc;
    rng_t *s = &c->rng;
    double *psi = c->psi;
    int64_t nt = 0;
    for (int64_t j = 0; j < p; j++) {
        const double v = gig_sample(g, &c->gs[j], s, &nt);
        psi[j] = v > 1 ? 1.0 : v;                                       /* psi[psi>1] = 1.0 */
    }
    c->n_gig += p;
    c->n_gig_trials += nt;
}

static void phase_a(chain_t *c) {
    phase_a1(c);
    gig_setup_range(c, 0, c->p);
    phase_a2(c);
}

/* phi, posterior accumulation */
static void phase_b(chain_t *c) {
    const int64_t p = c->p;
    if (c->phi_updt) {
        const double w = (1.0 / (c->phi + 1.0)) * c->e_w;               /* random.gamma(1.0, 1.0/(phi+1.0)) */
        double sd = 0.0;
        for (int64_t j = 0; j < p; j++) sd += c->delta[j];              /* sum(delta) */
        c->phi = (1.0 / (sd + w)) * c->g_phi;                           /* random.gamma(p*b+0.5, 1.0/(sum(delta)+w)) */
    }
    if (c->itr > c->n_burnin && c->itr % c->thin == 0) {
        const double nd = c->n_div;
        for (int64_t j = 0; j < p; j++) c->beta_est[j] = c->beta_est[j] + c->beta[j] / nd;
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

/* ------------------------------------------------------------------ thread pool */

typedef struct { int32_t chain; int32_t task; } item_t;   /* task >= 0: block group; < 0: GIG chunk -(task+1) */

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    item_t *q;
    int64_t qh, qt, qcap;
    int32_t *sq;                 /* chains whose serial phase is due (served first) */
    int64_t sh, st, scap;
    int64_t active;
    chain_t **chains;
    int64_t mmax;
    int par;                     /* more than one thread: GIG set-ups are queued as tasks */
} pool_t;

static void push_tasks(pool_t *P, int32_t ci) {          /* mutex held */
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

static void work_alloc(work_t *w, int64_t mmax) {
    size_t m = (size_t)(mmax > 0 ? mmax : 1);
    w->F = (double *)malloc(m * m * sizeof(double));
    w->t = (double *)malloc(m * sizeof(double));
    w->y = (double *)malloc(m * sizeof(double));
}

static void work_free(work_t *w) { free(w->F); free(w->t); free(w->y); }

static void run_task(chain_t *c, int64_t ti, work_t *w) {
    const double sc = sqrt(c->sigma / c->n);
    for (int64_t k = c->tk0[ti]; k < c->tk1[ti]; k++) {
        if (c->err) break;
        do_block(c, k, w, sc);
    }
}

/* Serial work of a chain between two batches of parallel tasks.  Returns 1 when the chain has
 * finished; otherwise c->stage says which tasks to queue next (0: the blocks of the next
 * iteration, 1: the GIG set-ups of this one).  `par`: set-ups may be queued as tasks. */
static int chain_serial(chain_t *c, int first, int par) {
    const int64_t p = c->p;
    if (first) {
        if (c->n_iter < 1) return 1;
        draw_normals(c);
        c->stage = 0;
        return 0;
    }
    if (c->stage == 0) {                         /* blocks done: sigma, delta */
        if (!c->err) {
            c->g_sigma = rng_std_gamma(&c->rng, (c->n + (double)p) / 2.0);
            const double sh = c->a + c->b;
            for (int64_t j = 0; j < p; j++) c->gdelta[j] = rng_std_gamma(&c->rng, sh);
            phase_a1(c);
            if (par && c->nchunk > 1) { c->stage = 1; return 0; }
            gig_setup_range(c, 0, p);
        }
    }
    c->stage = 0;                                /* set-ups done: psi, phi, posterior */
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
            while (!done && c->stage == 0 && c->ntask == 0) done = chain_serial(c, 0, P->par);   /* no SNPs */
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
            if (it.task >= 0) run_task(c, it.task, &w);
            else {
                const int64_t j0 = (int64_t)(-(it.task + 1)) * GIG_CHUNK;
                gig_setup_range(c, j0, j0 + GIG_CHUNK < c->p ? j0 + GIG_CHUNK : c->p);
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

/* Run chains to completion on nthreads threads, drawing everything from each chain's own
 * continuation of the MT19937 stream.  Returns the number of chains that stopped on an error. */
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
    P.par = nthreads > 1 && !getenv("FASTPRSCS_SERIAL_GIG");     /* (the variable is for benchmarking) */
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

/* ------------------------------------------------------------------ LD-block projection
 *
 * PRS-CS (parse_ldblk):   _, s, v = linalg.svd(ld_blk[blk])
 *                         h = np.dot(v.T, np.dot(np.diag(s), v))
 *                         ld_blk[blk] = (ld_blk[blk]+h)/2
 *
 * The same LAPACK dgesdd (SciPy's, with the workspace size SciPy asks for) and the same BLAS
 * dgemm call (NumPy's) on the same numbers, but on several threads: SciPy's wrapper holds the
 * interpreter lock, so Python threads cannot do this.  The product with diag(s) is a row
 * scaling (all other terms of that matrix product are exact zeros).  Blocks are replaced in
 * place.  status: 0 ok, >0 dgesdd's info (not converged: the caller decides), -1 non-finite input. */
typedef void (*gesdd_fn)(char *, int *, int *, double *, int *, double *, double *, int *, double *, int *,
                         double *, int *, int *, int *);
typedef void (*gemm_c64_fn)(int, int, int, int64_t, int64_t, int64_t, double, const double *, int64_t,
                            const double *, int64_t, double, double *, int64_t);
typedef void (*gemm_c32_fn)(int, int, int, int, int, int, double, const double *, int, const double *, int,
                            double, double *, int);
static gesdd_fn L_gesdd;
static void *L_gemm;
static int L_gemm_mode;        /* 1: cblas with 64-bit ints; 2: 32-bit ints */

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
    double *a = (double *)malloc(mm * sizeof(double));       /* Fortran-order copy; later s[:, None] * v */
    double *u = (double *)malloc(mm * sizeof(double));       /* left vectors (unused); later h */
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
        /* v = vt read column-major; v.T is the same buffer read row-major (C-contiguous) */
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
        if (P->used > 0 && P->used + need > P->budget) {       /* wait for memory */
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

/* blocks in the order given (the caller sorts them largest first); temporaries stay below
 * `budget` bytes unless a single block needs more */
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

/* all blocks of the current iteration, given c->z */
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
