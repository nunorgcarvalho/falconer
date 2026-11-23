/*
 * falconer: R bindings of the suite's SuSiE core (falconer/_susie.c, shared with the Python
 * front end).  The core is compiled into this translation unit with R's allocator,
 * interrupt check and BLAS.
 */
#define USE_FC_LEN_T
#include <R.h>
#include <Rinternals.h>
#include <R_ext/BLAS.h>
#include <R_ext/Rdynload.h>
#ifndef FCONE
#define FCONE
#endif
#define FSG_ALLOC(n) ((void *)R_alloc((n), 1))
#define FSG_TICK() R_CheckUserInterrupt()
#define FSG_BLAS
#include "../../../falconer/_susie.c"

static SEXP get_el(SEXP list, const char *name)
{
    SEXP names = getAttrib(list, R_NamesSymbol);
    for (int i = 0; i < length(list); i++)
        if (strcmp(CHAR(STRING_ELT(names, i)), name) == 0) return VECTOR_ELT(list, i);
    return R_NilValue;
}
static double num_el(SEXP list, const char *name)
{
    SEXP e = get_el(list, name);
    if (e == R_NilValue) error("falconer: missing parameter '%s'", name);
    return asReal(e);
}
/* L x p matrices: the core keeps rows contiguous, R columns */
static void t_copy(const double *rowmajor, double *colmajor, int L, int p)
{
    for (int l = 0; l < L; l++)
        for (int j = 0; j < p; j++) colmajor[l + (size_t)j * L] = rowmajor[(size_t)l * p + j];
}
static void t_copy_in(const double *colmajor, double *rowmajor, int L, int p)
{
    for (int l = 0; l < L; l++)
        for (int j = 0; j < p; j++) rowmajor[(size_t)l * p + j] = colmajor[l + (size_t)j * L];
}
static SEXP t_matrix(const double *rowmajor, int L, int p)
{
    SEXP a = PROTECT(allocMatrix(REALSXP, L, p));
    t_copy(rowmajor, REAL(a), L, p);
    UNPROTECT(1);
    return a;
}
static SEXP r_vector(const double *x, int n)
{
    SEXP a = PROTECT(allocVector(REALSXP, n));
    memcpy(REAL(a), x, (size_t)n * sizeof(double));
    UNPROTECT(1);
    return a;
}

/*
 * A        : numeric matrix (pd x pd symmetric, or n x pd factor)
 * par      : list(type, p, L, est_prior, est_sigma, max_iter, tol, check_null, nthreads,
 *                 fast_products)
 * mult     : numeric(T);  g : numeric(pd), pd x T matrix or NULL;  cm : numeric(pd) or NULL
 * Xty      : p x T,  d : p x T,  pi : numeric(p)
 * yty, n, sigma2, sig_lo, sig_hi : numeric(T);  V0 : L x T
 * init     : NULL or list of T elements, each NULL or list(alpha, mu, mu2) (L x p)
 */
SEXP fm_susie_ibss(SEXP A_, SEXP par, SEXP mult_, SEXP g_, SEXP cm_, SEXP Xty_, SEXP d_, SEXP pi_,
                   SEXP yty_, SEXP n_, SEXP sigma2_, SEXP siglo_, SEXP sighi_, SEXP V0_, SEXP init_)
{
    const int type = (int)num_el(par, "type"), p = (int)num_el(par, "p"), L = (int)num_el(par, "L");
    const int T = ncols(Xty_), pd = ncols(A_), max_iter = (int)num_el(par, "max_iter");
    const int g_per_trait = (g_ != R_NilValue && isMatrix(g_) && ncols(g_) > 1);
    if (nrows(Xty_) != p || nrows(d_) != p || length(pi_) != p || length(mult_) != T ||
        (g_ != R_NilValue && length(g_) != (g_per_trait ? (R_xlen_t)pd * T : pd)) || max_iter < 0)
        error("falconer: dimension mismatch");
    const size_t Lp = (size_t)L * p;
    double *alpha = (double *)R_alloc(Lp * T, sizeof(double)), *mu = (double *)R_alloc(Lp * T, sizeof(double));
    double *mu2 = (double *)R_alloc(Lp * T, sizeof(double)), *lbfv = (double *)R_alloc(Lp * T, sizeof(double));
    double *V = (double *)R_alloc((size_t)L * T, sizeof(double)), *lbf = (double *)R_alloc((size_t)L * T, sizeof(double));
    double *KL = (double *)R_alloc((size_t)L * T, sizeof(double)), *sigma2 = (double *)R_alloc(T, sizeof(double));
    double *XtXr = (double *)R_alloc((size_t)p * T, sizeof(double));
    double *elbo = (double *)R_alloc((size_t)(max_iter + 1) * T, sizeof(double));
    double *nprod = (double *)R_alloc(T, sizeof(double)), *nser = (double *)R_alloc(T, sizeof(double));
    int *niter = (int *)R_alloc(T, sizeof(int)), *conv = (int *)R_alloc(T, sizeof(int));
    int *warm = NULL;
    memcpy(V, REAL(V0_), (size_t)L * T * sizeof(double));
    memcpy(sigma2, REAL(sigma2_), (size_t)T * sizeof(double));
    if (init_ != R_NilValue) {
        warm = (int *)R_alloc(T, sizeof(int));
        for (int t = 0; t < T; t++) {
            SEXP it = VECTOR_ELT(init_, t);
            warm[t] = it != R_NilValue;
            if (!warm[t]) continue;
            t_copy_in(REAL(get_el(it, "alpha")), alpha + t * Lp, L, p);
            t_copy_in(REAL(get_el(it, "mu")), mu + t * Lp, L, p);
            t_copy_in(REAL(get_el(it, "mu2")), mu2 + t * Lp, L, p);
        }
    }
    const int rc = fsg_susie_ibss(REAL(A_), type, nrows(A_), pd, p, L, T, REAL(mult_),
                                  g_ == R_NilValue ? NULL : REAL(g_), g_per_trait,
                                  cm_ == R_NilValue ? NULL : REAL(cm_), REAL(Xty_), REAL(d_), REAL(pi_),
                                  REAL(yty_), REAL(n_), REAL(siglo_), REAL(sighi_),
                                  (int)num_el(par, "est_prior"), (int)num_el(par, "est_sigma"), max_iter,
                                  num_el(par, "tol"), num_el(par, "check_null"), (int)num_el(par, "nthreads"),
                                  (int)num_el(par, "fast_products"), NA_REAL, warm,
                                  alpha, mu, mu2, lbfv, V, lbf, KL, sigma2, XtXr, elbo, niter, conv, nprod, nser);
    if (rc) error("falconer: dimension mismatch");

    SEXP out = PROTECT(allocVector(VECSXP, T));
    const char *nms[] = { "alpha", "mu", "mu2", "V", "KL", "lbf", "lbf_variable", "sigma2", "XtXr",
                          "converged", "elbo", "niter", "nprod", "nser_eval", "" };
    for (int t = 0; t < T; t++) {
        SEXP r = PROTECT(mkNamed(VECSXP, nms));
        SET_VECTOR_ELT(r, 0, t_matrix(alpha + t * Lp, L, p));
        SET_VECTOR_ELT(r, 1, t_matrix(mu + t * Lp, L, p));
        SET_VECTOR_ELT(r, 2, t_matrix(mu2 + t * Lp, L, p));
        SET_VECTOR_ELT(r, 3, r_vector(V + (size_t)t * L, L));
        SET_VECTOR_ELT(r, 4, r_vector(KL + (size_t)t * L, L));
        SET_VECTOR_ELT(r, 5, r_vector(lbf + (size_t)t * L, L));
        SET_VECTOR_ELT(r, 6, t_matrix(lbfv + t * Lp, L, p));
        SET_VECTOR_ELT(r, 7, ScalarReal(sigma2[t]));
        SET_VECTOR_ELT(r, 8, r_vector(XtXr + (size_t)t * p, p));
        SET_VECTOR_ELT(r, 9, ScalarInteger(conv[t]));
        SET_VECTOR_ELT(r, 10, r_vector(elbo + (size_t)t * max_iter, niter[t]));
        SET_VECTOR_ELT(r, 11, ScalarInteger(niter[t]));
        SET_VECTOR_ELT(r, 12, ScalarReal(nprod[t]));
        SET_VECTOR_ELT(r, 13, ScalarReal(nser[t]));
        SET_VECTOR_ELT(out, t, r);
        UNPROTECT(1);
    }
    UNPROTECT(1);
    return out;
}

SEXP fm_is_symmetric(SEXP A_)
{
    if (ncols(A_) != nrows(A_)) return ScalarLogical(0);
    return ScalarLogical(fsg_is_symmetric(REAL(A_), nrows(A_)));
}

/* diag(A) of the lower-left pd x pd block */
SEXP fm_diag(SEXP A_)
{
    const int n = nrows(A_), m = ncols(A_) < n ? ncols(A_) : n;
    SEXP d = PROTECT(allocVector(REALSXP, m));
    for (int j = 0; j < m; j++) REAL(d)[j] = REAL(A_)[j + (size_t)j * n];
    UNPROTECT(1);
    return d;
}

static int *pos0(SEXP pos_)
{
    const int k = length(pos_);
    int *pos = (int *)R_alloc(k > 0 ? k : 1, sizeof(int));
    for (int i = 0; i < k; i++) pos[i] = INTEGER(pos_)[i] - 1;
    return pos;
}

/* purity (min, mean, median absolute correlation) of the set `pos` (1-based) from mult * A */
SEXP fm_purity_sym(SEXP A_, SEXP pos_, SEXP thresh_, SEXP squared_, SEXP mult_)
{
    SEXP out = PROTECT(allocVector(REALSXP, 3));
    if (fsg_purity_sym(REAL(A_), nrows(A_), pos0(pos_), length(pos_), asReal(thresh_), asLogical(squared_),
                       asReal(mult_), NA_REAL, REAL(out)))
        error("falconer: out of memory");
    UNPROTECT(1);
    return out;
}

/* the first |r| (or r^2) below thresh among anchor pairs of `pos` in X, or NA */
SEXP fm_purity_screen_x(SEXP X_, SEXP pos_, SEXP thresh_, SEXP squared_)
{
    double v;
    if (fsg_purity_screen_x(REAL(X_), nrows(X_), pos0(pos_), length(pos_), asReal(thresh_),
                            asLogical(squared_), &v))
        return ScalarReal(v);
    return ScalarReal(NA_REAL);
}

/* kernel self-test: ns per element of the vectorised exp-sum and of libm exp, and their
 * relative difference */
#include <time.h>
SEXP fm_bench_exp(SEXP x_)
{
    const int n = length(x_), reps = 200;
    const double *x = REAL(x_);
    struct timespec a, b, c;
    volatile double s = 0, s2 = 0;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int r = 0; r < reps; r++) s += fm_sumexp(x, n, 0.0);
    clock_gettime(CLOCK_MONOTONIC, &b);
    for (int r = 0; r < reps; r++) { double t = 0; for (int i = 0; i < n; i++) t += exp(x[i]); s2 += t; }
    clock_gettime(CLOCK_MONOTONIC, &c);
    SEXP o = PROTECT(allocVector(REALSXP, 3));
    REAL(o)[0] = ((b.tv_sec - a.tv_sec) + 1e-9 * (b.tv_nsec - a.tv_nsec)) / reps / n * 1e9;
    REAL(o)[1] = ((c.tv_sec - b.tv_sec) + 1e-9 * (c.tv_nsec - b.tv_nsec)) / reps / n * 1e9;
    REAL(o)[2] = fabs(s - s2) / s2;
    UNPROTECT(1);
    return o;
}
