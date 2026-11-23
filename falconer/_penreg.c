/*
 * falconer penalised regression kernel (plain C, no BLAS, no -march flags).
 *
 *  fsg_elnet   elastic-net / lasso regularisation path by coordinate descent
 *              (glmnet's dense gaussian solvers: covariance and naive updating)
 *
 * The one lasso / elastic-net solver of the suite: TWAS weights (lasso, elastic net) and
 * the MESC expression scores built from them use it.
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

/* ------------------------------------------------------------------ */
/* Elastic net path: glmnet 4.x/5.x (glmnetpp) gaussian solvers          */
/* ------------------------------------------------------------------ */
/*
 * A line-by-line equivalent of glmnet's dense gaussian path solver for the call
 *     glmnet(x, y, alpha = parm, standardize = FALSE, intercept = TRUE)
 * (unit weights, unit penalty factors, no limits, lambda sequence chosen by glmnet).
 * ka = 1: "covariance" updating (glmnet's choice when nvars < 500), ka = 2: "naive"
 * updating with the sequential strong rule.  The two differ in which coordinates a
 * full sweep visits, so both are needed to reproduce glmnet's iterates; glmnet stops
 * at a loose tolerance (thr = 1e-7), so reproducing its numbers means reproducing the
 * sequence of coordinate updates, not just solving the convex problem.
 *
 * Xin:  p x n_all, row j = variable j (any row-major matrix); rows: the n observations
 *       used (NULL = first n);  y: n responses.
 * Out:  lmu = number of lambdas fitted; alm[lmu] (already multiplied back by ys, first
 *       value NOT yet "fixed" as R's fix.lam does); a0[lmu]; beta[lmu * p] (row = lambda);
 *       rsq[lmu]; nlp = passes.  Returns glmnet's jerr (0 = ok, < 0 = maxit reached at
 *       lambda -jerr, 7777 = all variables constant, 9999 = y constant).
 */
#include "_vec.h"

typedef struct {
    int64_t n, p;
    double *x;       /* p x n standardised (centred, * sqrt(1/n)) */
    double *xv;
    char *ju;
    double *a, *g;   /* coefficients; gradient (cov) or |gradient| (naive) */
    double *y;       /* cov: unused after g is formed; naive: residual */
    int64_t *mm, *ia;
    int64_t nin;
    double *c;       /* cov: column l (p values) = X'x_{ia[l]}, 0 for excluded variables */
    double *ca;      /* cov: the same restricted to the active set, column l = c[l][ia[.]] */
    double *ga;      /* cov: gradient of the active variables during a partial fit */
    double *tmp;
    double *da;
    char *ix;        /* naive: strong set */
    double rsq, dlx, thr;
    int64_t nlp, maxit;
    int iz;
} elnet_t;

static inline double el_update_beta(double ak, double gk, double xv, double ab, double dem) {
    double u = gk + ak * xv;
    double v = fabs(u) - ab;
    if (v > 0.0) return copysign(v, u) / (xv + dem);
    return 0.0;
}

/* covariance method ------------------------------------------------- */
static void cov_activate(elnet_t *e, int64_t k) {
    int64_t p = e->p, n = e->n;
    e->nin++;
    e->mm[k] = e->nin;
    e->ia[e->nin - 1] = k;
    int64_t col = e->nin - 1;
    const double *xk = e->x + k * n;
    double *cc = e->c + col * p;
    for (int64_t j = 0; j < p; j++) {
        if (!e->ju[j]) { cc[j] = 0.0; continue; }
        if (j == k) { cc[j] = e->xv[j]; continue; }
        if (e->mm[j]) { cc[j] = e->c[(e->mm[j] - 1) * p + k]; continue; }
        cc[j] = el_dot(e->x + j * n, xk, n);
    }
    /* compact copy for the partial (active-set) passes */
    for (int64_t l = 0; l <= col; l++) e->ca[col * p + l] = cc[e->ia[l]];
    for (int64_t l = 0; l < col; l++) e->ca[l * p + col] = e->c[l * p + k];
}

/* returns 1 if converged, 0 if not, -1 if maxit reached */
static int cov_full(elnet_t *e, double ab, double dem) {
    int64_t p = e->p;
    e->nlp++;
    e->dlx = 0.0;
    for (int64_t k = 0; k < p; k++) {
        if (!e->ju[k]) continue;
        double ak = e->a[k];
        double nk = el_update_beta(ak, e->g[k], e->xv[k], ab, dem);
        e->a[k] = nk;
        if (nk == ak) continue;
        if (!e->mm[k]) cov_activate(e, k);
        double d = nk - ak;
        double t = e->xv[k] * d * d;
        if (t > e->dlx) e->dlx = t;
        e->rsq += d * (2.0 * e->g[k] - d * e->xv[k]);
        el_axpy_sub(e->g, e->c + (e->mm[k] - 1) * p, d, p);
    }
    if (e->dlx < e->thr) return 1;
    if (e->nlp > e->maxit) return -1;
    return 0;
}

static int cov_partial(elnet_t *e, double ab, double dem) {
    int64_t p = e->p, nin = e->nin;
    for (int64_t l = 0; l < nin; l++) { e->da[l] = e->a[e->ia[l]]; e->ga[l] = e->g[e->ia[l]]; }
    e->iz = 1;
    int rc = 1;
    for (;;) {
        e->nlp++;
        e->dlx = 0.0;
        for (int64_t l = 0; l < nin; l++) {
            int64_t k = e->ia[l];
            double ak = e->a[k];
            double gk = e->ga[l];
            double nk = el_update_beta(ak, gk, e->xv[k], ab, dem);
            e->a[k] = nk;
            if (nk == ak) continue;
            double d = nk - ak;
            double t = e->xv[k] * d * d;
            if (t > e->dlx) e->dlx = t;
            e->rsq += d * (2.0 * gk - d * e->xv[k]);
            el_axpy_sub(e->ga, e->ca + l * p, d, nin);
        }
        if (e->dlx < e->thr) break;
        if (e->nlp > e->maxit) { rc = -1; break; }
    }
    for (int64_t l = 0; l < nin; l++) e->g[e->ia[l]] = e->ga[l];
    if (rc < 0) return rc;
    /* gradient of the inactive variables: g[j] += sum_l (old - new)_l * c[l][j] */
    memset(e->tmp, 0, sizeof(double) * (size_t)p);
    for (int64_t l = 0; l < nin; l++) {
        e->da[l] -= e->a[e->ia[l]];
        el_axpy_add(e->tmp, e->c + l * p, e->da[l], p);
    }
    for (int64_t j = 0; j < p; j++)
        if (!e->mm[j] && e->ju[j]) e->g[j] += e->tmp[j];
    return 1;
}

static int cov_point(elnet_t *e, double ab, double dem) {
    if (e->iz) { if (cov_partial(e, ab, dem) < 0) return -1; }
    for (;;) {
        int r = cov_full(e, ab, dem);
        if (r < 0) return -1;
        if (r == 1) return 0;
        if (cov_partial(e, ab, dem) < 0) return -1;
    }
}

/* naive method ------------------------------------------------------ */
static int naive_full(elnet_t *e, double ab, double dem, int *kkt) {
    int64_t p = e->p, n = e->n;
    e->nlp++;
    e->dlx = 0.0;
    for (int64_t k = 0; k < p; k++) {
        if (!e->ix[k]) continue;
        const double *xk = e->x + k * n;
        double gk = el_dot(e->y, xk, n);
        double ak = e->a[k];
        double nk = el_update_beta(ak, gk, e->xv[k], ab, dem);
        e->a[k] = nk;
        if (nk == ak) continue;
        if (!e->mm[k]) { e->nin++; e->mm[k] = e->nin; e->ia[e->nin - 1] = k; }
        double d = nk - ak;
        double t = e->xv[k] * d * d;
        if (t > e->dlx) e->dlx = t;
        e->rsq += d * (2.0 * gk - d * e->xv[k]);
        el_axpy_sub(e->y, xk, d, n);
    }
    if (e->dlx < e->thr) {
        int updated = 0;
        for (int64_t k = 0; k < p; k++) {
            if (e->ix[k] || !e->ju[k]) continue;
            e->g[k] = fabs(el_dot(e->y, e->x + k * n, n));
        }
        for (int64_t k = 0; k < p; k++) {
            if (e->ix[k] || !e->ju[k]) continue;
            if (e->g[k] > ab) { e->ix[k] = 1; updated = 1; }
        }
        *kkt = !updated;
        return 1;
    }
    if (e->nlp > e->maxit) return -1;
    return 0;
}

static int naive_partial(elnet_t *e, double ab, double dem) {
    int64_t n = e->n;
    e->iz = 1;
    for (;;) {
        e->nlp++;
        e->dlx = 0.0;
        for (int64_t l = 0; l < e->nin; l++) {
            int64_t k = e->ia[l];
            const double *xk = e->x + k * n;
            double gk = el_dot(e->y, xk, n);
            double ak = e->a[k];
            double nk = el_update_beta(ak, gk, e->xv[k], ab, dem);
            e->a[k] = nk;
            if (nk == ak) continue;
            double d = nk - ak;
            double t = e->xv[k] * d * d;
            if (t > e->dlx) e->dlx = t;
            e->rsq += d * (2.0 * gk - d * e->xv[k]);
            el_axpy_sub(e->y, xk, d, n);
        }
        if (e->dlx < e->thr) return 1;
        if (e->nlp > e->maxit) return -1;
    }
}

static int naive_point(elnet_t *e, double ab, double dem) {
    if (e->iz) { if (naive_partial(e, ab, dem) < 0) return -1; }
    for (;;) {
        int conv_kkt = 0;
        for (;;) {
            if (e->nlp > e->maxit) return -1;
            int kkt = 0;
            int r = naive_full(e, ab, dem, &kkt);
            if (r < 0) return -1;
            if (r == 0) break;
            if (kkt) { conv_kkt = 1; break; }
        }
        if (conv_kkt) return 0;
        if (naive_partial(e, ab, dem) < 0) return -1;
    }
}

int fsg_elnet(int ka, double parm, int64_t n, int64_t p, const double *Xin, int64_t n_all,
             const int64_t *rows, const double *yin, int nlam, double flmin, double thr,
             int64_t maxit, int *lmu_out, double *alm, double *a0, double *beta, double *rsq_out,
             int64_t *nlp_out, const double *ulam) {
    const double sml = 1e-5, eps = 1e-6, big = 9.9e35, rsqmax = 0.999;
    const int mnlam = 5;
    elnet_t e;
    memset(&e, 0, sizeof(e));
    e.n = n; e.p = p; e.thr = thr; e.maxit = maxit;
    *lmu_out = 0; *nlp_out = 0;
    e.x = (double *)malloc(sizeof(double) * (size_t)(p * n > 0 ? p * n : 1));
    e.xv = (double *)calloc((size_t)p + 1, sizeof(double));
    e.ju = (char *)calloc((size_t)p + 1, 1);
    e.a = (double *)calloc((size_t)p + 1, sizeof(double));
    e.g = (double *)calloc((size_t)p + 1, sizeof(double));
    e.y = (double *)malloc(sizeof(double) * (size_t)(n > 0 ? n : 1));
    e.mm = (int64_t *)calloc((size_t)p + 1, sizeof(int64_t));
    e.ia = (int64_t *)calloc((size_t)p + 1, sizeof(int64_t));
    e.da = (double *)calloc((size_t)p + 1, sizeof(double));
    e.ix = (char *)calloc((size_t)p + 1, 1);
    double *xm = (double *)calloc((size_t)p + 1, sizeof(double));
    e.c = ka == 1 ? (double *)malloc(sizeof(double) * (size_t)(p * p > 0 ? p * p : 1)) : NULL;
    e.ca = ka == 1 ? (double *)malloc(sizeof(double) * (size_t)(p * p > 0 ? p * p : 1)) : NULL;
    e.ga = (double *)calloc((size_t)p + 1, sizeof(double));
    e.tmp = (double *)calloc((size_t)p + 1, sizeof(double));
    int jerr = 0;
    double w = 1.0 / (double)n, v = sqrt(w);
    int any = 0;
    for (int64_t j = 0; j < p; j++) {
        const double *src = Xin + j * n_all;
        double *xj = e.x + j * n;
        for (int64_t i = 0; i < n; i++) xj[i] = src[rows ? rows[i] : i];
        char ju = 0;
        for (int64_t i = 1; i < n; i++) if (xj[i] != xj[0]) { ju = 1; break; }
        e.ju[j] = ju;
        if (!ju) continue;
        any = 1;
        double m = 0.0;
        for (int64_t i = 0; i < n; i++) m += xj[i] * w;
        xm[j] = m;
        double ss = 0.0;
        for (int64_t i = 0; i < n; i++) { xj[i] = v * (xj[i] - m); ss += xj[i] * xj[i]; }
        e.xv[j] = ss;
    }
    if (!any) { jerr = 7777; goto done; }
    double ym = 0.0, ys = 0.0;
    for (int64_t i = 0; i < n; i++) ym += yin[i] * w;
    for (int64_t i = 0; i < n; i++) { e.y[i] = v * (yin[i] - ym); ys += e.y[i] * e.y[i]; }
    ys = sqrt(ys);
    if (!(ys > 0.0)) { jerr = 9999; goto done; }
    for (int64_t i = 0; i < n; i++) e.y[i] /= ys;
    for (int64_t j = 0; j < p; j++) {
        if (!e.ju[j]) continue;
        double gj = el_dot(e.x + j * n, e.y, n);
        e.g[j] = ka == 1 ? gj : fabs(gj);
    }
    {
        double omb = 1.0 - parm;
        double alf = 1.0;
        if (flmin < 1.0) {
            double eqs = flmin > eps ? flmin : eps;
            alf = pow(eqs, 1.0 / ((double)nlam - 1.0));
        }
        int mnl = mnlam < nlam ? mnlam : nlam;
        double cur = 0.0;
        int lmu = 0;
        for (int m = 0; m < nlam; m++) {
            double alm0 = cur, almv = cur;
            if (ulam) almv = ulam[m] / ys;       /* user-supplied lambda sequence (decreasing) */
            else if (m > 1) almv *= alf;
            else if (m == 0) almv = big;
            else {
                alm0 = 0.0;
                for (int64_t j = 0; j < p; j++) {
                    if (!e.ju[j]) continue;
                    double t = fabs(e.g[j]);
                    if (t > alm0) alm0 = t;
                }
                alm0 /= (parm > 1e-3 ? parm : 1e-3);
                almv = alm0 * alf;
            }
            cur = almv;
            double dem = almv * omb, ab = almv * parm;
            double rsq0 = e.rsq;
            int r;
            if (ka == 1) r = cov_point(&e, ab, dem);
            else {
                double tlam = parm * (2.0 * almv - alm0);
                for (int64_t k = 0; k < p; k++) {
                    if (e.ix[k] || !e.ju[k]) continue;
                    if (e.g[k] > tlam) e.ix[k] = 1;
                }
                r = naive_point(&e, ab, dem);
            }
            if (r < 0) { jerr = -(m + 1); break; }
            double *bm = beta + (size_t)m * (size_t)p;
            memset(bm, 0, sizeof(double) * (size_t)p);
            int64_t me = 0;
            for (int64_t l = 0; l < e.nin; l++) {
                int64_t k = e.ia[l];
                bm[k] = e.a[k];
                if (e.a[k] != 0.0) me++;
            }
            rsq_out[m] = e.rsq;
            alm[m] = almv;
            lmu = m + 1;
            if (lmu < mnl || flmin >= 1.0 || ulam) continue;
            double prop = e.rsq == 0.0 ? INFINITY : (e.rsq - rsq0) / e.rsq;
            if (me > p + 1 || prop < sml || e.rsq > rsqmax) break;
        }
        for (int k = 0; k < lmu; k++) {
            alm[k] *= ys;
            double *bm = beta + (size_t)k * (size_t)p;
            double s = 0.0;
            /* intercept: accumulate over the active set in order of entry, as glmnet */
            for (int64_t l = 0; l < e.nin; l++) {
                int64_t j = e.ia[l];
                bm[j] *= ys;
            }
            for (int64_t l = 0; l < e.nin; l++) {
                int64_t j = e.ia[l];
                s -= bm[j] * xm[j];
            }
            a0[k] = s + ym;
        }
        *lmu_out = lmu;
        *nlp_out = e.nlp;
    }
done:
    free(e.x); free(e.xv); free(e.ju); free(e.a); free(e.g); free(e.y); free(e.mm); free(e.ia);
    free(e.da); free(e.ix); free(xm); free(e.c); free(e.ca); free(e.ga); free(e.tmp);
    return jerr;
}
