/*
 * Pairwise log-sum-exp for colocalisation:  S[i, j] = log sum_k exp(A[i, k] + B[j, k]).
 *
 * coloc evaluates this (and everything derived from it) one credible-set pair at a time in
 * an R loop.  Here all pairs are done at once: with a_i = max_k A[i, k], b_j = max_k B[j, k],
 *     S[i, j] = a_i + b_j + log( E_A E_B' )[i, j],   E_A = exp(A - a),  E_B = exp(B - b),
 * which is one matrix product (BLAS dgemm) for all pairs.  The product is exact to rounding
 * unless every term underflows (two sets with no common support); those pairs
 * (product < 1e-200) are recomputed directly with the maximum taken over a + b.
 */
#define USE_FC_LEN_T
#include <R.h>
#include <Rinternals.h>
#include <R_ext/BLAS.h>
#include <float.h>
#include <math.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifndef FCONE
#define FCONE
#endif
#include "../../../falconer/_vexp.h"

static double pair_exact(const double *a, const double *b, int p)
{
    return fm_pair_logsumexp(a, b, p);
}

/* A: r1 x p, B: r2 x p (R matrices, rows = credible sets).  Returns r1 x r2. */
SEXP fm_pair_logsum(SEXP A_, SEXP B_, SEXP nthreads_)
{
    const int r1 = nrows(A_), r2 = nrows(B_), p = ncols(A_);
    if (ncols(B_) != p) error("falconer: column mismatch");
    int nthreads = asInteger(nthreads_);
#ifdef _OPENMP
    if (nthreads < 1) nthreads = omp_get_max_threads();
#else
    nthreads = 1;
#endif
    const double *A = REAL(A_), *B = REAL(B_);
    /* row-major copies, and their exponentials relative to the row maxima */
    double *Ar = (double *)R_alloc((size_t)r1 * p, sizeof(double));
    double *Br = (double *)R_alloc((size_t)r2 * p, sizeof(double));
    double *EA = (double *)R_alloc((size_t)r1 * p, sizeof(double));   /* p x r1 column-major */
    double *EB = (double *)R_alloc((size_t)r2 * p, sizeof(double));
    double *ma = (double *)R_alloc(r1, sizeof(double)), *mb = (double *)R_alloc(r2, sizeof(double));
    for (int i = 0; i < r1; i++) {
        double m = -INFINITY;
        for (int k = 0; k < p; k++) { const double v = A[i + (size_t)k * r1]; Ar[(size_t)i * p + k] = v; if (v > m) m = v; }
        ma[i] = m;
        fm_expv(Ar + (size_t)i * p, p, m, EA + (size_t)i * p);
    }
    for (int j = 0; j < r2; j++) {
        double m = -INFINITY;
        for (int k = 0; k < p; k++) { const double v = B[j + (size_t)k * r2]; Br[(size_t)j * p + k] = v; if (v > m) m = v; }
        mb[j] = m;
        fm_expv(Br + (size_t)j * p, p, m, EB + (size_t)j * p);
    }
    SEXP out = PROTECT(allocMatrix(REALSXP, r1, r2));
    double *S = REAL(out), one = 1.0, zero = 0.0;
    /* EA, EB hold rows contiguously = p x r column-major: S = EA' EB */
    F77_CALL(dgemm)("T", "N", &r1, &r2, &p, &one, EA, &p, EB, &p, &zero, S, &r1 FCONE FCONE);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16) num_threads(nthreads) if ((double)r1 * r2 > 256)
#endif
    for (int j = 0; j < r2; j++)
        for (int i = 0; i < r1; i++) {
            const double s = S[i + (size_t)j * r1];
            if (s > 1e-200 && R_FINITE(ma[i]) && R_FINITE(mb[j])) S[i + (size_t)j * r1] = ma[i] + mb[j] + log(s);
            else S[i + (size_t)j * r1] = pair_exact(Ar + (size_t)i * p, Br + (size_t)j * p, p);
        }
    UNPROTECT(1);
    return out;
}
