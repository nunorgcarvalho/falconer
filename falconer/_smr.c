/*
 * falconer SMR / HEIDI kernel (plain C).
 *
 * The parts of SMR (Zhu et al. 2016; program `smr` 1.3.1) that are evaluated once per
 * probe and per trait, written to follow the published program's arithmetic step by step
 * (function names of its source in brackets):
 *
 *   fsg_smr_max_abs_id   index of the largest |z| with the program's tie rule  [max_abs_id]
 *   fsg_smr_pchisqsum    upper tail of a weighted sum of 1-df chi-squares: saddle-point
 *                        approximation with Brent's root search                [pchisqsum, psadd]
 *   fsg_smr_heidi        the HEIDI statistic and its p-value for one probe and many traits
 *                        that share the probe's SNPs and LD                    [bxy_hetero3]
 *
 * The eigenvalues of the (m-1) x (m-1) correlation matrix of the deviations are computed
 * here by Householder tridiagonalisation and the implicit QL algorithm (the published
 * program uses Eigen's SelfAdjointEigenSolver; same values to rounding).
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* upper tail of chi-square(1) for n values: erfc(sqrt(x / 2)) */
void fsg_smr_pchisq1(const double *x, int64_t n, double *p) {
    for (int64_t i = 0; i < n; i++) p[i] = erfc(sqrt(x[i] / 2.0));
}

/* ---- [CommFunc::max_abs_id]: a later element replaces the current one when it is larger
 * or smaller by less than 1e-6; the comparison value then becomes that element's. ---- */
int fsg_smr_max_abs_id(const double *z, int64_t n) {
    int id = 0;
    double cmp = fabs(z[0]);
    for (int64_t i = 1; i < n; i++) {
        double t = fabs(z[i]);
        if (cmp - t < 1e-6) { cmp = t; id = (int)i; }
    }
    return id;
}

/* ---- eigenvalues of a symmetric matrix (a: n x n, destroyed; d: n values; e: work n) ---- */
static void tred_values(double *a, int n, double *d, double *e) {
    for (int i = n - 1; i > 0; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(a[i * n + k]);
            if (scale == 0.0) e[i] = a[i * n + l];
            else {
                for (int k = 0; k <= l; k++) { a[i * n + k] /= scale; h += a[i * n + k] * a[i * n + k]; }
                double f = a[i * n + l];
                double g = (f >= 0.0 ? -sqrt(h) : sqrt(h));
                e[i] = scale * g;
                h -= f * g;
                a[i * n + l] = f - g;
                f = 0.0;
                for (int j = 0; j <= l; j++) {
                    g = 0.0;
                    for (int k = 0; k <= j; k++) g += a[j * n + k] * a[i * n + k];
                    for (int k = j + 1; k <= l; k++) g += a[k * n + j] * a[i * n + k];
                    e[j] = g / h;
                    f += e[j] * a[i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    f = a[i * n + j];
                    e[j] = g = e[j] - hh * f;
                    for (int k = 0; k <= j; k++) a[j * n + k] -= (f * e[k] + g * a[i * n + k]);
                }
            }
        } else e[i] = a[i * n + l];
        d[i] = h;
    }
    e[0] = 0.0;
    for (int i = 0; i < n; i++) d[i] = a[i * n + i];
}

static int tql_values(double *d, double *e, int n) {
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    for (int l = 0; l < n; l++) {
        int iter = 0, m;
        do {
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= 2.220446049250313e-16 * dd) break;
            }
            if (m != l) {
                if (iter++ == 200) return 1;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? fabs(r) : -fabs(r)));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; i--) {
                    double f = s * e[i], b = c * e[i];
                    e[i + 1] = (r = hypot(f, g));
                    if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                    s = f / r; c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    d[i + 1] = g + (p = s * r);
                    g = c * r - b;
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p; e[l] = g; e[m] = 0.0;
            }
        } while (m != l);
    }
    return 0;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* eigenvalues in ascending order; returns non-zero when the iteration fails or the input
 * is not finite (the values are then NaN) */
int fsg_smr_eigvals(double *a, int n, double *d, double *e) {
    for (int i = 0; i < n * n; i++)
        if (!isfinite(a[i])) { for (int k = 0; k < n; k++) d[k] = NAN; return 2; }
    if (n == 1) { d[0] = a[0]; return 0; }
    tred_values(a, n, d, e);
    int rc = tql_values(d, e, n);
    if (rc) { for (int k = 0; k < n; k++) d[k] = NAN; return rc; }
    qsort(d, (size_t)n, sizeof(double), cmp_double);
    return 0;
}

/* ---- [StatFunc::pnorm]: upper tail, Abramowitz & Stegun 26.2.17 as in the program ---- */
static double smr_pnorm(double x) {
    double z = x > 0 ? -x : x;
    const double sqrt2pi = 2.50662827463;
    double t0 = 1 / (1 + 0.2316419 * fabs(z));
    double z1 = exp(-0.5 * z * z) / sqrt2pi;
    double p0 = z1 * t0 * (0.31938153 + t0 * (-0.356563782 + t0 * (1.781477937 + t0 * (-1.821255978 + 1.330274429 * t0))));
    return x >= 0 ? p0 : 1.0 - p0;
}

static double K_(double zeta, const double *lam, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += log(1.0 - 2.0 * zeta * lam[i]);
    return -0.5 * s;
}
static double Kp_(double zeta, const double *lam, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += lam[i] / (1.0 - 2.0 * zeta * lam[i]);
    return s;
}
static double Kpp_(double zeta, const double *lam, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) { double t = lam[i] / (1.0 - 2.0 * zeta * lam[i]); s += t * t; }
    return 2.0 * s;
}

/* [StatFunc::Brents_Kp_min_x] */
static double brent(const double *lam, int n, double x, double lower, double upper, double tol) {
    double a = lower, b = upper, c = 0, d = 1.7976931348623157E+308;
    double fa = Kp_(a, lam, n) - x, fb = Kp_(b, lam, n) - x, fc = 0, s = 0, fs = 0;
    if (fa * fb >= 0) return fa < fb ? a : b;
    if (fabs(fa) < fabs(fb)) { double t = a; a = b; b = t; t = fa; fa = fb; fb = t; }
    c = a; fc = fa;
    int mflag = 1, i = 0;
    while (!(fb == 0) && (fabs(a - b) > tol)) {
        if ((fa != fc) && (fb != fc))
            s = a * fb * fc / (fa - fb) / (fa - fc) + b * fa * fc / (fb - fa) / (fb - fc) + c * fa * fb / (fc - fa) / (fc - fb);
        else
            s = b - fb * (b - a) / (fb - fa);
        double tmp2 = (3 * a + b) / 4;
        if ((!(((s > tmp2) && (s < b)) || ((s < tmp2) && (s > b)))) || (mflag && (fabs(s - b) >= (fabs(b - c) / 2))) ||
            (!mflag && (fabs(s - b) >= (fabs(c - d) / 2)))) {
            s = (a + b) / 2; mflag = 1;
        } else {
            if ((mflag && (fabs(b - c) < tol)) || (!mflag && (fabs(c - d) < tol))) { s = (a + b) / 2; mflag = 1; }
            else mflag = 0;
        }
        fs = Kp_(s, lam, n) - x;
        d = c; c = b; fc = fb;
        if (fa * fs < 0) { b = s; fb = fs; } else { a = s; fa = fs; }
        if (fabs(fa) < fabs(fb)) { double t = a; a = b; b = t; t = fa; fa = fb; fb = t; }
        i++;
        if (i > 1000) return upper + 10;
    }
    return b;
}

/* [StatFunc::psadd]; lam is overwritten (scaled by its maximum).  2.0 = "not usable". */
static double psadd(double x, double *lam, int n) {
    double d = lam[0], m, sum = 0.0;
    for (int i = 1; i < n; i++) if (lam[i] > d) d = lam[i];
    if (d <= 0.0) return 2.0;
    for (int i = 0; i < n; i++) lam[i] /= d;
    x = x / d;
    m = lam[0];
    double mx = lam[0];
    for (int i = 0; i < n; i++) { if (lam[i] < m) m = lam[i]; if (lam[i] > mx) mx = lam[i]; sum += lam[i]; }
    double lmin;
    if (m < 0.0) lmin = 0.499995 / m;
    else if (x > sum) lmin = -0.01;
    else lmin = -0.5 * (double)n / x;
    double lmax = 0.499995 / mx;
    double hz = brent(lam, n, x, lmin, lmax, 1e-08);
    if (hz > lmax + 9) return 2.0;
    double sign = (hz < 0.0) ? -1.0 : 1.0;
    double w = sign * sqrt(2 * (hz * x - K_(hz, lam, n)));
    double v = hz * sqrt(Kpp_(hz, lam, n));
    if (fabs(hz) < 1e-04) return 2.0;
    return smr_pnorm(w + log(v / w) / w);
}

/*
 * [StatFunc::pchisqsum].  Returns the saddle-point p-value.  When the program falls back on
 * the Satterthwaite approximation (psadd > 1) the return value is -1 and aux[0], aux[1]
 * receive the argument and the degrees of freedom of the chi-square whose upper tail is the
 * answer (aux[0] = NaN when the program would return 2.0); the caller evaluates it.
 * lam is not modified.
 */
double fsg_smr_pchisqsum(double x, const double *lam, int n, double *aux) {
    double buf[64], *w = n <= 64 ? buf : (double *)malloc(sizeof(double) * (size_t)n);
    memcpy(w, lam, sizeof(double) * (size_t)n);
    double p = psadd(x, w, n);
    if (w != buf) free(w);
    /* a NaN saddle point (x = 0, extreme x) is "not usable" too: !(p <= 1) catches it */
    if (!(p <= 1.0)) {
        double sum = 0.0, sq = 0.0;
        for (int i = 0; i < n; i++) { sum += lam[i]; sq += lam[i] * lam[i]; }
        if (fabs(sum - 0.0) < 2.220446049250313e-16) { aux[0] = NAN; aux[1] = NAN; }
        else { aux[0] = x / (sq / sum); aux[1] = sum * sum / sq; }
        return -1.0;
    }
    return p;
}

/*
 * [bxy_hetero3] for one probe and T traits.
 *   m        SNPs in the test (the top SNP included), m >= 2
 *   C        m x m correlations of the SNPs (signed r)
 *   bxz, zxz eQTL effects and z-scores of the SNPs (length m)
 *   byz,seyz GWAS effects and standard errors, T x m (row = trait)
 *   p        T values: p-value as the program computes it (rounded to single precision by
 *            the caller); -1 = Satterthwaite fallback, see aux (T x 2); NaN when not finite
 *   work     at least 2 m^2 + 6 m doubles
 */
void fsg_smr_heidi(int m, const double *C, const double *bxz, const double *zxz, int T,
                   const double *byz, const double *seyz, double *p, double *aux, double *work) {
    int k = m - 1;
    int maxid = fsg_smr_max_abs_id(zxz, m);
    double *cov = work, *vd = work + (size_t)m * m, *bxy = vd + (size_t)m * m, *a = bxy + m, *c = a + m,
           *lam = c + m, *e = lam + m;
    for (int t = 0; t < T; t++) {
        const double *by = byz + (size_t)t * m, *sy = seyz + (size_t)t * m;
        for (int i = 0; i < m; i++) bxy[i] = by[i] / bxz[i];
        /* [est_cov_bxy] */
        for (int i = 0; i < m; i++)
            for (int j = 0; j < m; j++) {
                double bb = bxy[i] * bxy[j], zz = zxz[i] * zxz[j];
                cov[i * m + j] = C[i * m + j] * ((sy[i] * sy[j]) / (bxz[i] * bxz[j]) + bb / zz) - bb / (zz * zz);
            }
        double tmp1 = cov[maxid * m + maxid];
        double sumchi = 0.0;
        int ii = 0;
        for (int i = 0; i < m; i++) {
            if (i == maxid) continue;
            int jj = 0;
            for (int j = 0; j < m; j++) {
                if (j == maxid) continue;
                vd[ii * k + jj] = tmp1 + cov[i * m + j] - cov[maxid * m + j] - cov[maxid * m + i];
                jj++;
            }
            vd[ii * k + ii] += 1e-8;
            double var = tmp1 + cov[i * m + i] - 2 * cov[maxid * m + i] + 1e-8;
            double dev = bxy[maxid] - bxy[i];
            sumchi += dev * dev / var;
            a[ii] = vd[ii * k + ii];
            ii++;
        }
        for (int i = 0; i < k; i++)
            for (int j = 0; j < k; j++) cov[i * k + j] = vd[i * k + j] / sqrt(a[i] * a[j]);
        if (fsg_smr_eigvals(cov, k, lam, e)) { p[t] = NAN; aux[2 * t] = aux[2 * t + 1] = NAN; continue; }
        p[t] = fsg_smr_pchisqsum(sumchi, lam, k, aux + 2 * t);
    }
    (void)c;
}
