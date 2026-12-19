/*
 * falconer magma kernel (plain C): upper tail probability of a positive weighted sum of
 * independent chi-square(1) variables,  Q = sum_i lambda_i X_i^2,  P(Q > q).
 *
 * This is the null distribution of the SNP-wise mean gene statistic (sum of squared SNP
 * Z-scores; lambda = eigenvalues of the LD matrix of the gene's SNPs).
 *
 * Method.  With K(s) = -1/2 sum log(1 - 2 lambda_i s) the cumulant generating function,
 *
 *     P(Q > q) = 1/(2 pi i)  int_{c - i inf}^{c + i inf}  exp(K(s) - s q) / s  ds      (0 < c < 1 / (2 max lambda))
 *
 * (for c < 0 the same integral equals P(Q > q) - 1).  The line of integration is put
 * through the saddle point c = s^, K'(s^) = q.  On that line the integrand is
 * exp(K(c) - c q) times a function of order one whose phase is stationary at the real
 * axis, so the tiny factor comes out of the integral and the result keeps its RELATIVE
 * accuracy however small the probability is (Imhof's formula, which is the same integral
 * on the line c = 0, loses all digits once P is below the quadrature tolerance).
 * With s = c + i t,  a_i = 2 lambda_i / (1 - 2 lambda_i c):
 *
 *     P = [c < 0] + exp(K(c) - c q) / pi * int_0^inf rho(t) (c cos th + t sin th) / (c^2 + t^2) dt
 *     rho(t) = prod (1 + a_i^2 t^2)^(-1/4),      th(t) = 1/2 sum atan(a_i t) - q t
 *
 * Quadrature: 16-point Gauss-Legendre panels.  A panel is at most as wide as the distance
 * to the nearest singularity of the integrand allows, never spans more than 8 radians of
 * phase, and grows in proportion to t.  The oscillating algebraic tail beyond the last
 * panel is replaced by the first two terms of its asymptotic expansion, and integration
 * stops when the third term is below the tolerance.
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>

static const double GLX[8] = {0.0950125098376374401853193, 0.2816035507792589132304605, 0.4580167776572273863424194,
                              0.6178762444026437484466718, 0.7554044083550030338951012, 0.8656312023878317438804679,
                              0.9445750230732325760779884, 0.9894009349916499325961542};
static const double GLW[8] = {0.1894506104550684962853967, 0.1826034150449235888667637, 0.1691565193950025381893121,
                              0.1495959888165767320815017, 0.1246289712555338720524763, 0.0951585116824927848099251,
                              0.0622535239386478928628438, 0.0271524594117540948517806};

/*
 * The integrand at the 16 nodes of a panel.  prod (1 - i a_j t) is accumulated as a complex
 * product (no atan / log per term); its square root is taken once, on the branch followed by
 * counting the turns of the product around the origin (every factor turns it clockwise by
 * less than a quarter turn, so a turn is complete when the imaginary part comes back from
 * negative to non-negative).
 */
#define NN 16
static void panel_values(const double *a, int n, double c, double q, const double *t, double *f) {
    double re[NN], im[NN], ls[NN];
    int wind[NN];
    for (int k = 0; k < NN; k++) { re[k] = 1.0; im[k] = 0.0; ls[k] = 0.0; wind[k] = 0; }
    for (int i = 0; i < n; i++) {
        double ai = a[i];
        for (int k = 0; k < NN; k++) {
            double u = ai * t[k];
            double nr = re[k] + u * im[k], ni = im[k] - u * re[k];
            wind[k] += (im[k] < 0.0) & (ni >= 0.0);
            re[k] = nr; im[k] = ni;
        }
        if ((i & 3) == 3) {
            for (int k = 0; k < NN; k++) {
                double m = fabs(re[k]) + fabs(im[k]);
                if (m > 1e60) { re[k] *= 1e-60; im[k] *= 1e-60; ls[k] += 138.15510557964274; }
            }
        }
    }
    for (int k = 0; k < NN; k++) {
        double r = hypot(re[k], im[k]);
        double cr = re[k] / r;
        double cs = sqrt(0.5 * (1.0 + cr)), sn = sqrt(0.5 * (1.0 - cr));
        if (im[k] < 0.0) sn = -sn;
        /* (prod)^(-1/2) = rho * (cs - i sn) * (-1)^wind */
        double rho = exp(-0.5 * (log(r) + ls[k]));
        if (wind[k] & 1) rho = -rho;
        double er = rho * cs, ei = -rho * sn;
        double cq = cos(q * t[k]), sq = sin(q * t[k]);
        double Er = er * cq + ei * sq, Ei = ei * cq - er * sq;          /* times exp(-i q t) */
        f[k] = (Er * c + Ei * t[k]) / (c * c + t[k] * t[k]);
    }
}

/* at t: rho, theta, theta', theta'', rho'/rho */
static inline void envelope(const double *a, int n, double q, double t, double *rho, double *th, double *dth,
                            double *d2th, double *dlr) {
    double lr = 0.0, s = -q * t, d = -q, d2 = 0.0, dl = 0.0;
    for (int i = 0; i < n; i++) {
        double u = a[i] * t, v = 1.0 / (1.0 + u * u);
        lr += log1p(u * u);
        s += 0.5 * atan(u);
        d += 0.5 * a[i] * v;
        d2 -= a[i] * a[i] * u * v * v;
        dl -= 0.5 * a[i] * u * v;
    }
    *rho = exp(-0.25 * lr); *th = s; *dth = d; *d2th = d2; *dlr = dl;
}

/* theta' only */
static inline double dtheta(const double *a, int n, double q, double t) {
    double d = -q;
    for (int i = 0; i < n; i++) { double u = a[i] * t; d += 0.5 * a[i] / (1.0 + u * u); }
    return d;
}

/*
 * lam: n positive weights; a: work space of n doubles.  Returns P(Q > q); *status = 0 ok,
 * 1 = panel limit reached (result less accurate than tol), 2 = invalid input.
 */
double fm_wchisq_sf1(const double *lam, int n, double q, double tol, double *a, int *status) {
    *status = 0;
    if (n <= 0 || !(q == q)) { *status = 2; return NAN; }
    if (q <= 0.0) return 1.0;
    double lmax = 0.0, lmin = INFINITY, mu = 0.0, v2 = 0.0;
    for (int i = 0; i < n; i++) {
        if (!(lam[i] > 0.0)) { *status = 2; return NAN; }
        if (lam[i] > lmax) lmax = lam[i];
        if (lam[i] < lmin) lmin = lam[i];
        mu += lam[i]; v2 += 2.0 * lam[i] * lam[i];
    }
    /* tiny q: P(S <= q) <= P(lmin chi2_n <= q) < q / lmin is below double resolution, and the
     * saddle point would underflow (NaN for q below ~1e-110) */
    if (n >= 2 && q <= 1e-30 * lmin) return 1.0;
    double sigma = sqrt(v2);
    /* saddle point: K'(s) = sum lam / (1 - 2 lam s) = q, increasing in s on (-inf, 1 / (2 lmax)) */
    double lo, hi, s;
    if (q > mu) {
        lo = 0.0; hi = 0.5 / lmax;
        s = (q - mu) / (v2 + 2.0 * lmax * (q - mu));
    } else {
        hi = 0.0; lo = -1.0 / sigma;
        for (int it = 0; it < 200; it++) {
            double f = -q;
            for (int i = 0; i < n; i++) f += lam[i] / (1.0 - 2.0 * lam[i] * lo);
            if (f < 0.0) break;
            lo *= 2.0;
        }
        s = (q - mu) / v2;
        if (s <= lo) s = 0.5 * lo;
    }
    for (int it = 0; it < 200; it++) {
        double f = -q, df = 0.0;
        for (int i = 0; i < n; i++) {
            double r = lam[i] / (1.0 - 2.0 * lam[i] * s);
            f += r; df += 2.0 * r * r;
        }
        if (f > 0.0) hi = s; else lo = s;
        if (fabs(f) <= 1e-13 * q) break;
        double sn = s - f / df;
        if (!(sn > lo && sn < hi)) sn = 0.5 * (lo + hi);
        if (fabs(sn - s) <= 1e-15 * fabs(s) || hi - lo <= 1e-16 * fabs(hi)) { s = sn; break; }
        s = sn;
    }
    /* near the mean the saddle point approaches the pole at 0: stay half a standard
       deviation (in units of 1 / sigma) away from it; any c in the strip is exact */
    double c = s, cmin = 0.5 / sigma;
    if (fabs(c) < cmin) c = (q >= mu) ? cmin : -cmin;
    double Kc = 0.0, amax = 0.0, a2 = 0.0;
    for (int i = 0; i < n; i++) {
        double d = 1.0 - 2.0 * lam[i] * c;
        Kc -= 0.5 * log(d);
        a[i] = 2.0 * lam[i] / d;
        if (a[i] > amax) amax = a[i];
        a2 += a[i] * a[i];
    }
    double tau = 1.0 / sqrt(0.5 * a2);
    double w0 = 1.5 / amax;
    if (3.0 * tau < w0) w0 = 3.0 * tau;
    if (1.5 * fabs(c) < w0) w0 = 1.5 * fabs(c);
    double T = 0.0, I = 0.0, tail = 0.0;
    double rho, th, dth, d2th, dlr, t[NN], f[NN];
    double dth_prev = fabs(dtheta(a, n, q, 0.0));
    long panel = 0, maxpanel = 4000000;
    for (;; panel++) {
        if (panel >= maxpanel) { *status = 1; break; }
        double w = 0.7 * T;
        if (w < w0) w = w0;
        /* at most 8 radians of phase per panel: |theta'| is largest at one of the two ends */
        for (int k = 0; k < 3; k++) {
            double m = fabs(dtheta(a, n, q, T + w));
            if (dth_prev > m) m = dth_prev;
            if (m * w <= 8.0) break;
            w = 8.0 / m;
        }
        double mid = T + 0.5 * w, half = 0.5 * w, sum = 0.0;
        for (int k = 0; k < 8; k++) { t[k] = mid - half * GLX[k]; t[8 + k] = mid + half * GLX[k]; }
        panel_values(a, n, c, q, t, f);
        for (int k = 0; k < 8; k++) sum += GLW[k] * (f[k] + f[8 + k]);
        I += half * sum;
        T += w;
        dth_prev = fabs(dtheta(a, n, q, T));
        if (T * dth_prev > 10.0 && T > 6.0 * tau) {
            envelope(a, n, q, T, &rho, &th, &dth, &d2th, &dlr);
            if (rho == 0.0) { tail = 0.0; break; }
            /* int_T^inf A e^{i th} dt = e^{i th} [ i A / th' - (A' th' - A th'') / th'^3 + ... ],  A = rho / (c + i t) */
            double den = c * c + T * T;
            double Ar = rho * c / den, Ai = -rho * T / den;                /* A */
            double gr = dlr - T / den, gi = -c / den;                       /* A' / A = rho'/rho - i / (c + i T) */
            double Apr = Ar * gr - Ai * gi, Api = Ar * gi + Ai * gr;        /* A' */
            double Br = -(Apr * dth - Ar * d2th) / (dth * dth * dth) - Ai / dth;
            double Bi = -(Api * dth - Ai * d2th) / (dth * dth * dth) + Ar / dth;
            tail = Br * cos(th) - Bi * sin(th);
            double g = (1.0 + 0.5 * n) / (T * fabs(dth));
            double next = rho / (T * fabs(dth)) * g * g;
            if (next <= tol * fabs(I + tail)) break;
        }
    }
    double p = exp(Kc - c * q) * (I + tail) / M_PI;
    if (c < 0.0) p += 1.0;
    if (p < 0.0) p = 0.0;
    if (p > 1.0) p = 1.0;
    return p;
}

/* nq statistics against one set of weights; work: n doubles; returns the worst status */
int fm_wchisq_sf(const double *lam, int n, const double *q, int nq, double tol, double *work, double *p) {
    int worst = 0, st;
    for (int k = 0; k < nq; k++) {
        p[k] = fm_wchisq_sf1(lam, n, q[k], tol, work, &st);
        if (st > worst) worst = st;
    }
    return worst;
}
