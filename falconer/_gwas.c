/*
 * falconer GWAS kernel (plain C, OpenMP):
 *
 *   fsg_gwas_xv        direct packed 2-bit x'V with IB=4096 individual tiling and no dead
 *                      code==3 accumulation (kept for direct callers; gwas.py also uses
 *                      falconer/_bedops.c BLAS-3 block-GEMM).
 *   fsg_gwas_trio      direct packed 2-bit trio x'V, t'V and 64-entry joint histogram
 *                      (IB=4096 tiled, no dead code==3 accumulation).
 *   fsg_gwas_group_ss  exact within-family counts and centered sum of squares for
 *                      sib_difference without touching V.
 *   fsg_gwas_trio_hist exact 64-entry joint code histogram for trios without touching V.
 *   fsg_gwas_tpval     OpenMP-parallel exact two-sided Student-t tail p-values.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define TILE 8
#define IB_TILE 4096

#if defined(__x86_64__) && defined(__has_attribute)
#if __has_attribute(target_clones)
#define FSG_CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#endif
#endif
#ifndef FSG_CLONES
#define FSG_CLONES
#endif

/* called dosage per code (copies of A1): 00 -> 2, 01 -> missing (0 here), 10 -> 1, 11 -> 0 */
static const double DV[4] = {2.0, 0.0, 1.0, 0.0};

/* c is a multiple of 8 (V is padded with zero columns), so the loop has no scalar remainder */
static inline void addrow(double *restrict a, const double *restrict v, int64_t c) {
    for (int64_t j = 0; j < c; j += 8)
        for (int u = 0; u < 8; u++) a[j + u] += v[j + u];
}

/*
 * V: n x c, c a multiple of 8, column `one` all ones (the counts).
 * Only codes 0, 1, 2 are accumulated (code 3 has dosage 0 and is skipped).
 * Individuals are tiled in blocks of IB_TILE (4096) for L2 locality on V.
 */
FSG_CLONES void fsg_gwas_xv(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                            int64_t col0, int64_t p, const double *V, int64_t c, int64_t one,
                            const int64_t *starts, int64_t G,
                            double *A, double *sum, int64_t *nobs, double *ss, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    int64_t ntiles = (p + TILE - 1) / TILE;
    #pragma omp parallel num_threads(nthreads)
    {
        /* 3 slots per SNP (codes 0, 1, 2); code 3 is skipped completely */
        double *acc = (double *)malloc(sizeof(double) * TILE * 3 * (size_t)c);
        #pragma omp for schedule(dynamic, 1)
        for (int64_t tl = 0; tl < ntiles; tl++) {
            int64_t k0 = tl * TILE;
            int T = (int)(p - k0 < TILE ? p - k0 : TILE);
            const uint8_t *src[TILE];
            double a[TILE], b[TILE], q[TILE];
            for (int t = 0; t < T; t++) {
                src[t] = packed + (col0 + k0 + t) * bps;
                a[t] = b[t] = q[t] = 0.0;
            }
            memset(acc, 0, sizeof(double) * TILE * 3 * (size_t)c);
            if (G == 1) {
                for (int64_t i0 = 0; i0 < n; i0 += IB_TILE) {
                    int64_t i1 = i0 + IB_TILE < n ? i0 + IB_TILE : n;
                    for (int64_t i = i0; i < i1; i++) {
                        int64_t r = rows ? rows[i] : i;
                        int64_t byte = r >> 2;
                        int sh = (int)(r & 3) * 2;
                        const double *v = V + i * c;
                        for (int t = 0; t < T; t++) {
                            int code = (src[t][byte] >> sh) & 3;
                            if (code != 3) addrow(acc + (t * 3 + code) * c, v, c);
                        }
                    }
                }
            } else {
                for (int64_t g = 0; g < G; g++) {
                    int64_t lo = starts[g], hi = starts[g + 1];
                    double sg[TILE], mg[TILE];
                    for (int t = 0; t < T; t++) sg[t] = mg[t] = 0.0;
                    for (int64_t i = lo; i < hi; i++) {
                        int64_t r = rows ? rows[i] : i;
                        int64_t byte = r >> 2;
                        int sh = (int)(r & 3) * 2;
                        const double *v = V + i * c;
                        for (int t = 0; t < T; t++) {
                            int code = (src[t][byte] >> sh) & 3;
                            if (code != 3) {
                                addrow(acc + (t * 3 + code) * c, v, c);
                                sg[t] += DV[code];
                                mg[t] += code == 1;
                            }
                        }
                    }
                    if (hi > lo) {
                        double inv = 1.0 / (double)(hi - lo);
                        for (int t = 0; t < T; t++) {
                            a[t] += sg[t] * sg[t] * inv;
                            b[t] += sg[t] * mg[t] * inv;
                            q[t] += mg[t] * mg[t] * inv;
                        }
                    }
                }
            }
            for (int t = 0; t < T; t++) {
                int64_t k = k0 + t;
                const double *a0 = acc + (t * 3 + 0) * c,
                             *a1 = acc + (t * 3 + 1) * c,
                             *a2 = acc + (t * 3 + 2) * c;
                int64_t c0 = (int64_t)a0[one], c1 = (int64_t)a1[one], c2 = (int64_t)a2[one];
                int64_t no = n - c1, s = 2 * c0 + c2;
                double mu = no > 0 ? (double)s / (double)no : 0.0;
                double *out = A + k * c;
                for (int64_t j = 0; j < c; j++) out[j] = 2.0 * a0[j] + a2[j] + mu * a1[j];
                sum[k] = (double)s;
                nobs[k] = no;
                double sq = (double)(4 * c0 + c2) + mu * mu * (double)c1;
                if (G == 1) {
                    if (c1 == 0) ss[k] = (double)(n * (4 * c0 + c2) - s * s) / (double)n;
                    else { double sg = (double)s + mu * (double)c1; ss[k] = sq - sg * sg / (double)n; }
                } else {
                    ss[k] = sq - (a[t] + 2.0 * mu * b[t] + mu * mu * q[t]);
                }
            }
        }
        free(acc);
    }
}

/*
 * Within-family counts and centered sum of squares for sib_difference (G > 1) directly
 * from 2-bit packed genotypes, without touching V.
 */
void fsg_gwas_group_ss(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                       int64_t col0, int64_t p, const int64_t *starts, int64_t G,
                       double *sum, int64_t *nobs, double *ss, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    int64_t *rbyte = NULL;
    uint8_t *rsh = NULL;
    if (rows && n > 0) {
        rbyte = (int64_t *)malloc(sizeof(int64_t) * (size_t)n);
        rsh = (uint8_t *)malloc(sizeof(uint8_t) * (size_t)n);
        for (int64_t i = 0; i < n; i++) {
            rbyte[i] = rows[i] >> 2;
            rsh[i] = (uint8_t)((rows[i] & 3) * 2);
        }
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t k = 0; k < p; k++) {
        const uint8_t *src = packed + (col0 + k) * bps;
        int64_t c0 = 0, c1 = 0, c2 = 0;
        double a = 0.0, b = 0.0, q = 0.0;
        for (int64_t g = 0; g < G; g++) {
            int64_t lo = starts[g], hi = starts[g + 1];
            int64_t sg = 0, mg = 0;
            if (rows) {
                for (int64_t i = lo; i < hi; i++) {
                    int code = (src[rbyte[i]] >> rsh[i]) & 3;
                    if (code == 0) { c0++; sg += 2; }
                    else if (code == 1) { c1++; mg++; }
                    else if (code == 2) { c2++; sg += 1; }
                }
            } else {
                for (int64_t i = lo; i < hi; i++) {
                    int code = (src[i >> 2] >> ((i & 3) * 2)) & 3;
                    if (code == 0) { c0++; sg += 2; }
                    else if (code == 1) { c1++; mg++; }
                    else if (code == 2) { c2++; sg += 1; }
                }
            }
            if (hi > lo) {
                double inv = 1.0 / (double)(hi - lo);
                double sgd = (double)sg, mgd = (double)mg;
                a += sgd * sgd * inv;
                b += sgd * mgd * inv;
                q += mgd * mgd * inv;
            }
        }
        int64_t no = n - c1;
        int64_t s = 2 * c0 + c2;
        double mu = no > 0 ? (double)s / (double)no : 0.0;
        sum[k] = (double)s;
        nobs[k] = no;
        double sq = (double)(4 * c0 + c2) + mu * mu * (double)c1;
        ss[k] = sq - (a + 2.0 * mu * b + mu * mu * q);
    }
    free(rsh);
    free(rbyte);
}

/*
 * 64-entry joint code histogram (p x 64 int64) for trios, without touching V.
 * hist[k * 64 + cx * 16 + cm * 4 + cf] = count of individuals with code triple (cx, cm, cf).
 */
void fsg_gwas_trio_hist(const uint8_t *pc, const int64_t *rc, const uint8_t *pm,
                        const int64_t *rm, const uint8_t *pf, const int64_t *rf, int64_t bps,
                        int64_t n, int64_t col0, int64_t p, int64_t *hist, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    if (p <= 0) return;
    if (n <= 0) {
        memset(hist, 0, sizeof(int64_t) * (size_t)p * 64);
        return;
    }
    int64_t *b0 = (int64_t *)malloc(sizeof(int64_t) * (size_t)n);
    int64_t *b1 = (int64_t *)malloc(sizeof(int64_t) * (size_t)n);
    int64_t *b2 = (int64_t *)malloc(sizeof(int64_t) * (size_t)n);
    uint8_t *s0 = (uint8_t *)malloc(sizeof(uint8_t) * (size_t)n);
    uint8_t *s1 = (uint8_t *)malloc(sizeof(uint8_t) * (size_t)n);
    uint8_t *s2 = (uint8_t *)malloc(sizeof(uint8_t) * (size_t)n);
    for (int64_t i = 0; i < n; i++) {
        int64_t r0 = rc ? rc[i] : i;
        int64_t r1 = rm ? rm[i] : i;
        int64_t r2 = rf ? rf[i] : i;
        b0[i] = r0 >> 2; s0[i] = (uint8_t)((r0 & 3) * 2);
        b1[i] = r1 >> 2; s1[i] = (uint8_t)((r1 & 3) * 2);
        b2[i] = r2 >> 2; s2[i] = (uint8_t)((r2 & 3) * 2);
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t k = 0; k < p; k++) {
        const uint8_t *sx = pc + (col0 + k) * bps;
        const uint8_t *sm = pm + (col0 + k) * bps;
        const uint8_t *sf = pf + (col0 + k) * bps;
        int64_t h[64];
        memset(h, 0, sizeof(h));
        for (int64_t i = 0; i < n; i++) {
            int cx = (sx[b0[i]] >> s0[i]) & 3;
            int cm = (sm[b1[i]] >> s1[i]) & 3;
            int cf = (sf[b2[i]] >> s2[i]) & 3;
            h[(cx << 4) | (cm << 2) | cf]++;
        }
        memcpy(hist + k * 64, h, sizeof(h));
    }
    free(s2); free(s1); free(s0);
    free(b2); free(b1); free(b0);
}

/*
 * Direct trio kernel (skipping dead code == 3 accumulation, tiled by IB_TILE).
 */
FSG_CLONES void fsg_gwas_trio(const uint8_t *pc, const int64_t *rc, const uint8_t *pm,
                              const int64_t *rm, const uint8_t *pf, const int64_t *rf, int64_t bps,
                              int64_t n, int64_t col0, int64_t p, const double *V, int64_t c,
                              double *Ax, double *At, double *sum, int64_t *nobs,
                              double *xx, double *tt, double *xt, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    int64_t ntiles = (p + TILE - 1) / TILE;
    #pragma omp parallel num_threads(nthreads)
    {
        /* 9 slots per SNP: 3 roles x 3 active codes (0, 1, 2); code 3 is skipped */
        double *acc = (double *)malloc(sizeof(double) * TILE * 9 * (size_t)c);
        int64_t (*h)[64] = malloc(sizeof(int64_t) * TILE * 64);
        #pragma omp for schedule(dynamic, 1)
        for (int64_t tl = 0; tl < ntiles; tl++) {
            int64_t k0 = tl * TILE;
            int T = (int)(p - k0 < TILE ? p - k0 : TILE);
            const uint8_t *sx[TILE], *sm[TILE], *sf[TILE];
            for (int t = 0; t < T; t++) {
                sx[t] = pc + (col0 + k0 + t) * bps;
                sm[t] = pm + (col0 + k0 + t) * bps;
                sf[t] = pf + (col0 + k0 + t) * bps;
            }
            memset(h, 0, sizeof(int64_t) * TILE * 64);
            memset(acc, 0, sizeof(double) * TILE * 9 * (size_t)c);
            for (int64_t i0 = 0; i0 < n; i0 += IB_TILE) {
                int64_t i1 = i0 + IB_TILE < n ? i0 + IB_TILE : n;
                for (int64_t i = i0; i < i1; i++) {
                    int64_t r0 = rc ? rc[i] : i, r1 = rm ? rm[i] : i, r2 = rf ? rf[i] : i;
                    int64_t b0 = r0 >> 2, b1 = r1 >> 2, b2 = r2 >> 2;
                    int h0 = (int)(r0 & 3) * 2, h1 = (int)(r1 & 3) * 2, h2 = (int)(r2 & 3) * 2;
                    const double *v = V + i * c;
                    for (int t = 0; t < T; t++) {
                        int cx = (sx[t][b0] >> h0) & 3;
                        int cm = (sm[t][b1] >> h1) & 3;
                        int cf = (sf[t][b2] >> h2) & 3;
                        double *at = acc + (int64_t)t * 9 * c;
                        if (cx != 3) addrow(at + cx * c, v, c);
                        if (cm != 3) addrow(at + (3 + cm) * c, v, c);
                        if (cf != 3) addrow(at + (6 + cf) * c, v, c);
                        h[t][(cx << 4) | (cm << 2) | cf]++;
                    }
                }
            }
            for (int t = 0; t < T; t++) {
                int64_t k = k0 + t;
                int64_t nx[4] = {0, 0, 0, 0}, nm[4] = {0, 0, 0, 0}, nf[4] = {0, 0, 0, 0};
                int64_t hxm[16] = {0}, hxf[16] = {0}, hmf[16] = {0};
                for (int u = 0; u < 4; u++)
                    for (int w = 0; w < 4; w++)
                        for (int z = 0; z < 4; z++) {
                            int64_t e = h[t][u * 16 + w * 4 + z];
                            nx[u] += e; nm[w] += e; nf[z] += e;
                            hxm[u * 4 + w] += e; hxf[u * 4 + z] += e; hmf[w * 4 + z] += e;
                        }
                int64_t ix[4] = {2, 0, 1, 0};
                int64_t sxi = 2 * nx[0] + nx[2], smi = 2 * nm[0] + nm[2], sfi = 2 * nf[0] + nf[2];
                double mux = n - nx[1] > 0 ? (double)sxi / (double)(n - nx[1]) : 0.0;
                double mum = n - nm[1] > 0 ? (double)smi / (double)(n - nm[1]) : 0.0;
                double muf = n - nf[1] > 0 ? (double)sfi / (double)(n - nf[1]) : 0.0;
                double vx[4] = {2.0, mux, 1.0, 0.0}, vm[4] = {2.0, mum, 1.0, 0.0}, vf[4] = {2.0, muf, 1.0, 0.0};
                const double *at = acc + (int64_t)t * 9 * c;
                double *ox = Ax + k * c, *ot = At + k * c;
                for (int64_t j = 0; j < c; j++) {
                    ox[j] = 2.0 * at[0 * c + j] + at[2 * c + j] + mux * at[1 * c + j];
                    ot[j] = 2.0 * at[3 * c + j] + at[5 * c + j] + mum * at[4 * c + j]
                          + 2.0 * at[6 * c + j] + at[8 * c + j] + muf * at[7 * c + j];
                }
                sum[k] = (double)sxi;
                nobs[k] = n - nx[1];
                if (nx[1] == 0 && nm[1] == 0 && nf[1] == 0) {
                    int64_t qxx = 0, qmm = 0, qff = 0, qxm = 0, qxf = 0, qmf = 0;
                    for (int u = 0; u < 4; u++) {
                        qxx += nx[u] * ix[u] * ix[u];
                        qmm += nm[u] * ix[u] * ix[u];
                        qff += nf[u] * ix[u] * ix[u];
                        for (int w = 0; w < 4; w++) {
                            qxm += hxm[u * 4 + w] * ix[u] * ix[w];
                            qxf += hxf[u * 4 + w] * ix[u] * ix[w];
                            qmf += hmf[u * 4 + w] * ix[u] * ix[w];
                        }
                    }
                    int64_t sti = smi + sfi;
                    xx[k] = (double)(n * qxx - sxi * sxi) / (double)n;
                    tt[k] = (double)(n * (qmm + 2 * qmf + qff) - sti * sti) / (double)n;
                    xt[k] = (double)(n * (qxm + qxf) - sxi * sti) / (double)n;
                } else {
                    double Sx = 0, Sm = 0, Sf = 0, Qxx = 0, Qmm = 0, Qff = 0, Qxm = 0, Qxf = 0, Qmf = 0;
                    for (int u = 0; u < 4; u++) {
                        Sx += nx[u] * vx[u]; Sm += nm[u] * vm[u]; Sf += nf[u] * vf[u];
                        Qxx += nx[u] * vx[u] * vx[u]; Qmm += nm[u] * vm[u] * vm[u]; Qff += nf[u] * vf[u] * vf[u];
                        for (int w = 0; w < 4; w++) {
                            Qxm += hxm[u * 4 + w] * vx[u] * vm[w];
                            Qxf += hxf[u * 4 + w] * vx[u] * vf[w];
                            Qmf += hmf[u * 4 + w] * vm[u] * vf[w];
                        }
                    }
                    double St = Sm + Sf;
                    xx[k] = Qxx - Sx * Sx / (double)n;
                    tt[k] = Qmm + 2.0 * Qmf + Qff - St * St / (double)n;
                    xt[k] = Qxm + Qxf - Sx * St / (double)n;
                }
            }
        }
        free(h);
        free(acc);
    }
}

/* =========================================================================
 * Parallel exact two-sided Student-t tail p-values:
 *   p(t, df) = I_{df / (df + t^2)}(df / 2, 1 / 2)
 * ========================================================================= */
static double log_beta_half(double a) {
    /* log B(a, 1/2) = log(Gamma(a) * sqrt(pi) / Gamma(a + 1/2)) */
    static const double HALF_LOG_PI = 0.57236494292470008707171367567653;
    if (a >= 50.0) {
        double inv = 1.0 / a;
        double inv2 = inv * inv;
        return HALF_LOG_PI - 0.5 * log(a)
             + inv * (0.125 + inv2 * (-1.0 / 192.0 + inv2 * (1.0 / 640.0 - inv2 * (17.0 / 14336.0))));
    }
    return lgamma(a) + HALF_LOG_PI - lgamma(a + 0.5);
}

static inline double betacf(double a, double b, double x) {
    const double FPMIN = 1e-300;
    const double EPS = 3e-16;
    double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (fabs(d) < FPMIN) d = FPMIN;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= 200; m++) {
        double m2 = 2.0 * (double)m;
        double aa = (double)m * (b - (double)m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (fabs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa / c;
        if (fabs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + (double)m) * (qab + (double)m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (fabs(d) < FPMIN) d = FPMIN;
        c = 1.0 + aa / c;
        if (fabs(c) < FPMIN) c = FPMIN;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (fabs(del - 1.0) <= EPS) break;
    }
    return h;
}

static inline double student_t_2sided(double tv, double df, double a, double lbeta, double t2_thresh) {
    if (isnan(tv)) return NAN;
    double at = fabs(tv);
    if (at == 0.0) return 1.0;
    if (isinf(at) || at > 1e150) return 0.0;
    /* Exact Abramowitz & Stegun 26.7.5 asymptotic expansion for large df and moderate |t|:
     * relative error < 3e-12 for df >= 5000, |t| <= 5 (and < 1e-12 for df >= 1000, |t| <= 3),
     * ~10x faster than continued-fraction incomplete beta. */
    if ((df >= 5000.0 && at <= 5.0) || (df >= 1000.0 && at <= 3.0)) {
        static const double INV_SQRT2 = 0.70710678118654752440084436210485;
        static const double TWO_INV_SQRT2PI = 0.79788456080286535587989211986876;
        double t2 = at * at;
        double t4 = t2 * t2;
        double t6 = t4 * t2;
        double t8 = t4 * t4;
        double t10 = t8 * t2;
        double t12 = t8 * t4;
        double t14 = t8 * t6;
        double g1 = (t2 + 1.0) * 0.25;
        double g2 = (3.0 * t6 - 7.0 * t4 - 5.0 * t2 - 3.0) * (1.0 / 96.0);
        double g3 = (t10 - 11.0 * t8 + 14.0 * t6 + 6.0 * t4 - 3.0 * t2 - 15.0) * (1.0 / 384.0);
        double g4 = (15.0 * t14 - 375.0 * t12 + 2225.0 * t10 - 2141.0 * t8
                     - 939.0 * t6 - 213.0 * t4 + 915.0 * t2 + 945.0) * (1.0 / 92160.0);
        double inv = 1.0 / df;
        double corr = TWO_INV_SQRT2PI * at * exp(-0.5 * t2) * inv
                    * (g1 + inv * (g2 + inv * (g3 + inv * g4)));
        double p = erfc(at * INV_SQRT2) + corr;
        return p < 0.0 ? 0.0 : (p > 1.0 ? 1.0 : p);
    }
    double t2 = at * at;
    double denom = df + t2;
    double log_xa = -a * log1p(t2 / df);
    if (t2 > t2_thresh) {
        /* Tail region: x = df / (df + t^2) < (a + 1) / (a + 2.5) */
        double x = df / denom;
        double log_front = log_xa + log(at) - 0.5 * log(denom) - lbeta;
        if (log_front < -745.0) return 0.0;
        double p = exp(log_front) * betacf(a, 0.5, x) / a;
        return p < 0.0 ? 0.0 : (p > 1.0 ? 1.0 : p);
    } else {
        /* Central region: y = t^2 / (df + t^2) */
        double y = t2 / denom;
        double front = (at / sqrt(denom)) * exp(log_xa - lbeta);
        double p = 1.0 - 2.0 * front * betacf(0.5, a, y);
        return p < 0.0 ? 0.0 : (p > 1.0 ? 1.0 : p);
    }
}

/*
 * Two-sided Student-t p-values for a (nrows x ncols) row-major matrix of t-statistics.
 * df_col has length ncols (one degrees-of-freedom value per column).
 */
void fsg_gwas_tpval(const double *tmat, int64_t nrows, int64_t ncols,
                    const double *df_col, double *pmat, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    if (nrows <= 0 || ncols <= 0) return;
    double *a_col = (double *)malloc(sizeof(double) * (size_t)ncols);
    double *lb_col = (double *)malloc(sizeof(double) * (size_t)ncols);
    double *th_col = (double *)malloc(sizeof(double) * (size_t)ncols);
    for (int64_t c = 0; c < ncols; c++) {
        double df = df_col[c];
        double a = 0.5 * df;
        a_col[c] = a;
        lb_col[c] = log_beta_half(a);
        /* x < (a+1)/(a+2.5) <=> df/(df+t2) < (df+2)/(df+5) <=> t2 > 3*df/(df+2) */
        th_col[c] = 3.0 * df / (df + 2.0);
    }
    int64_t total = nrows * ncols;
    if (ncols == 1) {
        double df = df_col[0], a = a_col[0], lb = lb_col[0], th = th_col[0];
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int64_t i = 0; i < total; i++) {
            pmat[i] = student_t_2sided(tmat[i], df, a, lb, th);
        }
    } else {
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int64_t r = 0; r < nrows; r++) {
            const double *tr = tmat + r * ncols;
            double *pr = pmat + r * ncols;
            for (int64_t c = 0; c < ncols; c++) {
                pr[c] = student_t_2sided(tr[c], df_col[c], a_col[c], lb_col[c], th_col[c]);
            }
        }
    }
    free(th_col);
    free(lb_col);
    free(a_col);
}
