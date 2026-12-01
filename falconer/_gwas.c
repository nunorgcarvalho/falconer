/*
 * falconer GWAS kernel (plain C, OpenMP over tiles of SNPs): the cross-products of per-SNP
 * least squares straight from PLINK 2-bit genotypes, without decoding them to a matrix.
 *
 * The columns of V (n x c: an orthonormal basis Q of the covariates and the phenotypes M Y,
 * all with zero sum within every group of individuals) are orthogonal to the group
 * indicators, so for the dosage g of a SNP, centred within groups or not, x'V = g'V.  g takes
 * four values, one per 2-bit code, so g'V = 2 S_00 + 1 S_10 + mu S_01 where S_code is the sum
 * of the rows of V of the individuals with that code and mu (the mean of the called dosages,
 * imputed for missing calls) is known only at the end of the pass.  V carries one column of
 * ones (in its zero padding), whose sums are the code counts; sums of squares follow from the
 * counts (exactly, in integers, when no call is missing) and, with groups, from the per-group
 * sums.  V is read once per individual for a tile of TILE SNPs.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define TILE 8

/* The loops are compiled for several instruction sets and the widest one the processor has is
 * picked when the library is loaded (GCC / Clang function multiversioning on x86-64); other
 * compilers and processors get the portable build. */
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
 * packed: m x bps bytes (SNP-major .bed body); rows: individuals used in the order of V's rows
 * (NULL: all n in file order); SNPs col0 .. col0 + p - 1.
 * starts: G + 1 offsets of the groups of consecutive rows (G = 1: one group).
 * Out, per SNP k: A[k, :] = g'V (c values; column `one` = n), sum = sum of the called
 * dosages, nobs = number of calls, ss = sum of squares of the imputed dosages centred within
 * their groups.
 */
FSG_CLONES void fsg_gwas_xv(const uint8_t *packed, int64_t bps, const int64_t *rows, int64_t n,
                            int64_t col0, int64_t p, const double *V, int64_t c, int64_t one,
                            const int64_t *starts, int64_t G,
                            double *A, double *sum, int64_t *nobs, double *ss, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    int64_t ntiles = (p + TILE - 1) / TILE;
    #pragma omp parallel num_threads(nthreads)
    {
        double *acc = (double *)malloc(sizeof(double) * TILE * 4 * c);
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
            memset(acc, 0, sizeof(double) * TILE * 4 * c);
            if (G == 1) {
                for (int64_t i = 0; i < n; i++) {
                    int64_t r = rows ? rows[i] : i;
                    int64_t byte = r >> 2;
                    int sh = (int)(r & 3) * 2;
                    const double *v = V + i * c;
                    for (int t = 0; t < T; t++)
                        addrow(acc + (t * 4 + ((src[t][byte] >> sh) & 3)) * c, v, c);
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
                            addrow(acc + (t * 4 + code) * c, v, c);
                            sg[t] += DV[code];
                            mg[t] += code == 1;
                        }
                    }
                    if (hi > lo) {
                        /* sum over groups of S_g^2 / n_g with S_g = sg + mg mu: three terms in mu */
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
                const double *a0 = acc + (t * 4 + 0) * c, *a1 = acc + (t * 4 + 1) * c,
                             *a2 = acc + (t * 4 + 2) * c;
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
 * Trios (one group): the offspring's dosage x and the parental sum t = x_mother + x_father,
 * each parent from its own (packed, rows) pair (rows NULL: all n in file order; the three may
 * share one packed matrix).  Missing calls are imputed by the mean of the called dosages of
 * the same role (offspring, mothers, fathers) over the rows used.  The products of the three
 * dosages come from their joint histogram (64 code triples).
 * Out, per SNP k: Ax[k, :] = x'V, At[k, :] = t'V; sum, nobs of the offspring's calls; the
 * centred sums of squares and products xx = sum (x - xbar)^2, tt, xt.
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
        double *acc = (double *)malloc(sizeof(double) * TILE * 12 * c);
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
            memset(acc, 0, sizeof(double) * TILE * 12 * c);
            for (int64_t i = 0; i < n; i++) {
                int64_t r0 = rc ? rc[i] : i, r1 = rm ? rm[i] : i, r2 = rf ? rf[i] : i;
                int64_t b0 = r0 >> 2, b1 = r1 >> 2, b2 = r2 >> 2;
                int h0 = (int)(r0 & 3) * 2, h1 = (int)(r1 & 3) * 2, h2 = (int)(r2 & 3) * 2;
                const double *v = V + i * c;
                for (int t = 0; t < T; t++) {
                    int cx = (sx[t][b0] >> h0) & 3, cm = (sm[t][b1] >> h1) & 3, cf = (sf[t][b2] >> h2) & 3;
                    double *at = acc + (int64_t)t * 12 * c;
                    addrow(at + cx * c, v, c);
                    addrow(at + (4 + cm) * c, v, c);
                    addrow(at + (8 + cf) * c, v, c);
                    h[t][cx * 16 + cm * 4 + cf]++;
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
                int64_t ix[4] = {2, 0, 1, 0};                   /* integer dosage per code */
                int64_t sxi = 2 * nx[0] + nx[2], smi = 2 * nm[0] + nm[2], sfi = 2 * nf[0] + nf[2];
                double mux = n - nx[1] > 0 ? (double)sxi / (double)(n - nx[1]) : 0.0;
                double mum = n - nm[1] > 0 ? (double)smi / (double)(n - nm[1]) : 0.0;
                double muf = n - nf[1] > 0 ? (double)sfi / (double)(n - nf[1]) : 0.0;
                double vx[4] = {2.0, mux, 1.0, 0.0}, vm[4] = {2.0, mum, 1.0, 0.0}, vf[4] = {2.0, muf, 1.0, 0.0};
                const double *at = acc + (int64_t)t * 12 * c;
                double *ox = Ax + k * c, *ot = At + k * c;
                for (int64_t j = 0; j < c; j++) {
                    ox[j] = 2.0 * at[0 * c + j] + at[2 * c + j] + mux * at[1 * c + j];
                    ot[j] = 2.0 * at[4 * c + j] + at[6 * c + j] + mum * at[5 * c + j]
                          + 2.0 * at[8 * c + j] + at[10 * c + j] + muf * at[9 * c + j];
                }
                sum[k] = (double)sxi;
                nobs[k] = n - nx[1];
                if (nx[1] == 0 && nm[1] == 0 && nf[1] == 0) {
                    /* exact: n sum(u w) - sum(u) sum(w) in integers, divided by n once */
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
