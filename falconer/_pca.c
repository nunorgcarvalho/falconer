/*
 * falconer PCA kernel (plain C, OpenMP): products of the standardized genotype matrix with
 * blocks of vectors straight from PLINK 2-bit genotypes, without decoding them to a matrix.
 *
 * A packed row (a SNP of the .bed, or an individual of the transposed copy made by
 * fsg_pca_transpose) holds four 2-bit codes per byte.  For a matrix U with one row per
 * position, the product of a row's dosages with U is a sum over its nibbles (two genotypes)
 * of a partial sum that depends only on the nibble's value and its position: dosage(code 0)
 * x the first row of U plus dosage(code 1) x the second.  Those partial sums are tabulated
 * once per pass, 16 per nibble position (the "Mailman" idea of ProPCA, Agrawal et al. 2020,
 * with groups of two genotypes so that the tables of a few positions fit in the level-1
 * cache); each row of genotypes then costs one table look-up and one vector addition per two
 * genotypes.  The threads share the tables of a chunk of positions and split the rows in
 * blocks; a block's accumulators and the tables of a few positions stay in the level-1
 * cache while every row of the block uses them.  Missing calls (code 01) contribute 0 to
 * the dosage sums; the rows of a second matrix at the missing positions are summed
 * separately for the rows that have any, so that the caller can apply the mean imputation.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) && defined(__has_attribute)
#if __has_attribute(target_clones)
#define FSG_CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#endif
#endif
#ifndef FSG_CLONES
#define FSG_CLONES
#endif

/* dosage per code (copies of A1): 00 -> 2, 01 -> missing (0 here), 10 -> 1, 11 -> 0 */
static const double DV[4] = {2.0, 0.0, 1.0, 0.0};

/* eight doubles: one AVX-512 register, two AVX2 ones (GCC / Clang vector extension) */
typedef double v8d __attribute__((vector_size(64)));

/* mask of the missing (01) codes of a byte: bit 2k set when the code at position k is 01 */
static inline unsigned missing_mask(unsigned b) {
    unsigned x = b ^ 0x55u;
    return ~(x | (x >> 1)) & 0x55u;
}

/*
 * Code counts per row: cnt[r * 4 + c] = number of positions with code c among the first
 * npos positions of row r (idx NULL), or among positions idx[0 .. nidx - 1].  Whole bytes
 * are counted with a table of four 16-bit counters per byte value, emptied before they can
 * overflow.
 */
void fsg_pca_counts(const uint8_t *packed, int64_t bps, int64_t nrows, int64_t npos,
                    const int64_t *idx, int64_t nidx, int64_t *cnt, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    uint64_t lut[256];
    for (unsigned b = 0; b < 256; b++) {
        lut[b] = 0;
        for (int k = 0; k < 4; k++) lut[b] += (uint64_t)1 << (16 * ((b >> (2 * k)) & 3));
    }
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t r = 0; r < nrows; r++) {
        const uint8_t *p = packed + r * bps;
        int64_t c[4] = {0, 0, 0, 0};
        if (idx) {
            for (int64_t i = 0; i < nidx; i++) {
                int64_t j = idx[i];
                c[(p[j >> 2] >> ((j & 3) * 2)) & 3]++;
            }
        } else {
            int64_t full = npos >> 2;
            for (int64_t q0 = 0; q0 < full; q0 += 16000) {      /* at most 64000 per counter */
                int64_t q1 = q0 + 16000 < full ? q0 + 16000 : full;
                uint64_t a = 0, b = 0;
                int64_t q = q0;
                for (; q + 1 < q1; q += 2) { a += lut[p[q]]; b += lut[p[q + 1]]; }
                if (q < q1) a += lut[p[q]];
                for (int u = 0; u < 4; u++) c[u] += (int64_t)((a >> (16 * u)) & 0xffff) + (int64_t)((b >> (16 * u)) & 0xffff);
            }
            for (int64_t j = full * 4; j < npos; j++) c[(p[j >> 2] >> ((j & 3) * 2)) & 3]++;
        }
        for (int u = 0; u < 4; u++) cnt[r * 4 + u] = c[u];
    }
}

/*
 * Individual-major copy of SNP-major genotypes: out[i * bpt + q] holds the codes of SNPs
 * 4q .. 4q+3 of individual rows[i] (rows NULL: individual i), SNP 4q+s in bits 2s, 2s+1;
 * padding SNPs past m have code 00.  packed: m x bps; out: n x bpt, bpt = ceil(m / 4).
 * Without rows, four SNPs x four individuals (four bytes) are transposed at once as a 4 x 4
 * matrix of 2-bit fields in a 32-bit word.
 */
#define TB_I 256
#define TB_Q 64
static inline uint32_t transpose4x4(uint32_t w) {
    uint32_t x = ((w >> 6) ^ w) & 0x00CC00CCu;
    w ^= x ^ (x << 6);
    x = ((w >> 12) ^ w) & 0x0000F0F0u;
    return w ^ x ^ (x << 12);
}

void fsg_pca_transpose(const uint8_t *packed, int64_t bps, int64_t m, const int64_t *rows,
                       int64_t n, uint8_t *out, int64_t bpt, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    int64_t nib = (n + TB_I - 1) / TB_I, nqb = (bpt + TB_Q - 1) / TB_Q;
    #pragma omp parallel for num_threads(nthreads) schedule(dynamic, 1) collapse(2)
    for (int64_t ib = 0; ib < nib; ib++)
        for (int64_t qb = 0; qb < nqb; qb++) {
            int64_t i0 = ib * TB_I, i1 = i0 + TB_I < n ? i0 + TB_I : n;
            int64_t q0 = qb * TB_Q, q1 = q0 + TB_Q < bpt ? q0 + TB_Q : bpt;
            if (!rows) {
                for (int64_t q = q0; q < q1; q++) {
                    int64_t j = 4 * q;
                    const uint8_t *s0 = packed + j * bps;
                    for (int64_t g = i0 >> 2; 4 * g < i1; g++) {
                        uint32_t w = s0[g];
                        if (j + 1 < m) w |= (uint32_t)s0[bps + g] << 8;
                        if (j + 2 < m) w |= (uint32_t)s0[2 * bps + g] << 16;
                        if (j + 3 < m) w |= (uint32_t)s0[3 * bps + g] << 24;
                        if (j + 3 >= m) {                 /* padding SNPs: code 00 */
                            uint32_t keep = j + 1 < m ? (j + 2 < m ? 0x00FFFFFFu : 0x0000FFFFu) : 0x000000FFu;
                            w &= keep;
                        }
                        w = transpose4x4(w);
                        for (int k = 0; k < 4 && 4 * g + k < i1; k++)
                            out[(4 * g + k) * bpt + q] = (uint8_t)(w >> (8 * k));
                    }
                }
                continue;
            }
            for (int64_t i = i0; i < i1; i++) {
                int64_t r = rows[i];
                int64_t byte = r >> 2;
                int sh = (int)(r & 3) * 2;
                uint8_t *o = out + i * bpt;
                for (int64_t q = q0; q < q1; q++) {
                    int64_t j = 4 * q;
                    unsigned v = 0;
                    if (j + 3 < m) {
                        const uint8_t *s = packed + j * bps + byte;
                        v = ((s[0] >> sh) & 3u) | (((s[bps] >> sh) & 3u) << 2) |
                            (((s[2 * bps] >> sh) & 3u) << 4) | (((s[3 * bps] >> sh) & 3u) << 6);
                    } else {
                        for (int s = 0; j + s < m; s++)
                            v |= ((packed[(j + s) * bps + byte] >> sh) & 3u) << (2 * s);
                    }
                    o[q] = (uint8_t)v;
                }
            }
        }
}

/*
 * The products of the dosage rows with U, CW columns of U at a time.  The positions are
 * taken in chunks of CB bytes; for a chunk, T holds for each nibble (two genotypes) the 16
 * possible sums of dosage x row of U (2 CB x 16 x CW doubles, a few MB, shared).  The threads
 * split the rows in blocks of RB rows whose accumulators stay in the level-1 cache with the
 * tables of SB bytes at a time, so that each table entry is read from there RB times.
 */
#define RB 128
static inline __attribute__((always_inline)) void build_tables(
        double *restrict T, const double *restrict U, int64_t l, int64_t col, int64_t qa,
        int64_t qn, const int CW) {
    #pragma omp for schedule(static)
    for (int64_t h = 0; h < 2 * qn; h++) {
        const double *u0 = U + (4 * qa + 2 * h) * l + col, *u1 = u0 + l;
        double *t = T + h * 16 * CW;
        for (int c1 = 0; c1 < 4; c1++)
            for (int c0 = 0; c0 < 4; c0++) {
                double *e = t + (c1 * 4 + c0) * CW;
                for (int j = 0; j < CW; j++) e[j] = DV[c0] * u0[j] + DV[c1] * u1[j];
            }
    }
}

static inline __attribute__((always_inline)) void apply_tables(
        const uint8_t *restrict packed, int64_t bps, int64_t nrows, const double *restrict T,
        int64_t qa, int64_t qn, double *restrict G, int64_t l, int64_t col, const int CW,
        const double *restrict Um, const int64_t *restrict nmiss, double *restrict M) {
    const int SB = CW == 8 ? 8 : 4;                   /* tables of SB bytes: 16 KB */
    const int NV = CW / 8;                            /* vectors of 8 doubles per entry */
    int64_t nb = (nrows + RB - 1) / RB;
    const int do_miss = (M != NULL && col == 0);
    #pragma omp for schedule(dynamic, 1)
    for (int64_t blk = 0; blk < nb; blk++) {
        int64_t r0 = blk * RB, nr = nrows - r0 < RB ? nrows - r0 : RB;
        v8d acc[RB * 2];
        for (int64_t i = 0; i < nr; i++) {
            for (int v = 0; v < NV; v++)
                for (int j = 0; j < 8; j++)
                    acc[i * NV + v][j] = qa == 0 ? 0.0 : G[(r0 + i) * l + col + 8 * v + j];
            if (do_miss && qa == 0)
                memset(M + (r0 + i) * l, 0, sizeof(double) * (size_t)l);
        }
        for (int64_t s0 = 0; s0 < qn; s0 += SB) {
            int64_t s1 = s0 + SB < qn ? s0 + SB : qn;
            const v8d *ts = (const v8d *)(T + 2 * s0 * 16 * CW);
            for (int64_t i = 0; i < nr; i++) {
                const uint8_t *p = packed + (r0 + i) * bps + qa;
                const int row_miss = do_miss && (!nmiss || nmiss[r0 + i] > 0);
                double *mr = row_miss ? (M + (r0 + i) * l) : NULL;
                v8d a0[2], a1[2], a2[2], a3[2];        /* four chains of additions */
                for (int v = 0; v < NV; v++) {
                    a0[v] = acc[i * NV + v];
                    a1[v] = a2[v] = a3[v] = (v8d){0};
                }
                int64_t q = s0;
                for (; q + 1 < s1; q += 2) {
                    unsigned b = p[q], c = p[q + 1];
                    const v8d *e0 = ts + ((2 * (q - s0)) * 16 + (b & 15)) * NV;
                    const v8d *e1 = ts + ((2 * (q - s0) + 1) * 16 + (b >> 4)) * NV;
                    const v8d *e2 = ts + ((2 * (q - s0) + 2) * 16 + (c & 15)) * NV;
                    const v8d *e3 = ts + ((2 * (q - s0) + 3) * 16 + (c >> 4)) * NV;
                    for (int v = 0; v < NV; v++) {
                        a0[v] += e0[v]; a1[v] += e1[v]; a2[v] += e2[v]; a3[v] += e3[v];
                    }
                    if (row_miss) {
                        unsigned mb = missing_mask(b);
                        if (mb) {
                            for (int k = 0; mb; k++, mb >>= 2)
                                if (mb & 1u) {
                                    const double *u = Um + (4 * (qa + q) + k) * l;
                                    for (int64_t j = 0; j < l; j++) mr[j] += u[j];
                                }
                        }
                        unsigned mc = missing_mask(c);
                        if (mc) {
                            for (int k = 0; mc; k++, mc >>= 2)
                                if (mc & 1u) {
                                    const double *u = Um + (4 * (qa + q + 1) + k) * l;
                                    for (int64_t j = 0; j < l; j++) mr[j] += u[j];
                                }
                        }
                    }
                }
                if (q < s1) {
                    unsigned b = p[q];
                    const v8d *e0 = ts + ((2 * (q - s0)) * 16 + (b & 15)) * NV;
                    const v8d *e1 = ts + ((2 * (q - s0) + 1) * 16 + (b >> 4)) * NV;
                    for (int v = 0; v < NV; v++) { a0[v] += e0[v]; a1[v] += e1[v]; }
                    if (row_miss) {
                        unsigned mb = missing_mask(b);
                        if (mb) {
                            for (int k = 0; mb; k++, mb >>= 2)
                                if (mb & 1u) {
                                    const double *u = Um + (4 * (qa + q) + k) * l;
                                    for (int64_t j = 0; j < l; j++) mr[j] += u[j];
                                }
                        }
                    }
                }
                for (int v = 0; v < NV; v++) acc[i * NV + v] = (a0[v] + a1[v]) + (a2[v] + a3[v]);
            }
        }
        for (int64_t i = 0; i < nr; i++)
            for (int v = 0; v < NV; v++)
                for (int j = 0; j < 8; j++) G[(r0 + i) * l + col + 8 * v + j] = acc[i * NV + v][j];
    }
}

#define CB 1024
static inline __attribute__((always_inline)) void gtu_cw(
        const uint8_t *packed, int64_t bps, int64_t nrows, const double *U, int64_t l,
        int64_t col, double *G, double *T, const int CW,
        const double *Um, const int64_t *nmiss, double *M) {
    for (int64_t qa = 0; qa < bps; qa += CB) {
        int64_t qn = bps - qa < CB ? bps - qa : CB;
        build_tables(T, U, l, col, qa, qn, CW);          /* implicit barriers */
        apply_tables(packed, bps, nrows, T, qa, qn, G, l, col, CW, Um, nmiss, M);
    }
}

/*
 * G = D U for the dosages D (nrows x 4 bps, missing calls 0) of the packed rows, and, when M
 * is given, M = I U_m with I the indicators of the missing calls (fused into the first column
 * strip pass so packed is never rescanned a second time).
 * U, U_m: (4 bps) x l, one row per position (padding positions must be rows of zeros in U);
 * l a multiple of 8.  G, M: nrows x l.
 */
FSG_CLONES void fsg_pca_gtu(const uint8_t *packed, int64_t bps, int64_t nrows, const double *U,
                            const double *Um, int64_t l, const int64_t *nmiss, double *G, double *M,
                            int nthreads) {
    if (nthreads < 1) nthreads = 1;
    double *T = (double *)aligned_alloc(64, sizeof(double) * 2 * CB * 16 * 16);
    #pragma omp parallel num_threads(nthreads)
    {
        for (int64_t col = 0; col < l; ) {
            if (l - col >= 16) {
                gtu_cw(packed, bps, nrows, U, l, col, G, T, 16, Um, nmiss, M);
                col += 16;
            } else {
                gtu_cw(packed, bps, nrows, U, l, col, G, T, 8, Um, nmiss, M);
                col += 8;
            }
        }
    }
    free(T);
}

/*
 * Decoded block: X[i * w + jj] = tab[4 * (j0 + jj) + code], code that of position j0 + jj of
 * packed row r0 + i; X is nr x w.
 */
void fsg_pca_decode(const uint8_t *packed, int64_t bps, int64_t r0, int64_t nr, int64_t j0,
                    int64_t w, const double *tab, double *X, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (int64_t i = 0; i < nr; i++) {
        const uint8_t *p = packed + (r0 + i) * bps;
        double *x = X + i * w;
        for (int64_t jj = 0; jj < w; jj++) {
            int64_t j = j0 + jj;
            x[jj] = tab[4 * j + ((p[j >> 2] >> ((j & 3) * 2)) & 3)];
        }
    }
}
