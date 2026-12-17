/*
 * fastldsc compute kernel.
 *
 * Exact (integer-arithmetic) genotype correlations for LD Score estimation,
 * reproducing the pair set and the estimator of ldsc.py --l2.
 *
 *   - genotypes are held as one byte per call (0/1/2, missing -> 0) in a ring
 *     buffer that only ever spans the current LD window;
 *   - x.y for a pair of SNPs is an exact integer dot product of two byte
 *     vectors (AVX-512 VNNI / AVX-512BW / AVX2 / portable C, picked at run time);
 *   - r is recovered in closed form from the integer sums, including the
 *     mean-imputation of missing calls that ldsc.py performs;
 *   - annotation-weighted sums use a CSR annotation matrix, so their cost
 *     scales with the number of non-zero annotation entries.
 *
 * No BLAS, no -march flags: the shared library runs on any x86-64 (or other)
 * CPU and uses the widest instruction set that is actually present.
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define FL_X86 1
#else
#define FL_X86 0
#endif

#define FL_INLINE static inline __attribute__((always_inline))

#ifdef FL_PROFILE
#include <x86intrin.h>
static uint64_t prof[8];
#define TIC uint64_t _t0 = __rdtsc()
#define TOC(k) do { uint64_t _t1 = __rdtsc(); prof[k] += _t1 - _t0; _t0 = _t1; } while (0)
void fl_prof(uint64_t *out) { for (int k = 0; k < 8; k++) { out[k] = prof[k]; prof[k] = 0; } }
#else
#define TIC
#define TOC(k)
#endif

#define ALIGN 64
#define ROW_BLOCK 64 /* rows of the left window handled per work item */

static int cmp_i32(const void *a, const void *b) {
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

static void *xmalloc(size_t n) {
    void *p = NULL;
    if (n == 0) n = ALIGN;
    n = (n + ALIGN - 1) / ALIGN * ALIGN;
    if (posix_memalign(&p, ALIGN, n) != 0) return NULL;
    return p;
}

/* ------------------------------------------------------------------ */
/* integer dot products                                                 */
/*   d[j] += sum_k x[off+k] * Y[j][off+k],  k < len (len % 64 == 0)      */
/* ------------------------------------------------------------------ */
#define SEG 2048 /* bytes of each genotype row handled per pass (cache blocking) */

typedef void (*dot_fn)(const uint8_t *x, const uint8_t *const *Y, int ny, size_t off,
                       size_t len, int32_t *d);

static void dot_generic(const uint8_t *x, const uint8_t *const *Y, int ny, size_t off,
                        size_t len, int32_t *d) {
    x += off;
    for (int j = 0; j < ny; j++) {
        const uint8_t *y = Y[j] + off;
        uint32_t s = 0;
        for (size_t k = 0; k < len; k++) s += (uint32_t)(x[k] * y[k]);
        d[j] += (int32_t)s;
    }
}

#if FL_X86
/* horizontal sums of four 8x32-bit accumulators -> 4 x int32 */
__attribute__((target("avx2")))
static inline __m128i hsum4_256(__m256i a, __m256i b, __m256i c, __m256i e) {
    __m256i ab = _mm256_hadd_epi32(a, b), ce = _mm256_hadd_epi32(c, e);
    __m256i t = _mm256_hadd_epi32(ab, ce);
    return _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
}

/* genotype bytes are <= 2, so every 16-bit lane of maddubs is <= 8 and a 16-bit
 * accumulator cannot overflow within a SEG-byte pass. */
__attribute__((target("avx2")))
static void dot_avx2(const uint8_t *x, const uint8_t *const *Y, int ny, size_t off,
                     size_t len, int32_t *d) {
    const __m256i ones = _mm256_set1_epi16(1);
    x += off;
    for (int j = 0; j < ny; j += 4) {
        const int r = ny - j; /* rows left; duplicate the last one if fewer than 4 */
        const uint8_t *y0 = Y[j] + off, *y1 = Y[j + (r > 1 ? 1 : 0)] + off;
        const uint8_t *y2 = Y[j + (r > 2 ? 2 : 0)] + off, *y3 = Y[j + (r > 3 ? 3 : 0)] + off;
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        for (size_t k = 0; k < len; k += 32) {
            __m256i xv = _mm256_load_si256((const __m256i *)(x + k));
            a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(xv, _mm256_load_si256((const __m256i *)(y0 + k))));
            a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(xv, _mm256_load_si256((const __m256i *)(y1 + k))));
            a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(xv, _mm256_load_si256((const __m256i *)(y2 + k))));
            a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(xv, _mm256_load_si256((const __m256i *)(y3 + k))));
        }
        __m128i h = hsum4_256(_mm256_madd_epi16(a0, ones), _mm256_madd_epi16(a1, ones),
                              _mm256_madd_epi16(a2, ones), _mm256_madd_epi16(a3, ones));
        if (r >= 4) {
            _mm_storeu_si128((__m128i *)(d + j), _mm_add_epi32(h, _mm_loadu_si128((const __m128i *)(d + j))));
        } else {
            int32_t t[4];
            _mm_storeu_si128((__m128i *)t, h);
            for (int u = 0; u < r; u++) d[j + u] += t[u];
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx2")))
static inline __m256i fold512(__m512i v) {
    return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
}

__attribute__((target("avx512f,avx512bw,avx2")))
static void dot_avx512bw(const uint8_t *x, const uint8_t *const *Y, int ny, size_t off,
                         size_t len, int32_t *d) {
    const __m512i ones = _mm512_set1_epi16(1);
    x += off;
    for (int j = 0; j < ny; j += 4) {
        const int r = ny - j;
        const uint8_t *y0 = Y[j] + off, *y1 = Y[j + (r > 1 ? 1 : 0)] + off;
        const uint8_t *y2 = Y[j + (r > 2 ? 2 : 0)] + off, *y3 = Y[j + (r > 3 ? 3 : 0)] + off;
        __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
        for (size_t k = 0; k < len; k += 64) {
            __m512i xv = _mm512_load_si512((const void *)(x + k));
            a0 = _mm512_add_epi16(a0, _mm512_maddubs_epi16(xv, _mm512_load_si512((const void *)(y0 + k))));
            a1 = _mm512_add_epi16(a1, _mm512_maddubs_epi16(xv, _mm512_load_si512((const void *)(y1 + k))));
            a2 = _mm512_add_epi16(a2, _mm512_maddubs_epi16(xv, _mm512_load_si512((const void *)(y2 + k))));
            a3 = _mm512_add_epi16(a3, _mm512_maddubs_epi16(xv, _mm512_load_si512((const void *)(y3 + k))));
        }
        __m128i h = hsum4_256(fold512(_mm512_madd_epi16(a0, ones)), fold512(_mm512_madd_epi16(a1, ones)),
                              fold512(_mm512_madd_epi16(a2, ones)), fold512(_mm512_madd_epi16(a3, ones)));
        if (r >= 4) {
            _mm_storeu_si128((__m128i *)(d + j), _mm_add_epi32(h, _mm_loadu_si128((const __m128i *)(d + j))));
        } else {
            int32_t t[4];
            _mm_storeu_si128((__m128i *)t, h);
            for (int u = 0; u < r; u++) d[j + u] += t[u];
        }
    }
}

/* VNNI: u8*s8 products accumulated straight into 32-bit lanes */
__attribute__((target("avx512f,avx512bw,avx512vnni,avx2")))
static void dot_avx512vnni(const uint8_t *x, const uint8_t *const *Y, int ny, size_t off,
                           size_t len, int32_t *d) {
    x += off;
    for (int j = 0; j < ny; j += 4) {
        const int r = ny - j;
        const uint8_t *y0 = Y[j] + off, *y1 = Y[j + (r > 1 ? 1 : 0)] + off;
        const uint8_t *y2 = Y[j + (r > 2 ? 2 : 0)] + off, *y3 = Y[j + (r > 3 ? 3 : 0)] + off;
        __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
        for (size_t k = 0; k < len; k += 64) {
            __m512i xv = _mm512_load_si512((const void *)(x + k));
            a0 = _mm512_dpbusd_epi32(a0, xv, _mm512_load_si512((const void *)(y0 + k)));
            a1 = _mm512_dpbusd_epi32(a1, xv, _mm512_load_si512((const void *)(y1 + k)));
            a2 = _mm512_dpbusd_epi32(a2, xv, _mm512_load_si512((const void *)(y2 + k)));
            a3 = _mm512_dpbusd_epi32(a3, xv, _mm512_load_si512((const void *)(y3 + k)));
        }
        __m128i h = hsum4_256(fold512(a0), fold512(a1), fold512(a2), fold512(a3));
        if (r >= 4) {
            _mm_storeu_si128((__m128i *)(d + j), _mm_add_epi32(h, _mm_loadu_si128((const __m128i *)(d + j))));
        } else {
            int32_t t[4];
            _mm_storeu_si128((__m128i *)t, h);
            for (int u = 0; u < r; u++) d[j + u] += t[u];
        }
    }
}
#endif

static dot_fn g_dot = NULL;
static const char *g_dot_name = "unset";
static int g_force = -1; /* -1 auto, 0 generic, 1 avx2, 2 avx512bw, 3 vnni */

static void pick_dot(void) {
    g_dot = dot_generic;
    g_dot_name = "generic";
#if FL_X86
    __builtin_cpu_init();
    int has_avx2 = __builtin_cpu_supports("avx2");
    int has_bw = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
    int has_vnni = has_bw && __builtin_cpu_supports("avx512vnni");
    int want = g_force;
    if (want < 0) want = has_vnni ? 3 : (has_bw ? 2 : (has_avx2 ? 1 : 0));
    if (want == 3 && has_vnni) { g_dot = dot_avx512vnni; g_dot_name = "avx512-vnni"; }
    else if (want >= 2 && has_bw) { g_dot = dot_avx512bw; g_dot_name = "avx512bw"; }
    else if (want >= 1 && has_avx2) { g_dot = dot_avx2; g_dot_name = "avx2"; }
#endif
}

const char *fl_dot_name(void) {
    if (!g_dot) pick_dot();
    return g_dot_name;
}

void fl_force_dot(int level) {
    g_force = level;
    pick_dot();
}

/*
 * GNU OpenMP cannot be used in a child process forked from a parent that has already
 * run a parallel region (the child inherits the bookkeeping of a thread pool whose
 * threads do not exist there, and its next parallel region waits for them forever).
 * Forked workers therefore call fl_serial(1): every region below then runs with a team
 * of one, which never touches the pool.
 */
static int g_serial = 0;
void fl_serial(int on) { g_serial = on; }
#ifdef _OPENMP
#define NT(x) (g_serial ? 1 : (x))
#else
#define NT(x) (x)
#endif

int fl_max_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

/* ------------------------------------------------------------------ */
/* .bed decoding                                                        */
/* ------------------------------------------------------------------ */
/* PLINK 2-bit codes (low bit first): 0 hom A1 -> 0, 1 missing, 2 het -> 1,
 * 3 hom A2 -> 2.  Same coding as ldsc.py (count of A2 alleles). */
static uint8_t LUT_G[256][4], LUT_M[256][4];
static uint8_t CNT1[256], CNT2[256], CNTM[256];
static int lut_ready = 0;

static void init_lut(void) {
    static const uint8_t gmap[4] = {0, 0, 1, 2};
    if (lut_ready) return;
    for (int b = 0; b < 256; b++) {
        int n1 = 0, n2 = 0, nm = 0;
        for (int k = 0; k < 4; k++) {
            int code = (b >> (2 * k)) & 3;
            LUT_G[b][k] = gmap[code];
            LUT_M[b][k] = (code != 1);
            n1 += (code == 2);
            n2 += (code == 3);
            nm += (code == 1);
        }
        CNT1[b] = (uint8_t)n1;
        CNT2[b] = (uint8_t)n2;
        CNTM[b] = (uint8_t)nm;
    }
    lut_ready = 1;
}

static void unpack_row(const uint8_t *src, int64_t n_all, const int64_t *keep,
                       int64_t n, uint8_t *g, uint8_t *mk, int32_t *mlist,
                       size_t npad) {
    static const uint8_t gmap[4] = {0, 0, 1, 2};
    int32_t ml = 0;
    if (keep == NULL) {
        int64_t nfull = n_all / 4;
        if (mlist) {
            for (int64_t k = 0; k < nfull; k++) {
                uint8_t b = src[k];
                memcpy(g + 4 * k, LUT_G[b], 4);
                if (__builtin_expect(CNTM[b], 0)) {
                    for (int u = 0; u < 4; u++)
                        if (((b >> (2 * u)) & 3) == 1) mlist[ml++] = (int32_t)(4 * k + u);
                }
            }
            for (int64_t i = nfull * 4; i < n_all; i++) {
                int code = (src[i >> 2] >> ((i & 3) * 2)) & 3;
                g[i] = gmap[code];
                if (code == 1) mlist[ml++] = (int32_t)i;
            }
        } else {
            for (int64_t k = 0; k < nfull; k++) memcpy(g + 4 * k, LUT_G[src[k]], 4);
            for (int64_t i = nfull * 4; i < n_all; i++)
                g[i] = gmap[(src[i >> 2] >> ((i & 3) * 2)) & 3];
        }
        if (mk) {
            for (int64_t k = 0; k < nfull; k++) memcpy(mk + 4 * k, LUT_M[src[k]], 4);
            for (int64_t i = nfull * 4; i < n_all; i++)
                mk[i] = (((src[i >> 2] >> ((i & 3) * 2)) & 3) != 1);
        }
    } else {
        for (int64_t i = 0; i < n; i++) {
            int64_t s = keep[i];
            int code = (src[s >> 2] >> ((s & 3) * 2)) & 3;
            g[i] = gmap[code];
            if (mk) mk[i] = (code != 1);
            if (mlist && code == 1) mlist[ml++] = (int32_t)i;
        }
    }
    memset(g + n, 0, npad - (size_t)n);
    if (mk) memset(mk + n, 0, npad - (size_t)n);
}

/* genotype counts per SNP: counts[4*j] = (#0, #1, #2, #missing) */
int fl_bed_counts(const uint8_t *bed, int64_t m_all, int64_t n_all, int64_t bps,
                  const int64_t *keep, int64_t n, int32_t *counts, int nthreads) {
    init_lut();
#ifdef _OPENMP
    if (nthreads > 0) omp_set_num_threads(NT(nthreads));
#endif
    int64_t nfull = n_all / 4;
    #pragma omp parallel for schedule(static) num_threads(NT(omp_get_max_threads()))
    for (int64_t j = 0; j < m_all; j++) {
        const uint8_t *src = bed + j * bps;
        int64_t n1 = 0, n2 = 0, nm = 0;
        if (keep == NULL) {
            for (int64_t k = 0; k < nfull; k++) {
                n1 += CNT1[src[k]];
                n2 += CNT2[src[k]];
                nm += CNTM[src[k]];
            }
            for (int64_t i = nfull * 4; i < n_all; i++) {
                int code = (src[i >> 2] >> ((i & 3) * 2)) & 3;
                n1 += (code == 2);
                n2 += (code == 3);
                nm += (code == 1);
            }
        } else {
            for (int64_t i = 0; i < n; i++) {
                int64_t s = keep[i];
                int code = (src[s >> 2] >> ((s & 3) * 2)) & 3;
                n1 += (code == 2);
                n2 += (code == 3);
                nm += (code == 1);
            }
        }
        counts[4 * j] = (int32_t)(n - n1 - n2 - nm);
        counts[4 * j + 1] = (int32_t)n1;
        counts[4 * j + 2] = (int32_t)n2;
        counts[4 * j + 3] = (int32_t)nm;
    }
    return 0;
}

/* ldsc.getBlockLefts, verbatim semantics (including unsorted coordinates) */
void fl_block_lefts(const double *coords, int64_t m, double max_dist, int64_t *block_left) {
    int64_t j = 0;
    for (int64_t i = 0; i < m; i++) {
        while (j < m && fabs(coords[j] - coords[i]) > max_dist) j++;
        block_left[i] = j;
    }
}

/* ------------------------------------------------------------------ */
/* LD score accumulation                                                */
/* ------------------------------------------------------------------ */
/*
 * D[i*ld + j] = sum_k X[i][k] * Y[j][k] for nx x ny rows.
 * Cache blocking: a group of `yb` rows of Y (and SEG bytes of each) stays in
 * L1 while the rows of X stream past it, so each loaded cache line of X is
 * used against yb rows.
 */
static void dot_block(const uint8_t *const *X, int nx, const uint8_t *const *Y, int ny,
                      size_t npad, int32_t *D, int ld) {
    for (int i = 0; i < nx; i++) memset(D + (size_t)i * ld, 0, sizeof(int32_t) * ny);
    size_t seg = npad < SEG ? npad : SEG;
    int yb = (int)(12288 / seg);
    yb -= yb % 4;
    if (yb < 4) yb = 4;
    for (size_t off = 0; off < npad; off += SEG) {
        size_t len = npad - off < SEG ? npad - off : SEG;
        for (int y0 = 0; y0 < ny; y0 += yb) {
            int nyb = ny - y0 < yb ? ny - y0 : yb;
            for (int i = 0; i < nx; i++)
                g_dot(X[i], Y + y0, nyb, off, len, D + (size_t)i * ld + y0);
        }
    }
}

/*
 * Symmetric dot_block for diagonal chunks (Y x Y, c x c): computes only the strict
 * upper triangle (i < j) and mirrors to the lower triangle.  Diagonal entries (i == j)
 * are not needed because block_fp(diag=1) overwrites them directly.
 */
static void dot_block_sym(const uint8_t *const *Y, int c, size_t npad, int32_t *D, int ld) {
    for (int i = 0; i < c; i++) memset(D + (size_t)i * ld, 0, sizeof(int32_t) * (size_t)c);
    size_t seg = npad < SEG ? npad : SEG;
    int yb = (int)(12288 / seg);
    yb -= yb % 4;
    if (yb < 4) yb = 4;
    for (size_t off = 0; off < npad; off += SEG) {
        size_t len = npad - off < SEG ? npad - off : SEG;
        for (int y0 = 0; y0 < c; y0 += yb) {
            int nyb = c - y0 < yb ? c - y0 : yb;
            for (int i = 0; i < y0; i++)
                g_dot(Y[i], Y + y0, nyb, off, len, D + (size_t)i * ld + y0);
            for (int i = y0; i < y0 + nyb; i++) {
                int j0 = i + 1;
                if (j0 < y0 + nyb)
                    g_dot(Y[i], Y + j0, y0 + nyb - j0, off, len, D + (size_t)i * ld + j0);
            }
        }
    }
    for (int i = 0; i < c; i++)
        for (int j = i + 1; j < c; j++)
            D[(size_t)j * ld + i] = D[(size_t)i * ld + j];
}

/*
 * Exact integer sparse missing-index correction for T, U, N:
 *   T[i, j] = sum_{k called at i} Y[j][k] = S_y[j] - sum_{k in M_i} Y[j][k]
 *   U[i, j] = sum_{k called at j} X[i][k] = S_x[i] - sum_{k in M_j} X[i][k]
 *   N[i, j] = |C_i intersect C_j| = n - |M_i| - |M_j| + |M_i intersect M_j|
 *
 * Uses bit 2 (value 4) of thread-private X[i] temporarily to compute U and N in a
 * single branchless pass over M_j, restoring X[i][k] = 0 immediately after row i.
 */
static void sparse_missing_corr(
    uint8_t **X, const int32_t *S_x, const int32_t *const *mx, const int32_t *nmx, int nx,
    const uint8_t *const *Y, const int32_t *S_y, const int32_t *const *my, const int32_t *nmy, int ny,
    int32_t n, int32_t *Dt, int32_t *Du, int32_t *Dn) {
    /* T: outer j keeps Y[j] hot in L1 across all nx rows */
    for (int j = 0; j < ny; j++) {
        const uint8_t *yj = Y[j];
        const int32_t syj = S_y[j];
        for (int i = 0; i < nx; i++) {
            const int32_t li = nmx[i];
            if (li == 0) {
                Dt[(size_t)i * ny + j] = syj;
            } else {
                const int32_t *mi = mx[i];
                int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                int u = 0;
                for (; u + 4 <= li; u += 4) {
                    s0 += yj[mi[u]];
                    s1 += yj[mi[u + 1]];
                    s2 += yj[mi[u + 2]];
                    s3 += yj[mi[u + 3]];
                }
                int32_t sub = (s0 + s1) + (s2 + s3);
                for (; u < li; u++) sub += yj[mi[u]];
                Dt[(size_t)i * ny + j] = syj - sub;
            }
        }
    }
    /* U and N fused: outer i keeps X[i] hot in L1 across all ny columns */
    for (int i = 0; i < nx; i++) {
        uint8_t *xi = X[i];
        const int32_t sxi = S_x[i];
        const int32_t li = nmx[i];
        const int32_t *mi = mx[i];
        const int32_t base = n - li;
        int32_t *ui = Du + (size_t)i * ny;
        int32_t *ni = Dn + (size_t)i * ny;
        if (li == 0) {
            for (int j = 0; j < ny; j++) {
                const int32_t lj = nmy[j];
                if (lj == 0) {
                    ui[j] = sxi;
                    ni[j] = base;
                } else {
                    const int32_t *mj = my[j];
                    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    int u = 0;
                    for (; u + 4 <= lj; u += 4) {
                        s0 += xi[mj[u]];     s1 += xi[mj[u + 1]];
                        s2 += xi[mj[u + 2]]; s3 += xi[mj[u + 3]];
                    }
                    int32_t sub = (s0 + s1) + (s2 + s3);
                    for (; u < lj; u++) sub += xi[mj[u]];
                    ui[j] = sxi - sub;
                    ni[j] = base - lj;
                }
            }
            continue;
        }
        for (int u = 0; u < li; u++) xi[mi[u]] = 4;
        for (int j = 0; j < ny; j++) {
            const int32_t lj = nmy[j];
            if (lj == 0) {
                ui[j] = sxi;
                ni[j] = base;
            } else {
                const int32_t *mj = my[j];
                int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                int32_t n0 = 0, n1 = 0, n2 = 0, n3 = 0;
                int u = 0;
                for (; u + 4 <= lj; u += 4) {
                    uint8_t v0 = xi[mj[u]],     v1 = xi[mj[u + 1]];
                    uint8_t v2 = xi[mj[u + 2]], v3 = xi[mj[u + 3]];
                    s0 += v0 & 3; n0 += v0 >> 2;
                    s1 += v1 & 3; n1 += v1 >> 2;
                    s2 += v2 & 3; n2 += v2 >> 2;
                    s3 += v3 & 3; n3 += v3 >> 2;
                }
                int32_t sub = (s0 + s1) + (s2 + s3);
                int32_t inter = (n0 + n1) + (n2 + n3);
                for (; u < lj; u++) {
                    uint8_t v = xi[mj[u]];
                    sub += v & 3;
                    inter += v >> 2;
                }
                ui[j] = sxi - sub;
                ni[j] = base - lj + inter;
            }
        }
        for (int u = 0; u < li; u++) xi[mi[u]] = 0;
    }
}

/* Symmetric sparse missing-index correction for diagonal chunks (Y x Y, c x c):
 * computes U and N in a single pass, then sets T[j, i] = U[i, j]. */
static void sparse_missing_corr_sym(
    uint8_t **Y, const int32_t *S_y, const int32_t *const *my, const int32_t *nmy, int c,
    int32_t n, int32_t *Dt, int32_t *Du, int32_t *Dn) {
    for (int i = 0; i < c; i++) {
        uint8_t *yi = Y[i];
        const int32_t syi = S_y[i];
        const int32_t li = nmy[i];
        const int32_t *mi = my[i];
        const int32_t base = n - li;
        int32_t *ui = Du + (size_t)i * c;
        int32_t *ni = Dn + (size_t)i * c;
        if (li > 0) {
            for (int u = 0; u < li; u++) yi[mi[u]] = 4;
        }
        for (int j = 0; j < c; j++) {
            if (j == i) {
                ui[j] = syi;
                ni[j] = base;
                continue;
            }
            const int32_t lj = nmy[j];
            if (lj == 0) {
                ui[j] = syi;
                ni[j] = base;
            } else {
                const int32_t *mj = my[j];
                int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                int32_t n0 = 0, n1 = 0, n2 = 0, n3 = 0;
                int u = 0;
                for (; u + 4 <= lj; u += 4) {
                    uint8_t v0 = yi[mj[u]],     v1 = yi[mj[u + 1]];
                    uint8_t v2 = yi[mj[u + 2]], v3 = yi[mj[u + 3]];
                    s0 += v0 & 3; n0 += v0 >> 2;
                    s1 += v1 & 3; n1 += v1 >> 2;
                    s2 += v2 & 3; n2 += v2 >> 2;
                    s3 += v3 & 3; n3 += v3 >> 2;
                }
                int32_t sub = (s0 + s1) + (s2 + s3);
                int32_t inter = (n0 + n1) + (n2 + n3);
                for (; u < lj; u++) {
                    uint8_t v = yi[mj[u]];
                    sub += v & 3;
                    inter += v >> 2;
                }
                ui[j] = syi - sub;
                ni[j] = base - lj + inter;
            }
        }
        if (li > 0) {
            for (int u = 0; u < li; u++) yi[mi[u]] = 0;
        }
    }
    for (int i = 0; i < c; i++)
        for (int j = 0; j < c; j++)
            Dt[(size_t)j * c + i] = Du[(size_t)i * c + j];
}

/*
 * Floating point part of one work item.  Everything below is written once as
 * always-inline code and instantiated three times (SSE2 / AVX2+FMA / AVX-512) by the
 * wrappers further down; the variant is chosen at run time from CPUID feature bits.
 */
typedef struct {
    double inv_denom;            /* 1/(n-2) (or 1/n when n <= 2) */
    int c, c8;                   /* chunk size; padded row width of R */
    const double *Sb, *mub, *qb; /* per chunk SNP: sum, mean, 1/sqrt(centred SS) */
    /* chunk annotations grouped by column (CSC) */
    int ncol;
    const int32_t *cols, *cptr, *cj;
    const double *cval;
    /* annotations of the left-window rows, grouped by column within each row block */
    const int64_t *bg, *gptr;
    const int32_t *ga, *erow;
    const double *eval;
    int64_t n_a;
    int rb8;                     /* padded row width of RT */
} chunk_t;

/*
 * out[0..width) (+)= sum_e vals[e] * base[(idx[e] - off) * ld + 0..width), summed in the
 * order of e.  Eight vector accumulators hold the partial sums of one strip in
 * registers for the whole sum (no store-to-load round trip per term).  Instantiated
 * for 2-, 4- and 8-double vectors so that the accumulators fit the register file of
 * SSE2, AVX2 and AVX-512; width is a multiple of 64 (all buffers are padded), and the
 * order of additions per output element is the same in every variant.
 */
#define DEF_LINCOMB(NAME, VT, VW)                                                          \
    typedef double VT __attribute__((vector_size(8 * VW), aligned(8), may_alias));          \
    FL_INLINE void NAME(const double *restrict base, size_t ld, const int32_t *restrict idx, \
                        int64_t off, const double *restrict vals, int64_t ne, int width,     \
                        double *restrict out, const int init) {                              \
        for (int w0 = 0; w0 < width; w0 += 8 * VW) {                                         \
            VT t0, t1, t2, t3, t4, t5, t6, t7;                                               \
            double *o = out + w0;                                                            \
            int64_t e = 0;                                                                   \
            if (init) {                                                                      \
                const double v = vals[0];                                                    \
                const double *r = base + (size_t)(idx[0] - off) * ld + w0;                   \
                t0 = v * *(const VT *)(r);          t1 = v * *(const VT *)(r + VW);          \
                t2 = v * *(const VT *)(r + 2 * VW); t3 = v * *(const VT *)(r + 3 * VW);      \
                t4 = v * *(const VT *)(r + 4 * VW); t5 = v * *(const VT *)(r + 5 * VW);      \
                t6 = v * *(const VT *)(r + 6 * VW); t7 = v * *(const VT *)(r + 7 * VW);      \
                e = 1;                                                                       \
            } else {                                                                         \
                t0 = *(const VT *)(o);          t1 = *(const VT *)(o + VW);                  \
                t2 = *(const VT *)(o + 2 * VW); t3 = *(const VT *)(o + 3 * VW);              \
                t4 = *(const VT *)(o + 4 * VW); t5 = *(const VT *)(o + 5 * VW);              \
                t6 = *(const VT *)(o + 6 * VW); t7 = *(const VT *)(o + 7 * VW);              \
            }                                                                                \
            for (; e < ne; e++) {                                                            \
                const double v = vals[e];                                                    \
                const double *r = base + (size_t)(idx[e] - off) * ld + w0;                   \
                t0 += v * *(const VT *)(r);          t1 += v * *(const VT *)(r + VW);        \
                t2 += v * *(const VT *)(r + 2 * VW); t3 += v * *(const VT *)(r + 3 * VW);    \
                t4 += v * *(const VT *)(r + 4 * VW); t5 += v * *(const VT *)(r + 5 * VW);    \
                t6 += v * *(const VT *)(r + 6 * VW); t7 += v * *(const VT *)(r + 7 * VW);    \
            }                                                                                \
            *(VT *)(o) = t0;          *(VT *)(o + VW) = t1;                                  \
            *(VT *)(o + 2 * VW) = t2; *(VT *)(o + 3 * VW) = t3;                              \
            *(VT *)(o + 4 * VW) = t4; *(VT *)(o + 5 * VW) = t5;                              \
            *(VT *)(o + 6 * VW) = t6; *(VT *)(o + 7 * VW) = t7;                              \
        }                                                                                    \
    }
DEF_LINCOMB(lincomb2, vd2, 2)
DEF_LINCOMB(lincomb4, vd4, 4)
DEF_LINCOMB(lincomb8, vd8, 8)
#define STRIP 64 /* padding unit of row widths (doubles) */
#define LINCOMB(...)                                         \
    do {                                                     \
        if (vw == 8) lincomb8(__VA_ARGS__);                  \
        else if (vw == 4) lincomb4(__VA_ARGS__);             \
        else lincomb2(__VA_ARGS__);                          \
    } while (0)

/*
 * nb rows (SNPs i0..i0+nb) against the chunk:
 *   D (+ Dt, Du, Dn with missing data): integer dot products, nb x c
 *   -> R (nb x c, row-major) and RT (its transpose): bias-adjusted r^2
 *   -> cs[i, a] += sum_j R[i][j] annot[lB+j, a]                     ("right")
 *   -> PT[a][j] += sum_i annot[i0+i, a] R[i][j]  (if PT != NULL)    ("left")
 */
FL_INLINE void block_fp(const int vw, const chunk_t *ck, int nb, int64_t i0,
                        const double *restrict mu, const double *restrict q,
                        const int32_t *restrict D, const int32_t *restrict Dt,
                        const int32_t *restrict Du, const int32_t *restrict Dn, int diag,
                        double *restrict R, double *restrict RT, double *restrict T,
                        double *restrict cs, int64_t g, double *restrict PT, uint8_t *flag,
                        int32_t *touched, int *ntouched) {
    const int c = ck->c, c8 = ck->c8, rb8 = ck->rb8;
    const double idn = ck->inv_denom;
    const double *restrict Sb = ck->Sb, *restrict mub = ck->mub, *restrict qb = ck->qb;
    TIC;
    /* integer dot products -> LDSC's r^2 - (1 - r^2)/(n - 2) */
    if (Dt == NULL) {
        /* no missing genotypes in these SNPs:  n*cov = x.y - mean_i * sum_j */
        for (int i = 0; i < nb; i++) {
            const double mui = mu[i], qi = q[i];
            const int32_t *restrict d = D + (size_t)i * c;
            double *restrict r = R + (size_t)i * c8;
            for (int j = 0; j < c; j++) {
                double x = ((double)d[j] - mui * Sb[j]) * qi * qb[j];
                double sq = x * x;
                r[j] = sq - (1.0 - sq) * idn;
            }
        }
    } else {
        /* missing genotypes are mean-imputed (as in LDSC):
         *   n*cov = x.y - mean_i * T - mean_j * U + mean_i * mean_j * N
         * T = sum of g_j over the calls of i, U = sum of g_i over the calls of j,
         * N = number of individuals called at both SNPs. */
        for (int i = 0; i < nb; i++) {
            const double mui = mu[i], qi = q[i];
            const int32_t *restrict d = D + (size_t)i * c, *restrict t = Dt + (size_t)i * c;
            const int32_t *restrict u = Du + (size_t)i * c, *restrict nn = Dn + (size_t)i * c;
            double *restrict r = R + (size_t)i * c8;
            for (int j = 0; j < c; j++) {
                double muj = mub[j];
                double C = (double)d[j] - mui * (double)t[j] - muj * (double)u[j] +
                           mui * muj * (double)nn[j];
                double x = C * qi * qb[j];
                double sq = x * x;
                r[j] = sq - (1.0 - sq) * idn;
            }
        }
    }
    if (diag) /* a SNP with itself: r = 1 exactly */
        for (int i = 0; i < nb; i++) R[(size_t)i * c8 + i] = q[i] > 0 ? 1.0 : -idn;
    for (int i = 0; i < nb; i++)
        for (int j = 0; j < c; j++) RT[(size_t)j * rb8 + i] = R[(size_t)i * c8 + j];
    TOC(1);

    /* right: one linear combination of the rows of RT per annotation column */
    {
        const int width = (nb + STRIP - 1) / STRIP * STRIP;
        const int64_t n_a = ck->n_a;
        for (int k = 0; k < ck->ncol; k++) {
            const int e0 = ck->cptr[k], ne = ck->cptr[k + 1] - e0;
            LINCOMB(RT, (size_t)rb8, ck->cj + e0, 0, ck->cval + e0, ne, width, T, 1);
            double *p = cs + ck->cols[k];
            for (int i = 0; i < nb; i++) p[(size_t)i * n_a] += T[i];
        }
    }
    TOC(2);

    /* left: one linear combination of the rows of R per annotation column present in
     * this row block, accumulated into the chunk's partial sums PT */
    if (PT != NULL) {
        const int64_t i1 = i0 + nb;
        const int32_t *erow = ck->erow;
        for (int64_t gg = ck->bg[g]; gg < ck->bg[g + 1]; gg++) {
            int64_t ea = ck->gptr[gg], eb = ck->gptr[gg + 1];
            while (ea < eb && erow[ea] < i0) ea++;
            while (eb > ea && erow[eb - 1] >= i1) eb--;
            if (eb == ea) continue;
            const int32_t a = ck->ga[gg];
            if (!flag[a]) {
                flag[a] = 1;
                touched[(*ntouched)++] = a;
                LINCOMB(R, (size_t)c8, erow + ea, i0, ck->eval + ea, eb - ea, c8,
                        PT + (size_t)a * c8, 1);
            } else {
                LINCOMB(R, (size_t)c8, erow + ea, i0, ck->eval + ea, eb - ea, c8,
                        PT + (size_t)a * c8, 0);
            }
        }
    }
    TOC(3);
}

#define BLOCK_FP_ARGS const chunk_t *ck, int nb, int64_t i0, const double *mu, const double *q, \
    const int32_t *D, const int32_t *Dt, const int32_t *Du, const int32_t *Dn, int diag, \
    double *R, double *RT, double *T, double *cs, int64_t g, double *PT, uint8_t *flag, \
    int32_t *touched, int *ntouched
#define BLOCK_FP_PASS ck, nb, i0, mu, q, D, Dt, Du, Dn, diag, R, RT, T, cs, g, PT, flag, \
    touched, ntouched
typedef void (*block_fn)(BLOCK_FP_ARGS);

static void block_fp_base(BLOCK_FP_ARGS) { block_fp(2, BLOCK_FP_PASS); }
#if FL_X86
__attribute__((target("avx2,fma")))
static void block_fp_avx2(BLOCK_FP_ARGS) { block_fp(4, BLOCK_FP_PASS); }
__attribute__((target("avx512f,avx512vl,avx512dq,avx512bw,avx2,fma")))
static void block_fp_avx512(BLOCK_FP_ARGS) { block_fp(8, BLOCK_FP_PASS); }
#endif

static block_fn g_block = NULL;
static const char *g_fp_name = "unset";
static int g_fp_force = -1; /* -1 auto, 0 base, 1 avx2+fma, 2 avx512 */

static void pick_fp(void) {
    g_block = block_fp_base;
    g_fp_name = "base";
#if FL_X86
    __builtin_cpu_init();
    int has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    int has_512 = has_avx2 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl") &&
                  __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512bw");
    int want = g_fp_force;
    if (want < 0) want = has_512 ? 2 : (has_avx2 ? 1 : 0);
    if (want >= 2 && has_512) { g_block = block_fp_avx512; g_fp_name = "avx512"; }
    else if (want >= 1 && has_avx2) { g_block = block_fp_avx2; g_fp_name = "avx2+fma"; }
#endif
}

const char *fl_fp_name(void) {
    if (!g_block) pick_fp();
    return g_fp_name;
}

void fl_force_fp(int level) {
    g_fp_force = level;
    pick_fp();
}

/* everything one thread needs to process a segment of the plan */
typedef struct {
    uint8_t *G, *Mk;          /* ring buffers: genotypes, optional dense call masks */
    int32_t **mlist;          /* ring buffer: per-slot sparse missing-index lists */
    int32_t *mlen, *mcap;     /* per-slot missing counts and capacities */
    double *PT;               /* n_a x c8 partial sums for the current chunk's rows */
    uint8_t *flag;            /* n_a */
    int32_t *touched;         /* n_a */
    uint8_t **Bg, **X;
    const uint8_t **Bm, **XM;
    const int32_t **Bml, **Xml;
    int32_t *Bmn, *Xmn, *Sbi, *Sxi;
    double *Sb, *mub, *qb;
    int32_t *ccols, *ccptr, *ccnt, *cj;
    double *cval;
    int64_t ce_cap;
    int32_t *D;
    double *R, *RT, *T;
    int64_t cap;
    int ok;
} thread_t;

typedef struct {
    const uint8_t *bed;
    int64_t n_all, bps, m, n, n_a;
    const int64_t *snp_idx, *keep, *plan, *indptr;
    const int32_t *indices;
    const double *data;
    size_t npad;
    int any_missing, any_dense_missing, cmax, cmax8, rbx, rb8;
    int64_t cap, rb;
    const double *S, *mu, *q;
    const int32_t *Si, *nmiss;
    const uint8_t *hm, *ones_row;
    const int64_t *bg, *gptr;
    const int32_t *ga, *erow;
    const double *eval;
    double *cor_sum;
} shared_t;

static int thread_alloc(thread_t *t, const shared_t *sh) {
    const size_t dsz = (size_t)sh->rbx * sh->cmax;
    memset(t, 0, sizeof(*t));
    t->cap = sh->cap;
    t->G = xmalloc((size_t)sh->cap * sh->npad);
    t->Mk = sh->any_dense_missing ? xmalloc((size_t)sh->cap * sh->npad) : NULL;
    if (sh->any_missing) {
        t->mlist = calloc((size_t)sh->cap, sizeof(int32_t *));
        t->mlen = calloc((size_t)sh->cap, sizeof(int32_t));
        t->mcap = calloc((size_t)sh->cap, sizeof(int32_t));
    }
    t->PT = xmalloc(sizeof(double) * (size_t)sh->n_a * sh->cmax8);
    t->flag = xmalloc((size_t)sh->n_a);
    t->touched = xmalloc(sizeof(int32_t) * sh->n_a);
    t->Bg = xmalloc(sizeof(uint8_t *) * sh->cmax);
    t->Bm = xmalloc(sizeof(uint8_t *) * sh->cmax);
    t->X = xmalloc(sizeof(uint8_t *) * (size_t)sh->rbx);
    t->XM = xmalloc(sizeof(uint8_t *) * (size_t)sh->rbx);
    t->Bml = xmalloc(sizeof(int32_t *) * sh->cmax);
    t->Xml = xmalloc(sizeof(int32_t *) * (size_t)sh->rbx);
    t->Bmn = xmalloc(sizeof(int32_t) * sh->cmax);
    t->Xmn = xmalloc(sizeof(int32_t) * (size_t)sh->rbx);
    t->Sbi = xmalloc(sizeof(int32_t) * sh->cmax);
    t->Sxi = xmalloc(sizeof(int32_t) * (size_t)sh->rbx);
    t->Sb = xmalloc(sizeof(double) * sh->cmax8);
    t->mub = xmalloc(sizeof(double) * sh->cmax8);
    t->qb = xmalloc(sizeof(double) * sh->cmax8);
    t->ccols = xmalloc(sizeof(int32_t) * (sh->n_a + 1));
    t->ccptr = xmalloc(sizeof(int32_t) * (sh->n_a + 2));
    t->ccnt = xmalloc(sizeof(int32_t) * (sh->n_a + 1));
    t->ce_cap = 4096;
    t->cj = xmalloc(sizeof(int32_t) * t->ce_cap);
    t->cval = xmalloc(sizeof(double) * t->ce_cap);
    t->D = xmalloc(sizeof(int32_t) * dsz * (sh->any_missing ? 4 : 1));
    t->R = xmalloc(sizeof(double) * (size_t)sh->rbx * sh->cmax8);
    t->RT = xmalloc(sizeof(double) * (size_t)sh->cmax * sh->rb8);
    t->T = xmalloc(sizeof(double) * sh->rb8);
    t->ok = t->G && (!sh->any_dense_missing || t->Mk) &&
            (!sh->any_missing || (t->mlist && t->mlen && t->mcap)) &&
            t->PT && t->flag && t->touched && t->Bg && t->Bm && t->X && t->XM &&
            t->Bml && t->Xml && t->Bmn && t->Xmn && t->Sbi && t->Sxi &&
            t->Sb && t->mub && t->qb && t->ccols && t->ccptr && t->ccnt &&
            t->cj && t->cval && t->D && t->R && t->RT && t->T;
    if (t->ok) {
        memset(t->flag, 0, (size_t)sh->n_a);
        memset(t->ccnt, 0, sizeof(int32_t) * (sh->n_a + 1));
        memset(t->R, 0, sizeof(double) * (size_t)sh->rbx * sh->cmax8);
        memset(t->RT, 0, sizeof(double) * (size_t)sh->cmax * sh->rb8);
    }
    return t->ok;
}

static void thread_free(thread_t *t) {
    if (t->mlist) {
        for (int64_t i = 0; i < t->cap; i++) free(t->mlist[i]);
        free(t->mlist);
    }
    free(t->mlen); free(t->mcap);
    free(t->G); free(t->Mk); free(t->PT); free(t->flag); free(t->touched); free(t->Bg);
    free(t->Bm); free(t->X); free(t->XM); free(t->Bml); free(t->Xml); free(t->Bmn);
    free(t->Xmn); free(t->Sbi); free(t->Sxi); free(t->Sb); free(t->mub); free(t->qb);
    free(t->ccols); free(t->ccptr); free(t->ccnt); free(t->cj); free(t->cval); free(t->D);
    free(t->R); free(t->RT); free(t->T);
}

/*
 * Process plan steps [s0, s1).  Rows >= row0 (the first chunk of the segment) belong
 * to this segment and are updated in cor_sum directly; contributions to earlier rows
 * (the left window of the segment's first chunks, owned by previous segments) go to
 * `spill`, whose row 0 is SNP spill_lo.
 */
static int run_segment(const shared_t *sh, thread_t *t, int64_t s0, int64_t s1, double *spill,
                       int64_t spill_lo) {
    const int64_t n_a = sh->n_a, cap = sh->cap, rb = sh->rb;
    const size_t npad = sh->npad;
    const int cmax = sh->cmax, c8 = sh->cmax8, rbx = sh->rbx;
    const size_t dsz = (size_t)rbx * cmax;
    const int64_t *plan = sh->plan, *indptr = sh->indptr;
    const int32_t *indices = sh->indices;
    const uint8_t *hm = sh->hm;
    const int64_t row0 = plan[3 * s0 + 1];
    uint8_t *G = t->G, *Mk = t->Mk;
    int32_t *D = t->D;
#define GROW(i) (G + (size_t)((i) % cap) * npad)
#define MROW(i) (hm[i] ? Mk + (size_t)((i) % cap) * npad : sh->ones_row)

    int64_t unpacked = plan[3 * s0]; /* SNPs [.., unpacked) are in the ring buffer */
    for (int64_t s = s0; s < s1; s++) {
        const int64_t lA = plan[3 * s], lB = plan[3 * s + 1];
        const int c = (int)plan[3 * s + 2];
        if (c <= 0) continue;

        /* decode new SNPs into the ring buffer */
        int64_t first = unpacked > lA ? unpacked : lA;
        for (int64_t i = first; i < lB + c; i++) {
            int64_t slot = i % cap;
            uint8_t *mk_dst = (Mk && hm[i]) ? Mk + (size_t)slot * npad : NULL;
            int32_t *ml_dst = NULL;
            if (t->mlist) {
                int32_t nm = sh->nmiss[i];
                t->mlen[slot] = nm;
                if (hm[i] == 1 && nm > 0) {
                    if (nm > t->mcap[slot]) {
                        int32_t ncap = nm < 32 ? 32 : nm + nm / 2;
                        int32_t *np = realloc(t->mlist[slot], (size_t)ncap * sizeof(int32_t));
                        if (!np) return -1;
                        t->mlist[slot] = np;
                        t->mcap[slot] = ncap;
                    }
                    ml_dst = t->mlist[slot];
                }
            }
            unpack_row(sh->bed + sh->snp_idx[i] * sh->bps, sh->n_all, sh->keep, sh->n,
                       GROW(i), mk_dst, ml_dst, npad);
        }
        if (lB + c > unpacked) unpacked = lB + c;

        /* describe the chunk */
        int chunk_missing = 0;
        for (int j = 0; j < c; j++) {
            int64_t g = lB + j;
            int64_t slot = g % cap;
            t->Bg[j] = GROW(g);
            if (Mk) t->Bm[j] = MROW(g);
            if (t->mlist) { t->Bml[j] = t->mlist[slot]; t->Bmn[j] = t->mlen[slot]; }
            t->Sbi[j] = sh->Si[g];
            t->Sb[j] = sh->S[g]; t->mub[j] = sh->mu[g]; t->qb[j] = sh->q[g];
            chunk_missing |= hm[g];
        }

        /* chunk annotations, grouped by column (CSC), columns ascending */
        const int64_t e0 = indptr[lB], e1 = indptr[lB + c];
        if (e1 - e0 > t->ce_cap) {
            t->ce_cap = (e1 - e0) * 2;
            free(t->cj); free(t->cval);
            t->cj = xmalloc(sizeof(int32_t) * t->ce_cap);
            t->cval = xmalloc(sizeof(double) * t->ce_cap);
            if (!t->cj || !t->cval) return -1;
        }
        int32_t *ccols = t->ccols, *ccptr = t->ccptr, *ccnt = t->ccnt, *cj = t->cj;
        double *cval = t->cval;
        int ncol = 0;
        for (int64_t e = e0; e < e1; e++) ccnt[indices[e]]++;
        if (e1 - e0 > n_a / 4) {
            for (int64_t a = 0; a < n_a; a++)
                if (ccnt[a]) ccols[ncol++] = (int32_t)a;
        } else {
            for (int64_t e = e0; e < e1; e++)
                if (ccnt[indices[e]] > 0) { ccols[ncol++] = indices[e]; ccnt[indices[e]] = -ccnt[indices[e]]; }
            qsort(ccols, (size_t)ncol, sizeof(int32_t), cmp_i32);
            for (int u = 0; u < ncol; u++) ccnt[ccols[u]] = -ccnt[ccols[u]];
        }
        {
            int32_t ei = 0;
            for (int u = 0; u < ncol; u++) {
                ccptr[u] = ei;
                int32_t k = ccnt[ccols[u]];
                ccnt[ccols[u]] = ei; /* running insert position */
                ei += k;
            }
            ccptr[ncol] = ei;
            for (int j = 0; j < c; j++)
                for (int64_t e = indptr[lB + j]; e < indptr[lB + j + 1]; e++) {
                    int32_t w = ccnt[indices[e]]++;
                    cj[w] = j;
                    cval[w] = sh->data[e];
                }
            for (int u = 0; u < ncol; u++) ccnt[ccols[u]] = 0;
        }

        chunk_t ck;
        ck.inv_denom = 1.0 / (double)(sh->n > 2 ? sh->n - 2 : sh->n);
        ck.c = c; ck.c8 = c8; ck.Sb = t->Sb; ck.mub = t->mub; ck.qb = t->qb;
        ck.ncol = ncol; ck.cols = ccols; ck.cptr = ccptr; ck.cj = cj; ck.cval = cval;
        ck.bg = sh->bg; ck.gptr = sh->gptr; ck.ga = sh->ga; ck.erow = sh->erow; ck.eval = sh->eval;
        ck.n_a = n_a; ck.rb8 = sh->rb8;

        /* ---- left window x chunk: row blocks on a fixed global grid (split at row0) ---- */
        int ntouched = 0;
        int64_t i0 = lA;
        while (i0 < lB) {
            int64_t i1 = (i0 / rb + 1) * rb;
            if (i1 > lB) i1 = lB;
            if (i0 < row0 && i1 > row0) i1 = row0;
            const int nb = (int)(i1 - i0);
            int miss = chunk_missing;
            for (int i = 0; i < nb; i++) {
                int64_t gi = i0 + i;
                t->X[i] = GROW(gi);
                miss |= hm[gi];
            }
            TIC;
            dot_block((const uint8_t *const *)t->X, nb, (const uint8_t *const *)t->Bg, c, npad, D, c);
            if (miss == 1) {
                for (int i = 0; i < nb; i++) {
                    int64_t gi = i0 + i;
                    int64_t slot = gi % cap;
                    t->Xml[i] = t->mlist[slot];
                    t->Xmn[i] = t->mlen[slot];
                    t->Sxi[i] = sh->Si[gi];
                }
                sparse_missing_corr(t->X, t->Sxi, t->Xml, t->Xmn, nb,
                                    (const uint8_t *const *)t->Bg, t->Sbi, t->Bml, t->Bmn, c,
                                    (int32_t)sh->n, D + dsz, D + 2 * dsz, D + 3 * dsz);
            } else if (miss >= 2) {
                for (int i = 0; i < nb; i++) t->XM[i] = MROW(i0 + i);
                dot_block(t->XM, nb, (const uint8_t *const *)t->Bg, c, npad, D + dsz, c);     /* T */
                dot_block((const uint8_t *const *)t->X, nb, t->Bm, c, npad, D + 2 * dsz, c); /* U */
                dot_block(t->XM, nb, t->Bm, c, npad, D + 3 * dsz, c);                         /* N */
            }
            TOC(0);
            double *cs = i0 >= row0 ? sh->cor_sum + (size_t)i0 * n_a
                                    : spill + (size_t)(i0 - spill_lo) * n_a;
            g_block(&ck, nb, i0, sh->mu + i0, sh->q + i0, D, miss ? D + dsz : NULL, D + 2 * dsz,
                    D + 3 * dsz, 0, t->R, t->RT, t->T, cs, i0 / rb, t->PT, t->flag, t->touched,
                    &ntouched);
            i0 = i1;
        }
        /* add the chunk's partial sums to its rows */
        for (int u = 0; u < ntouched; u++) {
            const int32_t a = t->touched[u];
            const double *p = t->PT + (size_t)a * c8;
            double *o = sh->cor_sum + (size_t)lB * n_a + a;
            for (int j = 0; j < c; j++) o[(size_t)j * n_a] += p[j];
            t->flag[a] = 0;
        }

        /* ---- pairs inside the chunk (including each SNP with itself) ---- */
        dot_block_sym((const uint8_t *const *)t->Bg, c, npad, D, c);
        if (chunk_missing == 1) {
            sparse_missing_corr_sym(t->Bg, t->Sbi, t->Bml, t->Bmn, c,
                                    (int32_t)sh->n, D + dsz, D + 2 * dsz, D + 3 * dsz);
        } else if (chunk_missing >= 2) {
            dot_block(t->Bm, c, (const uint8_t *const *)t->Bg, c, npad, D + dsz, c);
            int32_t *Dt = D + dsz, *Du = D + 2 * dsz;
            for (int i = 0; i < c; i++)
                for (int j = 0; j < c; j++) Du[(size_t)j * c + i] = Dt[(size_t)i * c + j];
            dot_block_sym(t->Bm, c, npad, D + 3 * dsz, c);
        }
        g_block(&ck, c, lB, t->mub, t->qb, D, chunk_missing ? D + dsz : NULL, D + 2 * dsz,
                D + 3 * dsz, 1, t->R, t->RT, t->T, sh->cor_sum + (size_t)lB * n_a, 0, NULL, NULL,
                NULL, NULL);
    }
    return 0;
#undef GROW
#undef MROW
}

/*
 * plan: n_steps x 3 (l_A, l_B, c): SNPs [l_B, l_B+c) are paired with every SNP
 * in [l_A, l_B) and with each other.  This is exactly the set of pairs that
 * ldsc.py's __corSumVarBlocks__ visits.
 *
 * Parallelism: the plan is cut into segments of consecutive steps (a fixed function of
 * the plan, NOT of the thread count).  A segment is processed by one thread with its
 * own genotype ring buffer; updates that fall on rows owned by earlier segments are
 * collected in a per-segment spill buffer and added afterwards in segment order.  The
 * floating point result is therefore identical for any number of threads.
 */
int fl_ld_scores(const uint8_t *bed, int64_t n_all, int64_t bps,
                 const int64_t *snp_idx, int64_t m,
                 const int64_t *keep, int64_t n,
                 const int32_t *counts,
                 const int64_t *plan, int64_t n_steps,
                 const int64_t *indptr, const int32_t *indices, const double *data,
                 int64_t n_a, double *cor_sum, int nthreads) {
    init_lut();
    if (!g_dot) pick_dot();
    if (!g_block) pick_fp();
#ifdef _OPENMP
    if (nthreads > 0) omp_set_num_threads(NT(nthreads));
    const int nthr = omp_get_max_threads();
#else
    const int nthr = 1;
#endif
    int rc = 0;
    if (n_steps <= 0 || m <= 0) return 0;
    shared_t sh;
    memset(&sh, 0, sizeof(sh));
    sh.bed = bed; sh.n_all = n_all; sh.bps = bps; sh.m = m; sh.n = n; sh.n_a = n_a;
    sh.snp_idx = snp_idx; sh.keep = keep; sh.plan = plan; sh.indptr = indptr;
    sh.indices = indices; sh.data = data; sh.cor_sum = cor_sum;
    sh.npad = ((size_t)n + 63) / 64 * 64;
    if (sh.npad == 0) sh.npad = 64;

    /* ---- per-SNP statistics from the genotype counts ---- */
    double *S = xmalloc(sizeof(double) * m), *mu = xmalloc(sizeof(double) * m);
    double *q = xmalloc(sizeof(double) * m);
    int32_t *Si = xmalloc(sizeof(int32_t) * m), *nmiss = xmalloc(sizeof(int32_t) * m);
    uint8_t *hm = xmalloc(m), *ones_row = xmalloc(sh.npad);
    int64_t *bg = NULL, *gptr = NULL, *seg = NULL;
    int32_t *erow = NULL, *ga = NULL, *cnt = NULL, *pos = NULL;
    double *eval = NULL, **spills = NULL;
    thread_t *thr = NULL;
    if (!S || !mu || !q || !Si || !nmiss || !hm || !ones_row) { rc = -1; goto done; }
    int64_t sparse_thresh = n / 20; /* <= 5% missing uses exact sparse index lists */
    if (sparse_thresh < 16) sparse_thresh = n / 4;
    for (int64_t j = 0; j < m; j++) {
        int32_t i1 = counts[4 * j + 1], i2 = counts[4 * j + 2], im = counts[4 * j + 3];
        double n1 = i1, n2 = i2, nm = im;
        double nnj = (double)n - nm;
        double s = n1 + 2.0 * n2, ss = n1 + 4.0 * n2;
        S[j] = s;
        Si[j] = i1 + 2 * i2;
        nmiss[j] = im;
        mu[j] = nnj > 0 ? s / nnj : 0.0;
        double var = nnj > 0 ? ss - s * s / nnj : 0.0;
        q[j] = var > 0 ? 1.0 / sqrt(var) : 0.0;
        if (im == 0) hm[j] = 0;
        else if ((int64_t)im <= sparse_thresh) hm[j] = 1;
        else hm[j] = 2;
        sh.any_missing |= (im > 0);
        sh.any_dense_missing |= (hm[j] == 2);
    }
    memset(ones_row, 0, sh.npad);
    memset(ones_row, 1, (size_t)n);
    sh.S = S; sh.mu = mu; sh.q = q; sh.Si = Si; sh.nmiss = nmiss;
    sh.hm = hm; sh.ones_row = ones_row;

    /* ---- sizes ---- */
    int64_t maxspan = 1;
    int cmax = 1;
    double total_pairs = 0;
    for (int64_t s = 0; s < n_steps; s++) {
        int64_t lA = plan[3 * s], lB = plan[3 * s + 1], c = plan[3 * s + 2];
        if (lB + c - lA > maxspan) maxspan = lB + c - lA;
        if (c > cmax) cmax = (int)c;
        total_pairs += (double)c * (double)(lB - lA) + 0.5 * (double)c * (double)c;
    }
    const int64_t rb = ROW_BLOCK;
    sh.cap = maxspan; sh.rb = rb; sh.cmax = cmax;
    sh.cmax8 = (cmax + STRIP - 1) / STRIP * STRIP;        /* padded chunk width */
    sh.rbx = (int)(rb > cmax ? rb : cmax);                /* max rows in a work item */
    sh.rb8 = (sh.rbx + STRIP - 1) / STRIP * STRIP;        /* padded work-item height */

    /* ---- annotations grouped by column inside each global row block ---- */
    const int64_t nnz = indptr[m];
    const int64_t ngrid = (m + rb - 1) / rb;
    bg = xmalloc(sizeof(int64_t) * (ngrid + 1)); /* block -> first group */
    erow = xmalloc(sizeof(int32_t) * (nnz + 1));
    eval = xmalloc(sizeof(double) * (nnz + 1));
    cnt = xmalloc(sizeof(int32_t) * (n_a + 1));
    pos = xmalloc(sizeof(int32_t) * (n_a + 1));
    if (!bg || !erow || !eval || !cnt || !pos) { rc = -1; goto done; }
    {
        memset(cnt, 0, sizeof(int32_t) * (n_a + 1));
        int64_t ng = 0;
        for (int64_t g = 0; g < ngrid; g++) { /* count groups */
            int64_t r0 = g * rb, r1 = r0 + rb < m ? r0 + rb : m;
            for (int64_t e = indptr[r0]; e < indptr[r1]; e++)
                if (cnt[indices[e]]++ == 0) ng++;
            for (int64_t e = indptr[r0]; e < indptr[r1]; e++) cnt[indices[e]] = 0;
        }
        ga = xmalloc(sizeof(int32_t) * (ng + 1));
        gptr = xmalloc(sizeof(int64_t) * (ng + 1));
        if (!ga || !gptr) { rc = -1; goto done; }
        int64_t gi = 0, ei = 0;
        for (int64_t g = 0; g < ngrid; g++) {
            int64_t r0 = g * rb, r1 = r0 + rb < m ? r0 + rb : m;
            bg[g] = gi;
            int64_t e0 = indptr[r0], e1 = indptr[r1];
            for (int64_t e = e0; e < e1; e++) cnt[indices[e]]++;
            int64_t gstart = gi; /* columns in ascending order */
            if (e1 - e0 > n_a / 4) {
                for (int64_t a = 0; a < n_a; a++)
                    if (cnt[a]) ga[gi++] = (int32_t)a;
            } else {
                for (int64_t e = e0; e < e1; e++)
                    if (cnt[indices[e]] > 0) { ga[gi++] = indices[e]; cnt[indices[e]] = -cnt[indices[e]]; }
                qsort(ga + gstart, (size_t)(gi - gstart), sizeof(int32_t), cmp_i32);
                for (int64_t u = gstart; u < gi; u++) cnt[ga[u]] = -cnt[ga[u]];
            }
            for (int64_t u = gstart; u < gi; u++) {
                gptr[u] = ei;
                pos[ga[u]] = (int32_t)(ei - e0);
                ei += cnt[ga[u]];
                cnt[ga[u]] = 0;
            }
            for (int64_t r = r0; r < r1; r++)
                for (int64_t e = indptr[r]; e < indptr[r + 1]; e++) {
                    int64_t w = e0 + pos[indices[e]]++;
                    erow[w] = (int32_t)r;
                    eval[w] = data[e];
                }
        }
        bg[ngrid] = gi;
        gptr[gi] = ei;
    }
    sh.bg = bg; sh.gptr = gptr; sh.ga = ga; sh.erow = erow; sh.eval = eval;

    /* ---- segments: at most MAX_SEG runs of consecutive steps with about equal work ---- */
#define MAX_SEG 512
    int64_t nseg = n_steps / 4;
    if (nseg > MAX_SEG) nseg = MAX_SEG;
    if (nseg < 1) nseg = 1;
    seg = xmalloc(sizeof(int64_t) * (nseg + 1));
    spills = xmalloc(sizeof(double *) * (nseg + 1));
    thr = xmalloc(sizeof(thread_t) * nthr);
    if (!seg || !spills || !thr) { rc = -1; goto done; }
    memset(thr, 0, sizeof(thread_t) * nthr);
    {
        double acc = 0;
        int64_t k = 1;
        seg[0] = 0;
        for (int64_t s = 0; s < n_steps && k < nseg; s++) {
            int64_t lA = plan[3 * s], lB = plan[3 * s + 1], c = plan[3 * s + 2];
            acc += (double)c * (double)(lB - lA) + 0.5 * (double)c * (double)c;
            if (acc >= total_pairs * (double)k / (double)nseg && s + 1 < n_steps) seg[k++] = s + 1;
        }
        nseg = k;
        seg[nseg] = n_steps;
    }

    int alloc_fail = 0;
    #pragma omp parallel num_threads(NT(nthr))
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        if (!thread_alloc(&thr[tid], &sh)) {
            #pragma omp atomic write
            alloc_fail = 1;
        }
    }
    if (alloc_fail) { rc = -1; goto done; }

    /* waves of segments: bounds the memory held in spill buffers */
    const int64_t wave = 4 * (int64_t)nthr;
    for (int64_t w0 = 0; w0 < nseg && rc == 0; w0 += wave) {
        const int64_t w1 = w0 + wave < nseg ? w0 + wave : nseg;
        int fail = 0;
        #pragma omp parallel for schedule(dynamic, 1) num_threads(NT(nthr))
        for (int64_t k = w0; k < w1; k++) {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            const int64_t lo = plan[3 * seg[k]], hi = plan[3 * seg[k] + 1];
            spills[k] = NULL;
            if (hi > lo) {
                spills[k] = calloc((size_t)(hi - lo) * n_a, sizeof(double));
                if (!spills[k]) {
                    #pragma omp atomic write
                    fail = 1;
                    continue;
                }
            }
            if (run_segment(&sh, &thr[tid], seg[k], seg[k + 1], spills[k], lo) != 0) {
                #pragma omp atomic write
                fail = 1;
            }
        }
        if (fail) rc = -1;
        for (int64_t k = w0; k < w1; k++) { /* in segment order */
            if (!spills[k]) continue;
            const int64_t lo = plan[3 * seg[k]], hi = plan[3 * seg[k] + 1];
            const double *sp = spills[k];
            double *cs = cor_sum + (size_t)lo * n_a;
            const int64_t tot = (hi - lo) * n_a;
            #pragma omp parallel for schedule(static) num_threads(NT(nthr)) if (tot > 100000)
            for (int64_t u = 0; u < tot; u++) cs[u] += sp[u];
            free(spills[k]);
            spills[k] = NULL;
        }
    }

done:
    if (thr)
        for (int k = 0; k < nthr; k++) thread_free(&thr[k]);
    free(thr); free(seg); free(spills);
    free(S); free(mu); free(q); free(Si); free(nmiss); free(hm); free(ones_row); free(bg); free(erow); free(eval);
    free(cnt); free(pos); free(ga); free(gptr);
    return rc;
}

/* ------------------------------------------------------------------ */
/* text output: "%.3f" formatting of a block of rows                     */
/* ------------------------------------------------------------------ */
static inline char *put_u64(char *p, uint64_t v) {
    char tmp[24];
    int k = 0;
    do { tmp[k++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (k) *p++ = tmp[--k];
    return p;
}

/* identical to printf("%.3f"): exact round-half-even via an fma residual,
 * with snprintf as the fallback for values near a rounding boundary */
static const double PW10[7] = {1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0};
static const uint64_t PW10I[7] = {1, 10, 100, 1000, 10000, 100000, 1000000};

/* nd decimals (1 <= nd <= 6) */
static inline char *put_fn(char *p, double x, int nd) {
    if (!isfinite(x) || fabs(x) >= 1e12) return p + sprintf(p, "%.*f", nd, x);
    const double sc = PW10[nd];
    double ax = fabs(x);
    double t = ax * sc;
    double err = fma(ax, sc, -t);
    double r = floor(t);
    double frac = (t - r) + err; /* exact enough away from .5 */
    if (fabs(frac - 0.5) < 1e-6) return p + sprintf(p, "%.*f", nd, x);
    if (frac > 0.5) r += 1.0;
    uint64_t v = (uint64_t)r;
    if (signbit(x)) *p++ = '-';
    p = put_u64(p, v / PW10I[nd]);
    uint64_t f = v % PW10I[nd];
    *p++ = '.';
    for (int k = nd - 1; k >= 0; k--) *p++ = (char)('0' + (f / PW10I[k]) % 10);
    return p;
}

static inline char *put_f3(char *p, double x) { return put_fn(p, x, 3); }

/* rows[k] selects the row; prefix k is prefix[poff[k]..poff[k+1]).
 * Returns bytes written (caller provides enough room: see python side). */
static int g_decimals = 3;
void fl_set_decimals(int nd) { g_decimals = nd < 1 ? 1 : (nd > 6 ? 6 : nd); }

int64_t fl_format_rows(const char *prefix, const int64_t *poff, const int64_t *rows,
                       int64_t k0, int64_t k1, const double *vals, int64_t ncol,
                       const int32_t *cols, int64_t ncols_out, char *out) {
    const int nd = g_decimals;
    char *p = out;
    for (int64_t k = k0; k < k1; k++) {
        size_t len = (size_t)(poff[k + 1] - poff[k]);
        memcpy(p, prefix + poff[k], len);
        p += len;
        const double *v = vals + (size_t)rows[k] * ncol;
        for (int64_t a = 0; a < ncols_out; a++) {
            *p++ = '\t';
            p = put_fn(p, v[cols ? cols[a] : a], nd);
        }
        *p++ = '\n';
    }
    return (int64_t)(p - out);
}

/* ------------------------------------------------------------------ */
/* fast reader for whitespace-delimited numeric tables                  */
/* ------------------------------------------------------------------ */
/*
 * Reference files (.l2.ldscore, .annot, .frq) are large tables of plain decimal
 * numbers.  This parser splits the (already decompressed) text into chunks at line
 * boundaries and parses them in parallel, straight into a double matrix.
 *
 * Numbers are converted with the same algorithm as pandas' default C-parser float
 * converter (precise_xstrtod: accumulate up to 17 digits in a double, then scale by
 * an exact power of ten), so values are bit-identical to what LDSC gets from pandas.
 * Anything that is not a plain number or a recognised NA token makes the call
 * return non-zero, and the caller falls back to pandas.
 */
static const double P10[309] = {
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22, 1e23,
    1e24, 1e25, 1e26, 1e27, 1e28, 1e29, 1e30, 1e31, 1e32, 1e33, 1e34, 1e35,
    1e36, 1e37, 1e38, 1e39, 1e40, 1e41, 1e42, 1e43, 1e44, 1e45, 1e46, 1e47,
    1e48, 1e49, 1e50, 1e51, 1e52, 1e53, 1e54, 1e55, 1e56, 1e57, 1e58, 1e59,
    1e60, 1e61, 1e62, 1e63, 1e64, 1e65, 1e66, 1e67, 1e68, 1e69, 1e70, 1e71,
    1e72, 1e73, 1e74, 1e75, 1e76, 1e77, 1e78, 1e79, 1e80, 1e81, 1e82, 1e83,
    1e84, 1e85, 1e86, 1e87, 1e88, 1e89, 1e90, 1e91, 1e92, 1e93, 1e94, 1e95,
    1e96, 1e97, 1e98, 1e99, 1e100, 1e101, 1e102, 1e103, 1e104, 1e105, 1e106, 1e107,
    1e108, 1e109, 1e110, 1e111, 1e112, 1e113, 1e114, 1e115, 1e116, 1e117, 1e118, 1e119,
    1e120, 1e121, 1e122, 1e123, 1e124, 1e125, 1e126, 1e127, 1e128, 1e129, 1e130, 1e131,
    1e132, 1e133, 1e134, 1e135, 1e136, 1e137, 1e138, 1e139, 1e140, 1e141, 1e142, 1e143,
    1e144, 1e145, 1e146, 1e147, 1e148, 1e149, 1e150, 1e151, 1e152, 1e153, 1e154, 1e155,
    1e156, 1e157, 1e158, 1e159, 1e160, 1e161, 1e162, 1e163, 1e164, 1e165, 1e166, 1e167,
    1e168, 1e169, 1e170, 1e171, 1e172, 1e173, 1e174, 1e175, 1e176, 1e177, 1e178, 1e179,
    1e180, 1e181, 1e182, 1e183, 1e184, 1e185, 1e186, 1e187, 1e188, 1e189, 1e190, 1e191,
    1e192, 1e193, 1e194, 1e195, 1e196, 1e197, 1e198, 1e199, 1e200, 1e201, 1e202, 1e203,
    1e204, 1e205, 1e206, 1e207, 1e208, 1e209, 1e210, 1e211, 1e212, 1e213, 1e214, 1e215,
    1e216, 1e217, 1e218, 1e219, 1e220, 1e221, 1e222, 1e223, 1e224, 1e225, 1e226, 1e227,
    1e228, 1e229, 1e230, 1e231, 1e232, 1e233, 1e234, 1e235, 1e236, 1e237, 1e238, 1e239,
    1e240, 1e241, 1e242, 1e243, 1e244, 1e245, 1e246, 1e247, 1e248, 1e249, 1e250, 1e251,
    1e252, 1e253, 1e254, 1e255, 1e256, 1e257, 1e258, 1e259, 1e260, 1e261, 1e262, 1e263,
    1e264, 1e265, 1e266, 1e267, 1e268, 1e269, 1e270, 1e271, 1e272, 1e273, 1e274, 1e275,
    1e276, 1e277, 1e278, 1e279, 1e280, 1e281, 1e282, 1e283, 1e284, 1e285, 1e286, 1e287,
    1e288, 1e289, 1e290, 1e291, 1e292, 1e293, 1e294, 1e295, 1e296, 1e297, 1e298, 1e299,
    1e300, 1e301, 1e302, 1e303, 1e304, 1e305, 1e306, 1e307, 1e308,
};

static const char *const NA_TOKENS[] = {".", "NA", "nan", "NaN", "N/A", "n/a", "NULL", "null",
                                        "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN",
                                        "-nan", "1.#IND", "1.#QNAN", "<NA>", "None", NULL};

static inline int is_dig(char c) { return c >= '0' && c <= '9'; }

/* returns 0 on success; *isint = 1 if the token is an integer literal */
static inline int parse_number(const char *p, const char *end, double *out, int *isint) {
    double number = 0.0;
    int exponent = 0, negative = 0, num_digits = 0, num_decimals = 0;
    const int max_digits = 17;
    *isint = 1;
    if (p < end && (*p == '-' || *p == '+')) { negative = (*p == '-'); p++; }
    /* The first 15 digits are accumulated as an integer: number*10+digit is exact in
     * double arithmetic below 10^15 < 2^53, so this equals the double recurrence. */
    uint64_t ip = 0;
    while (p < end && is_dig(*p) && num_digits < 15) { ip = ip * 10 + (uint64_t)(*p - '0'); num_digits++; p++; }
    if (p < end && *p == '.' && num_digits < 15) {
        const char *p0 = ++p;
        *isint = 0;
        while (p < end && is_dig(*p) && num_digits < 15) { ip = ip * 10 + (uint64_t)(*p - '0'); num_digits++; p++; }
        num_decimals = (int)(p - p0);
        number = (double)ip;
        goto decimals;
    }
    number = (double)ip;
    while (p < end && is_dig(*p)) {
        if (num_digits < max_digits) { number = number * 10. + (*p - '0'); num_digits++; }
        else ++exponent;
        p++;
    }
    if (p < end && *p == '.') {
        *isint = 0;
        p++;
decimals:
        while (num_digits < max_digits && p < end && is_dig(*p)) {
            number = number * 10. + (*p - '0');
            p++; num_digits++; num_decimals++;
        }
        if (num_digits >= max_digits)
            while (p < end && is_dig(*p)) ++p;
        exponent -= num_decimals;
    }
    if (num_digits == 0) return 1;
    if (negative) number = -number;
    if (p < end && (*p == 'e' || *p == 'E')) {
        *isint = 0;
        int eneg = 0, n = 0, nd = 0;
        const char *save = p;
        p++;
        if (p < end && (*p == '-' || *p == '+')) { eneg = (*p == '-'); p++; }
        while (nd < max_digits && p < end && is_dig(*p)) { n = n * 10 + (*p - '0'); nd++; p++; }
        if (nd == 0) p = save;
        else if (eneg) exponent -= n;
        else exponent += n;
    }
    if (p != end) return 1;
    if (exponent > 308) return 1;
    else if (exponent > 0) number *= P10[exponent];
    else if (exponent < -308) {
        if (exponent < -616) number = 0.;
        else { number /= P10[-308 - exponent]; number /= P10[308]; }
    } else number /= P10[-exponent];
    if (number == HUGE_VAL || number == -HUGE_VAL) return 1;
    *out = number;
    return 0;
}

static int is_na_token(const char *p, size_t n) {
    for (int k = 0; NA_TOKENS[k]; k++)
        if (strlen(NA_TOKENS[k]) == n && memcmp(NA_TOKENS[k], p, n) == 0) return 1;
    return 0;
}

static inline int is_blank(char c) { return c == ' ' || c == '\t' || c == '\r'; }

/* number of non-blank lines in [p, end) */
static int64_t count_rows(const char *p, const char *end) {
    int64_t n = 0;
    while (p < end) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        const char *le = nl ? nl : end;
        const char *q = p;
        while (q < le && is_blank(*q)) q++;
        if (q < le) n++;
        p = le + 1;
    }
    return n;
}

static void chunk_bounds(const char *buf, int64_t len, int nchunk, int64_t *b) {
    b[0] = 0;
    for (int k = 1; k < nchunk; k++) {
        int64_t pos = len / nchunk * k;
        if (pos < b[k - 1]) pos = b[k - 1];
        const char *nl = pos < len ? memchr(buf + pos, '\n', (size_t)(len - pos)) : NULL;
        b[k] = nl ? (int64_t)(nl - buf) + 1 : len;
    }
    b[nchunk] = len;
}

/* byte offset just past the first nrows non-blank lines */
int64_t fl_table_advance(const char *buf, int64_t len, int64_t nrows) {
    const char *p = buf, *end = buf + len;
    int64_t n = 0;
    while (p < end && n < nrows) {
        const char *nl = memchr(p, '\n', (size_t)(end - p));
        const char *le = nl ? nl : end;
        const char *q = p;
        while (q < le && is_blank(*q)) q++;
        if (q < le) n++;
        p = le + 1;
    }
    return p < end ? (int64_t)(p - buf) : len;
}

int64_t fl_table_rows(const char *buf, int64_t len, int nthreads) {
#ifdef _OPENMP
    if (nthreads <= 0) nthreads = omp_get_max_threads();
#else
    nthreads = 1;
#endif
    int nchunk = nthreads;
    if (len < (1 << 20)) nchunk = 1;
    int64_t b[nchunk + 1];
    chunk_bounds(buf, len, nchunk, b);
    int64_t tot = 0;
    #pragma omp parallel for reduction(+:tot) num_threads(NT(nthreads)) if (nchunk > 1)
    for (int k = 0; k < nchunk; k++) tot += count_rows(buf + b[k], buf + b[k + 1]);
    return tot;
}

/*
 * kind[c]: 0 skip, 1 numeric (next column of num), 2 string (next string column),
 *          3 numeric (next column of aux)
 * The first skip_rows non-blank lines are skipped (header).
 * num: nrows x nnum doubles; aux: nrows x naux doubles;
 * soff/slen: nrows x nstr (offset into buf, length)
 * isfloat[j]: set to 1 if numeric column j has a non-integer literal or an NA
 * returns 0 ok, 1 unparseable number, 2 wrong field count, 3 row count mismatch
 */
int fl_table_parse(const char *buf, int64_t len, int64_t skip_rows, int64_t nrows, int ncol,
                   const int8_t *kind, double *num, int64_t nnum, double *aux, int64_t naux,
                   int64_t *soff, int32_t *slen, int64_t nstr, uint8_t *isfloat, uint8_t *strna,
                   int nthreads) {
#ifdef _OPENMP
    if (nthreads <= 0) nthreads = omp_get_max_threads();
#else
    nthreads = 1;
#endif
    int nchunk = nthreads;
    if (len < (1 << 20)) nchunk = 1;
    int64_t b[nchunk + 1], first[nchunk + 1];
    chunk_bounds(buf, len, nchunk, b);
    #pragma omp parallel for num_threads(NT(nthreads)) if (nchunk > 1)
    for (int k = 0; k < nchunk; k++) first[k + 1] = count_rows(buf + b[k], buf + b[k + 1]);
    first[0] = 0;
    for (int k = 0; k < nchunk; k++) first[k + 1] += first[k];
    if (first[nchunk] - skip_rows != nrows) return 3;
    int rc = 0;
    #pragma omp parallel for num_threads(NT(nthreads)) if (nchunk > 1)
    for (int k = 0; k < nchunk; k++) {
        const char *p = buf + b[k], *end = buf + b[k + 1];
        int64_t line = first[k];
        uint8_t fl[nnum > 0 ? nnum : 1];
        memset(fl, 0, sizeof(fl));
        int err = 0;
        while (p < end && !err) {
            const char *nl = memchr(p, '\n', (size_t)(end - p));
            const char *le = nl ? nl : end;
            const char *q = p;
            while (q < le && is_blank(*q)) q++;
            if (q == le) { p = le + 1; continue; }
            int64_t row = line - skip_rows;
            line++;
            if (row < 0) { p = le + 1; continue; }
            double *nr = num + (size_t)row * nnum;
            double *ar = aux + (size_t)row * naux;
            int c = 0, jn = 0, js = 0, ja = 0;
            while (q < le) {
                const char *t = q;
                while (q < le && !is_blank(*q)) q++;
                if (c >= ncol) { err = 2; break; }
                if (kind[c] == 1) {
                    int isint;
                    if (parse_number(t, q, &nr[jn], &isint) == 0) {
                        if (!isint) fl[jn] = 1;
                    } else if (is_na_token(t, (size_t)(q - t))) {
                        nr[jn] = NAN;
                        fl[jn] = 1;
                    } else { err = 1; break; }
                    jn++;
                } else if (kind[c] == 3) {
                    int isint;
                    if (parse_number(t, q, &ar[ja], &isint) != 0) {
                        if (is_na_token(t, (size_t)(q - t))) ar[ja] = NAN;
                        else { err = 1; break; }
                    }
                    ja++;
                } else if (kind[c] == 2) {
                    soff[(size_t)row * nstr + js] = (int64_t)(t - buf);
                    slen[(size_t)row * nstr + js] = (int32_t)(q - t);
                    if (strna && is_na_token(t, (size_t)(q - t))) strna[row] = 1;
                    js++;
                }
                c++;
                while (q < le && is_blank(*q)) q++;
            }
            /* a short row: the missing trailing fields are NA (as in pandas) */
            for (; !err && c < ncol; c++) {
                if (kind[c] == 1) { nr[jn] = NAN; fl[jn] = 1; jn++; }
                else if (kind[c] == 3) { ar[ja] = NAN; ja++; }
                else if (kind[c] == 2) {
                    soff[(size_t)row * nstr + js] = 0;
                    slen[(size_t)row * nstr + js] = 0;
                    if (strna) strna[row] = 1;
                    js++;
                }
            }
            p = le + 1;
        }
        #pragma omp critical
        {
            if (err && !rc) rc = err;
            for (int64_t j = 0; j < nnum; j++) isfloat[j] |= fl[j];
        }
    }
    return rc;
}

/* gather variable-length strings into a fixed-width, zero padded byte matrix */
void fl_copy_strings(const char *buf, const int64_t *soff, const int32_t *slen, int64_t n,
                     int64_t stride, int64_t width, char *out) {
    #pragma omp parallel for schedule(static) num_threads(NT(omp_get_max_threads())) if (n > 100000)
    for (int64_t i = 0; i < n; i++) {
        int32_t l = slen[i * stride];
        if (l > width) l = (int32_t)width;
        memcpy(out + i * width, buf + soff[i * stride], (size_t)l);
    }
}

/*
 * annot' annot (the SNP-annotation overlap matrix used by --overlap-annot), computed
 * while scanning the annot text: the SNPs x annotations matrix is never built.
 * Annotation files are mostly zeros, so a row costs (number of non-zeros)^2 / 2
 * updates.  kind[c] = 1 for annotation columns, 0 for columns to ignore; keep[r] != 0
 * selects rows (NULL = all).  G (p x p) must be zeroed by the caller.
 * Returns 0, or non-zero if the caller must use the general reader.
 */
int fl_annot_gram(const char *buf, int64_t len, int64_t skip_rows, int ncol, const int8_t *kind,
                  int64_t p, const uint8_t *keep, int64_t nkeep, double *G, int64_t *nrows_out) {
    const char *q = buf, *end = buf + len;
    int64_t line = 0, row = 0;
    int32_t *idx = malloc(sizeof(int32_t) * (size_t)(p + 1));
    double *val = malloc(sizeof(double) * (size_t)(p + 1));
    if (!idx || !val) { free(idx); free(val); return -1; }
    int err = 0;
    while (q < end && !err) {
        const char *nl = memchr(q, '\n', (size_t)(end - q));
        const char *le = nl ? nl : end;
        while (q < le && is_blank(*q)) q++;
        if (q == le) { q = le + 1; continue; }
        if (line++ < skip_rows) { q = le + 1; continue; }
        if (keep && row >= nkeep) { err = 3; break; }
        const int use = keep ? keep[row] : 1;
        row++;
        int c = 0, ja = 0, nz = 0;
        while (q < le) {
            /* a literal 0 in an annotation column (the common case) costs two bytes */
            if (q + 1 < le && q[0] == '0' && q[1] == '\t' && c < ncol && kind[c] == 1) {
                q += 2; c++; ja++;
                continue;
            }
            const char *t = q;
            while (q < le && !is_blank(*q)) q++;
            if (c >= ncol) { err = 2; break; }
            if (kind[c] == 1) {
                if (!(q == t + 1 && *t == '0')) { /* anything but a literal 0 */
                    double v;
                    int isint;
                    if (parse_number(t, q, &v, &isint) != 0) { err = 1; break; }
                    if (v != 0.0) { idx[nz] = ja; val[nz] = v; nz++; }
                }
                ja++;
            }
            c++;
            while (q < le && is_blank(*q)) q++;
        }
        if (!err && (c != ncol || ja != p)) err = 2;
        if (!err && use)
            for (int a = 0; a < nz; a++) {
                double *g = G + (size_t)idx[a] * p;
                const double va = val[a];
                for (int b = a; b < nz; b++) g[idx[b]] += va * val[b];
            }
        q = le + 1;
    }
    if (!err && keep && row != nkeep) err = 3;
    if (!err)
        for (int64_t a = 0; a < p; a++)
            for (int64_t b = a + 1; b < p; b++) G[b * p + a] = G[a * p + b];
    *nrows_out = row;
    free(idx); free(val);
    return err;
}

/* ------------------------------------------------------------------ */
/* dense (m x n_a) annotation matrix -> CSR, in parallel                */
/* ------------------------------------------------------------------ */
#define DEF_CSR(NAME, TYPE)                                                              \
    int64_t NAME(const TYPE *A, int64_t m, int64_t n_a, int64_t *indptr, int32_t *indices, \
                 double *data, int nthreads) {                                           \
        /* indices == NULL: only count (fills indptr); otherwise fill using indptr */    \
        if (indices == NULL) {                                                           \
            indptr[0] = 0;                                                               \
            _Pragma("omp parallel for schedule(static) num_threads(NT(nthreads))")           \
            for (int64_t i = 0; i < m; i++) {                                            \
                const TYPE *r = A + (size_t)i * n_a;                                     \
                int64_t c = 0;                                                           \
                for (int64_t a = 0; a < n_a; a++) c += (r[a] != 0);                      \
                indptr[i + 1] = c;                                                       \
            }                                                                            \
            for (int64_t i = 0; i < m; i++) indptr[i + 1] += indptr[i];                  \
            return indptr[m];                                                            \
        }                                                                                \
        _Pragma("omp parallel for schedule(static) num_threads(NT(nthreads))")               \
        for (int64_t i = 0; i < m; i++) {                                                \
            const TYPE *r = A + (size_t)i * n_a;                                         \
            int64_t e = indptr[i];                                                       \
            for (int64_t a = 0; a < n_a; a++)                                            \
                if (r[a] != 0) { indices[e] = (int32_t)a; data[e] = (double)r[a]; e++; } \
        }                                                                                \
        return indptr[m];                                                                \
    }
DEF_CSR(fl_csr_f64, double)
DEF_CSR(fl_csr_i64, int64_t)

/* ------------------------------------------------------------------ */
/* single-LD-Score regressions (h2 / genetic covariance): one pass      */
/* ------------------------------------------------------------------ */
/*
 * With one LD Score column, everything LDSC needs from the data in one IRWLS step or in
 * the block jackknife is five weighted sums per block:
 *     sum w, sum w x, sum w x^2, sum w y, sum w x y
 * with  y = z1*z2 - yshift,  x = N*ld/Nbar  and the LDSC regression weight w, which is a
 * closed-form function of (ld, w_ld, N) and the current estimates.  This routine makes
 * that pass without creating any intermediate vector; the 2x2 solves and the jackknife
 * algebra are done by the caller.
 *
 * rows:   SNP k uses reference row idx[k] (idx == NULL: k) for ld / wld
 * kind 0 (h2):      N = N1,            w = 1 / (2 (i + h N ld'/M)^2 wld')
 * kind 1 (gencov):  N = sqrt(N1 N2),   w = 1 / ((N1 h1 ld'/M + i1)(N2 h2 ld'/M + i2)
 *                                              + (N rho ld'/M + i)^2) / wld'
 *                   ld' = max(ld, 1), wld' = max(wld, 1)
 * par: M, Nbar, yshift, i, h|rho, h1, h2, i1, i2
 * wscaled != 0: the weight uses x (= N ld / Nbar) in place of ld (LDSC's two-step, step 1)
 * thr > 0: only SNPs with z1^2 < thr and z2^2 < thr are used (two-step, step 1)
 * bounds: nblk+1 block boundaries, as ranks among the SNPs used
 * out: nblk x 5 sums;  first: nblk+1 positions k of the first SNP of each block
 * returns 0, or 1 if a weight is not positive and finite (an error in LDSC too)
 */
#define RCH 256 /* rows per chunk of the two-stage loop below */

/* stage 1 (no branches, vectorised): per-SNP x, y, w for one chunk */
FL_INLINE void reg_chunk(int cn, const double *restrict L, const double *restrict WL,
                         const double *restrict n1, const double *restrict n2,
                         const double *restrict a1, const double *restrict a2, int kind,
                         const double *par, int wscaled, double *restrict X, double *restrict Y,
                         double *restrict W) {
    const double M = par[0], Nbar = par[1], yshift = par[2], ic = par[3], h = par[4];
    const double h1 = par[5], h2 = par[6], i1 = par[7], i2 = par[8];
    const double invNbar = 1.0 / Nbar;
    if (kind == 0) {
        const double hM = h / M;
        for (int k = 0; k < cn; k++) {
            const double Nk = n1[k];
            const double x = Nk * L[k] * invNbar;
            double l = wscaled ? x : L[k];
            double wl = WL[k];
            l = l < 1.0 ? 1.0 : l;      /* fmax(., 1); NaN stays NaN */
            wl = wl < 1.0 ? 1.0 : wl;
            const double t = ic + hM * Nk * l;
            X[k] = x;
            Y[k] = a1[k] * a2[k] - yshift;
            W[k] = 1.0 / (2.0 * (t * t) * wl);
        }
    } else {
        const double h1M = h1 / M, h2M = h2 / M, hM = h / M;
        for (int k = 0; k < cn; k++) {
            const double Nk = sqrt(n1[k] * n2[k]);
            const double x = Nk * L[k] * invNbar;
            double l = wscaled ? x : L[k];
            double wl = WL[k];
            l = l < 1.0 ? 1.0 : l;
            wl = wl < 1.0 ? 1.0 : wl;
            const double a = n1[k] * l * h1M + i1;
            const double bb = n2[k] * l * h2M + i2;
            const double c = Nk * l * hM + ic;
            X[k] = x;
            Y[k] = a1[k] * a2[k] - yshift;
            W[k] = 1.0 / ((a * bb + c * c) * wl);
        }
    }
}

/* stage 2: the five weighted sums of rows [lo, hi), in four interleaved lanes (lane =
 * (k - lo) mod 4) that stay in registers; added to acc lane by lane.  A fixed order of
 * additions, identical in every instruction-set variant. */
FL_INLINE void reg_sum4(const double *restrict W, const double *restrict X,
                        const double *restrict Y, int lo, int hi, double acc[4][5]) {
    double s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0}, s2[4] = {0, 0, 0, 0};
    double s3[4] = {0, 0, 0, 0}, s4[4] = {0, 0, 0, 0};
    int k = lo;
    for (; k + 4 <= hi; k += 4)
        for (int u = 0; u < 4; u++) {
            const double w = W[k + u], x = X[k + u], y = Y[k + u], wx = w * x;
            s0[u] += w; s1[u] += wx; s2[u] += wx * x; s3[u] += w * y; s4[u] += wx * y;
        }
    for (int u = 0; k < hi; k++, u++) {
        const double w = W[k], x = X[k], y = Y[k], wx = w * x;
        s0[u] += w; s1[u] += wx; s2[u] += wx * x; s3[u] += w * y; s4[u] += wx * y;
    }
    for (int u = 0; u < 4; u++) {
        acc[u][0] += s0[u]; acc[u][1] += s1[u]; acc[u][2] += s2[u]; acc[u][3] += s3[u];
        acc[u][4] += s4[u];
    }
}

#define REG_CHUNK_ARGS int cn, const double *L, const double *WL, const double *n1, const double *n2, \
    const double *a1, const double *a2, int kind, const double *par, int wscaled, double *X, \
    double *Y, double *W
#define REG_CHUNK_PASS cn, L, WL, n1, n2, a1, a2, kind, par, wscaled, X, Y, W
typedef void (*reg_fn)(REG_CHUNK_ARGS);
typedef void (*sum_fn)(const double *W, const double *X, const double *Y, int lo, int hi,
                       double acc[4][5]);
static void reg_chunk_base(REG_CHUNK_ARGS) { reg_chunk(REG_CHUNK_PASS); }
static void reg_sum4_base(const double *W, const double *X, const double *Y, int lo, int hi,
                          double acc[4][5]) { reg_sum4(W, X, Y, lo, hi, acc); }
#if FL_X86
__attribute__((target("avx2,fma")))
static void reg_chunk_avx2(REG_CHUNK_ARGS) { reg_chunk(REG_CHUNK_PASS); }
__attribute__((target("avx512f,avx512vl,avx512dq,avx512bw,avx2,fma")))
static void reg_chunk_avx512(REG_CHUNK_ARGS) { reg_chunk(REG_CHUNK_PASS); }
/* no FMA here: the sums must be the same numbers on every CPU */
__attribute__((target("avx2")))
static void reg_sum4_avx2(const double *W, const double *X, const double *Y, int lo, int hi,
                          double acc[4][5]) { reg_sum4(W, X, Y, lo, hi, acc); }
#endif

int fl_reg_pass(int64_t n, const int64_t *idx, const double *ld, const double *wld,
                const double *N1, const double *N2, const double *z1, const double *z2,
                int kind, const double *par, int wscaled, double thr, int64_t nblk,
                const int64_t *bounds, double *out, int64_t *first) {
    if (!g_block) pick_fp();
    reg_fn chunk = reg_chunk_base;
    sum_fn sum4 = reg_sum4_base;
#if FL_X86
    if (g_block == block_fp_avx512) { chunk = reg_chunk_avx512; sum4 = reg_sum4_avx2; }
    else if (g_block == block_fp_avx2) { chunk = reg_chunk_avx2; sum4 = reg_sum4_avx2; }
#endif
    if (!N2) N2 = N1;
    int64_t b = 0, r = 0; /* current block; rank of the next SNP among those used */
    double acc[4][5];
    memset(acc, 0, sizeof(acc));
    int bad = 0;
    double L[RCH], WL[RCH], X[RCH], Y[RCH], W[RCH];
    double cz1[RCH], cz2[RCH], cn1[RCH], cn2[RCH];
    int orig[RCH];
#define CLOSE_BLOCK(bb)                                                              \
    do {                                                                             \
        double *o = out + 5 * (bb);                                                  \
        for (int u = 0; u < 5; u++) o[u] = (acc[0][u] + acc[2][u]) + (acc[1][u] + acc[3][u]); \
        memset(acc, 0, sizeof(acc));                                                 \
    } while (0)
    for (int64_t q = 0; q <= nblk; q++) first[q] = n;
    for (int64_t k0 = 0; k0 < n; k0 += RCH) {
        const int cn = (int)(n - k0 < RCH ? n - k0 : RCH);
        const double *a1 = z1 + k0, *a2 = z2 + k0, *m1 = N1 + k0, *m2 = N2 + k0;
        int cm = cn;
        if (thr > 0) { /* two-step, step 1: compact the SNPs below the threshold */
            cm = 0;
            for (int k = 0; k < cn; k++) {
                const double u1 = a1[k], u2 = a2[k];
                if (!(u1 * u1 < thr && u2 * u2 < thr)) continue;
                const int64_t j = idx ? idx[k0 + k] : k0 + k;
                cz1[cm] = u1; cz2[cm] = u2; cn1[cm] = m1[k]; cn2[cm] = m2[k];
                L[cm] = ld[j]; WL[cm] = wld[j]; orig[cm] = k;
                cm++;
            }
            a1 = cz1; a2 = cz2; m1 = cn1; m2 = cn2;
        } else if (idx) {
            for (int k = 0; k < cn; k++) { L[k] = ld[idx[k0 + k]]; WL[k] = wld[idx[k0 + k]]; }
        } else {
            for (int k = 0; k < cn; k++) { L[k] = ld[k0 + k]; WL[k] = wld[k0 + k]; }
        }
        if (cm == 0) continue;
        chunk(cm, L, WL, m1, m2, a1, a2, kind, par, wscaled, X, Y, W);
        for (int k = 0; k < cm; k++) bad |= !(W[k] > 0.0) | (W[k] > 1.7e308);
        int lo = 0;
        while (lo < cm) { /* split the chunk at jackknife block boundaries */
            while (b < nblk && r >= bounds[b + 1]) { CLOSE_BLOCK(b); b++; }
            if (first[b] == n) first[b] = k0 + (thr > 0 ? orig[lo] : lo);
            int64_t room = b < nblk ? bounds[b + 1] - r : (int64_t)cm;
            int hi = (int64_t)(cm - lo) < room ? cm : lo + (int)room;
            sum4(W, X, Y, lo, hi, acc);
            r += hi - lo;
            lo = hi;
        }
    }
    for (; b < nblk; b++) CLOSE_BLOCK(b);
#undef CLOSE_BLOCK
    first[0] = 0;
    first[nblk] = n;
    for (int64_t q = nblk - 1; q > 0; q--)
        if (first[q] > first[q + 1]) first[q] = first[q + 1];
    return bad;
}

/* sums needed before the first pass: out = [sum y, sum ld*N, sum N, #SNPs passing thr] */
void fl_reg_prep(int64_t n, const int64_t *idx, const double *ld, const double *N1,
                 const double *N2, const double *z1, const double *z2, int kind, double thr,
                 double *out) {
    double sy = 0, sl = 0, sn = 0;
    int64_t cnt = 0;
    for (int64_t k = 0; k < n; k++) {
        const double a1 = z1[k], a2 = z2[k];
        const double Nk = kind ? sqrt(N1[k] * N2[k]) : N1[k];
        sy += a1 * a2;
        sl += ld[idx ? idx[k] : k] * Nk;
        sn += Nk;
        cnt += (a1 * a1 < thr && a2 * a2 < thr);
    }
    out[0] = sy; out[1] = sl; out[2] = sn; out[3] = (double)cnt;
}

/*
 * Inner join of two traits that are both aligned to the reference (ascending reference
 * rows), as LDSC's --rg does with DataFrame merges: SNPs present in both, rows of trait 2
 * with missing values dropped, alleles checked (match_tab) and Z2 sign-aligned (flip_tab).
 * Writes the merged columns; cnt = [n in both, n after NA drop, n with valid alleles,
 * allele code of the first invalid pair or -1].
 */
int64_t fl_pair_merge(const int64_t *pos1, int64_t n1, const double *Z1, const double *N1,
                      const int8_t *a1, const int8_t *a2,
                      const int64_t *pos2, int64_t n2, const double *Z2, const double *N2,
                      const int8_t *b1, const int8_t *b2, const uint8_t *na2,
                      const uint8_t *match_tab, const uint8_t *flip_tab, int check,
                      int64_t *opos, double *oZ1, double *oN1, double *oZ2, double *oN2,
                      int64_t *cnt) {
    int64_t i = 0, j = 0, m = 0, c0 = 0, c1 = 0;
    cnt[3] = -1; /* allele code of the first pair that fails the allele check */
    while (i < n1 && j < n2) {
        if (pos1[i] < pos2[j]) { i++; continue; }
        if (pos1[i] > pos2[j]) { j++; continue; }
        c0++;
        if (!(na2 && na2[j])) {
            c1++;
            double zz = Z2[j];
            int ok = 1;
            if (check) {
                int code = ((a1[i] * 5 + a2[i]) * 5 + b1[j]) * 5 + b2[j];
                ok = match_tab[code];
                if (ok && flip_tab[code]) zz = -zz;
                if (!ok && cnt[3] < 0) cnt[3] = code;
            }
            if (ok) {
                opos[m] = pos1[i]; oZ1[m] = Z1[i]; oN1[m] = N1[i]; oZ2[m] = zz; oN2[m] = N2[j];
                m++;
            }
        }
        i++; j++;
    }
    cnt[0] = c0; cnt[1] = c1; cnt[2] = m;
    return m;
}

/* ------------------------------------------------------------------ */
/* SNP id hash join                                                     */
/* ------------------------------------------------------------------ */
/*
 * Aligning a summary statistics file to the reference is a join on SNP id.  Instead of
 * materialising a million Python strings and hashing them in pandas, the ids are hashed
 * as raw bytes: the reference ids once (fl_snpmap_new), each file's ids straight out of
 * its text buffer (fl_snpmap_lookup).  fl_str_dups marks repeated ids within a file.
 */
typedef struct {
    int64_t n, cap, width;
    char *keys;      /* n x width, zero padded */
    int32_t *slot;   /* cap entries: reference row or -1 */
} snpmap;

static inline uint64_t hash_bytes(const char *p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= (unsigned char)p[i]; h *= 1099511628211ULL; }
    h ^= h >> 29;
    return h;
}

static inline size_t key_len(const char *k, size_t width) {
    size_t l = 0;
    while (l < width && k[l]) l++;
    return l;
}

/* keys: n fixed-width (zero padded) ids; if an id occurs twice the first row wins */
void *fl_snpmap_new(const char *keys, int64_t n, int64_t width) {
    snpmap *m = malloc(sizeof(snpmap));
    if (!m) return NULL;
    m->n = n; m->width = width;
    m->cap = 16;
    while (m->cap < 2 * n + 1) m->cap <<= 1;
    m->keys = malloc((size_t)(n > 0 ? n : 1) * width);
    m->slot = malloc(sizeof(int32_t) * m->cap);
    if (!m->keys || !m->slot) { free(m->keys); free(m->slot); free(m); return NULL; }
    memcpy(m->keys, keys, (size_t)n * width);
    for (int64_t i = 0; i < m->cap; i++) m->slot[i] = -1;
    const uint64_t mask = (uint64_t)m->cap - 1;
    for (int64_t i = 0; i < n; i++) {
        const char *k = m->keys + i * width;
        size_t l = key_len(k, (size_t)width);
        uint64_t h = hash_bytes(k, l) & mask;
        int dup = 0;
        while (m->slot[h] >= 0) {
            const char *o = m->keys + (int64_t)m->slot[h] * width;
            if (key_len(o, (size_t)width) == l && memcmp(o, k, l) == 0) { dup = 1; break; }
            h = (h + 1) & mask;
        }
        if (!dup) m->slot[h] = (int32_t)i;
    }
    return m;
}

void fl_snpmap_free(void *mp) {
    snpmap *m = mp;
    if (!m) return;
    free(m->keys); free(m->slot); free(m);
}

/* idx[i] = reference row of token i (buf + off[i*stride], len[i*stride]) or -1 */
void fl_snpmap_lookup(const void *mp, const char *buf, const int64_t *off, const int32_t *len,
                      int64_t stride, int64_t n, int64_t *idx) {
    const snpmap *m = mp;
    const uint64_t mask = (uint64_t)m->cap - 1;
    const size_t width = (size_t)m->width;
    for (int64_t i = 0; i < n; i++) {
        const char *k = buf + off[i * stride];
        const size_t l = (size_t)len[i * stride];
        int64_t found = -1;
        if (l <= width && l > 0) {
            uint64_t h = hash_bytes(k, l) & mask;
            while (m->slot[h] >= 0) {
                const char *o = m->keys + (int64_t)m->slot[h] * (int64_t)width;
                if (memcmp(o, k, l) == 0 && (l == width || o[l] == 0)) { found = m->slot[h]; break; }
                h = (h + 1) & mask;
            }
        }
        idx[i] = found;
    }
}

/* dup[i] = 1 if token i equals an earlier token (among rows with skip[i] == 0);
 * returns the number of duplicates, or -1 if out of memory */
int64_t fl_str_dups(const char *buf, const int64_t *off, const int32_t *len, int64_t stride,
                    int64_t n, const uint8_t *skip, uint8_t *dup) {
    int64_t cap = 16, ndup = 0;
    while (cap < 2 * n + 1) cap <<= 1;
    int32_t *slot = malloc(sizeof(int32_t) * cap);
    if (!slot) return -1;
    for (int64_t i = 0; i < cap; i++) slot[i] = -1;
    const uint64_t mask = (uint64_t)cap - 1;
    for (int64_t i = 0; i < n; i++) {
        dup[i] = 0;
        if (skip && skip[i]) continue;
        const char *k = buf + off[i * stride];
        const size_t l = (size_t)len[i * stride];
        uint64_t h = hash_bytes(k, l) & mask;
        int isdup = 0;
        while (slot[h] >= 0) {
            const int64_t j = slot[h];
            if ((size_t)len[j * stride] == l && memcmp(buf + off[j * stride], k, l) == 0) { isdup = 1; break; }
            h = (h + 1) & mask;
        }
        if (isdup) { dup[i] = 1; ndup++; }
        else slot[h] = (int32_t)i;
    }
    free(slot);
    return ndup;
}

/* ------------------------------------------------------------------ */
/* SLDP sign-flipping null with NumPy's legacy random stream            */
/* ------------------------------------------------------------------ */
/*
 * SLDP draws its null with  s = (-1) ** np.random.binomial(1, 0.5, size=(T, k)).
 * For n = 1, p = 0.5 NumPy's legacy binomial consumes exactly one 53-bit uniform U per
 * draw and returns (U > 0.5).  This routine continues the caller's MT19937 state
 * (key[624], pos), produces the same draws in the same order and accumulates
 * null[t] = sum_j s[t, j] q[j], without materialising the T x k matrix.
 */
static void mt_twist(uint32_t *key) {
    int i;
    for (i = 0; i < 624 - 397; i++) {
        const uint32_t y = (key[i] & 0x80000000U) | (key[i + 1] & 0x7fffffffU);
        key[i] = key[i + 397] ^ (y >> 1) ^ (-(y & 1U) & 0x9908b0dfU);
    }
    for (; i < 623; i++) {
        const uint32_t y = (key[i] & 0x80000000U) | (key[i + 1] & 0x7fffffffU);
        key[i] = key[i - 227] ^ (y >> 1) ^ (-(y & 1U) & 0x9908b0dfU);
    }
    const uint32_t y = (key[623] & 0x80000000U) | (key[0] & 0x7fffffffU);
    key[623] = key[396] ^ (y >> 1) ^ (-(y & 1U) & 0x9908b0dfU);
}

/* the next n tempered 32-bit outputs of the generator */
static void mt_fill(uint32_t *key, int *pos, uint32_t *restrict out, int64_t n) {
    int64_t done = 0;
    while (done < n) {
        if (*pos >= 624) { mt_twist(key); *pos = 0; }
        int64_t take = 624 - *pos;
        if (take > n - done) take = n - done;
        const uint32_t *src = key + *pos;
        uint32_t *dst = out + done;
        for (int64_t i = 0; i < take; i++) {
            uint32_t y = src[i];
            y ^= (y >> 11);
            y ^= (y << 7) & 0x9d2c5680U;
            y ^= (y << 15) & 0xefc60000U;
            y ^= (y >> 18);
            dst[i] = y;
        }
        *pos += (int)take;
        done += take;
    }
}

void fl_signflip(uint32_t *key, int *pos, const double *q, int64_t k, int64_t T, double *null) {
    uint32_t *W = (uint32_t *)malloc((size_t)(2 * k + 2) * sizeof(uint32_t));
    uint64_t *qb = (uint64_t *)malloc((size_t)(k + 1) * sizeof(uint64_t));
    memcpy(qb, q, (size_t)k * sizeof(double));
    for (int64_t t = 0; t < T; t++) {
        mt_fill(key, pos, W, 2 * k);
        /* draw j uses words a = W[2j] >> 5 (27 bits), b = W[2j+1] >> 6 (26 bits):
         * U = (a 2^26 + b) / 2^53 > 0.5  <=>  draw 1  <=>  sign -1.  That is the top bit
         * of W[2j], except for U == 0.5 exactly (a == 2^26 and b == 0). */
        double acc[4] = {0.0, 0.0, 0.0, 0.0};
        for (int64_t j = 0; j < k; j++) {
            const uint32_t w = W[2 * j];
            uint64_t one = w >> 31;
            if (__builtin_expect((w >> 5) == 67108864U, 0) && (W[2 * j + 1] >> 6) == 0) one = 0;
            const uint64_t bits = qb[j] ^ (one << 63);
            double v;
            memcpy(&v, &bits, sizeof v);
            acc[j & 3] += v;
        }
        null[t] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
    free(W);
    free(qb);
}
