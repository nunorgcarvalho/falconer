/*
 * falconer fam_impute kernel (plain C, OpenMP over SNPs): applies a stacked LinearPlan's sparse
 * weights W straight from PLINK 2-bit genotypes, without decoding them into a block (design
 * section 9.2, kernel 3).  The NumPy path (falconer.fam_impute._engine) decodes a (b, r) float32
 * block and forms W @ D.T with scipy; this kernel forms the same sums, in the same order and
 * in float32, so the two agree bit for bit:
 *
 *   for SNP j and target i, over the stored non-zeros of row i of W in order,
 *     acc = 0f;  acc += w * lut_j[code(row, j)]            (float32 multiply, then add)
 *
 * It must be compiled without floating-point contraction (build.load's default flags have
 * -ffp-contract=off; scipy's csr_matvecs, which the NumPy path calls, does not contract either).
 *
 *   fsg_fi_apply_centered      centered plans (BLUP, glaive, af, uaf):
 *                                  Y[j, tcols[i]] = (acc + mu_j) * scale_i
 *                              with lut_j = (2 - mu_j, 0, 1 - mu_j, -mu_j) given per SNP (a
 *                              missing call centers to 0, which is the fill mu = 2 p).  MZ
 *                              groups (gptr, gmptr, gmem, gw; the non-zeros of W exclude their
 *                              members) add, after the plain non-zeros and in group order,
 *                              gw * (sum of the called members' lut values / number called),
 *                              or 0 when none is called.  With
 *                              `filled` it also adds, per target, the number of SNPs for which
 *                              some stored member has a missing call.
 *   fsg_fi_apply_renormalized  exact per-SNP missingness (equal-weight lin): the sums of w * g
 *                              and of w over the called members,
 *                                  Y[j, tcols[i]] = (num / cnt  or  mu_j when cnt <= 0) * scale_i
 *                              MZ groups add gw * mean of the called members' dosages to num and
 *                              gw to cnt, when one is called.
 *
 * Layout: packed is the (m, bps) .bed body (SNP-major); SNP k of the block is packed row
 * cols[k]; the non-zero e of W reads genotype row nzrow[e] (already mapped through the stacked
 * plan's `rows`), with weight data[e]; indptr has t + 1 entries.  Y is (b, ldy) float32, row k
 * the SNP k of the block, and target i writes column tcols[i].  A cell is the work of one thread
 * and its sum runs in a fixed order, so results do not depend on the thread count or on how the
 * SNPs are blocked.
 */
#include <stdint.h>
#include <stdlib.h>

#define TCHUNK 256          /* targets per task: a SNP's packed row (r/4 bytes) stays cached */

static inline int code_at(const uint8_t *src, int64_t r) {
    return (src[r >> 2] >> ((r & 3) * 2)) & 3;
}

void fsg_fi_apply_centered(const uint8_t *packed, int64_t bps, const int64_t *cols, int64_t b,
                           const int64_t *indptr, const int64_t *nzrow, const float *data,
                           int64_t t, const int64_t *gptr, const int64_t *gmptr,
                           const int64_t *gmem, const float *gw, const float *lut,
                           const float *mu, const float *scale, const int64_t *tcols, float *Y, int64_t ldy, int64_t *filled,
                           int nthreads) {
    if (nthreads < 1) nthreads = 1;
    int64_t nch = (t + TCHUNK - 1) / TCHUNK;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
    for (int64_t task = 0; task < b * nch; task++) {
        int64_t k = task / nch, i0 = (task % nch) * TCHUNK;
        int64_t i1 = i0 + TCHUNK < t ? i0 + TCHUNK : t;
        const uint8_t *src = packed + cols[k] * bps;
        const float *l = lut + 4 * k;
        float m = mu[k];
        float *y = Y + k * ldy;
        for (int64_t i = i0; i < i1; i++) {
            float acc = 0.0f;
            int miss = 0;
            for (int64_t e = indptr[i]; e < indptr[i + 1]; e++) {
                int c = code_at(src, nzrow[e]);
                acc += data[e] * l[c];
                miss |= (c == 1);
            }
            /* MZ groups: the group's weight times the mean of its called members' values */
            for (int64_t g = gptr[i]; g < gptr[i + 1]; g++) {
                float s = 0.0f, n = 0.0f;
                for (int64_t q = gmptr[g]; q < gmptr[g + 1]; q++) {
                    int c = code_at(src, gmem[q]);
                    s += l[c];
                    n += (c != 1) ? 1.0f : 0.0f;
                }
                acc += n > 0.0f ? gw[g] * (s / n) : 0.0f;
                miss |= (n == 0.0f);
            }
            acc += m;
            acc *= scale[i];
            y[tcols[i]] = acc;
            if (filled && miss) {
                #pragma omp atomic
                filled[i] += 1;
            }
        }
    }
}

void fsg_fi_apply_renormalized(const uint8_t *packed, int64_t bps, const int64_t *cols,
                               int64_t b, const int64_t *indptr, const int64_t *nzrow,
                               const float *data, int64_t t, const int64_t *gptr,
                               const int64_t *gmptr, const int64_t *gmem, const float *gw,
                               const float *mu,
                               const float *scale, const int64_t *tcols, float *Y, int64_t ldy,
                               int nthreads) {
    static const float DOSE[4] = {2.0f, 0.0f, 1.0f, 0.0f};      /* raw dosage per code */
    static const float CALLED[4] = {1.0f, 0.0f, 1.0f, 1.0f};
    if (nthreads < 1) nthreads = 1;
    int64_t nch = (t + TCHUNK - 1) / TCHUNK;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nthreads)
    for (int64_t task = 0; task < b * nch; task++) {
        int64_t k = task / nch, i0 = (task % nch) * TCHUNK;
        int64_t i1 = i0 + TCHUNK < t ? i0 + TCHUNK : t;
        const uint8_t *src = packed + cols[k] * bps;
        float m = mu[k];
        float *y = Y + k * ldy;
        for (int64_t i = i0; i < i1; i++) {
            float num = 0.0f, cnt = 0.0f;
            for (int64_t e = indptr[i]; e < indptr[i + 1]; e++) {
                int c = code_at(src, nzrow[e]);
                num += data[e] * DOSE[c];
                cnt += data[e] * CALLED[c];
            }
            for (int64_t g = gptr[i]; g < gptr[i + 1]; g++) {
                float s = 0.0f, n = 0.0f;
                for (int64_t q = gmptr[g]; q < gmptr[g + 1]; q++) {
                    int c = code_at(src, gmem[q]);
                    s += DOSE[c];
                    n += CALLED[c];
                }
                num += n > 0.0f ? gw[g] * (s / n) : 0.0f;
                cnt += n > 0.0f ? gw[g] : 0.0f;
            }
            float z = cnt > 0.0f ? num / cnt : m;
            z *= scale[i];
            y[tcols[i]] = z;
        }
    }
}
