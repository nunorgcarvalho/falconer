/*
 * falconer vector helpers shared by the suite's C kernels: element-wise updates and a dot
 * product whose summation order is fixed by the source (8 lanes), so results do not depend
 * on the instruction set the compiler targets.
 */
#ifndef FSG_VEC_H
#define FSG_VEC_H
#include <stdint.h>
#include <string.h>

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define FSG_CLONES __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define FSG_CLONES
#endif

/* y[i] -= d * x[i]  (element-wise: any vector width gives the same result) */
FSG_CLONES static void el_axpy_sub(double *restrict y, const double *restrict x, double d, int64_t n) {
    for (int64_t i = 0; i < n; i++) y[i] -= x[i] * d;
}

FSG_CLONES static void el_axpy_add(double *restrict y, const double *restrict x, double d, int64_t n) {
    for (int64_t i = 0; i < n; i++) y[i] += x[i] * d;
}

/* dot product in 8 lanes (two 4-wide accumulators, GCC/clang vector types): the lane a term
 * goes to is fixed by the source, so the result is the same whatever instruction set the
 * compiler targets.  (glmnet's Eigen kernels also sum in several lanes; the association
 * order of a dot product is not reproducible across builds anyway.) */
typedef double fsg_v4d __attribute__((vector_size(32)));
FSG_CLONES static double el_dot(const double *restrict a, const double *restrict b, int64_t n) {
    fsg_v4d s0 = {0.0, 0.0, 0.0, 0.0}, s1 = {0.0, 0.0, 0.0, 0.0};
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        fsg_v4d a0, b0, a1, b1;
        memcpy(&a0, a + i, 32); memcpy(&b0, b + i, 32);
        memcpy(&a1, a + i + 4, 32); memcpy(&b1, b + i + 4, 32);
        s0 += a0 * b0;
        s1 += a1 * b1;
    }
    s0 += s1;
    double s = (s0[0] + s0[2]) + (s0[1] + s0[3]);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

FSG_CLONES static void el_mul(double *restrict z, const double *restrict x, const double *restrict w, int64_t n) {
    for (int64_t i = 0; i < n; i++) z[i] = x[i] * w[i];
}

#endif
