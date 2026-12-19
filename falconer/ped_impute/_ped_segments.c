/*
 * Exact C kernel for pedImpute segment geometry, single-pass sweep-line pair summaries,
 * CSR pair lookup, and scaled probability-space 2-state HMM forward algorithm.
 *
 * Compiled on first use via falconer/build.py (plain C11, no OpenMP; FSG_NO_KERNEL=1 falls back
 * to pure Python).  Every function here is 100% exact.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---- CSR pair lookup ----------------------------------------------------------------------- */

/*
 * Binary search for col `q` inside sorted slice pair_col[row_ptr[p] .. row_ptr[p+1]).
 * Writes segment range [lo, hi) into out_lo, out_hi and returns 1 if found, 0 otherwise.
 */
int ped_seg_find_pair(
    const int32_t *row_ptr, const int32_t *pair_col, const int64_t *starts,
    int32_t p, int32_t q, int64_t *out_lo, int64_t *out_hi
) {
    int32_t lo = row_ptr[p];
    int32_t hi = row_ptr[p + 1] - 1;
    while (lo <= hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        int32_t v = pair_col[mid];
        if (v < q) lo = mid + 1;
        else if (v > q) hi = mid - 1;
        else {
            *out_lo = starts[mid];
            *out_hi = starts[mid + 1];
            return 1;
        }
    }
    return 0;
}

/* ---- interval geometry (int64 chrom, double start/end) ------------------------------------- */

/* Check if (chrom, start) is already sorted non-decreasing. */
int ped_interval_is_sorted(int64_t n, const int64_t *chrom, const double *start) {
    for (int64_t k = 1; k < n; k++) {
        if (chrom[k] < chrom[k - 1] ||
            (chrom[k] == chrom[k - 1] && start[k] < start[k - 1])) {
            return 0;
        }
    }
    return 1;
}

/*
 * Union of sorted intervals (chrom, start, end) of length n (touching intervals merged).
 * Caller supplies output arrays of length >= n.  Returns output length.
 */
int64_t ped_interval_union_sorted(
    int64_t n, const int64_t *chrom, const double *start, const double *end,
    int64_t *out_c, double *out_s, double *out_e
) {
    if (n <= 0) return 0;
    int64_t m = 0;
    int64_t cc = chrom[0];
    double cs = start[0], ce = end[0];
    for (int64_t k = 1; k < n; k++) {
        if (chrom[k] == cc && start[k] <= ce) {
            if (end[k] > ce) ce = end[k];
        } else {
            out_c[m] = cc; out_s[m] = cs; out_e[m] = ce; m++;
            cc = chrom[k]; cs = start[k]; ce = end[k];
        }
    }
    out_c[m] = cc; out_s[m] = cs; out_e[m] = ce; m++;
    return m;
}

/*
 * Intersection of two sorted disjoint interval sets a (na) and b (nb).
 * Caller supplies output arrays of length >= na + nb.  Returns output length.
 */
int64_t ped_interval_intersect(
    int64_t na, const int64_t *ca, const double *sa, const double *ea,
    int64_t nb, const int64_t *cb, const double *sb, const double *eb,
    int64_t *out_c, double *out_s, double *out_e
) {
    int64_t i = 0, j = 0, m = 0;
    while (i < na && j < nb) {
        if (ca[i] < cb[j] || (ca[i] == cb[j] && ea[i] <= sb[j])) {
            i++;
            continue;
        }
        if (cb[j] < ca[i] || (ca[i] == cb[j] && eb[j] <= sa[i])) {
            j++;
            continue;
        }
        double lo = (sa[i] > sb[j]) ? sa[i] : sb[j];
        double hi = (ea[i] < eb[j]) ? ea[i] : eb[j];
        if (hi > lo) {
            out_c[m] = ca[i]; out_s[m] = lo; out_e[m] = hi; m++;
        }
        if (ea[i] < eb[j]) i++;
        else j++;
    }
    return m;
}

/*
 * Interval set a minus interval set b (both sorted and disjoint).
 * Caller supplies output arrays of length >= na + nb.  Returns output length.
 */
int64_t ped_interval_subtract(
    int64_t na, const int64_t *ca, const double *sa, const double *ea,
    int64_t nb, const int64_t *cb, const double *sb, const double *eb,
    int64_t *out_c, double *out_s, double *out_e
) {
    int64_t j = 0, m = 0;
    for (int64_t i = 0; i < na; i++) {
        int64_t c = ca[i];
        double cur = sa[i];
        double e0 = ea[i];
        while (j < nb && (cb[j] < c || (cb[j] == c && eb[j] <= cur))) j++;
        int64_t k = j;
        while (k < nb && cb[k] == c && sb[k] < e0) {
            if (sb[k] > cur) {
                out_c[m] = c; out_s[m] = cur; out_e[m] = sb[k]; m++;
            }
            if (eb[k] > cur) cur = eb[k];
            k++;
        }
        if (cur < e0) {
            out_c[m] = c; out_s[m] = cur; out_e[m] = e0; m++;
        }
    }
    return m;
}

/*
 * O(n) 4-state sweep for phased IBD2 intervals on segments sorted by (chrom, start).
 * h1, h2 are int8 in {0, 1}.  Caller supplies output arrays of length >= n.
 * Returns output length (sorted disjoint intervals).
 */
int64_t ped_phased_ibd2(
    int64_t n, const int64_t *chrom, const double *start, const double *end,
    const int8_t *h1, const int8_t *h2,
    int64_t *out_c, double *out_s, double *out_e
) {
    if (n <= 0) return 0;
    int64_t m = 0;
    int64_t cur_c = chrom[0] - 1;
    double max_end[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int d2_active = 0;
    int64_t d2_c = 0;
    double d2_s = 0.0, d2_e = 0.0;

    for (int64_t i = 0; i < n; i++) {
        int64_t c = chrom[i];
        if (c != cur_c) {
            if (d2_active) {
                out_c[m] = d2_c; out_s[m] = d2_s; out_e[m] = d2_e; m++;
                d2_active = 0;
            }
            cur_c = c;
            max_end[0] = max_end[1] = max_end[2] = max_end[3] = -INFINITY;
        }
        double s = start[i], e = end[i];
        int st = ((int)h1[i] << 1) | (int)h2[i];
        int opp = st ^ 3;
        double me = max_end[opp];
        double hi = (e < me) ? e : me;
        if (hi > s) {
            if (!d2_active) {
                d2_c = c; d2_s = s; d2_e = hi; d2_active = 1;
            } else if (s <= d2_e) {
                if (hi > d2_e) d2_e = hi;
            } else {
                out_c[m] = d2_c; out_s[m] = d2_s; out_e[m] = d2_e; m++;
                d2_c = c; d2_s = s; d2_e = hi;
            }
        }
        if (e > max_end[st]) max_end[st] = e;
    }
    if (d2_active) {
        out_c[m] = d2_c; out_s[m] = d2_s; out_e[m] = d2_e; m++;
    }
    return m;
}

/* ---- single-pass O(N_seg) sweep-line summarize_pairs --------------------------------------- */

/*
 * Compute per-pair (ibd1, ibd2, n_seg_merged) for all n_pairs in CSR layout `starts[0..n_pairs]`.
 * Segments within each pair [starts[p], starts[p+1]) MUST be sorted by (chrom, start).
 * chrom is passed as int32 (works regardless of compact int8/int16/int32 storage);
 * h1, h2 (int8) used when phased != 0; ty (int8) used when phased == 0.
 * Zero heap allocations, single linear pass over all segments.
 */
void ped_summarize_pairs(
    int64_t n_pairs, const int64_t *starts,
    const int32_t *chrom, const double *start, const double *end,
    const int8_t *h1, const int8_t *h2, const int8_t *ty,
    int32_t phased, double genome_cm, double merge_gap_cm, int32_t cap_unit,
    double *out_ibd1, double *out_ibd2, int64_t *out_nseg
) {
    double inv_g = 1.0 / genome_cm;
    for (int64_t p = 0; p < n_pairs; p++) {
        int64_t lo = starts[p], hi = starts[p + 1];
        if (lo >= hi) {
            out_ibd1[p] = 0.0;
            out_ibd2[p] = 0.0;
            out_nseg[p] = 0;
            continue;
        }
        double l_all = 0.0, l2 = 0.0;
        int64_t nm = 1;
        int32_t u_c = chrom[lo];
        double u_s = start[lo], u_e = end[lo];

        if (phased) {
            double max_end[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            int d2_active = 0;
            double d2_s = 0.0, d2_e = 0.0;
            int st0 = ((int)h1[lo] << 1) | (int)h2[lo];
            max_end[st0] = u_e;

            for (int64_t i = lo + 1; i < hi; i++) {
                int32_t c = chrom[i];
                double s = start[i], e = end[i];
                if (c != u_c) {
                    l_all += (u_e - u_s);
                    u_c = c; u_s = s; u_e = e;
                    nm++;
                    if (d2_active) { l2 += (d2_e - d2_s); d2_active = 0; }
                    max_end[0] = max_end[1] = max_end[2] = max_end[3] = -INFINITY;
                } else if (s <= u_e) {
                    if (e > u_e) u_e = e;
                } else {
                    l_all += (u_e - u_s);
                    if (s - u_e >= merge_gap_cm) nm++;
                    u_s = s; u_e = e;
                }
                int st = ((int)h1[i] << 1) | (int)h2[i];
                int opp = st ^ 3;
                double me = max_end[opp];
                double ohi = (e < me) ? e : me;
                if (ohi > s) {
                    if (!d2_active) {
                        d2_s = s; d2_e = ohi; d2_active = 1;
                    } else if (s <= d2_e) {
                        if (ohi > d2_e) d2_e = ohi;
                    } else {
                        l2 += (d2_e - d2_s);
                        d2_s = s; d2_e = ohi;
                    }
                }
                if (e > max_end[st]) max_end[st] = e;
            }
            l_all += (u_e - u_s);
            if (d2_active) l2 += (d2_e - d2_s);
        } else {
            int u2_active = 0;
            int32_t u2_c = 0;
            double u2_s = 0.0, u2_e = 0.0;
            if (ty[lo] == 2) {
                u2_active = 1; u2_c = u_c; u2_s = u_s; u2_e = u_e;
            }
            for (int64_t i = lo + 1; i < hi; i++) {
                int32_t c = chrom[i];
                double s = start[i], e = end[i];
                if (c != u_c) {
                    l_all += (u_e - u_s);
                    u_c = c; u_s = s; u_e = e;
                    nm++;
                } else if (s <= u_e) {
                    if (e > u_e) u_e = e;
                } else {
                    l_all += (u_e - u_s);
                    if (s - u_e >= merge_gap_cm) nm++;
                    u_s = s; u_e = e;
                }
                if (ty[i] == 2) {
                    if (!u2_active) {
                        u2_active = 1; u2_c = c; u2_s = s; u2_e = e;
                    } else if (c == u2_c && s <= u2_e) {
                        if (e > u2_e) u2_e = e;
                    } else {
                        l2 += (u2_e - u2_s);
                        u2_c = c; u2_s = s; u2_e = e;
                    }
                }
            }
            l_all += (u_e - u_s);
            if (u2_active) l2 += (u2_e - u2_s);
        }

        double i1 = (l_all - l2) * inv_g;
        double i2 = l2 * inv_g;
        if (cap_unit) {
            if (i2 > 1.0) i2 = 1.0;
            if (i1 > 1.0 - i2) i1 = 1.0 - i2;
        }
        out_ibd1[p] = i1;
        out_ibd2[p] = i2;
        out_nseg[p] = nm;
    }
}

/* ---- scaled probability-space 2-state HMM _forward ----------------------------------------- */

/*
 * Scaled probability-space 2-state HMM forward algorithm for multiway._forward.
 *   start[M], end[M]    double, sorted by start
 *   O[R * M]            int8 (0 or 1), row-major (R groupings x M observations)
 *   same[M]             uint8 (bool)
 *   out[R]              double, log P(observations) for each row
 *
 * Precomputes (p_stay, p_flip) once per step q = 1..M-1, then runs 4 mul + 2 add per step
 * in probability space with lazy renormalization (zero log/exp in inner loop).
 * Returns 0 OK, -2 OOM.
 */
int ped_hmm_forward(
    int64_t R, int64_t M,
    const double *start, const double *end,
    const int8_t *O, const uint8_t *same,
    double seg_error, double rate_gap, double rate_in, double boundary, double tol,
    double *out
) {
    if (R <= 0) return 0;
    if (M <= 0) {
        for (int64_t r = 0; r < R; r++) out[r] = 0.0;
        return 0;
    }

    double stack_ps[512], stack_pf[512];
    double *ps = (M <= 512) ? stack_ps : (double *)malloc((size_t)M * sizeof(double));
    double *pf = (M <= 512) ? stack_pf : (double *)malloc((size_t)M * sizeof(double));
    if (!ps || !pf) {
        if (M > 512) { free(ps); free(pf); }
        return -2;
    }

    double total_len = end[0] - start[0];
    double top = end[0];
    ps[0] = 1.0;
    pf[0] = 0.0;
    for (int64_t q = 1; q < M; q++) {
        total_len += end[q] - start[q];
        double gap = start[q] - top;
        if (same[q] && gap <= tol) {
            ps[q] = boundary;
            pf[q] = rate_in;
        } else {
            double gpos = (gap > 0.0) ? gap : 0.0;
            double m = -2.0 * rate_gap * gpos;
            double ex = exp(m);
            ps[q] = 0.5 * (1.0 + ex);
            pf[q] = -0.5 * expm1(m);
        }
        if (end[q] > top) top = end[q];
    }

    double in_pen = -rate_in * total_len;
    double e0 = 1.0 - seg_error;
    double e1 = seg_error;

    for (int64_t r = 0; r < R; r++) {
        const int8_t *orow = O + r * M;
        int8_t o0 = orow[0];
        double a0 = 0.5 * ((o0 == 0) ? e0 : e1);
        double a1 = 0.5 * ((o0 == 1) ? e0 : e1);
        double log_scale = 0.0;
        double tot = a0 + a1;
        if (tot <= 0.0) {
            out[r] = -INFINITY;
            continue;
        }
        if (tot < 1e-100 || tot > 1e100) {
            log_scale += log(tot);
            double inv = 1.0 / tot;
            a0 *= inv;
            a1 *= inv;
        }

        int zeroed = 0;
        for (int64_t q = 1; q < M; q++) {
            double p_s = ps[q], p_f = pf[q];
            double s0 = a0 * p_s + a1 * p_f;
            double s1 = a1 * p_s + a0 * p_f;
            int8_t oq = orow[q];
            if (oq == 0) {
                a0 = s0 * e0;
                a1 = s1 * e1;
            } else if (oq == 1) {
                a0 = s0 * e1;
                a1 = s1 * e0;
            } else {
                a0 = s0 * e1;
                a1 = s1 * e1;
            }
            tot = a0 + a1;
            if (tot < 1e-100 || tot > 1e100) {
                if (tot <= 0.0) { zeroed = 1; break; }
                log_scale += log(tot);
                double inv = 1.0 / tot;
                a0 *= inv;
                a1 *= inv;
            }
        }
        if (zeroed || (a0 + a1) <= 0.0) {
            out[r] = -INFINITY;
        } else {
            out[r] = log_scale + log(a0 + a1) + in_pen;
        }
    }

    if (M > 512) { free(ps); free(pf); }
    return 0;
}

/*
 * Single-relative chromosome-batched 2-state HMM forward for multiway._chrom_loglik.
 *   chrom[M]          int64, sorted by (chrom, start)
 *   start[M], end[M]  double
 *   h[M]              int8 (0 or 1), haplotype observation
 * Writes distinct chromosome ids into out_chrom[0..*out_nch-1] and their log-likelihoods
 * into out_ll[0..*out_nch-1].  Matches looping ped_hmm_forward per chromosome with same=all-1.
 */
int ped_hmm_forward_chroms(
    int64_t M,
    const int64_t *chrom, const double *start, const double *end, const int8_t *h,
    double seg_error, double rate_gap, double rate_in, double boundary, double tol,
    int64_t *out_chrom, double *out_ll, int64_t *out_nch
) {
    *out_nch = 0;
    if (M <= 0) return 0;

    double e0 = 1.0 - seg_error;
    double e1 = seg_error;
    int64_t nch = 0;
    int64_t i = 0;
    while (i < M) {
        int64_t ch = chrom[i];
        int64_t j = i + 1;
        while (j < M && chrom[j] == ch) j++;

        double total_len = end[i] - start[i];
        double top = end[i];
        int8_t o0 = h[i];
        double a0 = 0.5 * ((o0 == 0) ? e0 : e1);
        double a1 = 0.5 * ((o0 == 1) ? e0 : e1);
        double log_scale = 0.0;
        double tot = a0 + a1;
        int zeroed = (tot <= 0.0);
        if (!zeroed && (tot < 1e-100 || tot > 1e100)) {
            log_scale += log(tot);
            double inv = 1.0 / tot;
            a0 *= inv;
            a1 *= inv;
        }

        for (int64_t q = i + 1; q < j; q++) {
            total_len += end[q] - start[q];
            if (!zeroed) {
                double gap = start[q] - top;
                double p_s, p_f;
                if (gap <= tol) {
                    p_s = boundary;
                    p_f = rate_in;
                } else {
                    double gpos = (gap > 0.0) ? gap : 0.0;
                    double m = -2.0 * rate_gap * gpos;
                    double ex = exp(m);
                    p_s = 0.5 * (1.0 + ex);
                    p_f = -0.5 * expm1(m);
                }
                double s0 = a0 * p_s + a1 * p_f;
                double s1 = a1 * p_s + a0 * p_f;
                int8_t oq = h[q];
                if (oq == 0) {
                    a0 = s0 * e0;
                    a1 = s1 * e1;
                } else if (oq == 1) {
                    a0 = s0 * e1;
                    a1 = s1 * e0;
                } else {
                    a0 = s0 * e1;
                    a1 = s1 * e1;
                }
                tot = a0 + a1;
                if (tot < 1e-100 || tot > 1e100) {
                    if (tot <= 0.0) {
                        zeroed = 1;
                    } else {
                        log_scale += log(tot);
                        double inv = 1.0 / tot;
                        a0 *= inv;
                        a1 *= inv;
                    }
                }
            }
            if (end[q] > top) top = end[q];
        }

        out_chrom[nch] = ch;
        out_ll[nch] = (zeroed || (a0 + a1) <= 0.0)
            ? -INFINITY
            : (log_scale + log(a0 + a1) - rate_in * total_len);
        nch++;
        i = j;
    }
    *out_nch = nch;
    return 0;
}
