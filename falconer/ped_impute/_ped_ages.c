/*
 * Fast C kernel for pedImpute Layer 3 joint Gaussian birth-year density (`ages.joint_log_density`)
 * and ancestral-subgraph signature hashing (`age_component` memoization).
 *
 * Compiled on first use via falconer/build.py (plain C11, no OpenMP; FSG_NO_KERNEL=1 falls back
 * to pure Python).
 *
 * Exact for all k_g <= max_exact (or max_exact < 0): computes the sparse-assembled precision
 * matrix A = D^T W D, dense lower Cholesky A = L L^T, affine (k_g + 1)-RHS triangular solve
 * L Z = D^T W R, Gram matrix M = R^T W R - Z^T Z, and streaming logsumexp over all 2^{k_g}
 * mirror images.
 *
 * For k_g > max_exact (PED-A4, default MAX_EXACT_IMAGES = 4): converts the quadratic form to
 * spin coordinates s in {-1, +1}^{k_g}, greedily selects the top `max_exact` most-coupled spins
 * for exact 2^{max_exact} summation, and integrates the remaining k_g - max_exact spins via
 * exact conditional log(2 cosh) plus closed-form 1st and 2nd cumulants of the residual B-B
 * couplings.
 *
 * Skewed interval (skew_w > 0, skew_d > 0): every surviving parent factor's interval is a
 * two-part normal mixture (early part at mean - w d, late part d later, weight w, common SD
 * sd_interval).  Each such factor adds one affine "part" bit (column -d, log weight
 * log(w / (1 - w)) folded into the linear term, log(1 - w) into the constant), enumerated with
 * the mirror bits.  Exact when k_g <= max_exact and n_parts <= max_exact_parts (each < 0 for
 * uncapped); otherwise the bounded approximation runs over all bits with
 * K = min(k_g, max_exact) + min(n_parts, max_exact_parts) exact ones.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int cmp_i64(const void *a, const void *b) {
    int64_t x = *(const int64_t *)a;
    int64_t y = *(const int64_t *)b;
    return (x > y) - (x < y);
}

/* ---- ancestral-subgraph BFS signature ------------------------------------------------------ */

/*
 * Canonical BFS topological signature of the ancestral subgraph of `nodes[0..k_persons-1]`
 * in quotient `(mother, father, sex, group)`.
 *
 * Writes `k_persons + 4 * n_ord` int32 values into `out_sig` (caller provides capacity
 * >= k_persons + 4 * nc) and sets `*out_len`.
 *
 * Returns: 0 OK, -2 OOM, -4 invalid node index.
 */
int ped_age_component_sig(
    int32_t nc,
    const int32_t *mother,
    const int32_t *father,
    const int8_t *sex,
    const int64_t *group,
    int32_t k_persons,
    const int32_t *nodes,
    int32_t *out_sig,
    int32_t *out_len
) {
    if (k_persons <= 0) {
        *out_len = 0;
        return 0;
    }
    int32_t s_vid[512], s_ord[512], s_gmap[512];
    int32_t *vid = (nc <= 512) ? s_vid : (int32_t *)malloc((size_t)nc * sizeof(int32_t));
    int32_t *ord = (nc <= 512) ? s_ord : (int32_t *)malloc((size_t)nc * sizeof(int32_t));
    int32_t *gmap = (nc <= 512) ? s_gmap : (int32_t *)malloc((size_t)nc * sizeof(int32_t));
    int64_t *ov_key = NULL;
    int32_t *ov_val = NULL;
    int32_t ov_n = 0, ov_cap = 0;
    int rc = 0;

    if (!vid || !ord || !gmap) {
        rc = -2;
        goto cleanup;
    }
    for (int32_t i = 0; i < nc; i++) {
        vid[i] = -1;
        gmap[i] = -1;
    }

    int32_t n_ord = 0;
    for (int32_t i = 0; i < k_persons; i++) {
        int32_t nd = nodes[i];
        if (nd < 0 || nd >= nc) {
            rc = -4;
            goto cleanup;
        }
        if (vid[nd] < 0) {
            vid[nd] = n_ord;
            ord[n_ord++] = nd;
        }
    }
    for (int32_t i = 0; i < n_ord; i++) {
        int32_t x = ord[i];
        int32_t mx = mother[x];
        if (mx >= 0) {
            int32_t fx = father[x];
            if (mx >= nc || fx < 0 || fx >= nc) {
                rc = -4;
                goto cleanup;
            }
            if (vid[mx] < 0) {
                vid[mx] = n_ord;
                ord[n_ord++] = mx;
            }
            if (vid[fx] < 0) {
                vid[fx] = n_ord;
                ord[n_ord++] = fx;
            }
        }
    }

    int32_t pos = 0;
    for (int32_t i = 0; i < k_persons; i++) {
        out_sig[pos++] = vid[nodes[i]];
    }

    int32_t ng_seen = 0;
    for (int32_t i = 0; i < n_ord; i++) {
        int32_t x = ord[i];
        int32_t mx = mother[x];
        int32_t lm, lf;
        if (mx >= 0) {
            lm = vid[mx];
            lf = vid[father[x]];
        } else {
            lm = -1;
            lf = -1;
        }
        int32_t lg = -1;
        if (group != NULL) {
            int64_t gx = group[x];
            if (gx >= 0) {
                if (gx < (int64_t)nc) {
                    lg = gmap[gx];
                    if (lg < 0) {
                        lg = ng_seen++;
                        gmap[gx] = lg;
                    }
                } else {
                    for (int32_t j = 0; j < ov_n; j++) {
                        if (ov_key[j] == gx) {
                            lg = ov_val[j];
                            break;
                        }
                    }
                    if (lg < 0) {
                        if (ov_n == ov_cap) {
                            int32_t ncap = (ov_cap == 0) ? 16 : (ov_cap * 2);
                            int64_t *nk = (int64_t *)realloc(ov_key, (size_t)ncap * sizeof(int64_t));
                            int32_t *nv_ = (int32_t *)realloc(ov_val, (size_t)ncap * sizeof(int32_t));
                            if (!nk || !nv_) {
                                if (nk) ov_key = nk;
                                if (nv_) ov_val = nv_;
                                rc = -2;
                                goto cleanup;
                            }
                            ov_key = nk;
                            ov_val = nv_;
                            ov_cap = ncap;
                        }
                        lg = ng_seen++;
                        ov_key[ov_n] = gx;
                        ov_val[ov_n] = lg;
                        ov_n++;
                    }
                }
            }
        }
        out_sig[pos++] = lm;
        out_sig[pos++] = lf;
        out_sig[pos++] = (int32_t)sex[x];
        out_sig[pos++] = lg;
    }
    *out_len = pos;

cleanup:
    if (nc > 512) {
        free(vid);
        free(ord);
        free(gmap);
    }
    free(ov_key);
    free(ov_val);
    return rc;
}

/* ---- joint Gaussian birth-year density ----------------------------------------------------- */

/*
 * Returns:
 *   0  OK
 *  -1  missing year with !has_h
 *  -2  OOM
 *  -3  Cholesky failed (non-PD)
 *  -4  invalid node index
 *  -5  exact image count exceeds C limit (>24 bits)
 */
int ped_joint_log_density(
    int32_t nc,
    const int32_t *mother,
    const int32_t *father,
    const int8_t *sex,
    int32_t k_persons,
    const int32_t *persons,
    const double *years,
    const double *obs_var,
    double mean_mother,
    double mean_father,
    double sd_interval,
    double sd_spacing,
    double skew_w,
    double skew_d,
    int32_t has_h,
    double h_mean,
    double h_var,
    const int64_t *group,
    int32_t max_exact,
    int32_t max_exact_parts,
    double *out_logsum,
    int32_t *out_kg
) {
    if (k_persons <= 0) {
        *out_logsum = 0.0;
        *out_kg = 0;
        return 0;
    }

    int32_t n_fin = 0;
    double sum_fin = 0.0;
    for (int32_t q = 0; q < k_persons; q++) {
        int32_t px = persons[q];
        if (px < 0 || px >= nc) return -4;
        double y = years[q];
        if (isnan(y)) {
            if (!has_h) return -1;
        } else if (isfinite(y)) {
            sum_fin += y;
            n_fin++;
        } else {
            if (!has_h) return -1;
        }
    }
    double y_shift = (n_fin > 0) ? (sum_fin / (double)n_fin) : (has_h ? h_mean : 0.0);

    /* Stack buffers for common small/medium families (heap fallback for large) */
    int32_t s_idx[256], s_cls_of[256];
    int32_t *idx = (nc <= 256) ? s_idx : (int32_t *)malloc((size_t)nc * sizeof(int32_t));
    int32_t *cls_of = (nc <= 256) ? s_cls_of : (int32_t *)malloc((size_t)nc * sizeof(int32_t));

    uint64_t *ht_key = NULL;
    int32_t *ht_val = NULL;
    int ht_heap = 0;
    uint64_t s_ht_key[512];
    int32_t s_ht_val[512];

    int32_t *e_frm = NULL, *e_to = NULL, *e_par = NULL;
    double *e_fix = NULL, *e_mean = NULL, *e_var = NULL;
    int e_heap = 0;
    int32_t s_e_frm[1024], s_e_to[1024], s_e_par[1024];
    double s_e_fix[1024], s_e_mean[1024], s_e_var[1024];

    int32_t *deg = NULL, *inc_ptr = NULL, *inc_edge = NULL, *queue = NULL, *pos_map = NULL;
    uint8_t *alive_v = NULL, *alive_e = NULL;
    int32_t *surv_e = NULL, *edge_gpos = NULL;
    int64_t *raw_g = NULL;
    int pr_heap = 0;
    int32_t s_deg[512], s_inc_ptr[513], s_inc_edge[2048], s_queue[512], s_pos_map[512];
    uint8_t s_alive_v[512], s_alive_e[1024];
    int32_t s_surv_e[1024], s_edge_gpos[1024];
    int64_t s_raw_g[1024];

    double *A_mat = NULL, *B_mat = NULL, *G0 = NULL, *M_gram = NULL;
    int la_heap = 0;
    double s_A[64 * 64];
    double s_B[64 * 17];
    double s_G0[17 * 17];
    double s_M[17 * 17];

    double *approx_buf = NULL;
    int32_t *approx_ibuf = NULL;
    int rc = 0;

    if (!idx || !cls_of) {
        rc = -2;
        goto cleanup;
    }
    for (int32_t i = 0; i < nc; i++) idx[i] = -1;

    /* Step 1: Ancestral closure (BFS) */
    int32_t nv = 0;
    for (int32_t q = 0; q < k_persons; q++) {
        int32_t x = persons[q];
        if (idx[x] < 0) {
            idx[x] = nv;
            cls_of[nv++] = x;
        }
    }
    for (int32_t i = 0; i < nv; i++) {
        int32_t x = cls_of[i];
        int32_t m = mother[x];
        if (m >= 0) {
            int32_t f = father[x];
            if (m >= nc || f < 0 || f >= nc) {
                rc = -4;
                goto cleanup;
            }
            if (idx[m] < 0) {
                idx[m] = nv;
                cls_of[nv++] = m;
            }
            if (idx[f] < 0) {
                idx[f] = nv;
                cls_of[nv++] = f;
            }
        }
    }

    /* Step 2: Build couple centers + factor edges */
    int32_t ht_cap = 16;
    while (ht_cap < 2 * nv + 8) ht_cap <<= 1;
    if (ht_cap <= 512) {
        ht_key = s_ht_key;
        ht_val = s_ht_val;
    } else {
        ht_heap = 1;
        ht_key = (uint64_t *)malloc((size_t)ht_cap * sizeof(uint64_t));
        ht_val = (int32_t *)malloc((size_t)ht_cap * sizeof(int32_t));
        if (!ht_key || !ht_val) {
            rc = -2;
            goto cleanup;
        }
    }
    for (int32_t i = 0; i < ht_cap; i++) ht_key[i] = UINT64_MAX;
    uint32_t ht_mask = (uint32_t)(ht_cap - 1);

    int32_t max_e = 3 * nv + k_persons;
    if (max_e <= 1024) {
        e_frm = s_e_frm; e_to = s_e_to; e_par = s_e_par;
        e_fix = s_e_fix; e_mean = s_e_mean; e_var = s_e_var;
    } else {
        e_heap = 1;
        e_frm = (int32_t *)malloc((size_t)max_e * sizeof(int32_t));
        e_to = (int32_t *)malloc((size_t)max_e * sizeof(int32_t));
        e_par = (int32_t *)malloc((size_t)max_e * sizeof(int32_t));
        e_fix = (double *)malloc((size_t)max_e * sizeof(double));
        e_mean = (double *)malloc((size_t)max_e * sizeof(double));
        e_var = (double *)malloc((size_t)max_e * sizeof(double));
        if (!e_frm || !e_to || !e_par || !e_fix || !e_mean || !e_var) {
            rc = -2;
            goto cleanup;
        }
    }

    double var_int = sd_interval * sd_interval;
    const int skewed = (skew_w > 0.0 && skew_d > 0.0);
    const double early_off = skewed ? -skew_w * skew_d : 0.0;
    double var_spc = sd_spacing * sd_spacing;
    int32_t n_centers = 0;
    int32_t ne = 0;

    for (int32_t vx = 0; vx < nv; vx++) {
        int32_t x = cls_of[vx];
        int32_t m = mother[x];
        if (m < 0) continue;
        int32_t f = father[x];
        uint64_t key = ((uint64_t)(uint32_t)m << 32) | (uint32_t)f;
        uint32_t slot = (uint32_t)((key * 11400714819323198485ULL) >> 32) & ht_mask;
        int32_t cv = -1;
        while (ht_key[slot] != UINT64_MAX) {
            if (ht_key[slot] == key) {
                cv = ht_val[slot];
                break;
            }
            slot = (slot + 1) & ht_mask;
        }
        if (cv < 0) {
            cv = nv + n_centers++;
            ht_key[slot] = key;
            ht_val[slot] = cv;
            /* Parent edges: m -> cv, f -> cv */
            e_frm[ne] = idx[m]; e_to[ne] = cv; e_fix[ne] = 0.0;
            e_mean[ne] = ((sex[m] == 1) ? mean_father : mean_mother) + early_off;
            e_var[ne] = var_int; e_par[ne] = m; ne++;

            e_frm[ne] = idx[f]; e_to[ne] = cv; e_fix[ne] = 0.0;
            e_mean[ne] = ((sex[f] == 1) ? mean_father : mean_mother) + early_off;
            e_var[ne] = var_int; e_par[ne] = f; ne++;
        }
        /* Child edge: cv -> vx */
        e_frm[ne] = cv; e_to[ne] = vx; e_fix[ne] = 0.0;
        e_mean[ne] = 0.0; e_var[ne] = var_spc; e_par[ne] = -1; ne++;
    }

    for (int32_t q = 0; q < k_persons; q++) {
        int32_t vx = idx[persons[q]];
        double y = years[q];
        if (isfinite(y)) {
            e_frm[ne] = vx; e_to[ne] = -1; e_fix[ne] = y - y_shift;
            e_mean[ne] = 0.0; e_var[ne] = obs_var[q]; e_par[ne] = -1; ne++;
        } else {
            e_frm[ne] = -1; e_to[ne] = vx; e_fix[ne] = -(h_mean - y_shift);
            e_mean[ne] = 0.0; e_var[ne] = h_var; e_par[ne] = -1; ne++;
        }
    }

    int32_t nall = nv + n_centers;

    /* Step 3: Degree-<=1 leaf peeling */
    if (nall <= 512 && ne <= 1024) {
        deg = s_deg; inc_ptr = s_inc_ptr; inc_edge = s_inc_edge;
        queue = s_queue; pos_map = s_pos_map;
        alive_v = s_alive_v; alive_e = s_alive_e;
        surv_e = s_surv_e; edge_gpos = s_edge_gpos; raw_g = s_raw_g;
    } else {
        pr_heap = 1;
        deg = (int32_t *)malloc((size_t)nall * sizeof(int32_t));
        inc_ptr = (int32_t *)malloc((size_t)(nall + 1) * sizeof(int32_t));
        inc_edge = (int32_t *)malloc((size_t)(2 * ne + 1) * sizeof(int32_t));
        queue = (int32_t *)malloc((size_t)nall * sizeof(int32_t));
        pos_map = (int32_t *)malloc((size_t)nall * sizeof(int32_t));
        alive_v = (uint8_t *)malloc((size_t)nall);
        alive_e = (uint8_t *)malloc((size_t)ne);
        surv_e = (int32_t *)malloc((size_t)ne * sizeof(int32_t));
        edge_gpos = (int32_t *)malloc((size_t)ne * sizeof(int32_t));
        raw_g = (int64_t *)malloc((size_t)ne * sizeof(int64_t));
        if (!deg || !inc_ptr || !inc_edge || !queue || !pos_map ||
            !alive_v || !alive_e || !surv_e || !edge_gpos || !raw_g) {
            rc = -2;
            goto cleanup;
        }
    }

    memset(deg, 0, (size_t)nall * sizeof(int32_t));
    for (int32_t e = 0; e < ne; e++) {
        if (e_frm[e] >= 0) deg[e_frm[e]]++;
        if (e_to[e] >= 0) deg[e_to[e]]++;
    }
    inc_ptr[0] = 0;
    for (int32_t u = 0; u < nall; u++) inc_ptr[u + 1] = inc_ptr[u] + deg[u];
    /* Reuse pos_map temporarily as CSR write cursor */
    memcpy(pos_map, inc_ptr, (size_t)nall * sizeof(int32_t));
    for (int32_t e = 0; e < ne; e++) {
        if (e_frm[e] >= 0) inc_edge[pos_map[e_frm[e]]++] = e;
        if (e_to[e] >= 0) inc_edge[pos_map[e_to[e]]++] = e;
    }

    memset(alive_v, 1, (size_t)nall);
    memset(alive_e, 1, (size_t)ne);
    int32_t qhead = 0, qtail = 0;
    for (int32_t u = 0; u < nall; u++) {
        if (deg[u] <= 1) queue[qtail++] = u;
    }
    while (qhead < qtail) {
        int32_t u = queue[qhead++];
        if (!alive_v[u]) continue;
        alive_v[u] = 0;
        for (int32_t k = inc_ptr[u]; k < inc_ptr[u + 1]; k++) {
            int32_t e = inc_edge[k];
            if (alive_e[e]) {
                alive_e[e] = 0;
                int32_t w1 = e_frm[e];
                if (w1 >= 0 && w1 != u && alive_v[w1]) {
                    if (--deg[w1] <= 1) queue[qtail++] = w1;
                }
                int32_t w2 = e_to[e];
                if (w2 >= 0 && w2 != u && alive_v[w2]) {
                    if (--deg[w2] <= 1) queue[qtail++] = w2;
                }
            }
        }
    }

    int32_t m_e = 0;
    for (int32_t e = 0; e < ne; e++) {
        if (alive_e[e]) surv_e[m_e++] = e;
    }
    if (m_e == 0) {
        *out_logsum = 0.0;
        *out_kg = 0;
        rc = 0;
        goto cleanup;
    }

    int32_t p = 0;
    for (int32_t u = 0; u < nall; u++) {
        if (alive_v[u]) pos_map[u] = p++;
        else pos_map[u] = -1;
    }

    /* Step 4: Collect & sort unique surviving mirror groups */
    int32_t n_raw_g = 0;
    if (group != NULL) {
        for (int32_t k = 0; k < m_e; k++) {
            int32_t par = e_par[surv_e[k]];
            if (par >= 0) {
                int64_t g = group[par];
                if (g >= 0) raw_g[n_raw_g++] = g;
            }
        }
    }
    int32_t k_g = 0;
    if (n_raw_g > 0) {
        if (n_raw_g <= 32) {
            for (int32_t i = 1; i < n_raw_g; i++) {
                int64_t key = raw_g[i];
                int32_t j = i - 1;
                while (j >= 0 && raw_g[j] > key) {
                    raw_g[j + 1] = raw_g[j];
                    j--;
                }
                raw_g[j + 1] = key;
            }
        } else {
            qsort(raw_g, (size_t)n_raw_g, sizeof(int64_t), cmp_i64);
        }
        raw_g[0] = raw_g[0];
        k_g = 1;
        for (int32_t i = 1; i < n_raw_g; i++) {
            if (raw_g[i] != raw_g[k_g - 1]) raw_g[k_g++] = raw_g[i];
        }
    }

    for (int32_t k = 0; k < m_e; k++) {
        int32_t par = e_par[surv_e[k]];
        int32_t gp = -1;
        if (par >= 0 && group != NULL && k_g > 0) {
            int64_t g = group[par];
            if (g >= 0) {
                int32_t lo = 0, hi = k_g - 1;
                while (lo <= hi) {
                    int32_t mid = lo + ((hi - lo) >> 1);
                    if (raw_g[mid] < g) lo = mid + 1;
                    else if (raw_g[mid] > g) hi = mid - 1;
                    else { gp = mid; break; }
                }
            }
        }
        edge_gpos[k] = gp;
    }

    /* Interval-part bits: one per surviving parent factor when skewed */
    int32_t n_c = 0;
    if (skewed) {
        for (int32_t k = 0; k < m_e; k++) {
            if (e_par[surv_e[k]] >= 0) n_c++;
        }
    }
    int32_t n_bits = k_g + n_c;

    /* Step 5: Sparse assembly of A = D^T W D, B = D^T W R, G0 = R^T W R */
    int32_t ncols = n_bits + 1;
    if (p <= 64 && ncols <= 17) {
        A_mat = s_A;
        B_mat = s_B;
        G0 = s_G0;
        M_gram = s_M;
    } else {
        la_heap = 1;
        A_mat = (double *)malloc((size_t)p * (size_t)p * sizeof(double));
        B_mat = (double *)malloc((size_t)p * (size_t)ncols * sizeof(double));
        G0 = (double *)malloc((size_t)ncols * (size_t)ncols * sizeof(double));
        M_gram = (double *)malloc((size_t)ncols * (size_t)ncols * sizeof(double));
        if (!A_mat || !B_mat || !G0 || !M_gram) {
            rc = -2;
            goto cleanup;
        }
    }
    memset(A_mat, 0, (size_t)p * (size_t)p * sizeof(double));
    memset(B_mat, 0, (size_t)p * (size_t)ncols * sizeof(double));
    memset(G0, 0, (size_t)ncols * (size_t)ncols * sizeof(double));

    double sum_log_2pi_v = 0.0;
    const double two_pi = 2.0 * M_PI;
    const double dm = mean_father - mean_mother;
    int32_t part_next = 0;

    for (int32_t k = 0; k < m_e; k++) {
        int32_t e = surv_e[k];
        int32_t u = (e_frm[e] >= 0) ? pos_map[e_frm[e]] : -1;
        int32_t v = (e_to[e] >= 0) ? pos_map[e_to[e]] : -1;
        double c0 = ((e_to[e] < 0) ? e_fix[e] : 0.0) + ((e_frm[e] < 0) ? e_fix[e] : 0.0);
        double c_base = c0 - e_mean[e];
        double ve = e_var[e];
        double we = 1.0 / ve;
        sum_log_2pi_v += log(two_pi * ve);

        /* Lower triangle of A = D^T W D */
        if (v >= 0) A_mat[(size_t)v * p + v] += we;
        if (u >= 0) A_mat[(size_t)u * p + u] += we;
        if (u >= 0 && v >= 0) {
            if (u > v) A_mat[(size_t)u * p + v] -= we;
            else A_mat[(size_t)v * p + u] -= we;
        }

        /* Column 0: c_base */
        double wc = we * c_base;
        G0[0] += c_base * wc;
        if (v >= 0) B_mat[v] += wc;
        if (u >= 0) B_mat[u] -= wc;

        /* Group column gp + 1 */
        int32_t gp = edge_gpos[k];
        if (gp >= 0) {
            int32_t col = gp + 1;
            double uk = (sex[e_par[e]] == 1) ? dm : -dm;
            double wuk = we * uk;
            double g0c = uk * wc;
            G0[(size_t)col * ncols] += g0c;
            G0[col] += g0c;
            G0[(size_t)col * ncols + col] += uk * wuk;
            double *Bc = B_mat + (size_t)col * p;
            if (v >= 0) Bc[v] += wuk;
            if (u >= 0) Bc[u] -= wuk;
        }

        /* Part column (late part: the factor's mean + d) */
        if (skewed && e_par[e] >= 0) {
            int32_t col = k_g + 1 + part_next++;
            double uk = -skew_d;
            double wuk = we * uk;
            double g0c = uk * wc;
            G0[(size_t)col * ncols] += g0c;
            G0[col] += g0c;
            G0[(size_t)col * ncols + col] += uk * wuk;
            /* cross terms with this edge's group column */
            if (gp >= 0) {
                int32_t gcol = gp + 1;
                double ug = (sex[e_par[e]] == 1) ? dm : -dm;
                double x = ug * wuk;
                G0[(size_t)col * ncols + gcol] += x;
                G0[(size_t)gcol * ncols + col] += x;
            }
            double *Bc = B_mat + (size_t)col * p;
            if (v >= 0) Bc[v] += wuk;
            if (u >= 0) Bc[u] -= wuk;
        }
    }

    /* Step 6: Dense lower Cholesky A = L L^T */
    double logdet = 0.0;
    for (int32_t j = 0; j < p; j++) {
        double *Aj = A_mat + (size_t)j * p;
        double s = Aj[j];
        for (int32_t k = 0; k < j; k++) {
            double ljk = Aj[k];
            s -= ljk * ljk;
        }
        if (!(s > 0.0)) {
            rc = -3;
            goto cleanup;
        }
        double ljj = sqrt(s);
        Aj[j] = ljj;
        logdet += log(ljj);
        double inv_ljj = 1.0 / ljj;
        for (int32_t i = j + 1; i < p; i++) {
            double *Ai = A_mat + (size_t)i * p;
            double t = Ai[j];
            for (int32_t k = 0; k < j; k++) {
                t -= Ai[k] * Aj[k];
            }
            Ai[j] = t * inv_ljj;
        }
    }
    logdet *= 2.0;
    double const_term = -0.5 * sum_log_2pi_v + 0.5 * (double)p * log(two_pi) - 0.5 * logdet;
    if (n_c > 0) const_term += (double)n_c * log1p(-skew_w);

    /* Step 7: Forward triangular solve L Z = B in-place */
    for (int32_t col = 0; col < ncols; col++) {
        double *z = B_mat + (size_t)col * p;
        for (int32_t i = 0; i < p; i++) {
            const double *Li = A_mat + (size_t)i * p;
            double s = z[i];
            for (int32_t k = 0; k < i; k++) {
                s -= Li[k] * z[k];
            }
            z[i] = s / Li[i];
        }
    }

    if (n_bits == 0) {
        double z2 = 0.0;
        for (int32_t i = 0; i < p; i++) z2 += B_mat[i] * B_mat[i];
        double quad = G0[0] - z2;
        *out_logsum = const_term - 0.5 * quad;
        *out_kg = 0;
        rc = 0;
        goto cleanup;
    }

    /* Step 8: Gram matrix M_gram = G0 - Z^T Z */
    for (int32_t c1 = 0; c1 < ncols; c1++) {
        const double *z1 = B_mat + (size_t)c1 * p;
        for (int32_t c2 = c1; c2 < ncols; c2++) {
            const double *z2 = B_mat + (size_t)c2 * p;
            double dot = 0.0;
            for (int32_t i = 0; i < p; i++) dot += z1[i] * z2[i];
            double val = G0[(size_t)c1 * ncols + c2] - dot;
            M_gram[(size_t)c1 * ncols + c2] = val;
            M_gram[(size_t)c2 * ncols + c1] = val;
        }
    }

    /* Part bits: fold the log weight log(w / (1 - w)) into the linear term g = 2 M[i, 0] */
    if (n_c > 0) {
        double lr_w = log(skew_w) - log1p(-skew_w);
        for (int32_t i = k_g; i < n_bits; i++) {
            M_gram[(size_t)(i + 1) * ncols] -= lr_w;
            M_gram[i + 1] -= lr_w;
        }
    }
    double q0 = M_gram[0];

    /* Step 9: Mirror-image summation */
    if ((max_exact < 0 || k_g <= max_exact) && (max_exact_parts < 0 || n_c <= max_exact_parts)) {
        /* Exact 2^{n_bits} enumeration in Gray-code order (O(n_bits) per step) */
        const int32_t k_g_img = k_g;
        const int32_t k_g = n_bits;   /* all bits below */
        (void)k_g_img;
        if (k_g > 24) {
            rc = -5;
            goto cleanup;
        }
        double g_s[24], Qd_s[24], grad[24];
        double Q2[24 * 24];
        for (int32_t i = 0; i < k_g; i++) {
            g_s[i] = 2.0 * M_gram[(size_t)(i + 1) * ncols];
            Qd_s[i] = M_gram[(size_t)(i + 1) * ncols + (i + 1)];
            grad[i] = g_s[i] + Qd_s[i];
            const double *Qrow = M_gram + (size_t)(i + 1) * ncols + 1;
            double *Q2row = Q2 + (size_t)i * k_g;
            for (int32_t j = 0; j < k_g; j++) {
                Q2row[j] = (i == j) ? 0.0 : (2.0 * Qrow[j]);
            }
        }
        uint64_t n_img = 1ULL << k_g;
        double q = q0;
        double max_lr = const_term - 0.5 * q;
        double sum_exp = 1.0;
        uint64_t cur = 0;
        int32_t sb[24];
        for (uint64_t step = 1; step < n_img; step++) {
            uint64_t next_g = step ^ (step >> 1);
            uint64_t diff = cur ^ next_g;
            int bit = __builtin_ctzll(diff);
            const double *Q2row = Q2 + (size_t)bit * k_g;
            if (next_g & diff) {
                q += grad[bit];
                for (int32_t j = 0; j < k_g; j++) grad[j] += Q2row[j];
            } else {
                q -= grad[bit];
                for (int32_t j = 0; j < k_g; j++) grad[j] -= Q2row[j];
            }
            cur = next_g;
            if ((step & 1023ULL) == 0) {
                /* Periodic exact recompute to bound float64 drift */
                int32_t cnt = 0;
                uint64_t tmp = cur;
                while (tmp) {
                    int b = __builtin_ctzll(tmp);
                    sb[cnt++] = b;
                    tmp &= tmp - 1;
                }
                q = q0;
                for (int32_t i = 0; i < k_g; i++) grad[i] = g_s[i] + Qd_s[i];
                for (int32_t a = 0; a < cnt; a++) {
                    int32_t pa = sb[a];
                    q += g_s[pa] + Qd_s[pa];
                    const double *Q2r = Q2 + (size_t)pa * k_g;
                    for (int32_t j = 0; j < k_g; j++) grad[j] += Q2r[j];
                    const double *Qrow = M_gram + (size_t)(pa + 1) * ncols + 1;
                    double s2 = 0.0;
                    for (int32_t b = a + 1; b < cnt; b++) s2 += Qrow[sb[b]];
                    q += 2.0 * s2;
                }
            }
            double lr = const_term - 0.5 * q;
            if (lr > max_lr) {
                sum_exp = sum_exp * exp(max_lr - lr) + 1.0;
                max_lr = lr;
            } else if (lr >= max_lr - 45.0) {
                sum_exp += exp(lr - max_lr);
            }
        }
        *out_logsum = max_lr + log(sum_exp);
        *out_kg = k_g_img;
        rc = 0;
        goto cleanup;
    }

    /* Bounded approximation (PED-A4): exact over top K = max_exact most-coupled spins,
     * plus exact conditional log(2 cosh) and 1st + 2nd cumulant correction over remaining nB spins. */
    {
        const int32_t k_g_img = k_g;
        int32_t K = ((max_exact < 0 || k_g < max_exact) ? k_g : max_exact)
                  + ((max_exact_parts < 0 || n_c < max_exact_parts) ? n_c : max_exact_parts);
        const int32_t k_g = n_bits;   /* all bits below */
        if (K > 20) {
            rc = -5;
            goto cleanup;
        }
        int32_t nB = k_g - K;

        /* Allocate working arrays for spin transform & Gray-code state */
        size_t nB2 = (size_t)nB * (size_t)nB;
        size_t KnB = (K > 0) ? (size_t)K * (size_t)nB : 1;
        size_t n_dbl = (size_t)k_g                            /* h */
                     + (size_t)k_g * (size_t)k_g              /* Q_off */
                     + (size_t)(K > 0 ? K : 1)                /* hA */
                     + (size_t)nB                             /* hB */
                     + (size_t)(K > 0 ? (size_t)K * K : 1)    /* QAA */
                     + KnB                                    /* QBA_T (K x nB, contiguous in u) */
                     + (nB2 > 0 ? nB2 : 1)                    /* CBB */
                     + (nB2 > 0 ? nB2 : 1)                    /* CBB2 */
                     + (size_t)(K > 0 ? K : 1)                /* sA */
                     + (size_t)nB                             /* he_vec */
                     + (size_t)nB                             /* m_vec */
                     + (size_t)nB;                            /* v_vec */
        size_t n_i32 = (size_t)k_g + (size_t)(K > 0 ? K : 1) + (size_t)nB;

        double s_ap_dbl[2048];
        int32_t s_ap_i32[128];
        double *ap_dbl = (n_dbl <= 2048) ? s_ap_dbl : (double *)malloc(n_dbl * sizeof(double));
        int32_t *ap_i32 = (n_i32 <= 128) ? s_ap_i32 : (int32_t *)malloc(n_i32 * sizeof(int32_t));
        if (n_dbl > 2048) approx_buf = ap_dbl;
        if (n_i32 > 128) approx_ibuf = ap_i32;
        if (!ap_dbl || !ap_i32) {
            rc = -2;
            goto cleanup;
        }

        double *ptr = ap_dbl;
        double *h_vec = ptr;  ptr += k_g;
        double *Q_off = ptr;  ptr += (size_t)k_g * k_g;
        double *hA = ptr;     ptr += (K > 0 ? K : 1);
        double *hB = ptr;     ptr += nB;
        double *QAA = ptr;    ptr += (K > 0 ? (size_t)K * K : 1);
        double *QBA_T = ptr;  ptr += KnB;
        double *CBB = ptr;    ptr += (nB2 > 0 ? nB2 : 1);
        double *CBB2 = ptr;   ptr += (nB2 > 0 ? nB2 : 1);
        double *sA = ptr;     ptr += (K > 0 ? K : 1);
        double *he_vec = ptr; ptr += nB;
        double *m_vec = ptr;  ptr += nB;
        double *v_vec = ptr;

        int32_t *in_B = ap_i32;
        int32_t *A_idx = in_B + k_g;
        int32_t *B_idx = A_idx + (K > 0 ? K : 1);

        double sum_g = 0.0, sum_Q = 0.0, tr_Q = 0.0;
        for (int32_t i = 0; i < k_g; i++) {
            double gi = 2.0 * M_gram[(size_t)(i + 1) * ncols];
            sum_g += gi;
            double row_sum = 0.0;
            const double *Qrow = M_gram + (size_t)(i + 1) * ncols + 1;
            for (int32_t j = 0; j < k_g; j++) {
                double qij = Qrow[j];
                row_sum += qij;
                if (i == j) {
                    tr_Q += qij;
                    Q_off[(size_t)i * k_g + j] = 0.0;
                } else {
                    Q_off[(size_t)i * k_g + j] = qij;
                }
            }
            sum_Q += row_sum;
            h_vec[i] = 0.5 * (gi + row_sum);
            in_B[i] = 1;
        }

        double q_mid = q0 + 0.5 * sum_g + 0.25 * sum_Q;
        double base = const_term - 0.5 * (q_mid + 0.25 * tr_Q);

        /* Greedily select top K most-coupled spins into A_idx */
        for (int32_t t = 0; t < K; t++) {
            int32_t best_u = -1;
            double best_c = -1.0, best_h = -1.0;
            for (int32_t u = 0; u < k_g; u++) {
                if (!in_B[u]) continue;
                double sc = 0.0;
                const double *Qrow = Q_off + (size_t)u * k_g;
                for (int32_t v = 0; v < k_g; v++) {
                    if (in_B[v] && v != u) sc += fabs(Qrow[v]);
                }
                double sh = fabs(h_vec[u]);
                /* relative tie tolerance (see ages._bounded_image_logsumexp) */
                double tc = 1e-9 * fmax(1.0, fmax(fabs(sc), fabs(best_c)));
                double th = 1e-9 * fmax(1.0, fmax(sh, best_h));
                if (best_u < 0 || sc > best_c + tc ||
                    (fabs(sc - best_c) <= tc && sh > best_h + th)) {
                    best_u = u;
                    best_c = sc;
                    best_h = sh;
                }
            }
            A_idx[t] = best_u;
            in_B[best_u] = 0;
        }
        int32_t b_cnt = 0;
        for (int32_t u = 0; u < k_g; u++) {
            if (in_B[u]) B_idx[b_cnt++] = u;
        }

        for (int32_t i = 0; i < K; i++) {
            int32_t ai = A_idx[i];
            hA[i] = h_vec[ai];
            for (int32_t j = 0; j < K; j++) {
                QAA[(size_t)i * K + j] = Q_off[(size_t)ai * k_g + A_idx[j]];
            }
            for (int32_t u = 0; u < nB; u++) {
                QBA_T[(size_t)i * nB + u] = Q_off[(size_t)B_idx[u] * k_g + ai];
            }
        }
        for (int32_t u = 0; u < nB; u++) {
            int32_t bu = B_idx[u];
            hB[u] = h_vec[bu];
            const double *Qrow = Q_off + (size_t)bu * k_g;
            double *Crow = CBB + (size_t)u * nB;
            double *C2row = CBB2 + (size_t)u * nB;
            for (int32_t v = 0; v < nB; v++) {
                double c = -0.25 * Qrow[B_idx[v]];
                Crow[v] = c;
                C2row[v] = c * c;
            }
        }

        /* Initialize Gray-code state g = 0: sA[i] = -1.0 for all i */
        double eA = 0.0;
        for (int32_t i = 0; i < K; i++) {
            sA[i] = -1.0;
            eA += 0.5 * hA[i];
        }
        for (int32_t i = 0; i < K; i++) {
            const double *Qrow = QAA + (size_t)i * K;
            double q_acc = 0.0;
            for (int32_t j = i + 1; j < K; j++) q_acc += Qrow[j];
            eA -= 0.25 * q_acc;
        }
        for (int32_t u = 0; u < nB; u++) {
            double he = hB[u];
            for (int32_t i = 0; i < K; i++) he -= 0.5 * QBA_T[(size_t)i * nB + u];
            he_vec[u] = he;
        }

        uint64_t nA = 1ULL << K;
        uint64_t cur = 0;
        double max_val = -INFINITY;
        double sum_exp = 0.0;
        for (uint64_t step = 0; step < nA; step++) {
            if (step > 0) {
                uint64_t next_g = step ^ (step >> 1);
                uint64_t diff = cur ^ next_g;
                int bit = __builtin_ctzll(diff);
                double new_s = (next_g & diff) ? 1.0 : -1.0;
                sA[bit] = new_s;
                cur = next_g;
                if ((step & 255ULL) == 0) {
                    /* Periodic exact recompute to bound float64 drift */
                    eA = 0.0;
                    for (int32_t i = 0; i < K; i++) eA -= 0.5 * hA[i] * sA[i];
                    for (int32_t i = 0; i < K; i++) {
                        double q_acc = 0.0;
                        const double *Qrow = QAA + (size_t)i * K;
                        for (int32_t j = i + 1; j < K; j++) q_acc += Qrow[j] * sA[j];
                        eA -= 0.25 * sA[i] * q_acc;
                    }
                    for (int32_t u = 0; u < nB; u++) he_vec[u] = hB[u];
                    for (int32_t i = 0; i < K; i++) {
                        double half_s = 0.5 * sA[i];
                        const double *qbi = QBA_T + (size_t)i * nB;
                        for (int32_t u = 0; u < nB; u++) he_vec[u] += half_s * qbi[u];
                    }
                } else {
                    /* O(K) update to eA and O(nB) contiguous update to he_vec */
                    const double *Qrow = QAA + (size_t)bit * K;
                    double q_acc = 0.0;
                    for (int32_t j = 0; j < K; j++) q_acc += Qrow[j] * sA[j];
                    eA += new_s * (-hA[bit] - 0.5 * q_acc);
                    const double *qbb = QBA_T + (size_t)bit * nB;
                    if (new_s > 0.0) {
                        for (int32_t u = 0; u < nB; u++) he_vec[u] += qbb[u];
                    } else {
                        for (int32_t u = 0; u < nB; u++) he_vec[u] -= qbb[u];
                    }
                }
            }

            double zB0 = 0.0;
            for (int32_t u = 0; u < nB; u++) {
                double x = 0.5 * he_vec[u];
                double ax = fabs(x);
                if (ax >= 20.0) {
                    zB0 += ax;
                    m_vec[u] = (x >= 0.0) ? -1.0 : 1.0;
                    v_vec[u] = 0.0;
                } else {
                    double e2 = exp(-2.0 * ax);
                    zB0 += ax + log1p(e2);
                    double inv_1pe = 1.0 / (1.0 + e2);
                    double th = (1.0 - e2) * inv_1pe;
                    m_vec[u] = (x >= 0.0) ? -th : th;
                    v_vec[u] = 4.0 * e2 * inv_1pe * inv_1pe;
                }
            }

            double k1 = 0.0, k2_lin = 0.0, k2_quad = 0.0;
            for (int32_t u = 0; u < nB; u++) {
                const double *Crow = CBB + (size_t)u * nB;
                double gu = 0.0;
                for (int32_t v = 0; v < nB; v++) gu += Crow[v] * m_vec[v];
                k1 += 0.5 * m_vec[u] * gu;
                k2_lin += gu * gu * v_vec[u];
            }
            for (int32_t u = 0; u < nB; u++) {
                double vu = v_vec[u];
                if (vu == 0.0) continue;
                const double *C2row = CBB2 + (size_t)u * nB;
                double acc = 0.0;
                for (int32_t v = u + 1; v < nB; v++) acc += C2row[v] * v_vec[v];
                k2_quad += vu * acc;
            }
            double k2 = 0.5 * (k2_lin + k2_quad);

            double val = eA + zB0 + k1 + k2;
            if (val > max_val) {
                if (sum_exp > 0.0) sum_exp = sum_exp * exp(max_val - val) + 1.0;
                else sum_exp = 1.0;
                max_val = val;
            } else if (val >= max_val - 45.0) {
                sum_exp += exp(val - max_val);
            }
        }
        *out_logsum = base + max_val + log(sum_exp);
        *out_kg = k_g_img;
        rc = 0;
    }

cleanup:
    if (nc > 256) {
        free(idx);
        free(cls_of);
    }
    if (ht_heap) {
        free(ht_key);
        free(ht_val);
    }
    if (e_heap) {
        free(e_frm); free(e_to); free(e_par);
        free(e_fix); free(e_mean); free(e_var);
    }
    if (pr_heap) {
        free(deg); free(inc_ptr); free(inc_edge);
        free(queue); free(pos_map);
        free(alive_v); free(alive_e);
        free(surv_e); free(edge_gpos); free(raw_g);
    }
    if (la_heap) {
        free(A_mat); free(B_mat); free(G0); free(M_gram);
    }
    free(approx_buf);
    free(approx_ibuf);
    return rc;
}
