/*
 * Exact C kernel for pedImpute slot partitions, quotient pedigrees, bitmask relationship typing,
 * and component-factored incremental RGS canonicalization.
 *
 * Compiled on first use via falconer/build.py (plain C11, no OpenMP; FSG_NO_KERNEL=1 falls back
 * to pure Python).  Every function here is 100% exact (zero approximations).
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---- union-find helpers -------------------------------------------------------------------- */

static inline int32_t uf_find(int32_t *par, int32_t x) {
    while (par[x] != x) {
        par[x] = par[par[x]];
        x = par[x];
    }
    return x;
}

static inline uint32_t to_be32(uint32_t v) {
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    return __builtin_bswap32(v);
#else
    return v;
#endif
}

/* ---- quotient build, Kahn O(C) cycle check, and O(C) age propagation ----------------------- */

/*
 * Build quotient pedigree from a union-find state (parent, csex, row, pin) of length N = n * S,
 * check acyclicity via Kahn's O(C) topological sort, compute `level`, and (if has_ages) run
 * two-pass O(C) age-interval propagation.
 *
 * Returns: 0 OK, 3 cycle conflict, 4 age conflict, -2 OOM.
 */
int ped_build_quotient_and_check(
    int32_t n, int32_t S,
    int32_t *parent, const int8_t *csex, const int32_t *row, const uint8_t *pin,
    const double *birth_year, int32_t has_ages, double min_gap,
    int32_t *out_cls, int32_t *out_mother, int32_t *out_father,
    int8_t *out_qsex, int32_t *out_qrow, uint8_t *out_qpin,
    int32_t *out_level, int32_t *out_node_of_row,
    int32_t *out_nc
) {
    int32_t N = n * S;
    int32_t stack_r2c[512], stack_rof[512];
    int32_t *r2c = (N <= 512) ? stack_r2c : (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int32_t *rof = (N <= 512) ? stack_rof : (int32_t *)malloc((size_t)N * sizeof(int32_t));
    if (!r2c || !rof) {
        if (N > 512) { free(r2c); free(rof); }
        return -2;
    }
    for (int32_t s = 0; s < N; s++) r2c[s] = -1;

    int32_t nc = 0;
    for (int32_t s = 0; s < N; s++) {
        int32_t r = uf_find(parent, s);
        int32_t c = r2c[r];
        if (c < 0) {
            c = nc++;
            r2c[r] = c;
            rof[c] = r;
        }
        out_cls[s] = c;
    }

    for (int32_t c = 0; c < nc; c++) {
        int32_t r = rof[c];
        out_mother[c] = -1;
        out_father[c] = -1;
        out_qsex[c] = csex[r];
        out_qrow[c] = row[r];
        out_qpin[c] = pin[r];
    }

    int32_t n_inner_k = (S - 1) >> 1;
    for (int32_t i = 0; i < n; i++) {
        int32_t base = i * S;
        out_node_of_row[i] = out_cls[base];
        for (int32_t k = 0; k < n_inner_k; k++) {
            int32_t c = out_cls[base + k];
            out_mother[c] = out_cls[base + 2 * k + 1];
            out_father[c] = out_cls[base + 2 * k + 2];
        }
    }

    if (N > 512) { free(r2c); free(rof); }
    *out_nc = nc;
    if (nc <= 0) return 0;

    /* Kahn's O(C) topological sort (parents before children) + exact longest-path level. */
    int32_t stack_buf[512 * 6 + 1];
    int32_t *heap_buf = NULL;
    int32_t *in_deg, *head, *edges, *topo, *cur;
    if (nc <= 512) {
        in_deg = stack_buf;
        head   = in_deg + nc;
        edges  = head + nc + 1;
        topo   = edges + 2 * nc;
        cur    = topo + nc;
    } else {
        heap_buf = (int32_t *)malloc((size_t)(6 * nc + 1) * sizeof(int32_t));
        if (!heap_buf) return -2;
        in_deg = heap_buf;
        head   = in_deg + nc;
        edges  = head + nc + 1;
        topo   = edges + 2 * nc;
        cur    = topo + nc;
    }

    memset(head, 0, (size_t)(nc + 1) * sizeof(int32_t));
    for (int32_t c = 0; c < nc; c++) {
        int32_t m = out_mother[c], f = out_father[c];
        int32_t deg = 0;
        if (m >= 0) { head[m + 1]++; deg++; }
        if (f >= 0) { head[f + 1]++; deg++; }
        in_deg[c] = deg;
        out_level[c] = 0;
    }
    for (int32_t c = 0; c < nc; c++) head[c + 1] += head[c];
    memcpy(cur, head, (size_t)nc * sizeof(int32_t));
    for (int32_t c = 0; c < nc; c++) {
        int32_t m = out_mother[c], f = out_father[c];
        if (m >= 0) edges[cur[m]++] = c;
        if (f >= 0) edges[cur[f]++] = c;
    }

    int32_t qh = 0, qt = 0;
    for (int32_t c = 0; c < nc; c++) {
        if (in_deg[c] == 0) topo[qt++] = c;
    }
    while (qh < qt) {
        int32_t u = topo[qh++];
        int32_t nl = out_level[u] + 1;
        int32_t e0 = head[u], e1 = head[u + 1];
        for (int32_t e = e0; e < e1; e++) {
            int32_t v = edges[e];
            if (nl > out_level[v]) out_level[v] = nl;
            if (--in_deg[v] == 0) topo[qt++] = v;
        }
    }
    if (qt < nc) {
        free(heap_buf);
        return 3; /* cycle */
    }

    /* Two-pass O(C) age-interval propagation along topological order. */
    if (has_ages && birth_year != NULL) {
        double stack_lo[512], stack_hi[512];
        double *lo = (nc <= 512) ? stack_lo : (double *)malloc((size_t)nc * sizeof(double));
        double *hi = (nc <= 512) ? stack_hi : (double *)malloc((size_t)nc * sizeof(double));
        if (!lo || !hi) {
            if (nc > 512) { free(lo); free(hi); }
            free(heap_buf);
            return -2;
        }
        int any_known = 0;
        for (int32_t c = 0; c < nc; c++) {
            int32_t r = out_qrow[c];
            if (r >= 0 && !isnan(birth_year[r])) {
                double by = birth_year[r];
                lo[c] = by;
                hi[c] = by;
                any_known = 1;
            } else {
                lo[c] = -INFINITY;
                hi[c] = INFINITY;
            }
        }
        int age_bad = 0;
        if (any_known) {
            for (int32_t idx = 0; idx < nc; idx++) {
                int32_t c = topo[idx];
                int32_t m = out_mother[c], f = out_father[c];
                if (m >= 0) {
                    double v = lo[m] + min_gap;
                    if (v > lo[c]) lo[c] = v;
                }
                if (f >= 0) {
                    double v = lo[f] + min_gap;
                    if (v > lo[c]) lo[c] = v;
                }
            }
            for (int32_t idx = nc - 1; idx >= 0; idx--) {
                int32_t c = topo[idx];
                int32_t m = out_mother[c], f = out_father[c];
                if (m >= 0) {
                    double v = hi[c] - min_gap;
                    if (v < hi[m]) hi[m] = v;
                }
                if (f >= 0) {
                    double v = hi[c] - min_gap;
                    if (v < hi[f]) hi[f] = v;
                }
            }
            for (int32_t c = 0; c < nc; c++) {
                if (lo[c] > hi[c] + 1e-9) {
                    age_bad = 1;
                    break;
                }
            }
        }
        if (nc > 512) { free(lo); free(hi); }
        if (age_bad) {
            free(heap_buf);
            return 4; /* age */
        }
    }

    free(heap_buf);
    return 0;
}

/*
 * Copy union-find state, apply m_pairs identifications with congruence closure,
 * build quotient, check acyclicity and ages.
 *
 * Returns:
 *   0  OK (*out_nc = nc)
 *  -1  IndexError (slot out of range)
 *   1  PartitionConflict('sampled'): out_info[0]=row_a, out_info[1]=row_b
 *   2  PartitionConflict('sex'):     out_info[0]=slot_a, out_info[1]=slot_b
 *   3  PartitionConflict('cycle')
 *   4  PartitionConflict('age')
 *  -2  OOM
 */
int ped_identify_and_quotient(
    int32_t n, int32_t S,
    const int32_t *in_parent, const int32_t *in_size, const int8_t *in_csex,
    const int32_t *in_row, const int32_t *in_up, const uint8_t *in_pin,
    const double *birth_year, int32_t has_ages, double min_gap,
    const int32_t *pairs, int32_t m_pairs,
    int32_t *out_parent, int32_t *out_size, int8_t *out_csex,
    int32_t *out_row, int32_t *out_up, uint8_t *out_pin,
    int32_t *out_cls, int32_t *out_mother, int32_t *out_father,
    int8_t *out_qsex, int32_t *out_qrow, uint8_t *out_qpin,
    int32_t *out_level, int32_t *out_node_of_row,
    int32_t *out_nc, int32_t *out_info
) {
    int32_t N = n * S;
    for (int32_t k = 0; k < m_pairs; k++) {
        int32_t s = pairs[2 * k];
        int32_t t = pairs[2 * k + 1];
        if (s < 0 || s >= N || t < 0 || t >= N) return -1;
    }

    if (out_parent != in_parent) memcpy(out_parent, in_parent, (size_t)N * sizeof(int32_t));
    if (out_size != in_size)     memcpy(out_size,   in_size,   (size_t)N * sizeof(int32_t));
    if (out_csex != in_csex)     memcpy(out_csex,   in_csex,   (size_t)N * sizeof(int8_t));
    if (out_row != in_row)       memcpy(out_row,    in_row,    (size_t)N * sizeof(int32_t));
    if (out_up != in_up)         memcpy(out_up,     in_up,     (size_t)N * sizeof(int32_t));
    if (out_pin != in_pin)       memcpy(out_pin,    in_pin,    (size_t)N * sizeof(uint8_t));

    if (m_pairs > 0) {
        int32_t cap = (m_pairs > 256) ? (m_pairs * 2) : 512;
        int32_t stack_q[1024];
        int32_t *q = (cap <= 512) ? stack_q : (int32_t *)malloc((size_t)(2 * cap) * sizeof(int32_t));
        int on_heap = (cap > 512);
        if (!q) return -2;

        /* Reverse into LIFO stack to match Python's queue.reverse(); pop(). */
        int32_t top = 0;
        for (int32_t k = m_pairs - 1; k >= 0; k--) {
            q[2 * top]     = pairs[2 * k];
            q[2 * top + 1] = pairs[2 * k + 1];
            top++;
        }

        while (top > 0) {
            top--;
            int32_t a = q[2 * top];
            int32_t b = q[2 * top + 1];
            int32_t ra = uf_find(out_parent, a);
            int32_t rb = uf_find(out_parent, b);
            if (ra == rb) continue;

            if (out_row[ra] >= 0 && out_row[rb] >= 0) {
                if (out_info) { out_info[0] = out_row[ra]; out_info[1] = out_row[rb]; }
                if (on_heap) free(q);
                return 1; /* sampled */
            }
            int8_t sa = out_csex[ra], sb = out_csex[rb];
            if (sa >= 0 && sb >= 0 && sa != sb) {
                if (out_info) { out_info[0] = a; out_info[1] = b; }
                if (on_heap) free(q);
                return 2; /* sex */
            }
            if (out_size[ra] < out_size[rb]) {
                int32_t tmp = ra; ra = rb; rb = tmp;
            }
            out_parent[rb] = ra;
            out_size[ra] += out_size[rb];
            out_csex[ra] = (sa >= 0) ? sa : sb;
            if (out_row[rb] > out_row[ra]) out_row[ra] = out_row[rb];
            out_pin[ra] |= out_pin[rb];

            int32_t ua = out_up[ra], ub = out_up[rb];
            if (ua >= 0 && ub >= 0) {
                if (top + 2 > cap) {
                    int32_t ncap = cap * 2;
                    int32_t *nq = (int32_t *)malloc((size_t)(2 * ncap) * sizeof(int32_t));
                    if (!nq) { if (on_heap) free(q); return -2; }
                    memcpy(nq, q, (size_t)(2 * top) * sizeof(int32_t));
                    if (on_heap) free(q);
                    q = nq;
                    cap = ncap;
                    on_heap = 1;
                }
                int32_t ka = ua % S, ba = ua - ka;
                int32_t kb = ub % S, bb = ub - kb;
                q[2 * top]     = ba + 2 * ka + 1;
                q[2 * top + 1] = bb + 2 * kb + 1;
                top++;
                q[2 * top]     = ba + 2 * ka + 2;
                q[2 * top + 1] = bb + 2 * kb + 2;
                top++;
            } else if (ua < 0) {
                out_up[ra] = ub;
            }
        }
        if (on_heap) free(q);
    }

    return ped_build_quotient_and_check(
        n, S, out_parent, out_csex, out_row, out_pin,
        birth_year, has_ages, min_gap,
        out_cls, out_mother, out_father,
        out_qsex, out_qrow, out_qpin,
        out_level, out_node_of_row, out_nc
    );
}

/* ---- bitmask Typer (topo-indexed anc/desc bitmasks, W = (C + 63) / 64) --------------------- */

/*
 * Initialize topo-indexed bitmask tables for a DAG quotient (mother[C], father[C]).
 *   topo[t]      = class index at topological rank t (parents before children)
 *   topo_pos[c]  = topological rank t of class c
 *   anc[t * W]   = bitmask of ancestors (in topo indices) of topo[t], including t itself
 *   desc[t * W]  = bitmask of descendants (in topo indices) of topo[t], including t itself
 *
 * Returns 0 on success, -1 on cycle, -2 on OOM.
 */
int ped_typer_init(
    int32_t C, int32_t W,
    const int32_t *mother, const int32_t *father,
    int32_t *topo, int32_t *topo_pos,
    uint64_t *anc, uint64_t *desc
) {
    if (C <= 0) return 0;
    int32_t stack_buf[512 * 5 + 1];
    int32_t *heap_buf = NULL;
    int32_t *in_deg, *head, *edges, *cur;
    if (C <= 512) {
        in_deg = stack_buf;
        head   = in_deg + C;
        edges  = head + C + 1;
        cur    = edges + 2 * C;
    } else {
        heap_buf = (int32_t *)malloc((size_t)(5 * C + 1) * sizeof(int32_t));
        if (!heap_buf) return -2;
        in_deg = heap_buf;
        head   = in_deg + C;
        edges  = head + C + 1;
        cur    = edges + 2 * C;
    }

    memset(head, 0, (size_t)(C + 1) * sizeof(int32_t));
    for (int32_t c = 0; c < C; c++) {
        int32_t m = mother[c], f = father[c];
        int32_t deg = 0;
        if (m >= 0) { head[m + 1]++; deg++; }
        if (f >= 0) { head[f + 1]++; deg++; }
        in_deg[c] = deg;
    }
    for (int32_t c = 0; c < C; c++) head[c + 1] += head[c];
    memcpy(cur, head, (size_t)C * sizeof(int32_t));
    for (int32_t c = 0; c < C; c++) {
        int32_t m = mother[c], f = father[c];
        if (m >= 0) edges[cur[m]++] = c;
        if (f >= 0) edges[cur[f]++] = c;
    }

    int32_t qh = 0, qt = 0;
    for (int32_t c = 0; c < C; c++) {
        if (in_deg[c] == 0) topo[qt++] = c;
    }
    while (qh < qt) {
        int32_t u = topo[qh++];
        int32_t e0 = head[u], e1 = head[u + 1];
        for (int32_t e = e0; e < e1; e++) {
            int32_t v = edges[e];
            if (--in_deg[v] == 0) topo[qt++] = v;
        }
    }
    free(heap_buf);
    if (qt < C) return -1;

    for (int32_t t = 0; t < C; t++) topo_pos[topo[t]] = t;

    memset(anc,  0, (size_t)C * (size_t)W * sizeof(uint64_t));
    memset(desc, 0, (size_t)C * (size_t)W * sizeof(uint64_t));

    if (W == 1) {
        for (int32_t t = 0; t < C; t++) {
            int32_t c = topo[t];
            uint64_t a = (uint64_t)1 << t;
            int32_t m = mother[c], f = father[c];
            if (m >= 0) a |= anc[topo_pos[m]];
            if (f >= 0) a |= anc[topo_pos[f]];
            anc[t] = a;
            desc[t] = (uint64_t)1 << t;
        }
        for (int32_t t = C - 1; t >= 0; t--) {
            int32_t c = topo[t];
            uint64_t d = desc[t];
            int32_t m = mother[c], f = father[c];
            if (m >= 0) desc[topo_pos[m]] |= d;
            if (f >= 0) desc[topo_pos[f]] |= d;
        }
    } else {
        for (int32_t t = 0; t < C; t++) {
            int32_t c = topo[t];
            uint64_t *a = anc + (size_t)t * W;
            a[t >> 6] |= (uint64_t)1 << (t & 63);
            int32_t m = mother[c], f = father[c];
            if (m >= 0) {
                const uint64_t *am = anc + (size_t)topo_pos[m] * W;
                for (int32_t w = 0; w < W; w++) a[w] |= am[w];
            }
            if (f >= 0) {
                const uint64_t *af = anc + (size_t)topo_pos[f] * W;
                for (int32_t w = 0; w < W; w++) a[w] |= af[w];
            }
            desc[(size_t)t * W + (t >> 6)] |= (uint64_t)1 << (t & 63);
        }
        for (int32_t t = C - 1; t >= 0; t--) {
            int32_t c = topo[t];
            const uint64_t *d = desc + (size_t)t * W;
            int32_t m = mother[c], f = father[c];
            if (m >= 0) {
                uint64_t *dm = desc + (size_t)topo_pos[m] * W;
                for (int32_t w = 0; w < W; w++) dm[w] |= d[w];
            }
            if (f >= 0) {
                uint64_t *df = desc + (size_t)topo_pos[f] * W;
                for (int32_t w = 0; w < W; w++) df[w] |= d[w];
            }
        }
    }
    return 0;
}

/*
 * Walk upward from topo-node tx (within anc[tx]) stopping at mrca_mask.
 * Checks:
 *   1. No node in (common_mask \ mrca_mask) is reached without passing through an MRCA.
 *   2. Every mrca_t[k] is reached by exactly 1 route from tx.
 * Records d_out[k], child_out[k] (topo index of child right before mrca_t[k]), end_step_out[k].
 * If want_prev != 0, fills prev_t[0..C-1] and prev_step[0..C-1] along the unique routes.
 * Returns 1 if valid, 0 if CX.
 */
static int check_side_routes(
    int32_t C, int32_t W,
    const int32_t *mother, const int32_t *father,
    const int32_t *topo, const int32_t *topo_pos,
    const uint64_t *anc,
    const uint64_t *common_mask, const uint64_t *mrca_mask,
    const int32_t *mrca_t, int32_t nm,
    int32_t tx,
    int32_t *d_out, int32_t *child_out, uint8_t *end_step_out,
    int32_t *prev_t_out, uint8_t *prev_step_out, int want_prev
) {
    uint8_t stack_cnt[512], stack_pstep[512];
    int32_t stack_dist[512], stack_pt[512];
    uint8_t *cnt = (C <= 512) ? stack_cnt : (uint8_t *)malloc((size_t)C);
    int32_t *dist = (C <= 512) ? stack_dist : (int32_t *)malloc((size_t)C * sizeof(int32_t));
    int32_t *pt = want_prev ? prev_t_out :
                  ((C <= 512) ? stack_pt : (int32_t *)malloc((size_t)C * sizeof(int32_t)));
    uint8_t *ps = want_prev ? prev_step_out :
                  ((C <= 512) ? stack_pstep : (uint8_t *)malloc((size_t)C));
    if (!cnt || !dist || !pt || !ps) {
        if (C > 512) {
            free(cnt); free(dist);
            if (!want_prev) { free(pt); free(ps); }
        }
        return 0;
    }

    const uint64_t *ax = anc + (size_t)tx * W;
    /* Zero only set bits of anc[tx]. */
    for (int32_t w = 0; w < W; w++) {
        uint64_t word = ax[w];
        int32_t base = w << 6;
        while (word) {
            int b = __builtin_ctzll(word);
            cnt[base + b] = 0;
            word &= word - 1;
        }
    }

    cnt[tx] = 1;
    dist[tx] = 0;
    pt[tx] = -1;
    ps[tx] = 0;

    int ok = 1;
    for (int32_t w = W - 1; w >= 0 && ok; w--) {
        uint64_t word = ax[w];
        int32_t base = w << 6;
        while (word) {
            int b = 63 - __builtin_clzll(word);
            word ^= (uint64_t)1 << b;
            int32_t t = base + b;
            uint8_t cv = cnt[t];
            if (cv == 0) continue;
            uint64_t bit = (uint64_t)1 << b;
            if (mrca_mask[w] & bit) continue;      /* stop at MRCA */
            if (common_mask[w] & bit) { ok = 0; break; } /* common \ mrca reached! */
            int32_t u = topo[t];
            int32_t m = mother[u], f = father[u];
            if (m >= 0) {
                int32_t tm = topo_pos[m];
                uint8_t nv = cnt[tm] + cv;
                if (nv > 2) nv = 2;
                cnt[tm] = nv;
                if (nv == 1) { dist[tm] = dist[t] + 1; pt[tm] = t; ps[tm] = 0; }
            }
            if (f >= 0) {
                int32_t tf = topo_pos[f];
                uint8_t nv = cnt[tf] + cv;
                if (nv > 2) nv = 2;
                cnt[tf] = nv;
                if (nv == 1) { dist[tf] = dist[t] + 1; pt[tf] = t; ps[tf] = 1; }
            }
        }
    }

    if (ok) {
        for (int32_t k = 0; k < nm; k++) {
            int32_t tc = mrca_t[k];
            if (cnt[tc] != 1) { ok = 0; break; }
            d_out[k] = dist[tc];
            child_out[k] = pt[tc];
            end_step_out[k] = ps[tc];
        }
    }

    if (C > 512) {
        free(cnt); free(dist);
        if (!want_prev) { free(pt); free(ps); }
    }
    return ok;
}

/*
 * Exact relationship of quotient nodes (i, j) from i's view (max_depth = None).
 * Returns:
 *   0  UN
 *  -1  CX
 *   1  explicit (*out_u, *out_v, *out_a); if out_orient != NULL, writes ASCII 'm'/'f'
 *      (up to orient_cap bytes) and sets *out_orient_len.
 */
int ped_typer_rel(
    int32_t C, int32_t W,
    const int32_t *mother, const int32_t *father,
    const int32_t *topo, const int32_t *topo_pos,
    const uint64_t *anc, const uint64_t *desc,
    int32_t i, int32_t j,
    int32_t *out_u, int32_t *out_v, int32_t *out_a,
    char *out_orient, int32_t orient_cap, int32_t *out_orient_len
) {
    if (out_orient_len) *out_orient_len = 0;
    if (i == j) {
        *out_u = 0; *out_v = 0; *out_a = 1;
        return 1;
    }

    (void)C;
    int32_t ti = topo_pos[i], tj = topo_pos[j];
    const uint64_t *ai = anc + (size_t)ti * W;
    const uint64_t *aj = anc + (size_t)tj * W;

    /* Fast path for W == 1 (C <= 64). */
    uint64_t stack_comm[16], stack_mrca[16];
    uint64_t *comm = (W <= 16) ? stack_comm : (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
    uint64_t *mrca_m = (W <= 16) ? stack_mrca : (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
    if (!comm || !mrca_m) {
        if (W > 16) { free(comm); free(mrca_m); }
        return -1;
    }

    int32_t mrca_t[5];
    int32_t nm = 0;

    if (W == 1) {
        uint64_t cm = ai[0] & aj[0];
        if (!cm) return 0; /* UN */
        comm[0] = cm;
        uint64_t mm = 0;
        uint64_t tmp = cm;
        while (tmp) {
            int b = __builtin_ctzll(tmp);
            tmp &= tmp - 1;
            uint64_t bit = (uint64_t)1 << b;
            if (((desc[b] ^ bit) & cm) == 0) {
                if (nm < 5) mrca_t[nm] = b;
                nm++;
                mm |= bit;
            }
        }
        mrca_m[0] = mm;
    } else {
        uint64_t any = 0;
        for (int32_t w = 0; w < W; w++) {
            comm[w] = ai[w] & aj[w];
            mrca_m[w] = 0;
            any |= comm[w];
        }
        if (!any) {
            if (W > 16) { free(comm); free(mrca_m); }
            return 0; /* UN */
        }
        for (int32_t w = 0; w < W; w++) {
            uint64_t tmp = comm[w];
            int32_t base = w << 6;
            while (tmp) {
                int b = __builtin_ctzll(tmp);
                tmp &= tmp - 1;
                int32_t t = base + b;
                const uint64_t *dt = desc + (size_t)t * W;
                int is_m = 1;
                for (int32_t w2 = 0; w2 < W; w2++) {
                    uint64_t dval = dt[w2];
                    if (w2 == w) dval ^= (uint64_t)1 << b;
                    if (dval & comm[w2]) { is_m = 0; break; }
                }
                if (is_m) {
                    if (nm < 5) mrca_t[nm] = t;
                    nm++;
                    mrca_m[w] |= (uint64_t)1 << b;
                }
            }
        }
    }

    if (nm != 1 && nm != 2 && nm != 4) {
        if (W > 16) { free(comm); free(mrca_m); }
        return -1; /* CX */
    }

    /* Check Wright paths for nm >= 2: anc[mrca_p] & anc[mrca_q] must be 0 for all p < q. */
    if (nm >= 2) {
        for (int32_t p = 0; p < nm; p++) {
            const uint64_t *ap = anc + (size_t)mrca_t[p] * W;
            for (int32_t q = p + 1; q < nm; q++) {
                const uint64_t *aq = anc + (size_t)mrca_t[q] * W;
                for (int32_t w = 0; w < W; w++) {
                    if (ap[w] & aq[w]) {
                        if (W > 16) { free(comm); free(mrca_m); }
                        return -1; /* CX */
                    }
                }
            }
        }
    }

    int32_t di[4], dj[4], ci[4], cj[4];
    uint8_t si[4], sj[4];
    int want_orient = (out_orient != NULL && orient_cap > 0);
    int32_t stack_pt[512];
    uint8_t stack_ps[512];
    int32_t *pt_i = (want_orient && C > 512) ? (int32_t *)malloc((size_t)C * sizeof(int32_t)) : stack_pt;
    uint8_t *ps_i = (want_orient && C > 512) ? (uint8_t *)malloc((size_t)C) : stack_ps;

    int ok_i = check_side_routes(C, W, mother, father, topo, topo_pos, anc,
                                 comm, mrca_m, mrca_t, nm, ti,
                                 di, ci, si, pt_i, ps_i, want_orient);
    int ok_j = ok_i ? check_side_routes(C, W, mother, father, topo, topo_pos, anc,
                                        comm, mrca_m, mrca_t, nm, tj,
                                        dj, cj, sj, NULL, NULL, 0) : 0;

    if (W > 16) { free(comm); free(mrca_m); }

    int res = -1;
    int32_t orient_target = -1;

    if (ok_i && ok_j) {
        if (nm == 1) {
            *out_u = di[0];
            *out_v = dj[0];
            *out_a = 1;
            orient_target = mrca_t[0];
            res = 1;
        } else if (nm == 2) {
            if (di[0] >= 1 && dj[0] >= 1 && di[1] >= 1 && dj[1] >= 1 &&
                si[0] == sj[0] && si[1] == sj[1] && si[0] != si[1] &&
                ci[0] == ci[1] && cj[0] == cj[1]) {
                *out_u = di[0];
                *out_v = dj[0];
                *out_a = 2;
                orient_target = ci[0];
                res = 1;
            }
        } else { /* nm == 4: double first cousins */
            int valid4 = 1;
            for (int32_t k = 0; k < 4; k++) {
                if (di[k] != 2 || dj[k] != 2 || si[k] != sj[k]) { valid4 = 0; break; }
            }
            if (valid4) {
                int mate = -1;
                for (int32_t k = 1; k < 4; k++) {
                    if (ci[k] == ci[0] && cj[k] == cj[0] && si[k] != si[0]) {
                        mate = k;
                        break;
                    }
                }
                if (mate > 0) {
                    int p = -1, q = -1;
                    for (int32_t k = 1; k < 4; k++) {
                        if (k != mate) {
                            if (p < 0) p = k; else q = k;
                        }
                    }
                    if (ci[p] == ci[q] && cj[p] == cj[q] && si[p] != si[q] &&
                        (ci[p] != ci[0] || cj[p] != cj[0])) {
                        *out_u = 2;
                        *out_v = 2;
                        *out_a = 4;
                        res = 1;
                    }
                }
            }
        }
    }

    if (res == 1 && want_orient && orient_target >= 0 && orient_target != ti) {
        int32_t len = 0;
        int32_t cur = orient_target;
        while (cur != ti && cur >= 0 && len < orient_cap) {
            out_orient[len++] = ps_i[cur] ? 'f' : 'm';
            cur = pt_i[cur];
        }
        /* Reverse in place (path reads from i outward). */
        for (int32_t a = 0, b = len - 1; a < b; a++, b--) {
            char ch = out_orient[a];
            out_orient[a] = out_orient[b];
            out_orient[b] = ch;
        }
        if (out_orient_len) *out_orient_len = len;
    }

    if (want_orient && C > 512) { free(pt_i); free(ps_i); }
    return res;
}

/*
 * Batch relationship for all pairs (nodes[a], nodes[b]), 0 <= a < b < np.
 * Writes flat arrays of length np*(np-1)/2:
 *   out_kind[idx]: 0=UN, -1=CX, 1=explicit
 *   out_u[idx], out_v[idx], out_a[idx] when out_kind == 1.
 */
void ped_typer_all_pairs(
    int32_t C, int32_t W,
    const int32_t *mother, const int32_t *father,
    const int32_t *topo, const int32_t *topo_pos,
    const uint64_t *anc, const uint64_t *desc,
    const int32_t *nodes, int32_t np,
    int8_t *out_kind, int32_t *out_u, int32_t *out_v, int32_t *out_a
) {
    int32_t idx = 0;
    for (int32_t a = 0; a < np; a++) {
        int32_t na = nodes[a];
        for (int32_t b = a + 1; b < np; b++) {
            int32_t u = 0, v = 0, aa = 0;
            int rc = ped_typer_rel(C, W, mother, father, topo, topo_pos, anc, desc,
                                   na, nodes[b], &u, &v, &aa, NULL, 0, NULL);
            out_kind[idx] = (int8_t)rc;
            out_u[idx] = u;
            out_v[idx] = v;
            out_a[idx] = aa;
            idx++;
        }
    }
}

/*
 * Exact `lines(i, j)`: MRCA class indices (in out_mrca[0..*out_nm-1]) and first step
 * from i and j (0='m', 1='f', -1=None).
 */
int ped_typer_lines(
    int32_t C, int32_t W,
    const int32_t *mother, const int32_t *father,
    const int32_t *topo, const int32_t *topo_pos,
    const uint64_t *anc, const uint64_t *desc,
    int32_t i, int32_t j,
    int32_t *out_mrca, int32_t *out_nm,
    int8_t *out_fa, int8_t *out_fb
) {
    (void)C;
    int32_t ti = topo_pos[i], tj = topo_pos[j];
    const uint64_t *ai = anc + (size_t)ti * W;
    const uint64_t *aj = anc + (size_t)tj * W;

    uint64_t stack_comm[16], stack_mrca[16];
    uint64_t *comm = (W <= 16) ? stack_comm : (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
    uint64_t *mrca_m = (W <= 16) ? stack_mrca : (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
    if (!comm || !mrca_m) {
        if (W > 16) { free(comm); free(mrca_m); }
        return -2;
    }

    int32_t nm = 0;
    if (W == 1) {
        uint64_t cm = ai[0] & aj[0];
        uint64_t mm = 0;
        uint64_t tmp = cm;
        while (tmp) {
            int b = __builtin_ctzll(tmp);
            tmp &= tmp - 1;
            uint64_t bit = (uint64_t)1 << b;
            if (((desc[b] ^ bit) & cm) == 0) {
                out_mrca[nm++] = topo[b];
                mm |= bit;
            }
        }
        mrca_m[0] = mm;
    } else {
        for (int32_t w = 0; w < W; w++) {
            comm[w] = ai[w] & aj[w];
            mrca_m[w] = 0;
        }
        for (int32_t w = 0; w < W; w++) {
            uint64_t tmp = comm[w];
            int32_t base = w << 6;
            while (tmp) {
                int b = __builtin_ctzll(tmp);
                tmp &= tmp - 1;
                int32_t t = base + b;
                const uint64_t *dt = desc + (size_t)t * W;
                int is_m = 1;
                for (int32_t w2 = 0; w2 < W; w2++) {
                    uint64_t dval = dt[w2];
                    if (w2 == w) dval ^= (uint64_t)1 << b;
                    if (dval & comm[w2]) { is_m = 0; break; }
                }
                if (is_m) {
                    out_mrca[nm++] = topo[t];
                    mrca_m[w] |= (uint64_t)1 << b;
                }
            }
        }
    }
    *out_nm = nm;

    int32_t qs[2] = {i, j};
    int8_t *outs[2] = {out_fa, out_fb};
    for (int s = 0; s < 2; s++) {
        int32_t x = qs[s];
        int32_t tx = topo_pos[x];
        if (nm == 0 || (mrca_m[tx >> 6] & ((uint64_t)1 << (tx & 63)))) {
            *outs[s] = -1;
            continue;
        }
        int32_t mx = mother[x], fx = father[x];
        int tm = 0, tf = 0;
        if (mx >= 0) {
            const uint64_t *am = anc + (size_t)topo_pos[mx] * W;
            for (int32_t w = 0; w < W; w++) if (am[w] & mrca_m[w]) { tm = 1; break; }
        }
        if (fx >= 0) {
            const uint64_t *af = anc + (size_t)topo_pos[fx] * W;
            for (int32_t w = 0; w < W; w++) if (af[w] & mrca_m[w]) { tf = 1; break; }
        }
        *outs[s] = (tm && !tf) ? 0 : ((!tm && tf) ? 1 : -1);
    }

    if (W > 16) { free(comm); free(mrca_m); }
    return 0;
}

/* ---- mirror groups & exact component-factored RGS canonicalization ------------------------- */

/*
 * Check if flipping classes where child_grp[c] == g changes the RGS key relative to `cls`
 * (which is already in RGS order).  O(N), exits on first differing slot.
 */
static int flip_changes_rgs(
    int32_t n, int32_t S, int32_t nc,
    const int32_t *cls, const int32_t *mother, const int32_t *father,
    const int32_t *node_of_row, const int32_t *raw_child_grp, int32_t g,
    int32_t *rgs_map, int32_t *cur_slot
) {
    for (int32_t c = 0; c < nc; c++) rgs_map[c] = -1;
    int32_t next_id = 0;
    int32_t pos = 0;
    for (int32_t i = 0; i < n; i++) {
        int32_t c0 = node_of_row[i];
        cur_slot[0] = c0;
        int32_t r0 = rgs_map[c0];
        if (r0 < 0) { r0 = next_id++; rgs_map[c0] = r0; }
        if (r0 != cls[pos]) return 1;
        pos++;
        for (int32_t k = 1; k < S; k++) {
            int32_t u = cur_slot[(k - 1) >> 1];
            int32_t side = (k - 1) & 1;
            int32_t fl = (raw_child_grp[u] == g) ? 1 : 0;
            int32_t c = ((side ^ fl) == 0) ? mother[u] : father[u];
            cur_slot[k] = c;
            int32_t r = rgs_map[c];
            if (r < 0) { r = next_id++; rgs_map[c] = r; }
            if (r != cls[pos]) return 1;
            pos++;
        }
    }
    return 0;
}

/*
 * Compute unoriented mirror groups whose swap changes the partition, in sorted group-root order.
 * Outputs:
 *   out_child_grp[nc]:  -1 or 0..ng-1 (mirror group swapping c's parents)
 *   out_parent_grp[nc]: -1 or 0..ng-1 (mirror group owning parent class c)
 *   *out_ng = ng.
 * Returns 0 OK, -2 OOM.
 */
int ped_mirror_groups(
    int32_t n, int32_t S, int32_t nc,
    const int32_t *cls, const int32_t *mother, const int32_t *father,
    const int32_t *row, const uint8_t *pinned, const int8_t *person_sex,
    const int32_t *node_of_row,
    int32_t *out_child_grp, int32_t *out_parent_grp, int32_t *out_ng
) {
    for (int32_t c = 0; c < nc; c++) {
        out_child_grp[c] = -1;
        out_parent_grp[c] = -1;
    }
    *out_ng = 0;
    if (nc == 0) return 0;

    int32_t *buf = (int32_t *)malloc((size_t)(4 * nc + S) * sizeof(int32_t));
    uint8_t *oriented = (uint8_t *)calloc((size_t)nc, 1);
    uint8_t *has_couple = (uint8_t *)calloc((size_t)nc, 1);
    if (!buf || !oriented || !has_couple) {
        free(buf); free(oriented); free(has_couple);
        return -2;
    }
    int32_t *uf = buf;
    int32_t *raw_cg = uf + nc;
    int32_t *rgs_map = raw_cg + nc;
    int32_t *remap = rgs_map + nc;
    int32_t *cur_slot = remap + nc;

    for (int32_t c = 0; c < nc; c++) { uf[c] = c; raw_cg[c] = -1; remap[c] = -1; }

    for (int32_t c = 0; c < nc; c++) {
        int32_t m = mother[c];
        if (m < 0) continue;
        int32_t f = father[c];
        int32_t rm = uf_find(uf, m), rf = uf_find(uf, f);
        if (rm != rf) {
            if (rm < rf) uf[rf] = rm; else uf[rm] = rf;
        }
    }
    for (int32_t c = 0; c < nc; c++) {
        int32_t m = mother[c];
        if (m < 0) continue;
        int32_t f = father[c];
        int32_t g = uf_find(uf, m);
        has_couple[g] = 1;
        if (pinned[m] || (row[m] >= 0 && person_sex[row[m]] >= 0)) oriented[g] = 1;
        if (pinned[f] || (row[f] >= 0 && person_sex[row[f]] >= 0)) oriented[g] = 1;
    }
    for (int32_t c = 0; c < nc; c++) {
        int32_t m = mother[c];
        if (m < 0) continue;
        int32_t g = uf_find(uf, m);
        if (!oriented[g]) raw_cg[c] = g;
    }

    int32_t ng = 0;
    for (int32_t g = 0; g < nc; g++) {
        if (!has_couple[g] || oriented[g]) continue;
        if (flip_changes_rgs(n, S, nc, cls, mother, father, node_of_row,
                             raw_cg, g, rgs_map, cur_slot)) {
            remap[g] = ng++;
        }
    }
    if (ng > 0) {
        for (int32_t c = 0; c < nc; c++) {
            int32_t g = raw_cg[c];
            if (g >= 0 && remap[g] >= 0) {
                int32_t rg = remap[g];
                out_child_grp[c] = rg;
                out_parent_grp[mother[c]] = rg;
                out_parent_grp[father[c]] = rg;
            }
        }
    }

    *out_ng = ng;
    free(buf); free(oriented); free(has_couple);
    return 0;
}

/* ---- exact incremental RGS frontier + DFS branch-and-bound fallback ------------------------ */

typedef struct {
    int32_t nc;
    int32_t S;
    int32_t cp_len;
    int32_t kr;
    const int32_t *mother;
    const int32_t *father;
    const int32_t *node_of_row;
    const int32_t *comp_people;
    const int32_t *loc_cgrp;   /* per class: -1 or 0..kr-1 */
    int32_t *best_rgs;         /* [M] */
    int8_t  *best_bits;        /* [kr] */
    int32_t *cur_rgs;          /* [M] */
    int32_t *cur_cls;          /* [M] */
    int32_t *rgs_map;          /* [nc] */
    int8_t  *decided;          /* [kr] */
    int      have_best;
} BnbCtx;

static void bnb_dfs(BnbCtx *ctx, int32_t pos, int32_t next_id, int tied) {
    int32_t M = ctx->cp_len * ctx->S;
    if (pos == M) {
        if (!ctx->have_best || !tied) {
            memcpy(ctx->best_rgs, ctx->cur_rgs, (size_t)M * sizeof(int32_t));
            for (int32_t g = 0; g < ctx->kr; g++)
                ctx->best_bits[g] = (ctx->decided[g] == 1) ? 1 : 0;
            ctx->have_best = 1;
        }
        return;
    }

    int32_t S = ctx->S;
    int32_t pi = pos / S;
    int32_t k = pos - pi * S;
    int32_t c;
    if (k == 0) {
        c = ctx->node_of_row[ctx->comp_people[pi]];
    } else {
        int32_t u = ctx->cur_cls[pi * S + ((k - 1) >> 1)];
        int32_t side = (k - 1) & 1;
        int32_t g = ctx->loc_cgrp[u];
        if (g >= 0 && ctx->decided[g] < 0) {
            int32_t c0 = (side == 0) ? ctx->mother[u] : ctx->father[u];
            int32_t c1 = (side == 0) ? ctx->father[u] : ctx->mother[u];
            int32_t r0 = (ctx->rgs_map[c0] >= 0) ? ctx->rgs_map[c0] : next_id;
            int32_t r1 = (ctx->rgs_map[c1] >= 0) ? ctx->rgs_map[c1] : next_id;

            /* Exact dominance: strictly smaller RGS at pos dominates all completions. */
            if (r0 < r1) {
                if (ctx->have_best && tied && r0 > ctx->best_rgs[pos]) return;
                ctx->decided[g] = 0;
                ctx->cur_cls[pos] = c0;
                ctx->cur_rgs[pos] = r0;
                int was_new = (ctx->rgs_map[c0] < 0);
                if (was_new) ctx->rgs_map[c0] = r0;
                bnb_dfs(ctx, pos + 1, next_id + was_new,
                        tied && (!ctx->have_best || r0 == ctx->best_rgs[pos]));
                if (was_new) ctx->rgs_map[c0] = -1;
                ctx->decided[g] = -1;
                return;
            }
            if (r1 < r0) {
                if (ctx->have_best && tied && r1 > ctx->best_rgs[pos]) return;
                ctx->decided[g] = 1;
                ctx->cur_cls[pos] = c1;
                ctx->cur_rgs[pos] = r1;
                int was_new = (ctx->rgs_map[c1] < 0);
                if (was_new) ctx->rgs_map[c1] = r1;
                bnb_dfs(ctx, pos + 1, next_id + was_new,
                        tied && (!ctx->have_best || r1 == ctx->best_rgs[pos]));
                if (was_new) ctx->rgs_map[c1] = -1;
                ctx->decided[g] = -1;
                return;
            }
            /* r0 == r1: both unseen; try both branches. */
            for (int8_t b = 0; b <= 1; b++) {
                if (ctx->have_best && tied && r0 > ctx->best_rgs[pos]) break;
                int32_t cb = (b == 0) ? c0 : c1;
                ctx->decided[g] = b;
                ctx->cur_cls[pos] = cb;
                ctx->cur_rgs[pos] = r0;
                ctx->rgs_map[cb] = r0;
                bnb_dfs(ctx, pos + 1, next_id + 1,
                        tied && (!ctx->have_best || r0 == ctx->best_rgs[pos]));
                ctx->rgs_map[cb] = -1;
                ctx->decided[g] = -1;
            }
            return;
        }
        int32_t fl = (g >= 0) ? ctx->decided[g] : 0;
        c = ((side ^ fl) == 0) ? ctx->mother[u] : ctx->father[u];
    }

    int32_t r = (ctx->rgs_map[c] >= 0) ? ctx->rgs_map[c] : next_id;
    if (ctx->have_best && tied && r > ctx->best_rgs[pos]) return;
    int was_new = (ctx->rgs_map[c] < 0);
    if (was_new) ctx->rgs_map[c] = r;
    ctx->cur_cls[pos] = c;
    ctx->cur_rgs[pos] = r;
    bnb_dfs(ctx, pos + 1, next_id + was_new,
            tied && (!ctx->have_best || r == ctx->best_rgs[pos]));
    if (was_new) ctx->rgs_map[c] = -1;
}

/*
 * Solve one connected component's exact minimizing flip bits (out_bits[0..kr-1]) over
 * comp_people[0..cp_len-1] via level-wise frontier minimization (exact in O(M) for chains and
 * typical pedigrees of arbitrary kr), falling back to exact DFS branch-and-bound only if the
 * frontier ever exceeds MAX_FRONTIER (512).
 */
static int solve_component_exact(
    int32_t nc, int32_t S, int32_t cp_len, int32_t kr,
    const int32_t *mother, const int32_t *father,
    const int32_t *node_of_row, const int32_t *comp_people,
    const int32_t *loc_cgrp,
    int8_t *out_bits
) {
    const int32_t MAX_FRONTIER = 512;
    int32_t M = cp_len * S;

    /* Compact class numbering within this component: only classes reachable from comp_people. */
    int32_t *c2l = (int32_t *)malloc((size_t)nc * sizeof(int32_t));
    if (!c2l) return -2;
    for (int32_t c = 0; c < nc; c++) c2l[c] = -1;

    /* Mark reachable classes via BFS over S slots of comp_people. */
    int32_t *bfs = (int32_t *)malloc((size_t)nc * sizeof(int32_t));
    if (!bfs) { free(c2l); return -2; }
    int32_t nloc = 0;
    for (int32_t pi = 0; pi < cp_len; pi++) {
        int32_t r = node_of_row[comp_people[pi]];
        if (c2l[r] < 0) { c2l[r] = nloc; bfs[nloc++] = r; }
    }
    for (int32_t q = 0; q < nloc; q++) {
        int32_t u = bfs[q];
        int32_t m = mother[u], f = father[u];
        if (m >= 0 && c2l[m] < 0) { c2l[m] = nloc; bfs[nloc++] = m; }
        if (f >= 0 && c2l[f] < 0) { c2l[f] = nloc; bfs[nloc++] = f; }
    }

    int32_t *l_mo = (int32_t *)malloc((size_t)nloc * sizeof(int32_t));
    int32_t *l_fa = (int32_t *)malloc((size_t)nloc * sizeof(int32_t));
    int32_t *l_cg = (int32_t *)malloc((size_t)nloc * sizeof(int32_t));
    if (!l_mo || !l_fa || !l_cg) {
        free(c2l); free(bfs); free(l_mo); free(l_fa); free(l_cg);
        return -2;
    }
    for (int32_t u = 0; u < nloc; u++) {
        int32_t orig = bfs[u];
        l_mo[u] = (mother[orig] >= 0) ? c2l[mother[orig]] : -1;
        l_fa[u] = (father[orig] >= 0) ? c2l[father[orig]] : -1;
        l_cg[u] = loc_cgrp[orig];
    }

    /* Frontier states: each state holds dec[kr], rmap[nloc], slot_cls[S] (only current person!),
     * and next_id.  Notice slot_cls only needs the CURRENT person's S slots! */
    int32_t f_cap = 16;
    int32_t n_cap = 32;
    int8_t  *f_dec  = (int8_t  *)malloc((size_t)f_cap * (size_t)kr);
    int32_t *f_rmap = (int32_t *)malloc((size_t)f_cap * (size_t)nloc * sizeof(int32_t));
    int32_t *f_scls = (int32_t *)malloc((size_t)f_cap * (size_t)S * sizeof(int32_t));
    int32_t *f_nid  = (int32_t *)malloc((size_t)f_cap * sizeof(int32_t));

    int8_t  *n_dec  = (int8_t  *)malloc((size_t)n_cap * (size_t)kr);
    int32_t *n_rmap = (int32_t *)malloc((size_t)n_cap * (size_t)nloc * sizeof(int32_t));
    int32_t *n_scls = (int32_t *)malloc((size_t)n_cap * (size_t)S * sizeof(int32_t));
    int32_t *n_nid  = (int32_t *)malloc((size_t)n_cap * sizeof(int32_t));

    if (!f_dec || !f_rmap || !f_scls || !f_nid ||
        !n_dec || !n_rmap || !n_scls || !n_nid) {
        free(c2l); free(bfs); free(l_mo); free(l_fa); free(l_cg);
        free(f_dec); free(f_rmap); free(f_scls); free(f_nid);
        free(n_dec); free(n_rmap); free(n_scls); free(n_nid);
        return -2;
    }

    int32_t nf = 1;
    memset(f_dec, -1, (size_t)kr);
    for (int32_t u = 0; u < nloc; u++) f_rmap[u] = -1;
    f_nid[0] = 0;

    int overflow = 0;
    for (int32_t pi = 0; pi < cp_len && !overflow; pi++) {
        int32_t root_l = c2l[node_of_row[comp_people[pi]]];
        for (int32_t k = 0; k < S && !overflow; k++) {
            /* Ensure n_* holds at least 2 * nf candidate expansions. */
            if (2 * nf > n_cap) {
                int32_t new_ncap = n_cap * 2;
                while (new_ncap < 2 * nf) new_ncap *= 2;
                free(n_dec); free(n_rmap); free(n_scls); free(n_nid);
                n_dec  = (int8_t  *)malloc((size_t)new_ncap * (size_t)kr);
                n_rmap = (int32_t *)malloc((size_t)new_ncap * (size_t)nloc * sizeof(int32_t));
                n_scls = (int32_t *)malloc((size_t)new_ncap * (size_t)S * sizeof(int32_t));
                n_nid  = (int32_t *)malloc((size_t)new_ncap * sizeof(int32_t));
                if (!n_dec || !n_rmap || !n_scls || !n_nid) {
                    overflow = -2;
                    break;
                }
                n_cap = new_ncap;
            }

            int32_t nn = 0;
            int32_t best_r = INT32_MAX;

            for (int32_t s = 0; s < nf; s++) {
                const int8_t  *sd = f_dec  + (size_t)s * kr;
                const int32_t *sr = f_rmap + (size_t)s * nloc;
                const int32_t *sc = f_scls + (size_t)s * S;
                int32_t snid = f_nid[s];

                if (k == 0) {
                    int32_t c = root_l;
                    int32_t r = (sr[c] >= 0) ? sr[c] : snid;
                    if (r > best_r) continue;
                    if (r < best_r) { best_r = r; nn = 0; }
                    int8_t  *dd = n_dec  + (size_t)nn * kr;
                    int32_t *dr = n_rmap + (size_t)nn * nloc;
                    int32_t *dc = n_scls + (size_t)nn * S;
                    memcpy(dd, sd, (size_t)kr);
                    memcpy(dr, sr, (size_t)nloc * sizeof(int32_t));
                    dc[0] = c;
                    if (dr[c] < 0) { dr[c] = r; n_nid[nn] = snid + 1; }
                    else { n_nid[nn] = snid; }
                    nn++;
                } else {
                    int32_t u = sc[(k - 1) >> 1];
                    int32_t side = (k - 1) & 1;
                    int32_t g = l_cg[u];
                    if (g >= 0 && sd[g] < 0) {
                        int32_t c0 = (side == 0) ? l_mo[u] : l_fa[u];
                        int32_t c1 = (side == 0) ? l_fa[u] : l_mo[u];
                        int32_t r0 = (sr[c0] >= 0) ? sr[c0] : snid;
                        int32_t r1 = (sr[c1] >= 0) ? sr[c1] : snid;
                        int32_t lo = (r0 < r1) ? r0 : r1;
                        if (lo > best_r) continue;
                        if (lo < best_r) { best_r = lo; nn = 0; }
                        for (int8_t b = 0; b <= 1; b++) {
                            int32_t cb = (b == 0) ? c0 : c1;
                            int32_t rb = (b == 0) ? r0 : r1;
                            if (rb != best_r) continue;
                            int8_t  *dd = n_dec  + (size_t)nn * kr;
                            int32_t *dr = n_rmap + (size_t)nn * nloc;
                            int32_t *dc = n_scls + (size_t)nn * S;
                            memcpy(dd, sd, (size_t)kr);
                            dd[g] = b;
                            memcpy(dr, sr, (size_t)nloc * sizeof(int32_t));
                            memcpy(dc, sc, (size_t)k * sizeof(int32_t));
                            dc[k] = cb;
                            if (dr[cb] < 0) { dr[cb] = rb; n_nid[nn] = snid + 1; }
                            else { n_nid[nn] = snid; }
                            nn++;
                        }
                    } else {
                        int32_t fl = (g >= 0) ? sd[g] : 0;
                        int32_t c = ((side ^ fl) == 0) ? l_mo[u] : l_fa[u];
                        int32_t r = (sr[c] >= 0) ? sr[c] : snid;
                        if (r > best_r) continue;
                        if (r < best_r) { best_r = r; nn = 0; }
                        int8_t  *dd = n_dec  + (size_t)nn * kr;
                        int32_t *dr = n_rmap + (size_t)nn * nloc;
                        int32_t *dc = n_scls + (size_t)nn * S;
                        memcpy(dd, sd, (size_t)kr);
                        memcpy(dr, sr, (size_t)nloc * sizeof(int32_t));
                        memcpy(dc, sc, (size_t)k * sizeof(int32_t));
                        dc[k] = c;
                        if (dr[c] < 0) { dr[c] = r; n_nid[nn] = snid + 1; }
                        else { n_nid[nn] = snid; }
                        nn++;
                    }
                }
            }

            if (nn > MAX_FRONTIER) {
                overflow = 1;
                break;
            }
            if (nn > f_cap) {
                int32_t new_fcap = f_cap * 2;
                while (new_fcap < nn) new_fcap *= 2;
                if (new_fcap > MAX_FRONTIER) new_fcap = MAX_FRONTIER;
                free(f_dec); free(f_rmap); free(f_scls); free(f_nid);
                f_dec  = (int8_t  *)malloc((size_t)new_fcap * (size_t)kr);
                f_rmap = (int32_t *)malloc((size_t)new_fcap * (size_t)nloc * sizeof(int32_t));
                f_scls = (int32_t *)malloc((size_t)new_fcap * (size_t)S * sizeof(int32_t));
                f_nid  = (int32_t *)malloc((size_t)new_fcap * sizeof(int32_t));
                if (!f_dec || !f_rmap || !f_scls || !f_nid) { overflow = -2; break; }
                f_cap = new_fcap;
            }
            memcpy(f_dec,  n_dec,  (size_t)nn * (size_t)kr);
            memcpy(f_rmap, n_rmap, (size_t)nn * (size_t)nloc * sizeof(int32_t));
            memcpy(f_scls, n_scls, (size_t)nn * (size_t)S * sizeof(int32_t));
            memcpy(f_nid,  n_nid,  (size_t)nn * sizeof(int32_t));
            nf = nn;
        }
    }

    if (!overflow) {
        for (int32_t g = 0; g < kr; g++) out_bits[g] = (f_dec[g] == 1) ? 1 : 0;
    }

    free(c2l); free(bfs); free(l_mo); free(l_fa); free(l_cg);
    free(f_dec); free(f_rmap); free(f_scls); free(f_nid);
    free(n_dec); free(n_rmap); free(n_scls); free(n_nid);

    if (overflow == -2) return -2;
    if (overflow == 1) {
        /* Exact DFS branch-and-bound fallback (O(kr) memory, 100% exact). */
        BnbCtx ctx;
        ctx.nc = nc; ctx.S = S; ctx.cp_len = cp_len; ctx.kr = kr;
        ctx.mother = mother; ctx.father = father; ctx.node_of_row = node_of_row;
        ctx.comp_people = comp_people; ctx.loc_cgrp = loc_cgrp;
        ctx.best_rgs  = (int32_t *)malloc((size_t)M * sizeof(int32_t));
        ctx.best_bits = out_bits;
        ctx.cur_rgs   = (int32_t *)malloc((size_t)M * sizeof(int32_t));
        ctx.cur_cls   = (int32_t *)malloc((size_t)M * sizeof(int32_t));
        ctx.rgs_map   = (int32_t *)malloc((size_t)nc * sizeof(int32_t));
        ctx.decided   = (int8_t  *)malloc((size_t)kr);
        ctx.have_best = 0;
        if (!ctx.best_rgs || !ctx.cur_rgs || !ctx.cur_cls || !ctx.rgs_map || !ctx.decided) {
            free(ctx.best_rgs); free(ctx.cur_rgs); free(ctx.cur_cls);
            free(ctx.rgs_map); free(ctx.decided);
            return -2;
        }
        for (int32_t c = 0; c < nc; c++) ctx.rgs_map[c] = -1;
        memset(ctx.decided, -1, (size_t)kr);
        bnb_dfs(&ctx, 0, 0, 1);
        free(ctx.best_rgs); free(ctx.cur_rgs); free(ctx.cur_cls);
        free(ctx.rgs_map); free(ctx.decided);
    }
    return 0;
}

/*
 * Exact component-factored canonical flip + big-endian int32 RGS key over `people_order[0..p_len-1]`
 * (if people_order == NULL, uses 0..n-1 with p_len = n).
 *
 * child_grp[nc]: -1 or 0..ng-1 (mirror group swapping class c's parents).
 * out_flip[nc]:  uint8 0/1 exact minimizing flip mask per class.
 * out_rgs_be[p_len * S]: big-endian uint32 RGS bytes (may be NULL if only flip is wanted).
 *
 * Returns 0 OK, -2 OOM.
 */
int ped_canonical_flip(
    int32_t n, int32_t S, int32_t nc,
    const int32_t *mother, const int32_t *father, const int32_t *node_of_row,
    const int32_t *people_order, int32_t p_len,
    const int32_t *child_grp, int32_t ng,
    uint8_t *out_flip, uint32_t *out_rgs_be
) {
    memset(out_flip, 0, (size_t)nc);
    if (people_order == NULL) p_len = n;

    if (ng > 0 && p_len > 0 && nc > 0) {
        /* 1. Undirected parent-child connected components of quotient classes. */
        int32_t *uf = (int32_t *)malloc((size_t)nc * sizeof(int32_t));
        int32_t *grp_comp = (int32_t *)malloc((size_t)ng * sizeof(int32_t));
        int32_t *comp_cnt_g = (int32_t *)calloc((size_t)nc, sizeof(int32_t));
        int32_t *comp_cnt_p = (int32_t *)calloc((size_t)nc, sizeof(int32_t));
        int32_t *loc_cgrp = (int32_t *)malloc((size_t)nc * sizeof(int32_t));
        int32_t *grp_loc = (int32_t *)malloc((size_t)ng * sizeof(int32_t));
        int32_t *comp_people = (int32_t *)malloc((size_t)p_len * sizeof(int32_t));
        int8_t  *bits = (int8_t *)malloc((size_t)ng);
        if (!uf || !grp_comp || !comp_cnt_g || !comp_cnt_p ||
            !loc_cgrp || !grp_loc || !comp_people || !bits) {
            free(uf); free(grp_comp); free(comp_cnt_g); free(comp_cnt_p);
            free(loc_cgrp); free(grp_loc); free(comp_people); free(bits);
            return -2;
        }

        for (int32_t c = 0; c < nc; c++) uf[c] = c;
        for (int32_t c = 0; c < nc; c++) {
            int32_t m = mother[c];
            if (m < 0) continue;
            int32_t f = father[c];
            int32_t rc = uf_find(uf, c), rm = uf_find(uf, m);
            if (rc != rm) { if (rc < rm) uf[rm] = rc; else uf[rc] = rm; }
            rc = uf_find(uf, c);
            int32_t rf = uf_find(uf, f);
            if (rc != rf) { if (rc < rf) uf[rf] = rc; else uf[rc] = rf; }
        }
        for (int32_t c = 0; c < nc; c++) uf[c] = uf_find(uf, c);

        for (int32_t g = 0; g < ng; g++) grp_comp[g] = -1;
        for (int32_t c = 0; c < nc; c++) {
            int32_t g = child_grp[c];
            if (g >= 0 && grp_comp[g] < 0) {
                grp_comp[g] = uf[c];
                comp_cnt_g[uf[c]]++;
            }
        }
        for (int32_t i = 0; i < p_len; i++) {
            int32_t p = people_order ? people_order[i] : i;
            comp_cnt_p[uf[node_of_row[p]]]++;
        }

        int rc = 0;
        for (int32_t comp = 0; comp < nc && rc == 0; comp++) {
            int32_t kr = comp_cnt_g[comp];
            int32_t cp_len = comp_cnt_p[comp];
            if (kr == 0 || cp_len == 0) continue;

            int32_t k = 0;
            for (int32_t g = 0; g < ng; g++) {
                if (grp_comp[g] == comp) grp_loc[g] = k++;
                else grp_loc[g] = -1;
            }
            for (int32_t c = 0; c < nc; c++) {
                int32_t g = child_grp[c];
                loc_cgrp[c] = (g >= 0) ? grp_loc[g] : -1;
            }
            int32_t pi = 0;
            for (int32_t i = 0; i < p_len; i++) {
                int32_t p = people_order ? people_order[i] : i;
                if (uf[node_of_row[p]] == comp) comp_people[pi++] = p;
            }

            rc = solve_component_exact(nc, S, cp_len, kr, mother, father,
                                       node_of_row, comp_people, loc_cgrp, bits);
            if (rc == 0) {
                for (int32_t c = 0; c < nc; c++) {
                    int32_t lg = loc_cgrp[c];
                    if (lg >= 0 && bits[lg]) out_flip[c] = 1;
                }
            }
        }

        free(uf); free(grp_comp); free(comp_cnt_g); free(comp_cnt_p);
        free(loc_cgrp); free(grp_loc); free(comp_people); free(bits);
        if (rc != 0) return rc;
    }

    if (out_rgs_be != NULL && p_len > 0) {
        int32_t stack_map[512], stack_sc[64];
        int32_t *rmap = (nc <= 512) ? stack_map : (int32_t *)malloc((size_t)nc * sizeof(int32_t));
        int32_t *sc = (S <= 64) ? stack_sc : (int32_t *)malloc((size_t)S * sizeof(int32_t));
        if (!rmap || !sc) {
            if (nc > 512) free(rmap);
            if (S > 64) free(sc);
            return -2;
        }
        for (int32_t c = 0; c < nc; c++) rmap[c] = -1;
        int32_t next_id = 0, pos = 0;
        for (int32_t i = 0; i < p_len; i++) {
            int32_t p = people_order ? people_order[i] : i;
            int32_t c0 = node_of_row[p];
            sc[0] = c0;
            int32_t r0 = rmap[c0];
            if (r0 < 0) { r0 = next_id++; rmap[c0] = r0; }
            out_rgs_be[pos++] = to_be32((uint32_t)r0);
            for (int32_t k = 1; k < S; k++) {
                int32_t u = sc[(k - 1) >> 1];
                int32_t side = (k - 1) & 1;
                int32_t fl = out_flip[u];
                int32_t c = ((side ^ fl) == 0) ? mother[u] : father[u];
                sc[k] = c;
                int32_t r = rmap[c];
                if (r < 0) { r = next_id++; rmap[c] = r; }
                out_rgs_be[pos++] = to_be32((uint32_t)r);
            }
        }
        if (nc > 512) free(rmap);
        if (S > 64) free(sc);
    }

    return 0;
}

/* ---- component-factored mirror multiplicity ------------------------------------------------ */

static int component_multiplicity(
    int32_t nc, int32_t S, int32_t cp_len, int32_t kr,
    const int32_t *mother, const int32_t *father,
    const int32_t *node_of_row, const int32_t *comp_people,
    const int32_t *loc_cgrp, int32_t max_exact_groups,
    uint64_t *out_m, int32_t *out_overflow
) {
    if (kr <= 0 || cp_len <= 0) {
        *out_m = 1;
        return 0;
    }
    if (kr == 1) {
        *out_m = 2;
        return 0;
    }
    if (kr > max_exact_groups || kr > 20) {
        if (kr >= 64) {
            *out_overflow = 1;
            *out_m = 0;
        } else {
            *out_m = (uint64_t)1 << kr;
        }
        return 0;
    }

    uint32_t n_states = (uint32_t)1 << kr;
    int32_t M = cp_len * S;
    uint32_t ht_cap = n_states << 1;
    uint32_t ht_mask = ht_cap - 1;

    int32_t stack_rmap[256], stack_stamp[256], stack_sc[64], stack_cur[512];
    uint64_t stack_hth[64];
    int32_t stack_hti[64];

    int32_t *rmap = (nc <= 256) ? stack_rmap : (int32_t *)malloc((size_t)nc * sizeof(int32_t));
    int32_t *stamp = (nc <= 256) ? stack_stamp : (int32_t *)malloc((size_t)nc * sizeof(int32_t));
    int32_t *sc = (S <= 64) ? stack_sc : (int32_t *)malloc((size_t)S * sizeof(int32_t));
    int32_t *cur_rgs = (M <= 512) ? stack_cur : (int32_t *)malloc((size_t)M * sizeof(int32_t));
    uint64_t *ht_hash = (ht_cap <= 64) ? stack_hth : (uint64_t *)malloc((size_t)ht_cap * sizeof(uint64_t));
    int32_t *ht_idx = (ht_cap <= 64) ? stack_hti : (int32_t *)malloc((size_t)ht_cap * sizeof(int32_t));

    uint32_t uniq_cap = (n_states < 64) ? n_states : 64;
    int32_t *uniq_rgs = (int32_t *)malloc((size_t)uniq_cap * (size_t)M * sizeof(int32_t));

    if (!rmap || !stamp || !sc || !cur_rgs || !ht_hash || !ht_idx || !uniq_rgs) {
        if (nc > 256) { free(rmap); free(stamp); }
        if (S > 64) free(sc);
        if (M > 512) free(cur_rgs);
        if (ht_cap > 64) { free(ht_hash); free(ht_idx); }
        free(uniq_rgs);
        return -2;
    }

    memset(stamp, 0, (size_t)nc * sizeof(int32_t));
    for (uint32_t i = 0; i < ht_cap; i++) ht_idx[i] = -1;
    uint32_t n_uniq = 0;

    for (uint32_t mask = 0; mask < n_states; mask++) {
        int32_t cur_stamp = (int32_t)(mask + 1);
        int32_t next_id = 0;
        int32_t pos = 0;
        uint64_t h = 14695981039346656037ULL;
        for (int32_t pi = 0; pi < cp_len; pi++) {
            int32_t c0 = node_of_row[comp_people[pi]];
            sc[0] = c0;
            int32_t r0;
            if (stamp[c0] == cur_stamp) {
                r0 = rmap[c0];
            } else {
                stamp[c0] = cur_stamp;
                r0 = next_id++;
                rmap[c0] = r0;
            }
            cur_rgs[pos++] = r0;
            h = (h ^ (uint64_t)(uint32_t)r0) * 1099511628211ULL;
            for (int32_t k = 1; k < S; k++) {
                int32_t u = sc[(k - 1) >> 1];
                int32_t side = (k - 1) & 1;
                int32_t lg = loc_cgrp[u];
                int32_t fl = (lg >= 0) ? (int32_t)((mask >> lg) & 1U) : 0;
                int32_t c = ((side ^ fl) == 0) ? mother[u] : father[u];
                sc[k] = c;
                int32_t r;
                if (stamp[c] == cur_stamp) {
                    r = rmap[c];
                } else {
                    stamp[c] = cur_stamp;
                    r = next_id++;
                    rmap[c] = r;
                }
                cur_rgs[pos++] = r;
                h = (h ^ (uint64_t)(uint32_t)r) * 1099511628211ULL;
            }
        }
        uint64_t hh = h ^ (h >> 33);
        hh *= 0xff51afd7ed558ccdULL;
        hh ^= hh >> 33;

        uint32_t slot = (uint32_t)hh & ht_mask;
        int found = 0;
        while (ht_idx[slot] >= 0) {
            int32_t idx = ht_idx[slot];
            if (ht_hash[slot] == h &&
                memcmp(cur_rgs, uniq_rgs + (size_t)idx * (size_t)M,
                       (size_t)M * sizeof(int32_t)) == 0) {
                found = 1;
                break;
            }
            slot = (slot + 1) & ht_mask;
        }
        if (!found) {
            if (n_uniq >= uniq_cap) {
                uint32_t new_cap = uniq_cap << 1;
                if (new_cap > n_states) new_cap = n_states;
                int32_t *nb = (int32_t *)realloc(
                    uniq_rgs, (size_t)new_cap * (size_t)M * sizeof(int32_t));
                if (!nb) {
                    if (nc > 256) { free(rmap); free(stamp); }
                    if (S > 64) free(sc);
                    if (M > 512) free(cur_rgs);
                    if (ht_cap > 64) { free(ht_hash); free(ht_idx); }
                    free(uniq_rgs);
                    return -2;
                }
                uniq_rgs = nb;
                uniq_cap = new_cap;
            }
            memcpy(uniq_rgs + (size_t)n_uniq * (size_t)M, cur_rgs,
                   (size_t)M * sizeof(int32_t));
            ht_hash[slot] = h;
            ht_idx[slot] = (int32_t)n_uniq;
            n_uniq++;
        }
    }

    if (nc > 256) { free(rmap); free(stamp); }
    if (S > 64) free(sc);
    if (M > 512) free(cur_rgs);
    if (ht_cap > 64) { free(ht_hash); free(ht_idx); }
    free(uniq_rgs);

    *out_m = (uint64_t)n_uniq;
    return 0;
}

/*
 * Component-factored number of distinct mirror images of a partition, given precomputed
 * `child_grp[nc]` (-1 or 0..ng-1) from `ped_mirror_groups`.  Matches Python
 * `Partition.multiplicity()` bit-for-bit (exact per component up to `max_exact_groups`,
 * 2^kr beyond).  Sets `*out_overflow = 1` if the product exceeds UINT64_MAX.
 * Returns 0 OK, -2 OOM.
 */
int ped_multiplicity(
    int32_t n, int32_t S, int32_t nc,
    const int32_t *mother, const int32_t *father, const int32_t *node_of_row,
    const int32_t *child_grp, int32_t ng, int32_t max_exact_groups,
    uint64_t *out_mult, int32_t *out_overflow
) {
    *out_overflow = 0;
    if (ng <= 0 || nc <= 0 || n <= 0) {
        *out_mult = 1;
        return 0;
    }
    if (ng == 1) {
        *out_mult = 2;
        return 0;
    }

    int32_t stack_uf[256], stack_cg[256], stack_cp[256], stack_lcg[256];
    int32_t stack_gc[64], stack_gl[64], stack_ppl[64];

    int32_t *uf = (nc <= 256) ? stack_uf : (int32_t *)malloc((size_t)nc * sizeof(int32_t));
    int32_t *comp_cnt_g = (nc <= 256) ? stack_cg : (int32_t *)malloc((size_t)nc * sizeof(int32_t));
    int32_t *comp_cnt_p = (nc <= 256) ? stack_cp : (int32_t *)malloc((size_t)nc * sizeof(int32_t));
    int32_t *loc_cgrp = (nc <= 256) ? stack_lcg : (int32_t *)malloc((size_t)nc * sizeof(int32_t));
    int32_t *grp_comp = (ng <= 64) ? stack_gc : (int32_t *)malloc((size_t)ng * sizeof(int32_t));
    int32_t *grp_loc = (ng <= 64) ? stack_gl : (int32_t *)malloc((size_t)ng * sizeof(int32_t));
    int32_t *comp_people = (n <= 64) ? stack_ppl : (int32_t *)malloc((size_t)n * sizeof(int32_t));

    if (!uf || !comp_cnt_g || !comp_cnt_p || !loc_cgrp || !grp_comp || !grp_loc || !comp_people) {
        if (nc > 256) { free(uf); free(comp_cnt_g); free(comp_cnt_p); free(loc_cgrp); }
        if (ng > 64) { free(grp_comp); free(grp_loc); }
        if (n > 64) free(comp_people);
        return -2;
    }

    for (int32_t c = 0; c < nc; c++) {
        uf[c] = c;
        comp_cnt_g[c] = 0;
        comp_cnt_p[c] = 0;
    }
    for (int32_t c = 0; c < nc; c++) {
        int32_t m = mother[c];
        if (m >= 0) {
            int32_t rc = uf_find(uf, c), rm = uf_find(uf, m);
            if (rc != rm) { if (rc < rm) uf[rm] = rc; else uf[rc] = rm; }
        }
        int32_t f = father[c];
        if (f >= 0) {
            int32_t rc = uf_find(uf, c), rf = uf_find(uf, f);
            if (rc != rf) { if (rc < rf) uf[rf] = rc; else uf[rc] = rf; }
        }
    }
    for (int32_t c = 0; c < nc; c++) uf[c] = uf_find(uf, c);

    for (int32_t g = 0; g < ng; g++) grp_comp[g] = -1;
    for (int32_t c = 0; c < nc; c++) {
        int32_t g = child_grp[c];
        if (g >= 0 && grp_comp[g] < 0) {
            grp_comp[g] = uf[c];
            comp_cnt_g[uf[c]]++;
        }
    }
    for (int32_t p = 0; p < n; p++) {
        comp_cnt_p[uf[node_of_row[p]]]++;
    }

    uint64_t mult = 1;
    int32_t ov = 0;
    int rc = 0;
    for (int32_t comp = 0; comp < nc && rc == 0 && !ov; comp++) {
        int32_t kr = comp_cnt_g[comp];
        int32_t cp_len = comp_cnt_p[comp];
        if (kr == 0 || cp_len == 0) continue;

        uint64_t m_r = 1;
        if (kr == 1) {
            m_r = 2;
        } else if (kr > max_exact_groups || kr > 20) {
            if (kr >= 64) {
                ov = 1;
                break;
            }
            m_r = (uint64_t)1 << kr;
        } else {
            int32_t k = 0;
            for (int32_t g = 0; g < ng; g++) {
                grp_loc[g] = (grp_comp[g] == comp) ? (k++) : -1;
            }
            for (int32_t c = 0; c < nc; c++) {
                int32_t g = child_grp[c];
                loc_cgrp[c] = (g >= 0) ? grp_loc[g] : -1;
            }
            int32_t pi = 0;
            for (int32_t p = 0; p < n; p++) {
                if (uf[node_of_row[p]] == comp) comp_people[pi++] = p;
            }
            rc = component_multiplicity(nc, S, cp_len, kr, mother, father,
                                        node_of_row, comp_people, loc_cgrp,
                                        max_exact_groups, &m_r, &ov);
            if (rc != 0 || ov) break;
        }
        if (m_r > UINT64_MAX / mult) {
            ov = 1;
            break;
        }
        mult *= m_r;
    }

    if (nc > 256) { free(uf); free(comp_cnt_g); free(comp_cnt_p); free(loc_cgrp); }
    if (ng > 64) { free(grp_comp); free(grp_loc); }
    if (n > 64) free(comp_people);

    if (rc != 0) return rc;
    *out_mult = mult;
    *out_overflow = ov;
    return 0;
}

/*
 * Return classes c in 0..nc-1 of q_cls that contain slots from >= 2 distinct classes of q0_cls.
 * Writes sorted class indices into out_merged[0..m-1] and returns m (or -2 on OOM).
 */
int32_t ped_merged_classes(
    int32_t N, int32_t nc,
    const int32_t *q_cls, const int32_t *q0_cls,
    int32_t *out_merged
) {
    if (nc <= 0) return 0;
    int32_t stack_first[512];
    uint8_t stack_multi[512];
    int32_t *first = (nc <= 512) ? stack_first : (int32_t *)malloc((size_t)nc * sizeof(int32_t));
    uint8_t *multi = (nc <= 512) ? stack_multi : (uint8_t *)malloc((size_t)nc);
    if (!first || !multi) {
        if (nc > 512) { free(first); free(multi); }
        return -2;
    }
    for (int32_t c = 0; c < nc; c++) { first[c] = -1; multi[c] = 0; }
    for (int32_t s = 0; s < N; s++) {
        int32_t c = q_cls[s];
        int32_t c0 = q0_cls[s];
        if (first[c] < 0) first[c] = c0;
        else if (first[c] != c0) multi[c] = 1;
    }
    int32_t m = 0;
    for (int32_t c = 0; c < nc; c++) {
        if (multi[c]) out_merged[m++] = c;
    }
    if (nc > 512) { free(first); free(multi); }
    return m;
}

/*
 * Fused child-step helper for search.py:
 * 1. Find classes c in 0..nc-1 that merged >= 2 classes of q0_cls.
 * 2. Compute aff_mask = OR_{c in merged} desc[topo_pos[c]], and extract sorted aff_people[0..*out_naff-1].
 * 3. For every pair 0 <= a < b < np where (a in aff || b in aff) and (anc[node[a]] & anc[node[b]]) != 0,
 *    compute ped_typer_rel(node[a], node[b]) and append to out_a, out_b, out_kind, out_u, out_v, out_aa.
 * Returns number of affected pairs (*out_npairs), or -2 on OOM.
 */
int32_t ped_child_affected_rels(
    int32_t N, int32_t C, int32_t W,
    const int32_t *q_cls, const int32_t *q0_cls,
    const int32_t *mother, const int32_t *father,
    const int32_t *topo, const int32_t *topo_pos,
    const uint64_t *anc, const uint64_t *desc,
    const int32_t *nodes, int32_t np,
    int32_t *out_aff_people, int32_t *out_naff,
    int32_t *out_pa, int32_t *out_pb,
    int8_t *out_kind, int32_t *out_u, int32_t *out_v, int32_t *out_aa
) {
    *out_naff = 0;
    if (C <= 0 || np <= 0) return 0;

    int32_t stack_first[512];
    uint8_t stack_multi[512];
    uint64_t stack_aff[16];
    uint8_t stack_is_aff[128];
    int32_t *first = (C <= 512) ? stack_first : (int32_t *)malloc((size_t)C * sizeof(int32_t));
    uint8_t *multi = (C <= 512) ? stack_multi : (uint8_t *)malloc((size_t)C);
    uint64_t *aff_m = (W <= 16) ? stack_aff : (uint64_t *)malloc((size_t)W * sizeof(uint64_t));
    uint8_t *is_aff = (np <= 128) ? stack_is_aff : (uint8_t *)malloc((size_t)np);
    if (!first || !multi || !aff_m || !is_aff) {
        if (C > 512) { free(first); free(multi); }
        if (W > 16) free(aff_m);
        if (np > 128) free(is_aff);
        return -2;
    }

    for (int32_t c = 0; c < C; c++) { first[c] = -1; multi[c] = 0; }
    for (int32_t s = 0; s < N; s++) {
        int32_t c = q_cls[s], c0 = q0_cls[s];
        if (first[c] < 0) first[c] = c0;
        else if (first[c] != c0) multi[c] = 1;
    }

    memset(aff_m, 0, (size_t)W * sizeof(uint64_t));
    for (int32_t c = 0; c < C; c++) {
        if (!multi[c]) continue;
        const uint64_t *dc = desc + (size_t)topo_pos[c] * W;
        for (int32_t w = 0; w < W; w++) aff_m[w] |= dc[w];
    }

    int32_t naff = 0;
    for (int32_t a = 0; a < np; a++) {
        int32_t ta = topo_pos[nodes[a]];
        if (aff_m[ta >> 6] & ((uint64_t)1 << (ta & 63))) {
            is_aff[a] = 1;
            out_aff_people[naff++] = a;
        } else {
            is_aff[a] = 0;
        }
    }
    *out_naff = naff;

    int32_t npairs = 0;
    if (naff > 0) {
        for (int32_t a = 0; a < np; a++) {
            int32_t na = nodes[a];
            const uint64_t *aa_m = anc + (size_t)topo_pos[na] * W;
            int aff_a = is_aff[a];
            for (int32_t b = a + 1; b < np; b++) {
                if (!aff_a && !is_aff[b]) continue;
                int32_t nb = nodes[b];
                const uint64_t *ab_m = anc + (size_t)topo_pos[nb] * W;
                int has_c = 0;
                if (W == 1) {
                    has_c = (aa_m[0] & ab_m[0]) != 0;
                } else {
                    for (int32_t w = 0; w < W; w++) {
                        if (aa_m[w] & ab_m[w]) { has_c = 1; break; }
                    }
                }
                if (!has_c) continue;
                int32_t u = 0, v = 0, aa = 0;
                int rc = ped_typer_rel(C, W, mother, father, topo, topo_pos, anc, desc,
                                       na, nb, &u, &v, &aa, NULL, 0, NULL);
                out_pa[npairs] = a;
                out_pb[npairs] = b;
                out_kind[npairs] = (int8_t)rc;
                out_u[npairs] = u;
                out_v[npairs] = v;
                out_aa[npairs] = aa;
                npairs++;
            }
        }
    }

    if (C > 512) { free(first); free(multi); }
    if (W > 16) free(aff_m);
    if (np > 128) free(is_aff);
    return npairs;
}

/*
 * Fused typer-init + target pair check + child_affected_rels directly on scratch arrays.
 * Returns:
 *   >= 0 : npairs written to out_pa..out_aa
 *   -3   : target pair (ta, tb) did not match (target_kind, target_u, target_v, target_aa)
 *   -1   : cycle in ped_typer_init
 *   -2   : OOM
 */
int32_t ped_probe_typer_affected(
    int32_t N, int32_t C, int32_t W,
    const int32_t *q_cls, const int32_t *q0_cls,
    const int32_t *mother, const int32_t *father,
    const int32_t *nodes, int32_t np,
    int32_t ta, int32_t tb,
    int32_t check_target, int8_t target_kind,
    int32_t target_u, int32_t target_v, int32_t target_aa,
    int32_t *topo, int32_t *topo_pos, uint64_t *anc, uint64_t *desc,
    int8_t *out_ab_kind, int32_t *out_ab_u, int32_t *out_ab_v, int32_t *out_ab_aa,
    int32_t *out_aff_people, int32_t *out_naff,
    int32_t *out_pa, int32_t *out_pb,
    int8_t *out_kind, int32_t *out_u, int32_t *out_v, int32_t *out_aa
) {
    int rc_init = ped_typer_init(C, W, mother, father, topo, topo_pos, anc, desc);
    if (rc_init != 0) return rc_init;

    int32_t u_ab = 0, v_ab = 0, aa_ab = 0;
    int rc_ab = ped_typer_rel(C, W, mother, father, topo, topo_pos, anc, desc,
                              nodes[ta], nodes[tb], &u_ab, &v_ab, &aa_ab, NULL, 0, NULL);
    *out_ab_kind = (int8_t)rc_ab;
    *out_ab_u = u_ab;
    *out_ab_v = v_ab;
    *out_ab_aa = aa_ab;
    if (check_target && (rc_ab != target_kind || u_ab != target_u ||
                         v_ab != target_v || aa_ab != target_aa)) {
        return -3;
    }

    return ped_child_affected_rels(
        N, C, W, q_cls, q0_cls, mother, father,
        topo, topo_pos, anc, desc, nodes, np,
        out_aff_people, out_naff,
        out_pa, out_pb, out_kind, out_u, out_v, out_aa
    );
}

/*
 * Apply a mirror-image flip mask `flip[nc]` to an existing valid quotient, producing the
 * flat union-find arrays and full Quotient directly into scratch in one pass.
 * Returns 0 on success, 1 sampled conflict, 2 sex conflict, 3 cycle, 4 age, -2 OOM.
 */
int ped_apply_flip(
    int32_t n, int32_t S, int32_t nc,
    const int32_t *in_mother, const int32_t *in_father, const int32_t *in_nor,
    const uint8_t *in_qpin, const int8_t *in_sex,
    const double *birth_year, int32_t has_ages, double min_gap,
    const uint8_t *flip,
    int32_t *out_parent, int32_t *out_size, int8_t *out_csex,
    int32_t *out_row, int32_t *out_up, uint8_t *out_pin,
    int32_t *out_cls, int32_t *out_mother, int32_t *out_father,
    int8_t *out_qsex, int32_t *out_qrow, uint8_t *out_qpin,
    int32_t *out_level, int32_t *out_nor,
    int32_t *out_nc
) {
    int32_t N = n * S;
    int32_t stack_img[512], stack_first[512];
    int32_t *img = (N <= 512) ? stack_img : (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int32_t *first_slot = (nc <= 512) ? stack_first : (int32_t *)malloc((size_t)nc * sizeof(int32_t));
    if (!img || !first_slot) {
        if (N > 512) free(img);
        if (nc > 512) free(first_slot);
        return -2;
    }

    int32_t n_inner_k = (S - 1) >> 1;
    for (int32_t i = 0; i < n; i++) {
        int32_t base = i * S;
        img[base] = in_nor[i];
        for (int32_t k = 0; k < n_inner_k; k++) {
            int32_t c = img[base + k];
            uint8_t fl = flip[c];
            img[base + 2 * k + 1] = fl ? in_father[c] : in_mother[c];
            img[base + 2 * k + 2] = fl ? in_mother[c] : in_father[c];
        }
    }

    for (int32_t c = 0; c < nc; c++) first_slot[c] = -1;
    for (int32_t s = 0; s < N; s++) {
        out_size[s] = 0;
        out_csex[s] = -1;
        out_row[s] = -1;
        out_up[s] = -1;
        out_pin[s] = 0;
    }

    int rc_err = 0;
    for (int32_t i = 0; i < n; i++) {
        int32_t base = i * S;
        int8_t sex_i = in_sex[i];
        for (int32_t k = 0; k < S; k++) {
            int32_t s = base + k;
            int32_t c = img[s];
            int32_t rep = first_slot[c];
            if (rep < 0) {
                rep = s;
                first_slot[c] = s;
                if (in_qpin) out_pin[s] = in_qpin[c];
            }
            out_parent[s] = rep;
            out_size[rep]++;
            int8_t rs = (k == 0) ? sex_i : ((k & 1) ? 0 : 1);
            if (rs >= 0) {
                if (out_csex[rep] >= 0 && out_csex[rep] != rs) {
                    rc_err = 2;
                    goto done_err;
                }
                out_csex[rep] = rs;
            }
            if (k == 0) {
                if (out_row[rep] >= 0) {
                    rc_err = 1;
                    goto done_err;
                }
                out_row[rep] = i;
            }
            if (k < n_inner_k) out_up[rep] = s;
        }
    }

done_err:
    if (N > 512) free(img);
    if (nc > 512) free(first_slot);
    if (rc_err != 0) return rc_err;

    return ped_build_quotient_and_check(
        n, S, out_parent, out_csex, out_row, out_pin,
        birth_year, has_ages, min_gap,
        out_cls, out_mother, out_father,
        out_qsex, out_qrow, out_qpin,
        out_level, out_nor, out_nc
    );
}

/* ---- exact dense Henderson kinship matrix for small/medium ancestral closures -------------- */

/*
 * Compute the exact (k x k) kinship matrix Phi among query nodes Q[0..k-1] on an acyclic
 * pedigree (mother[0..N-1], father[0..N-1], -1 for unknown) via Henderson's 2*Phi = T D T^T.
 * Returns: 0 OK, -1 cycle detected, -2 OOM or closure size > max_nc.
 */
int ped_henderson_dense(
    int32_t N, const int32_t *mother, const int32_t *father,
    int32_t k, const int32_t *Q, int32_t max_nc,
    double *out_phi
) {
    if (k <= 0) return 0;
    if (N <= 0) return -2;

    int32_t stack_pos[512], stack_clo[512];
    int32_t *pos = (N <= 512) ? stack_pos : (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int32_t *clo = (N <= 512) ? stack_clo : (int32_t *)malloc((size_t)N * sizeof(int32_t));
    if (!pos || !clo) {
        if (N > 512) { free(pos); free(clo); }
        return -2;
    }
    for (int32_t i = 0; i < N; i++) pos[i] = -1;

    int32_t nc = 0;
    for (int32_t i = 0; i < k; i++) {
        int32_t u = Q[i];
        if (u < 0 || u >= N) {
            if (N > 512) { free(pos); free(clo); }
            return -2;
        }
        if (pos[u] < 0) {
            pos[u] = nc;
            clo[nc++] = u;
        }
    }
    int32_t head = 0;
    while (head < nc) {
        int32_t u = clo[head++];
        int32_t m = mother[u];
        if (m >= 0 && pos[m] < 0) {
            pos[m] = nc;
            clo[nc++] = m;
        }
        int32_t f = father[u];
        if (f >= 0 && pos[f] < 0) {
            pos[f] = nc;
            clo[nc++] = f;
        }
    }

    if (nc > max_nc) {
        if (N > 512) { free(pos); free(clo); }
        return -2;
    }

    /* Kahn topological sort (parents before children) on closure 0..nc-1 */
    int32_t stack_i[512 * 9 + 1];
    int32_t *heap_i = NULL;
    int32_t *lm, *lf, *in_deg, *chead, *cedges, *topo, *rank, *cur;
    if (nc <= 512) {
        lm     = stack_i;
        lf     = lm + nc;
        in_deg = lf + nc;
        chead  = in_deg + nc;
        cedges = chead + nc + 1;
        topo   = cedges + 2 * nc;
        rank   = topo + nc;
        cur    = rank + nc;
    } else {
        heap_i = (int32_t *)malloc((size_t)(9 * nc + 1) * sizeof(int32_t));
        if (!heap_i) {
            if (N > 512) { free(pos); free(clo); }
            return -2;
        }
        lm     = heap_i;
        lf     = lm + nc;
        in_deg = lf + nc;
        chead  = in_deg + nc;
        cedges = chead + nc + 1;
        topo   = cedges + 2 * nc;
        rank   = topo + nc;
        cur    = rank + nc;
    }

    memset(chead, 0, (size_t)(nc + 1) * sizeof(int32_t));
    for (int32_t i = 0; i < nc; i++) {
        int32_t u = clo[i];
        int32_t m = mother[u], f = father[u];
        int32_t lmi = (m >= 0) ? pos[m] : -1;
        int32_t lfi = (f >= 0) ? pos[f] : -1;
        lm[i] = lmi;
        lf[i] = lfi;
        int32_t deg = 0;
        if (lmi >= 0) { chead[lmi + 1]++; deg++; }
        if (lfi >= 0) { chead[lfi + 1]++; deg++; }
        in_deg[i] = deg;
    }
    for (int32_t i = 0; i < nc; i++) chead[i + 1] += chead[i];
    memcpy(cur, chead, (size_t)nc * sizeof(int32_t));
    for (int32_t i = 0; i < nc; i++) {
        if (lm[i] >= 0) cedges[cur[lm[i]]++] = i;
        if (lf[i] >= 0) cedges[cur[lf[i]]++] = i;
    }

    int32_t qh = 0, qt = 0;
    for (int32_t i = 0; i < nc; i++) {
        if (in_deg[i] == 0) topo[qt++] = i;
    }
    while (qh < qt) {
        int32_t u = topo[qh++];
        for (int32_t e = chead[u]; e < chead[u + 1]; e++) {
            int32_t v = cedges[e];
            if (--in_deg[v] == 0) topo[qt++] = v;
        }
    }
    if (qt < nc) {
        if (heap_i) free(heap_i);
        if (N > 512) { free(pos); free(clo); }
        return -1;
    }
    for (int32_t t = 0; t < nc; t++) rank[topo[t]] = t;

    /* Allocate T (nc x nc), D (nc), F (nc); use stack for tiny closures (nc <= 64) */
    double stack_T[64 * 64];
    double stack_DF[128];
    double *T = (nc <= 64) ? stack_T : (double *)malloc((size_t)nc * (size_t)nc * sizeof(double));
    double *D = (nc <= 64) ? stack_DF : (double *)malloc((size_t)(2 * nc) * sizeof(double));
    if (!T || !D) {
        if (nc > 64) { free(T); free(D); }
        if (heap_i) free(heap_i);
        if (N > 512) { free(pos); free(clo); }
        return -2;
    }
    double *F = D + nc;

    for (int32_t x = 0; x < nc; x++) {
        double *Tx = T + (size_t)x * (size_t)nc;
        memset(Tx, 0, (size_t)x * sizeof(double));
        Tx[x] = 1.0;
        int32_t orig = topo[x];
        int32_t m = (lm[orig] >= 0) ? rank[lm[orig]] : -1;
        int32_t f = (lf[orig] >= 0) ? rank[lf[orig]] : -1;
        const double *Tm = (m >= 0) ? (T + (size_t)m * (size_t)nc) : NULL;
        const double *Tf = (f >= 0) ? (T + (size_t)f * (size_t)nc) : NULL;
        if (m >= 0) {
            for (int32_t j = 0; j <= m; j++) Tx[j] += 0.5 * Tm[j];
        }
        if (f >= 0) {
            for (int32_t j = 0; j <= f; j++) Tx[j] += 0.5 * Tf[j];
        }
        if (m >= 0 && f >= 0) {
            int32_t lim = (m < f) ? m : f;
            double s = 0.0;
            for (int32_t j = 0; j <= lim; j++) s += Tm[j] * Tf[j] * D[j];
            F[x] = 0.5 * s;
        } else {
            F[x] = 0.0;
        }
        double Fm = (m >= 0) ? F[m] : -1.0;
        double Ff = (f >= 0) ? F[f] : -1.0;
        D[x] = 1.0 - (2.0 + Fm + Ff) * 0.25;
    }

    int32_t stack_qidx[128];
    int32_t *qidx = (k <= 128) ? stack_qidx : (int32_t *)malloc((size_t)k * sizeof(int32_t));
    if (!qidx) {
        if (nc > 64) { free(T); free(D); }
        if (heap_i) free(heap_i);
        if (N > 512) { free(pos); free(clo); }
        return -2;
    }
    for (int32_t i = 0; i < k; i++) qidx[i] = rank[pos[Q[i]]];

    for (int32_t a = 0; a < k; a++) {
        int32_t u = qidx[a];
        const double *Tu = T + (size_t)u * (size_t)nc;
        for (int32_t b = a; b < k; b++) {
            int32_t v = qidx[b];
            int32_t lim = (u < v) ? u : v;
            const double *Tv = T + (size_t)v * (size_t)nc;
            double s = 0.0;
            for (int32_t j = 0; j <= lim; j++) s += Tu[j] * Tv[j] * D[j];
            double val = 0.5 * s;
            out_phi[(size_t)a * (size_t)k + (size_t)b] = val;
            out_phi[(size_t)b * (size_t)k + (size_t)a] = val;
        }
    }

    if (k > 128) free(qidx);
    if (nc > 64) { free(T); free(D); }
    if (heap_i) free(heap_i);
    if (N > 512) { free(pos); free(clo); }
    return 0;
}



