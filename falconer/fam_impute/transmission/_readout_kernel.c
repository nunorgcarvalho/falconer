/* Stage C of `transmission`: OpenMP C readout kernel and one-pass CSC site mixer
 * (transmission/_readout.py binds them; pure-Python variable elimination stays as the
 * reference and fallback for n_cls > 64, elimination width > 16, or FSG_NO_KERNEL=1).
 *
 * Compiled on first use by falconer's build.py (ctypes, openmp=True).
 * Exact double-precision arithmetic (-ffp-contract=off), deterministic across thread counts.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define RO_MAX_N 64
#define RO_MAX_WIDTH 16
#define RO_MAX_Q 16

typedef int32_t i32;
typedef int64_t i64;
typedef uint64_t u64;

static void *rxmalloc(size_t n) { return malloc(n ? n : 1); }
static void *rxcalloc(size_t n, size_t m) { return calloc(n ? n : 1, m ? m : 1); }

/* ---------------------------------------------------------------------------------------- */
/* Direct one-pass CSC site mixer (`_site_mix`)                                             */
/* SNPs in `snps[0..ns-1]` are strictly increasing, so duplicate (snp, cid) entries from    */
/* up to 4 sites (k0, k1, kl, kr) are detected in O(1) via `last_snp[cid]` with zero        */
/* sorting and zero CSR -> sum_duplicates() -> CSC thrashing.                               */

i64 ro_site_mix_csc_count(
    i64 K, const i64 *site_ptr, const i64 *site_cid,
    i64 ns, const i64 *snps,
    const i64 *k0, const i64 *k1, const double *t,
    const i64 *kl, const i64 *kr, const double *wl, const double *wr,
    i64 nk, i64 *indptr)
{
    memset(indptr, 0, sizeof(i64) * (size_t)(nk + 1));
    if (ns <= 0 || K <= 0 || nk <= 0) return 0;
    i64 *last_snp = (i64 *)rxmalloc(sizeof(i64) * (size_t)nk);
    for (i64 c = 0; c < nk; c++) last_snp[c] = -1;
    i64 ks[4];
    double ws[4];
    for (i64 idx = 0; idx < ns; idx++) {
        i64 s = snps[idx];
        double wls = wl[s], wrs = wr[s], wn = 1.0 - wls - wrs, ts = t[s];
        ks[0] = k0[s]; ws[0] = wn * (1.0 - ts);
        ks[1] = k1[s]; ws[1] = wn * ts;
        ks[2] = kl[s]; ws[2] = wls;
        ks[3] = kr[s]; ws[3] = wrs;
        for (int a = 0; a < 4; a++) {
            if (!(ws[a] > 0.0)) continue;
            i64 st = ks[a];
            i64 p0 = site_ptr[st], p1 = site_ptr[st + 1];
            for (i64 p = p0; p < p1; p++) {
                i64 c = site_cid[p];
                if (last_snp[c] != s) {
                    last_snp[c] = s;
                    indptr[c + 1]++;
                }
            }
        }
    }
    free(last_snp);
    for (i64 c = 0; c < nk; c++) indptr[c + 1] += indptr[c];
    return indptr[nk];
}

void ro_site_mix_csc_fill(
    i64 K, const i64 *site_ptr, const i64 *site_cid, const double *site_w,
    i64 ns, const i64 *snps,
    const i64 *k0, const i64 *k1, const double *t,
    const i64 *kl, const i64 *kr, const double *wl, const double *wr,
    i64 nk, const i64 *indptr, i64 *indices, double *data)
{
    if (ns <= 0 || K <= 0 || nk <= 0) return;
    i64 *last_snp = (i64 *)rxmalloc(sizeof(i64) * (size_t)nk);
    i64 *last_pos = (i64 *)rxmalloc(sizeof(i64) * (size_t)nk);
    i64 *col_pos = (i64 *)rxmalloc(sizeof(i64) * (size_t)nk);
    for (i64 c = 0; c < nk; c++) { last_snp[c] = -1; last_pos[c] = -1; col_pos[c] = indptr[c]; }
    i64 ks[4];
    double ws[4];
    for (i64 idx = 0; idx < ns; idx++) {
        i64 s = snps[idx];
        double wls = wl[s], wrs = wr[s], wn = 1.0 - wls - wrs, ts = t[s];
        ks[0] = k0[s]; ws[0] = wn * (1.0 - ts);
        ks[1] = k1[s]; ws[1] = wn * ts;
        ks[2] = kl[s]; ws[2] = wls;
        ks[3] = kr[s]; ws[3] = wrs;
        for (int a = 0; a < 4; a++) {
            double ew = ws[a];
            if (!(ew > 0.0)) continue;
            i64 st = ks[a];
            i64 p0 = site_ptr[st], p1 = site_ptr[st + 1];
            for (i64 p = p0; p < p1; p++) {
                i64 c = site_cid[p];
                double val = ew * site_w[p];
                if (last_snp[c] != s) {
                    i64 pos = col_pos[c]++;
                    indices[pos] = s;
                    data[pos] = val;
                    last_snp[c] = s;
                    last_pos[c] = pos;
                } else {
                    data[last_pos[c]] += val;
                }
            }
        }
    }
    free(last_snp); free(last_pos); free(col_pos);
}

/* ---------------------------------------------------------------------------------------- */
/* Precompiled binary variable-elimination plan per configuration                           */

typedef struct {
    i32 tab_off;              /* offset of hit factor's table in thread-local pool */
    int8_t n_vars;            /* number of variables in this factor (1..16) */
    int8_t v_bit;             /* bit index of eliminated var inside this factor (-1 in final) */
    int8_t out_pos[RO_MAX_WIDTH]; /* for each var j != v_bit, its bit pos in output mask */
} hit_fac_t;

typedef struct {
    int8_t n_out;             /* number of remaining vars in output table (0..15) */
    int8_t n_hit;             /* number of hit factors */
    i32 dst_off;              /* output table offset in pool (unused if n_out == 0) */
    hit_fac_t *hits;
} elim_step_t;

typedef struct {
    i32 obs_p;                /* person index in 0..n_obs-1 */
    int8_t kind;              /* 0='u', 1='l', 2='s' */
    int8_t transp;            /* 1 if a > b */
    i32 target_idx;           /* class a (for self-edge) or edge index e (for binary edge) */
} obs_bind_t;

typedef struct {
    int ok;
    int n_cls;                /* founder classes (<= RO_MAX_N) */
    int n_edges;              /* distinct undirected binary edges */
    int n_self, n_bin;
    obs_bind_t *self_obs;
    obs_bind_t *bin_obs;
    int n_steps;
    elim_step_t *steps;
    int nq;                   /* number of query classes (0..RO_MAX_Q) */
    int n_rem;                /* remaining factors entering final joint over Q */
    hit_fac_t *rem;
    i32 pool_size;            /* doubles needed for intermediate tables */
    i32 joint_off;            /* offset of J[1 << nq] in pool */
    /* local bit positions in Q (0..nq-1, or -1 if absent in this config) */
    int8_t *qp_ba, *qp_bb;    /* n_qp */
    int has_couple_c;
    int8_t ma, mb, fa, fb;
    int8_t *prob_nq;          /* n_prob (0, 1, or 2) */
    int8_t *prob_q;           /* n_prob * 8 */
} cfg_plan_t;

static void cfg_plan_free(cfg_plan_t *P) {
    if (!P) return;
    free(P->self_obs); free(P->bin_obs);
    if (P->steps) {
        for (int i = 0; i < P->n_steps; i++) free(P->steps[i].hits);
        free(P->steps);
    }
    free(P->rem);
    free(P->qp_ba); free(P->qp_bb);
    free(P->prob_nq); free(P->prob_q);
    memset(P, 0, sizeof(*P));
}

static inline int popcnt64(u64 x) { return __builtin_popcountll(x); }

/* Compile greedy binary variable elimination plan for configuration `c`.
 * Returns 1 on success, 0 if n_cls > RO_MAX_N, nq > RO_MAX_Q, or max width > RO_MAX_WIDTH. */
static int compile_cfg_plan(
    cfg_plan_t *P, int n_cls, int n_obs,
    const int8_t *obs_kind, const int16_t *obs_a, const int16_t *obs_b,
    int n_qp, const int16_t *qp_a, const int16_t *qp_b,
    int has_couple, int mo_qp, int fa_qp,
    int n_prob, const int8_t *prob_nq, const int16_t *prob_q)
{
    memset(P, 0, sizeof(*P));
    if (n_cls < 0 || n_cls > RO_MAX_N) return 0;
    P->n_cls = n_cls;

    /* 1. Identify query classes Q (sorted) */
    u64 qmask = 0ULL;
    for (int p = 0; p < n_qp; p++) {
        if (qp_a[p] >= 0) qmask |= (1ULL << qp_a[p]);
        if (qp_b[p] >= 0) qmask |= (1ULL << qp_b[p]);
    }
    for (int ch = 0; ch < n_prob; ch++) {
        int nqc = prob_nq[ch];
        for (int r = 0; r < nqc; r++) {
            for (int u = 0; u < 4; u++) {
                int16_t cl = prob_q[ch * 8 + r * 4 + u];
                if (cl >= 0) qmask |= (1ULL << cl);
            }
        }
    }
    int nq = popcnt64(qmask);
    if (nq > RO_MAX_Q) return 0;
    P->nq = nq;
    int8_t cls_to_q[RO_MAX_N];
    for (int i = 0; i < RO_MAX_N; i++) cls_to_q[i] = -1;
    {
        int qi = 0;
        for (int v = 0; v < n_cls; v++) {
            if ((qmask >> v) & 1ULL) cls_to_q[v] = (int8_t)(qi++);
        }
    }

    P->qp_ba = (int8_t *)rxmalloc((size_t)(n_qp + 1));
    P->qp_bb = (int8_t *)rxmalloc((size_t)(n_qp + 1));
    for (int p = 0; p < n_qp; p++) {
        P->qp_ba[p] = qp_a[p] >= 0 ? cls_to_q[qp_a[p]] : -1;
        P->qp_bb[p] = qp_b[p] >= 0 ? cls_to_q[qp_b[p]] : -1;
    }
    P->has_couple_c = (has_couple && mo_qp >= 0 && fa_qp >= 0 &&
                       P->qp_ba[mo_qp] >= 0 && P->qp_ba[fa_qp] >= 0);
    if (P->has_couple_c) {
        P->ma = P->qp_ba[mo_qp]; P->mb = P->qp_bb[mo_qp];
        P->fa = P->qp_ba[fa_qp]; P->fb = P->qp_bb[fa_qp];
    }
    P->prob_nq = (int8_t *)rxmalloc((size_t)(n_prob + 1));
    P->prob_q = (int8_t *)rxmalloc((size_t)(n_prob * 8 + 1));
    for (int ch = 0; ch < n_prob; ch++) {
        int nqc = P->has_couple_c ? prob_nq[ch] : 0;
        P->prob_nq[ch] = (int8_t)nqc;
        for (int r = 0; r < nqc; r++) {
            for (int u = 0; u < 4; u++) {
                P->prob_q[ch * 8 + r * 4 + u] = cls_to_q[prob_q[ch * 8 + r * 4 + u]];
            }
        }
    }

    /* 2. Collect self-edges and deduplicated undirected binary edges */
    int n_self = 0, n_bin = 0;
    for (int p = 0; p < n_obs; p++) {
        if (obs_kind[p] < 0) continue;
        if (obs_a[p] == obs_b[p]) n_self++; else n_bin++;
    }
    P->n_self = n_self; P->n_bin = n_bin;
    P->self_obs = (obs_bind_t *)rxmalloc(sizeof(obs_bind_t) * (size_t)(n_self + 1));
    P->bin_obs = (obs_bind_t *)rxmalloc(sizeof(obs_bind_t) * (size_t)(n_bin + 1));
    int ea[RO_MAX_N * RO_MAX_N], eb[RO_MAX_N * RO_MAX_N];
    int n_edges = 0;
    int is = 0, ib = 0;
    for (int p = 0; p < n_obs; p++) {
        if (obs_kind[p] < 0) continue;
        int a = obs_a[p], b = obs_b[p];
        if (a == b) {
            P->self_obs[is].obs_p = p;
            P->self_obs[is].kind = obs_kind[p];
            P->self_obs[is].transp = 0;
            P->self_obs[is].target_idx = a;
            is++;
        } else {
            int u = a < b ? a : b, v = a < b ? b : a, tr = a > b ? 1 : 0;
            int e = -1;
            for (int k = 0; k < n_edges; k++) {
                if (ea[k] == u && eb[k] == v) { e = k; break; }
            }
            if (e < 0) { e = n_edges++; ea[e] = u; eb[e] = v; }
            P->bin_obs[ib].obs_p = p;
            P->bin_obs[ib].kind = obs_kind[p];
            P->bin_obs[ib].transp = (int8_t)tr;
            P->bin_obs[ib].target_idx = e;
            ib++;
        }
    }
    P->n_edges = n_edges;

    /* 3. Build active factor list: unary 0..n_cls-1, binary n_cls..n_cls+n_edges-1 */
    int max_facs = n_cls + n_edges + n_cls + 4;
    u64 *fmask = (u64 *)rxmalloc(sizeof(u64) * (size_t)max_facs);
    int8_t *fnv = (int8_t *)rxmalloc((size_t)max_facs);
    int8_t *fvars = (int8_t *)rxmalloc((size_t)max_facs * RO_MAX_WIDTH);
    i32 *foff = (i32 *)rxmalloc(sizeof(i32) * (size_t)max_facs);
    uint8_t *fact = (uint8_t *)rxmalloc((size_t)max_facs);
    int nf = 0;
    i32 pool = 0;
    for (int v = 0; v < n_cls; v++) {
        fmask[nf] = 1ULL << v;
        fnv[nf] = 1;
        fvars[nf * RO_MAX_WIDTH] = (int8_t)v;
        foff[nf] = pool; pool += 2;
        fact[nf] = 1;
        nf++;
    }
    for (int e = 0; e < n_edges; e++) {
        fmask[nf] = (1ULL << ea[e]) | (1ULL << eb[e]);
        fnv[nf] = 2;
        fvars[nf * RO_MAX_WIDTH + 0] = (int8_t)ea[e];
        fvars[nf * RO_MAX_WIDTH + 1] = (int8_t)eb[e];
        foff[nf] = pool; pool += 4;
        fact[nf] = 1;
        nf++;
    }

    /* 4. Greedy elimination of non-query classes */
    u64 elim_mask = (n_cls == 64 ? ~0ULL : ((1ULL << n_cls) - 1ULL)) & ~qmask;
    int n_elim = popcnt64(elim_mask);
    P->steps = (elim_step_t *)rxcalloc((size_t)(n_elim + 1), sizeof(elim_step_t));
    int n_steps = 0;
    int ok = 1;
    while (elim_mask) {
        int best = -1, bsz = 1000;
        for (int v = 0; v < n_cls; v++) {
            if (!((elim_mask >> v) & 1ULL)) continue;
            u64 u = 0ULL;
            for (int f = 0; f < nf; f++) if (fact[f] && ((fmask[f] >> v) & 1ULL)) u |= fmask[f];
            int sz = popcnt64(u);
            if (sz < bsz) { bsz = sz; best = v; }
        }
        elim_mask &= ~(1ULL << best);
        int hits[256], nh = 0;
        u64 allm = 0ULL;
        for (int f = 0; f < nf; f++) {
            if (fact[f] && ((fmask[f] >> best) & 1ULL)) {
                if (nh >= 256) { ok = 0; break; }
                hits[nh++] = f;
                allm |= fmask[f];
            }
        }
        if (!ok) break;
        if (nh == 0) continue;
        int n_all = popcnt64(allm);
        if (n_all > RO_MAX_WIDTH) { ok = 0; break; }
        u64 outm = allm & ~(1ULL << best);
        int n_out = n_all - 1;
        int outv[RO_MAX_WIDTH];
        int8_t cls_to_out[RO_MAX_N];
        for (int i = 0; i < RO_MAX_N; i++) cls_to_out[i] = -1;
        {
            int oi = 0;
            for (int v = 0; v < n_cls; v++) {
                if ((outm >> v) & 1ULL) { cls_to_out[v] = (int8_t)oi; outv[oi++] = v; }
            }
        }
        elim_step_t *st = &P->steps[n_steps++];
        st->n_out = (int8_t)n_out;
        st->n_hit = (int8_t)nh;
        st->hits = (hit_fac_t *)rxcalloc((size_t)nh, sizeof(hit_fac_t));
        for (int h = 0; h < nh; h++) {
            int f = hits[h];
            fact[f] = 0;
            hit_fac_t *hf = &st->hits[h];
            hf->tab_off = foff[f];
            hf->n_vars = fnv[f];
            hf->v_bit = -1;
            for (int j = 0; j < fnv[f]; j++) {
                int u = fvars[f * RO_MAX_WIDTH + j];
                if (u == best) { hf->v_bit = (int8_t)j; hf->out_pos[j] = -1; }
                else { hf->out_pos[j] = cls_to_out[u]; }
            }
        }
        if (n_out > 0) {
            st->dst_off = pool;
            pool += (1 << n_out);
            fmask[nf] = outm;
            fnv[nf] = (int8_t)n_out;
            for (int j = 0; j < n_out; j++) fvars[nf * RO_MAX_WIDTH + j] = (int8_t)outv[j];
            foff[nf] = st->dst_off;
            fact[nf] = 1;
            nf++;
        } else {
            st->dst_off = -1;
        }
    }
    P->n_steps = n_steps;

    /* 5. Collect remaining factors over Q */
    if (ok) {
        int n_rem = 0;
        for (int f = 0; f < nf; f++) if (fact[f]) n_rem++;
        P->n_rem = n_rem;
        P->rem = (hit_fac_t *)rxcalloc((size_t)(n_rem + 1), sizeof(hit_fac_t));
        int ri = 0;
        for (int f = 0; f < nf; f++) {
            if (!fact[f]) continue;
            hit_fac_t *hf = &P->rem[ri++];
            hf->tab_off = foff[f];
            hf->n_vars = fnv[f];
            hf->v_bit = -1;
            for (int j = 0; j < fnv[f]; j++) {
                hf->out_pos[j] = cls_to_q[fvars[f * RO_MAX_WIDTH + j]];
            }
        }
        P->joint_off = pool;
        pool += (1 << nq);
        P->pool_size = pool;
    }

    free(fmask); free(fnv); free(fvars); free(foff); free(fact);
    P->ok = ok;
    if (!ok) cfg_plan_free(P);
    return ok;
}

/* ---------------------------------------------------------------------------------------- */
/* Per-SNP edge factors and single-config evaluation                                        */

/* Compute 4-double factor F[0..3] for person p at SNP s under kind (0='u', 1='l', 2='s'):
 * index = x_A + 2 * x_B -> F[0]=(0,0), F[1]=(1,0), F[2]=(0,1), F[3]=(1,1). */
static inline void fill_edge_one(
    int kind, int8_t g, int8_t h0, int8_t h1, double r, double eps, double *F)
{
    if (g < 0) {
        F[0] = 1.0; F[1] = 1.0; F[2] = 1.0; F[3] = 1.0;
        return;
    }
    double p_eq = 1.0 - eps, p_ne = 0.5 * eps;
    double e0 = (g == 0) ? p_eq : p_ne;
    double e1 = (g == 1) ? p_eq : p_ne;
    double e2 = (g == 2) ? p_eq : p_ne;
    F[0] = e0; F[1] = e1; F[2] = e1; F[3] = e2;
    if (kind != 0 && h0 >= 0 && h1 >= 0 && h0 != h1) {
        double p10 = (h0 == 1) ? (1.0 - r) : r;
        F[1] = p_eq * p10;
        F[2] = p_eq * (1.0 - p10);
        F[0] = 0.25 * eps;
        F[3] = 0.25 * eps;
    }
}

/* Evaluate one configuration plan `P` at one SNP given:
 *   f_snp: allele frequency
 *   F_u, F_l, F_s: per-person (n_obs * 4) edge factors for kinds 'u', 'l', 's'
 *   tilt_snp: NULL or 9 doubles (3x3 log-factor over (G_M, G_F))
 *   pool: thread-local scratch buffer (>= P->pool_size doubles)
 * Outputs:
 *   returns 1 if Z > 0 (valid), 0 if impossible (Z == 0)
 *   *out_logz = log(Z) + scale
 *   p1[0..nq-1] = P(x_{Q[j]} = 1)
 *   p11[0..nq*nq-1] = P(x_{Q[i]} = 1 & x_{Q[j]} = 1) */
static int eval_one_cfg(
    const cfg_plan_t *P, double f_snp,
    const double *F_u, const double *F_l, const double *F_s,
    const double *tilt_snp, double *pool,
    double *out_logz, double *p1, double *p11)
{
    int n_cls = P->n_cls, n_edges = P->n_edges;
    double q0 = 1.0 - f_snp, q1 = f_snp;
    /* 1. Initialize unary tables (priors + self-edges) */
    for (int v = 0; v < n_cls; v++) {
        pool[2 * v] = q0;
        pool[2 * v + 1] = q1;
    }
    for (int i = 0; i < P->n_self; i++) {
        const obs_bind_t *ob = &P->self_obs[i];
        const double *F = (ob->kind == 0 ? F_u : (ob->kind == 1 ? F_l : F_s)) + 4 * ob->obs_p;
        int v = ob->target_idx;
        pool[2 * v] *= F[0];
        pool[2 * v + 1] *= F[3];
    }
    /* 2. Initialize binary edge tables */
    double *ebase = pool + 2 * n_cls;
    for (int e = 0; e < n_edges; e++) {
        double *E = ebase + 4 * e;
        E[0] = 1.0; E[1] = 1.0; E[2] = 1.0; E[3] = 1.0;
    }
    for (int i = 0; i < P->n_bin; i++) {
        const obs_bind_t *ob = &P->bin_obs[i];
        const double *F = (ob->kind == 0 ? F_u : (ob->kind == 1 ? F_l : F_s)) + 4 * ob->obs_p;
        double *E = ebase + 4 * ob->target_idx;
        if (!ob->transp) {
            E[0] *= F[0]; E[1] *= F[1]; E[2] *= F[2]; E[3] *= F[3];
        } else {
            E[0] *= F[0]; E[1] *= F[2]; E[2] *= F[1]; E[3] *= F[3];
        }
    }

    /* 3. Execute variable elimination steps */
    double scale = 0.0;
    for (int si = 0; si < P->n_steps; si++) {
        const elim_step_t *st = &P->steps[si];
        int n_out = st->n_out, nh = st->n_hit;
        int n_om = 1 << n_out;
        double *dst = n_out > 0 ? (pool + st->dst_off) : NULL;
        double mx = 0.0;
        /* Fast path: unary isolated variable (n_out == 0, nh == 1) */
        if (n_out == 0 && nh == 1) {
            const double *t0 = pool + st->hits[0].tab_off;
            double s = t0[0] + t0[1];
            if (!(s > 0.0)) return 0;
            scale += log(s);
            continue;
        }
        /* Fast path: degree-1 elimination (n_out == 1, nh == 2: unary(v) + binary(u, v)) */
        if (n_out == 1 && nh == 2 && st->hits[0].n_vars == 1 && st->hits[1].n_vars == 2) {
            const double *u0 = pool + st->hits[0].tab_off;
            const double *b1 = pool + st->hits[1].tab_off;
            double a0 = u0[0], a1 = u0[1];
            double v0, v1;
            if (st->hits[1].v_bit == 0) {
                /* b1 indexed by v + 2*u */
                v0 = a0 * b1[0] + a1 * b1[1];
                v1 = a0 * b1[2] + a1 * b1[3];
            } else {
                /* b1 indexed by u + 2*v */
                v0 = a0 * b1[0] + a1 * b1[2];
                v1 = a0 * b1[1] + a1 * b1[3];
            }
            mx = v0 > v1 ? v0 : v1;
            if (!(mx > 0.0)) return 0;
            double inv = 1.0 / mx;
            dst[0] = v0 * inv;
            dst[1] = v1 * inv;
            scale += log(mx);
            continue;
        }
        /* General step (n_out <= 15) */
        for (int om = 0; om < n_om; om++) {
            double p0 = 1.0, p1v = 1.0;
            for (int h = 0; h < nh; h++) {
                const hit_fac_t *hf = &st->hits[h];
                const double *tab = pool + hf->tab_off;
                int nv = hf->n_vars, vb = hf->v_bit;
                int idx0 = 0;
                if (nv == 2) {
                    int uj = 1 - vb;
                    idx0 = ((om >> hf->out_pos[uj]) & 1) << uj;
                } else if (nv > 2) {
                    for (int j = 0; j < nv; j++) {
                        if (j != vb) idx0 |= ((om >> hf->out_pos[j]) & 1) << j;
                    }
                }
                p0 *= tab[idx0];
                p1v *= tab[idx0 | (1 << vb)];
            }
            double val = p0 + p1v;
            if (n_out > 0) dst[om] = val;
            if (val > mx) mx = val;
        }
        if (!(mx > 0.0)) return 0;
        scale += log(mx);
        if (n_out > 0) {
            double inv = 1.0 / mx;
            for (int om = 0; om < n_om; om++) dst[om] *= inv;
        }
    }

    /* 4. Final joint J over Q (size 1 << nq) */
    int nq = P->nq, n_cells = 1 << nq;
    double *J = pool + P->joint_off;
    for (int cell = 0; cell < n_cells; cell++) J[cell] = 1.0;
    for (int h = 0; h < P->n_rem; h++) {
        const hit_fac_t *hf = &P->rem[h];
        const double *tab = pool + hf->tab_off;
        int nv = hf->n_vars;
        if (nv == 1) {
            int b0 = hf->out_pos[0];
            double t0 = tab[0], t1 = tab[1];
            for (int cell = 0; cell < n_cells; cell++) J[cell] *= ((cell >> b0) & 1) ? t1 : t0;
        } else if (nv == 2) {
            int b0 = hf->out_pos[0], b1 = hf->out_pos[1];
            for (int cell = 0; cell < n_cells; cell++) {
                int idx = ((cell >> b0) & 1) | (((cell >> b1) & 1) << 1);
                J[cell] *= tab[idx];
            }
        } else {
            for (int cell = 0; cell < n_cells; cell++) {
                int idx = 0;
                for (int j = 0; j < nv; j++) idx |= ((cell >> hf->out_pos[j]) & 1) << j;
                J[cell] *= tab[idx];
            }
        }
    }

    /* 5. Optional kinship tilt over (G_M, G_F) */
    if (tilt_snp && P->has_couple_c) {
        int ma = P->ma, mb = P->mb, fa = P->fa, fb = P->fb;
        double lmx = -INFINITY;
        for (int cell = 0; cell < n_cells; cell++) {
            int gm = ((cell >> ma) & 1) + ((cell >> mb) & 1);
            int gf = ((cell >> fa) & 1) + ((cell >> fb) & 1);
            double lt = tilt_snp[gm * 3 + gf];
            if (lt > lmx) lmx = lt;
        }
        for (int cell = 0; cell < n_cells; cell++) {
            int gm = ((cell >> ma) & 1) + ((cell >> mb) & 1);
            int gf = ((cell >> fa) & 1) + ((cell >> fb) & 1);
            J[cell] *= exp(tilt_snp[gm * 3 + gf] - lmx);
        }
        scale += lmx;
    }

    /* 6. Normalize J and compute single-bit p1[i] and pairwise p11[i, j] */
    double Z = 0.0;
    for (int cell = 0; cell < n_cells; cell++) Z += J[cell];
    if (!(Z > 0.0)) return 0;
    *out_logz = log(Z) + scale;
    double invZ = 1.0 / Z;
    for (int i = 0; i < nq; i++) p1[i] = 0.0;
    for (int i = 0; i < nq * nq; i++) p11[i] = 0.0;
    for (int cell = 0; cell < n_cells; cell++) {
        double pr = J[cell] * invZ;
        if (pr == 0.0) continue;
        unsigned int m = (unsigned int)cell;
        while (m) {
            int i = __builtin_ctz(m);
            m &= m - 1;
            p1[i] += pr;
            p11[i * nq + i] += pr;
            unsigned int m2 = m;
            while (m2) {
                int j = __builtin_ctz(m2);
                m2 &= m2 - 1;
                p11[i * nq + j] += pr;
                p11[j * nq + i] += pr;
            }
        }
    }
    return 1;
}

/* Shared context passed to per-SNP evaluator */
typedef struct {
    i64 m;
    int n_obs, n_cfg, n_qp, has_couple, mo_qp, fa_qp, n_prob;
    const int8_t *G;          /* n_obs * m */
    const int8_t *H;          /* NULL or n_obs * m * 2 */
    const double *f;          /* m */
    double error;
    double site_err_scalar;
    const double *site_err;   /* NULL or n_obs * m */
    const uint8_t *has_sp;    /* NULL or n_obs */
    const double *side_post;  /* NULL or n_obs * m */
    const double *tilt;       /* NULL or m * 9 */
    const uint8_t *need_kind; /* n_obs: bitmask of kinds (1='u', 2='l', 4='s') used across configs */
    const cfg_plan_t *plans;
    /* outputs */
    int8_t *status;
    double *log_lik;
    i64 *n_configs;
    double *out_m1;           /* n_qp * m */
    double *out_m2;           /* n_qp * m */
    double *out_mf;           /* m (if has_couple) */
    double *out_al;           /* n_prob * 4 * m (if has_couple && n_prob) */
} ro_ctx_t;

static inline void compute_snp_edges(
    const ro_ctx_t *C, i64 s, double *F_u, double *F_l, double *F_s)
{
    i64 m = C->m;
    int n_obs = C->n_obs;
    double eps = C->error;
    for (int p = 0; p < n_obs; p++) {
        uint8_t nk = C->need_kind[p];
        if (!nk) continue;
        int8_t g = C->G[(i64)p * m + s];
        int8_t h0 = -1, h1 = -1;
        if (C->H && (nk & 6)) {
            const int8_t *hp = C->H + ((i64)p * m + s) * 2;
            h0 = hp[0]; h1 = hp[1];
        }
        if (nk & 1) fill_edge_one(0, g, -1, -1, 0.0, eps, F_u + 4 * p);
        if (nk & 2) {
            double eta = C->site_err ? C->site_err[(i64)p * m + s] : C->site_err_scalar;
            fill_edge_one(1, g, h0, h1, eta, eps, F_l + 4 * p);
        }
        if (nk & 4) {
            double eta = C->site_err ? C->site_err[(i64)p * m + s] : C->site_err_scalar;
            double qm = (C->has_sp && C->has_sp[p]) ? C->side_post[(i64)p * m + s] : 0.5;
            double r = 1.0 - (qm * (1.0 - eta) + (1.0 - qm) * eta);
            fill_edge_one(2, g, h0, h1, r, eps, F_s + 4 * p);
        }
    }
}

static inline void write_nan_snp(const ro_ctx_t *C, i64 s, int8_t st, i64 nc) {
    i64 m = C->m;
    C->status[s] = st;
    C->log_lik[s] = NAN;
    C->n_configs[s] = nc;
    for (int p = 0; p < C->n_qp; p++) {
        C->out_m1[(i64)p * m + s] = NAN;
        C->out_m2[(i64)p * m + s] = NAN;
    }
    if (C->has_couple) {
        C->out_mf[s] = NAN;
        for (int ch = 0; ch < C->n_prob; ch++) {
            for (int u = 0; u < 4; u++) C->out_al[((i64)ch * 4 + u) * m + s] = NAN;
        }
    }
}

/* Write moments of a SINGLE config directly (weight-1.0 / single-config fast path: zero
 * log-sum-exp, zero mixture buffers!) */
static inline void eval_single_cfg_snp(
    const ro_ctx_t *C, i64 s, i64 cid, double w,
    const double *F_u, const double *F_l, const double *F_s,
    double *pool, i64 *imp_cnt)
{
    i64 m = C->m;
    const cfg_plan_t *P = &C->plans[cid];
    const double *tilt_s = C->tilt ? (C->tilt + s * 9) : NULL;
    double logz = -INFINITY;
    double p1[RO_MAX_Q], p11[RO_MAX_Q * RO_MAX_Q];
    if (!eval_one_cfg(P, C->f[s], F_u, F_l, F_s, tilt_s, pool, &logz, p1, p11)) {
        (*imp_cnt)++;
        write_nan_snp(C, s, 2, 1);
        return;
    }
    C->status[s] = 0;
    C->n_configs[s] = 1;
    if (w >= 1e-300) {
        C->log_lik[s] = logz;
    } else {
        C->log_lik[s] = logz + log(1e-300) - (w > 0.0 ? log(w) : 0.0);
    }
    int nq = P->nq;
    for (int p = 0; p < C->n_qp; p++) {
        int ba = P->qp_ba[p], bb = P->qp_bb[p];
        if (ba < 0) {
            C->out_m1[(i64)p * m + s] = NAN;
            C->out_m2[(i64)p * m + s] = NAN;
        } else {
            double e1 = p1[ba] + p1[bb];
            double e2 = e1 + 2.0 * p11[ba * nq + bb];
            C->out_m1[(i64)p * m + s] = e1;
            C->out_m2[(i64)p * m + s] = e2;
        }
    }
    if (C->has_couple) {
        if (!P->has_couple_c) {
            C->out_mf[s] = NAN;
            for (int ch = 0; ch < C->n_prob; ch++)
                for (int u = 0; u < 4; u++) C->out_al[((i64)ch * 4 + u) * m + s] = NAN;
        } else {
            int ma = P->ma, mb = P->mb, fa = P->fa, fb = P->fb;
            C->out_mf[s] = p11[ma * nq + fa] + p11[ma * nq + fb]
                         + p11[mb * nq + fa] + p11[mb * nq + fb];
            for (int ch = 0; ch < C->n_prob; ch++) {
                int nqc = P->prob_nq[ch];
                if (nqc == 0) {
                    for (int u = 0; u < 4; u++) C->out_al[((i64)ch * 4 + u) * m + s] = NAN;
                } else if (nqc == 1) {
                    const int8_t *qq = P->prob_q + ch * 8;
                    for (int u = 0; u < 4; u++) C->out_al[((i64)ch * 4 + u) * m + s] = p1[qq[u]];
                } else {
                    const int8_t *qq = P->prob_q + ch * 8;
                    for (int u = 0; u < 4; u++) {
                        C->out_al[((i64)ch * 4 + u) * m + s] = 0.5 * (p1[qq[u]] + p1[qq[4 + u]]);
                    }
                }
            }
        }
    }
}

/* Thread-local scratch for multi-config mixture at one SNP */
typedef struct {
    i64 cap_k;
    double *logp;
    double *m1_buf;           /* cap_k * n_qp */
    double *m2_buf;           /* cap_k * n_qp */
    double *mf_buf;           /* cap_k */
    double *al_buf;           /* cap_k * n_prob * 4 */
    double *acc_m1, *acc_m2, *acc_al;
    uint8_t *bad_qp, *bad_prob;
} mix_ws_t;

static void mix_ws_init(mix_ws_t *W, int n_qp, int n_prob) {
    memset(W, 0, sizeof(*W));
    W->acc_m1 = (double *)rxmalloc(sizeof(double) * (size_t)(n_qp + 1));
    W->acc_m2 = (double *)rxmalloc(sizeof(double) * (size_t)(n_qp + 1));
    W->acc_al = (double *)rxmalloc(sizeof(double) * (size_t)(n_prob * 4 + 1));
    W->bad_qp = (uint8_t *)rxmalloc((size_t)(n_qp + 1));
    W->bad_prob = (uint8_t *)rxmalloc((size_t)(n_prob + 1));
}
static void mix_ws_free(mix_ws_t *W) {
    free(W->logp); free(W->m1_buf); free(W->m2_buf); free(W->mf_buf); free(W->al_buf);
    free(W->acc_m1); free(W->acc_m2); free(W->acc_al); free(W->bad_qp); free(W->bad_prob);
    memset(W, 0, sizeof(*W));
}
static void mix_ws_ensure(mix_ws_t *W, i64 k, int n_qp, int n_prob, int has_couple) {
    if (k <= W->cap_k) return;
    i64 ck = k < 32 ? 32 : k + k / 2;
    W->logp = (double *)realloc(W->logp, sizeof(double) * (size_t)ck);
    W->m1_buf = (double *)realloc(W->m1_buf, sizeof(double) * (size_t)(ck * (n_qp ? n_qp : 1)));
    W->m2_buf = (double *)realloc(W->m2_buf, sizeof(double) * (size_t)(ck * (n_qp ? n_qp : 1)));
    if (has_couple) {
        W->mf_buf = (double *)realloc(W->mf_buf, sizeof(double) * (size_t)ck);
        if (n_prob) {
            W->al_buf = (double *)realloc(W->al_buf, sizeof(double) * (size_t)(ck * n_prob * 4));
        }
    }
    W->cap_k = ck;
}

static void eval_multi_cfg_snp(
    const ro_ctx_t *C, i64 s, i64 k, const i64 *cids, const double *ws,
    const double *F_u, const double *F_l, const double *F_s,
    double *pool, mix_ws_t *MW, i64 *imp_cnt)
{
    if (k == 0) { write_nan_snp(C, s, 1, 0); return; }
    if (k == 1) { eval_single_cfg_snp(C, s, cids[0], ws[0], F_u, F_l, F_s, pool, imp_cnt); return; }
    int n_qp = C->n_qp, n_prob = C->n_prob, hc = C->has_couple;
    i64 m = C->m;
    mix_ws_ensure(MW, k, n_qp, n_prob, hc);
    const double *tilt_s = C->tilt ? (C->tilt + s * 9) : NULL;
    double p1[RO_MAX_Q], p11[RO_MAX_Q * RO_MAX_Q];
    double mx = -INFINITY, wsum = 0.0;
    for (i64 i = 0; i < k; i++) {
        double wi = ws[i];
        wsum += wi;
        const cfg_plan_t *P = &C->plans[cids[i]];
        double logz = -INFINITY;
        if (!eval_one_cfg(P, C->f[s], F_u, F_l, F_s, tilt_s, pool, &logz, p1, p11)) {
            (*imp_cnt)++;
            MW->logp[i] = -INFINITY;
            continue;
        }
        double lp = logz + log(wi > 1e-300 ? wi : 1e-300);
        MW->logp[i] = lp;
        if (lp > mx) mx = lp;
        int nq = P->nq;
        double *m1i = MW->m1_buf + i * n_qp, *m2i = MW->m2_buf + i * n_qp;
        for (int p = 0; p < n_qp; p++) {
            int ba = P->qp_ba[p], bb = P->qp_bb[p];
            if (ba < 0) { m1i[p] = NAN; m2i[p] = NAN; }
            else {
                double e1 = p1[ba] + p1[bb];
                m1i[p] = e1;
                m2i[p] = e1 + 2.0 * p11[ba * nq + bb];
            }
        }
        if (hc) {
            if (!P->has_couple_c) {
                MW->mf_buf[i] = NAN;
                for (int ch = 0; ch < n_prob; ch++)
                    for (int u = 0; u < 4; u++) MW->al_buf[(i * n_prob + ch) * 4 + u] = NAN;
            } else {
                int ma = P->ma, mb = P->mb, fa = P->fa, fb = P->fb;
                MW->mf_buf[i] = p11[ma * nq + fa] + p11[ma * nq + fb]
                              + p11[mb * nq + fa] + p11[mb * nq + fb];
                for (int ch = 0; ch < n_prob; ch++) {
                    int nqc = P->prob_nq[ch];
                    double *al = MW->al_buf + (i * n_prob + ch) * 4;
                    if (nqc == 0) {
                        for (int u = 0; u < 4; u++) al[u] = NAN;
                    } else if (nqc == 1) {
                        const int8_t *qq = P->prob_q + ch * 8;
                        for (int u = 0; u < 4; u++) al[u] = p1[qq[u]];
                    } else {
                        const int8_t *qq = P->prob_q + ch * 8;
                        for (int u = 0; u < 4; u++) al[u] = 0.5 * (p1[qq[u]] + p1[qq[4 + u]]);
                    }
                }
            }
        }
    }
    if (!isfinite(mx)) { write_nan_snp(C, s, 2, k); return; }
    double tot = 0.0;
    for (i64 i = 0; i < k; i++) {
        double lp = MW->logp[i];
        double pw = isfinite(lp) ? exp(lp - mx) : 0.0;
        MW->logp[i] = pw;
        tot += pw;
    }
    C->status[s] = 0;
    C->n_configs[s] = k;
    C->log_lik[s] = mx + log(tot) - log(wsum > 0.0 ? wsum : 1.0);
    double inv_tot = tot > 0.0 ? (1.0 / tot) : 0.0;
    for (int p = 0; p < n_qp; p++) { MW->acc_m1[p] = 0.0; MW->acc_m2[p] = 0.0; MW->bad_qp[p] = 0; }
    double acc_mf = 0.0;
    uint8_t bad_mf = 0;
    for (int ch = 0; ch < n_prob; ch++) {
        MW->bad_prob[ch] = 0;
        for (int u = 0; u < 4; u++) MW->acc_al[ch * 4 + u] = 0.0;
    }
    for (i64 i = 0; i < k; i++) {
        double pn = MW->logp[i] * inv_tot;
        if (!(pn > 0.0)) continue;
        const double *m1i = MW->m1_buf + i * n_qp, *m2i = MW->m2_buf + i * n_qp;
        for (int p = 0; p < n_qp; p++) {
            if (isfinite(m1i[p])) {
                MW->acc_m1[p] += pn * m1i[p];
                MW->acc_m2[p] += pn * m2i[p];
            } else {
                MW->bad_qp[p] = 1;
            }
        }
        if (hc) {
            if (isfinite(MW->mf_buf[i])) acc_mf += pn * MW->mf_buf[i];
            else bad_mf = 1;
            for (int ch = 0; ch < n_prob; ch++) {
                const double *al = MW->al_buf + (i * n_prob + ch) * 4;
                if (isfinite(al[0])) {
                    for (int u = 0; u < 4; u++) MW->acc_al[ch * 4 + u] += pn * al[u];
                } else {
                    MW->bad_prob[ch] = 1;
                }
            }
        }
    }
    for (int p = 0; p < n_qp; p++) {
        C->out_m1[(i64)p * m + s] = MW->bad_qp[p] ? NAN : MW->acc_m1[p];
        C->out_m2[(i64)p * m + s] = MW->bad_qp[p] ? NAN : MW->acc_m2[p];
    }
    if (hc) {
        C->out_mf[s] = bad_mf ? NAN : acc_mf;
        for (int ch = 0; ch < n_prob; ch++) {
            for (int u = 0; u < 4; u++) {
                C->out_al[((i64)ch * 4 + u) * m + s] = MW->bad_prob[ch] ? NAN : MW->acc_al[ch * 4 + u];
            }
        }
    }
}

/* Compile plans for all configs with used[c] != 0. Returns max pool size, or -1 on fallback. */
static i32 compile_all_plans(
    int n_cfg, const uint8_t *used,
    const i32 *cfg_ncls, int n_obs,
    const int8_t *obs_kind, const int16_t *obs_a, const int16_t *obs_b,
    int n_qp, const int16_t *qp_a, const int16_t *qp_b,
    int has_couple, int mo_qp, int fa_qp,
    int n_prob, const int8_t *prob_nq, const int16_t *prob_q,
    cfg_plan_t *plans, uint8_t *need_kind)
{
    memset(need_kind, 0, (size_t)(n_obs + 1));
    i32 max_pool = 16;
    for (int c = 0; c < n_cfg; c++) {
        if (used && !used[c]) continue;
        const int8_t *okc = obs_kind + (i64)c * n_obs;
        for (int p = 0; p < n_obs; p++) {
            if (okc[p] >= 0) need_kind[p] |= (uint8_t)(1u << okc[p]);
        }
        if (!compile_cfg_plan(
                &plans[c], cfg_ncls[c], n_obs,
                okc, obs_a + (i64)c * n_obs, obs_b + (i64)c * n_obs,
                n_qp, qp_a + (i64)c * n_qp, qp_b + (i64)c * n_qp,
                has_couple, mo_qp, fa_qp,
                n_prob, prob_nq + (i64)c * n_prob, prob_q + (i64)c * n_prob * 8)) {
            return -1;
        }
        if (plans[c].pool_size > max_pool) max_pool = plans[c].pool_size;
    }
    return max_pool;
}

/* Per-SNP configuration weight filtering and renormalization (FALC-A3) */
typedef struct { i64 cid; double w; } ro_cw_t;
static int cmp_ro_cw_desc(const void *x, const void *y) {
    double wa = ((const ro_cw_t *)x)->w, wb = ((const ro_cw_t *)y)->w;
    if (wa > wb) return -1;
    if (wa < wb) return 1;
    i64 a = ((const ro_cw_t *)x)->cid, b = ((const ro_cw_t *)y)->cid;
    return (a > b) - (a < b);
}

static i64 filter_snp_configs(
    i64 k, i64 *cids, double *ws, double min_weight, double max_cum_mass, ro_cw_t *buf)
{
    if (k <= 0) return 0;
    double tot_w = 0.0, max_w = -1.0;
    for (i64 i = 0; i < k; i++) {
        double wi = ws[i];
        if (wi > 0.0) {
            tot_w += wi;
            if (wi > max_w) max_w = wi;
        }
    }
    if (!(tot_w > 0.0)) return 0;
    double thr = (min_weight > 0.0) ? (min_weight * tot_w) : 0.0;
    double eff_min = (max_w >= thr) ? thr : (0.5 * max_w);
    i64 nk = 0;
    for (i64 i = 0; i < k; i++) {
        if (ws[i] >= eff_min && ws[i] > 0.0) {
            buf[nk].cid = cids[i];
            buf[nk].w = ws[i];
            nk++;
        }
    }
    int use_cum = (max_cum_mass > 0.0 && max_cum_mass < 1.0);
    if (use_cum && nk > 1) {
        qsort(buf, (size_t)nk, sizeof(ro_cw_t), cmp_ro_cw_desc);
        double target = max_cum_mass * tot_w;
        double cum = buf[0].w, cut_w = buf[0].w;
        i64 n_sel = 1;
        for (i64 i = 1; i < nk; i++) {
            double wi = buf[i].w;
            if (cum < target) {
                cum += wi;
                cut_w = wi;
                n_sel = i + 1;
            } else if (cut_w - wi <= 1e-11 * cut_w + 1e-13) {
                cum += wi;
                n_sel = i + 1;
            } else {
                break;
            }
        }
        nk = n_sel;
    }
    double kept_sum = 0.0;
    for (i64 i = 0; i < nk; i++) kept_sum += buf[i].w;
    double inv_s = kept_sum > 0.0 ? (1.0 / kept_sum) : 1.0;
    for (i64 i = 0; i < nk; i++) {
        cids[i] = buf[i].cid;
        ws[i] = buf[i].w * inv_s;
    }
    return nk;
}

/* ---------------------------------------------------------------------------------------- */
/* Entry point 1: CSR weights (`read_configs`)                                              */
/* Returns >= 0 (number of impossible config-SNP cells), or -1 if fallback to Python needed */

i64 ro_eval_csr(
    i64 m, int n_obs, int n_cfg, int n_qp,
    int has_couple, int mo_qp, int fa_qp, int n_prob,
    const i32 *cfg_ncls,
    const int8_t *obs_kind, const int16_t *obs_a, const int16_t *obs_b,
    const int16_t *qp_a, const int16_t *qp_b,
    const int8_t *prob_nq, const int16_t *prob_q,
    const i64 *w_ptr, const i64 *w_cid, const double *w_val,
    const int8_t *G, const int8_t *H, const double *f,
    double error, double site_err_scalar, const double *site_err,
    const uint8_t *has_sp, const double *side_post, const double *tilt,
    double min_weight, double max_cum_mass,
    int8_t *status, double *log_lik, i64 *n_configs,
    double *out_m1, double *out_m2, double *out_mf, double *out_al)
{
    uint8_t *used = (uint8_t *)rxcalloc((size_t)(n_cfg + 1), 1);
    i64 nnz = w_ptr[m];
    for (i64 i = 0; i < nnz; i++) used[w_cid[i]] = 1;
    cfg_plan_t *plans = (cfg_plan_t *)rxcalloc((size_t)(n_cfg + 1), sizeof(cfg_plan_t));
    uint8_t *need_kind = (uint8_t *)rxcalloc((size_t)(n_obs + 1), 1);
    i32 max_pool = compile_all_plans(
        n_cfg, used, cfg_ncls, n_obs, obs_kind, obs_a, obs_b,
        n_qp, qp_a, qp_b, has_couple, mo_qp, fa_qp, n_prob, prob_nq, prob_q,
        plans, need_kind);
    free(used);
    if (max_pool < 0) {
        for (int c = 0; c < n_cfg; c++) cfg_plan_free(&plans[c]);
        free(plans); free(need_kind);
        return -1;
    }

    ro_ctx_t C = {
        m, n_obs, n_cfg, n_qp, has_couple, mo_qp, fa_qp, n_prob,
        G, H, f, error, site_err_scalar, site_err, has_sp, side_post, tilt,
        need_kind, plans, status, log_lik, n_configs, out_m1, out_m2, out_mf, out_al
    };

    int do_filter = (min_weight > 0.0) || (max_cum_mass > 0.0 && max_cum_mass < 1.0);
    i64 total_imp = 0;
    #pragma omp parallel reduction(+:total_imp)
    {
        double *pool = (double *)rxmalloc(sizeof(double) * (size_t)max_pool);
        double *F_u = (double *)rxmalloc(sizeof(double) * (size_t)(4 * (n_obs + 1)));
        double *F_l = (double *)rxmalloc(sizeof(double) * (size_t)(4 * (n_obs + 1)));
        double *F_s = (double *)rxmalloc(sizeof(double) * (size_t)(4 * (n_obs + 1)));
        mix_ws_t MW;
        mix_ws_init(&MW, n_qp, n_prob);
        i64 *loc_cids = do_filter ? (i64 *)rxmalloc(sizeof(i64) * (size_t)(n_cfg + 1)) : NULL;
        double *loc_ws = do_filter ? (double *)rxmalloc(sizeof(double) * (size_t)(n_cfg + 1)) : NULL;
        ro_cw_t *filt_buf = do_filter ? (ro_cw_t *)rxmalloc(sizeof(ro_cw_t) * (size_t)(n_cfg + 1)) : NULL;
        i64 loc_imp = 0;

        #pragma omp for schedule(static)
        for (i64 s = 0; s < m; s++) {
            i64 p0 = w_ptr[s], p1 = w_ptr[s + 1], k = p1 - p0;
            if (k == 0) {
                write_nan_snp(&C, s, 1, 0);
                continue;
            }
            compute_snp_edges(&C, s, F_u, F_l, F_s);
            if (k == 1) {
                eval_single_cfg_snp(&C, s, w_cid[p0], w_val[p0], F_u, F_l, F_s, pool, &loc_imp);
            } else if (do_filter) {
                memcpy(loc_cids, w_cid + p0, sizeof(i64) * (size_t)k);
                memcpy(loc_ws, w_val + p0, sizeof(double) * (size_t)k);
                i64 kf = filter_snp_configs(k, loc_cids, loc_ws, min_weight, max_cum_mass, filt_buf);
                eval_multi_cfg_snp(&C, s, kf, loc_cids, loc_ws, F_u, F_l, F_s, pool, &MW, &loc_imp);
            } else {
                eval_multi_cfg_snp(&C, s, k, w_cid + p0, w_val + p0, F_u, F_l, F_s, pool, &MW, &loc_imp);
            }
        }

        total_imp += loc_imp;
        mix_ws_free(&MW);
        free(pool); free(F_u); free(F_l); free(F_s);
        free(loc_cids); free(loc_ws); free(filt_buf);
    }

    for (int c = 0; c < n_cfg; c++) cfg_plan_free(&plans[c]);
    free(plans); free(need_kind);
    return total_imp;
}

/* ---------------------------------------------------------------------------------------- */
/* Entry point 2: Direct site-interpolated chromosome readout (`read_chrom` / `impute_block`) */
/* Skips sparse weight matrix construction completely and fast-paths weight-1.0 intervals!  */

i64 ro_eval_chrom(
    i64 m, int n_obs, int n_cfg, int n_qp,
    int has_couple, int mo_qp, int fa_qp, int n_prob,
    const i32 *cfg_ncls,
    const int8_t *obs_kind, const int16_t *obs_a, const int16_t *obs_b,
    const int16_t *qp_a, const int16_t *qp_b,
    const int8_t *prob_nq, const int16_t *prob_q,
    i64 K, const i64 *site_ptr, const i64 *site_cid, const double *site_w,
    const uint8_t *has_snp, const i64 *k0, const i64 *k1, const double *t,
    int has_soft, const i64 *kl, const i64 *kr, const double *wl, const double *wr,
    const int8_t *G, const int8_t *H, const double *f,
    double error, double site_err_scalar, const double *site_err,
    const uint8_t *has_sp, const double *side_post, const double *tilt,
    double min_weight, double max_cum_mass,
    int8_t *status, double *log_lik, i64 *n_configs,
    double *out_m1, double *out_m2, double *out_mf, double *out_al)
{
    uint8_t *used = (uint8_t *)rxcalloc((size_t)(n_cfg + 1), 1);
    i64 tot_site = K > 0 ? site_ptr[K] : 0;
    for (i64 i = 0; i < tot_site; i++) used[site_cid[i]] = 1;
    cfg_plan_t *plans = (cfg_plan_t *)rxcalloc((size_t)(n_cfg + 1), sizeof(cfg_plan_t));
    uint8_t *need_kind = (uint8_t *)rxcalloc((size_t)(n_obs + 1), 1);
    i32 max_pool = compile_all_plans(
        n_cfg, used, cfg_ncls, n_obs, obs_kind, obs_a, obs_b,
        n_qp, qp_a, qp_b, has_couple, mo_qp, fa_qp, n_prob, prob_nq, prob_q,
        plans, need_kind);
    free(used);
    if (max_pool < 0) {
        for (int c = 0; c < n_cfg; c++) cfg_plan_free(&plans[c]);
        free(plans); free(need_kind);
        return -1;
    }

    ro_ctx_t C = {
        m, n_obs, n_cfg, n_qp, has_couple, mo_qp, fa_qp, n_prob,
        G, H, f, error, site_err_scalar, site_err, has_sp, side_post, tilt,
        need_kind, plans, status, log_lik, n_configs, out_m1, out_m2, out_mf, out_al
    };

    int do_filter = (min_weight > 0.0) || (max_cum_mass > 0.0 && max_cum_mass < 1.0);
    i64 total_imp = 0;
    #pragma omp parallel reduction(+:total_imp)
    {
        double *pool = (double *)rxmalloc(sizeof(double) * (size_t)max_pool);
        double *F_u = (double *)rxmalloc(sizeof(double) * (size_t)(4 * (n_obs + 1)));
        double *F_l = (double *)rxmalloc(sizeof(double) * (size_t)(4 * (n_obs + 1)));
        double *F_s = (double *)rxmalloc(sizeof(double) * (size_t)(4 * (n_obs + 1)));
        mix_ws_t MW;
        mix_ws_init(&MW, n_qp, n_prob);
        /* thread-local O(1) site-merge table */
        i32 *pos_of = (i32 *)rxmalloc(sizeof(i32) * (size_t)(n_cfg + 1));
        for (int c = 0; c < n_cfg; c++) pos_of[c] = -1;
        i64 *loc_cids = (i64 *)rxmalloc(sizeof(i64) * (size_t)(n_cfg + 1));
        double *loc_ws = (double *)rxmalloc(sizeof(double) * (size_t)(n_cfg + 1));
        ro_cw_t *filt_buf = do_filter ? (ro_cw_t *)rxmalloc(sizeof(ro_cw_t) * (size_t)(n_cfg + 1)) : NULL;
        i64 loc_imp = 0;

        #pragma omp for schedule(static)
        for (i64 s = 0; s < m; s++) {
            if (!has_snp[s] || K <= 0) {
                write_nan_snp(&C, s, 1, 0);
                continue;
            }
            double wls = has_soft ? wl[s] : 0.0;
            double wrs = has_soft ? wr[s] : 0.0;
            double wn = 1.0 - wls - wrs;
            double ts = t[s];
            i64 s0 = k0[s], s1 = k1[s];

            /* Weight-1.0 / single-config interval fast path */
            if (!(wls > 0.0) && !(wrs > 0.0) && wn > 0.0) {
                i64 p0a = site_ptr[s0], p0b = site_ptr[s0 + 1];
                i64 p1a = site_ptr[s1], p1b = site_ptr[s1 + 1];
                if (p0b - p0a == 1 && (s0 == s1 || ts == 0.0 ||
                                       (p1b - p1a == 1 && site_cid[p0a] == site_cid[p1a]))) {
                    i64 cid = site_cid[p0a];
                    double w = (s0 == s1 || ts == 0.0)
                        ? wn * site_w[p0a]
                        : wn * ((1.0 - ts) * site_w[p0a] + ts * site_w[p1a]);
                    compute_snp_edges(&C, s, F_u, F_l, F_s);
                    eval_single_cfg_snp(&C, s, cid, w, F_u, F_l, F_s, pool, &loc_imp);
                    continue;
                }
                if (ts == 1.0 && p1b - p1a == 1) {
                    compute_snp_edges(&C, s, F_u, F_l, F_s);
                    eval_single_cfg_snp(&C, s, site_cid[p1a], wn * site_w[p1a], F_u, F_l, F_s,
                                        pool, &loc_imp);
                    continue;
                }
            }

            /* General 1..4 site merge on thread-local stack */
            i64 ks[4] = { s0, s1, has_soft ? kl[s] : 0, has_soft ? kr[s] : 0 };
            double ews[4] = { wn * (1.0 - ts), wn * ts, wls, wrs };
            i64 k = 0;
            for (int a = 0; a < 4; a++) {
                double ew = ews[a];
                if (!(ew > 0.0)) continue;
                i64 st = ks[a];
                i64 pa = site_ptr[st], pb = site_ptr[st + 1];
                for (i64 p = pa; p < pb; p++) {
                    i64 c = site_cid[p];
                    i32 idx = pos_of[c];
                    if (idx < 0) {
                        pos_of[c] = (i32)k;
                        loc_cids[k] = c;
                        loc_ws[k] = ew * site_w[p];
                        k++;
                    } else {
                        loc_ws[idx] += ew * site_w[p];
                    }
                }
            }
            for (i64 i = 0; i < k; i++) pos_of[loc_cids[i]] = -1;
            if (do_filter && k > 1) {
                k = filter_snp_configs(k, loc_cids, loc_ws, min_weight, max_cum_mass, filt_buf);
            }
            if (k == 0) {
                write_nan_snp(&C, s, 1, 0);
                continue;
            }
            compute_snp_edges(&C, s, F_u, F_l, F_s);
            eval_multi_cfg_snp(&C, s, k, loc_cids, loc_ws, F_u, F_l, F_s, pool, &MW, &loc_imp);
        }

        total_imp += loc_imp;
        mix_ws_free(&MW);
        free(pool); free(F_u); free(F_l); free(F_s);
        free(pos_of); free(loc_cids); free(loc_ws); free(filt_buf);
    }

    for (int c = 0; c < n_cfg; c++) cfg_plan_free(&plans[c]);
    free(plans); free(need_kind);
    return total_imp;
}
