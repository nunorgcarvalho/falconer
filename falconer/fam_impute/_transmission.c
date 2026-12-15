/* Stage B's transmission kernels (transmission/_kernel.py binds them; the pure-Python
 * methods of transmission/_states.py and _lumped.py are the reference).  Compiled on first
 * use by falconer's build.py (ctypes), like falconer's other C kernels; FSG_NO_KERNEL=1 (all
 * kernels) or _kernel.use_kernel(False) (this one) runs the Python path instead.
 *
 *   K1  tm_splan_new / tm_cursor_new / tm_query / tm_fetch: the memoized, resumable search
 *   K2  tm_consistent, tm_check_moves (incremental), tm_closure (+ tm_closure_fetch),
 *       tm_pair_codes
 *   K3  tm_enum (the plain search with a partition observation: the lumped chain's class
 *       listing)
 *   K4  tm_class_rows (class key rows), tm_ctab_new / tm_class_ids (class ids)
 *   K5-K7 (TM-7) tm_jump (the chain's breakpoint step), tm_mapidx / tm_flip_entries /
 *       tm_closure_fetch_sorted (the hidden moves' bookkeeping), tm_unique
 *   K9  (TM-7) tm_nb_new / tm_nb_ids: the lumped chain's neighbors and their class ids
 *   K10 (TM-7) tm_coo_csr / tm_uexp / tm_uexp_io: the hidden moves' matrix exponential
 *       applied to vectors by uniformization
 *   K11 (TM-7) tm_hidden: a whole hidden step (closure, sorted states, generator, sources)
 *   K12 (TM-7) tm_prune: the chain's pruning decision, exactly as the numpy code
 *
 * States are W little-endian uint64 words (W <= MAXW).  K1 to K9 equal falconer's Python
 * exactly: the same states in the same order, the same step counts (the memo and the
 * incremental checks change no output), with only integer and bit operations.  K10 is the one
 * floating-point kernel: plain C (no BLAS, -ffp-contract=off), so the same on every CPU; it
 * makes no decision (pruning stays in Python; _chain.py, "CPU-robust pruning").
 * Single-threaded; no globals besides constants.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAXW 16
#define OWN 0
#define PIN 1
#define MEMO_MAX_LEAVES 64
#define MEMO_MAX_ENTRIES 1000000
#ifndef MEMO_ADAPT
#define MEMO_ADAPT 1               /* stop using the memo at a depth where it rarely hits */
#endif
#ifndef MEMO_MIN_STEPS
#define MEMO_MIN_STEPS 256          /* smaller subtrees are cheaper to redo than to look up */
#endif

typedef int32_t i32;
typedef int64_t i64;
typedef uint64_t u64;

static inline int getbit(const u64 *s, int b) { return (int)((s[b >> 6] >> (b & 63)) & 1u); }

static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); return p; }
static void *xcalloc(size_t n, size_t m) { return calloc(n ? n : 1, m ? m : 1); }

/* ---------------------------------------------------------------------------------------- */
/* the plan                                                                                  */

enum { F_SRC_KIND, F_SRC_ARG, F_SRC_BIT, F_OBS_NODE, F_OBS_POS, F_SBIT, F_PAIR_A, F_PAIR_B,
       F_PAIR_KIND, F_PAIR_OF, F_GRP_BITS_PTR, F_GRP_BITS, F_GRP_LATER, F_RW_PTR, F_RW, F_RAW,
       F_LATER_PTR, F_LATER_GRP, F_ORDER, F_UNIT_PTR, F_UNIT_BITS, F_ORIENT_BITS, F_NEED_AL_PTR,
       F_NEED_AL, F_NEED_IDS_PTR, F_NEED_IDS, F_NEED_BITS_PTR, F_NEED_BITS, F_PAIR_ORDER,
       F_N_BELOW, F_TARGETS, NFIELDS };

typedef struct {
    int n, B, W, NF, no, P, E, G, nt, nori;
    i32 *blob;
    i32 *f[NFIELDS];
    i32 len[NFIELDS];
    u64 *ev;                     /* E*W */
    /* derived */
    i32 *bstart, *blen, *bpos;   /* per node: observed people placed before (positions) */
    int8_t *blab;
    u64 resolve_bits[MAXW];      /* bits `resolve` reads */
    /* incremental moves: per event */
    i32 *aff_ptr, *aff;          /* affected nodes (topological) */
    uint8_t *affm;               /* E*n: node affected by event */
    i32 *aobs_ptr, *aobs;        /* affected observed positions */
    uint8_t *aobsm;              /* E*no */
    i32 *tp_ptr, *tp;            /* pairs touching an affected observed position */
    uint8_t *ev_res;             /* event flips a bit resolve reads */
} plan_t;

#define SRC_KIND(p, v, u) ((p)->f[F_SRC_KIND][2 * (v) + (u)])
#define SRC_ARG(p, v, u) ((p)->f[F_SRC_ARG][2 * (v) + (u)])
#define SRC_BIT(p, v, u) ((p)->f[F_SRC_BIT][2 * (v) + (u)])

void tm_plan_free(plan_t *p) {
    if (!p) return;
    free(p->blob); free(p->ev); free(p->bstart); free(p->blen); free(p->bpos); free(p->blab);
    free(p->aff_ptr); free(p->aff); free(p->affm); free(p->aobs_ptr); free(p->aobs);
    free(p->aobsm); free(p->tp_ptr); free(p->tp); free(p->ev_res);
    free(p);
}

/* hdr: n, B, W, NF, no, P, E, G, nt, then NFIELDS offsets, then NFIELDS lengths */
plan_t *tm_plan_new(const i32 *hdr, const i32 *blob, i64 blob_len, const u64 *ev) {
    plan_t *p = (plan_t *)xcalloc(1, sizeof(plan_t));
    p->n = hdr[0]; p->B = hdr[1]; p->W = hdr[2]; p->NF = hdr[3]; p->no = hdr[4]; p->P = hdr[5];
    p->E = hdr[6]; p->G = hdr[7]; p->nt = hdr[8];
    if (p->W > MAXW) { free(p); return NULL; }
    p->blob = (i32 *)xmalloc(sizeof(i32) * (size_t)blob_len);
    memcpy(p->blob, blob, sizeof(i32) * (size_t)blob_len);
    for (int k = 0; k < NFIELDS; k++) { p->f[k] = p->blob + hdr[9 + k]; p->len[k] = hdr[9 + NFIELDS + k]; }
    p->nori = p->len[F_ORIENT_BITS];
    int n = p->n, W = p->W, no = p->no, E = p->E;
    p->ev = (u64 *)xmalloc(sizeof(u64) * (size_t)E * W);
    memcpy(p->ev, ev, sizeof(u64) * (size_t)E * W);
    /* before lists */
    p->bstart = (i32 *)xcalloc(n, sizeof(i32)); p->blen = (i32 *)xcalloc(n, sizeof(i32));
    p->bpos = (i32 *)xcalloc((size_t)no * no + 1, sizeof(i32));
    p->blab = (int8_t *)xcalloc((size_t)no * no + 1, 1);
    {
        i32 *done = (i32 *)xcalloc(no + 1, sizeof(i32)); int8_t *dl = (int8_t *)xcalloc(no + 1, 1);
        int nd = 0, at = 0;
        for (int d = 0; d < n; d++) {
            int v = p->f[F_ORDER][d];
            int j = p->f[F_OBS_POS][v];
            if (j < 0) continue;
            p->bstart[v] = at; p->blen[v] = nd;
            for (int q = 0; q < nd; q++) { p->bpos[at + q] = done[q]; p->blab[at + q] = dl[q]; }
            at += nd;
            done[nd] = j; dl[nd] = p->f[F_SBIT][v] != -2; nd++;
        }
        free(done); free(dl);
    }
    /* bits resolve reads */
    memset(p->resolve_bits, 0, sizeof(p->resolve_bits));
    for (int g = 0; g < p->G; g++) {
        for (int k = p->f[F_GRP_BITS_PTR][g]; k < p->f[F_GRP_BITS_PTR][g + 1]; k++) {
            int b = p->f[F_GRP_BITS][k]; p->resolve_bits[b >> 6] |= 1ULL << (b & 63);
            for (int r = p->f[F_RW_PTR][k]; r < p->f[F_RW_PTR][k + 1]; r++) {
                const i32 *rw = p->f[F_RW] + 6 * r;
                if (rw[2] >= 0) p->resolve_bits[rw[2] >> 6] |= 1ULL << (rw[2] & 63);
                if (rw[5] >= 0) p->resolve_bits[rw[5] >> 6] |= 1ULL << (rw[5] & 63);
            }
        }
    }
    /* per node side: the bits its founder id depends on (outside resolve) */
    u64 *dep = (u64 *)xcalloc((size_t)n * 2 * W, sizeof(u64));
    for (int v = 0; v < n; v++)
        for (int u = 0; u < 2; u++) {
            u64 *dd = dep + ((size_t)v * 2 + u) * W;
            int k = SRC_KIND(p, v, u), a = SRC_ARG(p, v, u);
            if (k == OWN) continue;
            if (k == PIN) { memcpy(dd, dep + (size_t)a * 2 * W, sizeof(u64) * W); continue; }
            for (int w = 0; w < W; w++) dd[w] = dep[((size_t)a * 2) * W + w] | dep[((size_t)a * 2 + 1) * W + w];
            int b = SRC_BIT(p, v, u); dd[b >> 6] |= 1ULL << (b & 63);
        }
    p->aff_ptr = (i32 *)xcalloc(E + 1, sizeof(i32)); p->aobs_ptr = (i32 *)xcalloc(E + 1, sizeof(i32));
    p->tp_ptr = (i32 *)xcalloc(E + 1, sizeof(i32));
    p->affm = (uint8_t *)xcalloc((size_t)E * n, 1); p->aobsm = (uint8_t *)xcalloc((size_t)E * no, 1);
    p->ev_res = (uint8_t *)xcalloc(E, 1);
    i64 naff = 0, nao = 0, ntp = 0;
    for (int e = 0; e < E; e++) {
        const u64 *m = p->ev + (size_t)e * W;
        for (int w = 0; w < W; w++) if (m[w] & p->resolve_bits[w]) p->ev_res[e] = 1;
        for (int v = 0; v < n; v++) {
            int hit = 0;
            for (int w = 0; w < W; w++) if ((dep[((size_t)v * 2) * W + w] | dep[((size_t)v * 2 + 1) * W + w]) & m[w]) hit = 1;
            if (hit) { p->affm[(size_t)e * n + v] = 1; naff++; }
        }
        for (int j = 0; j < no; j++) {
            int v = p->f[F_OBS_NODE][j], sb = p->f[F_SBIT][v];
            if (p->affm[(size_t)e * n + v] || (sb >= 0 && ((m[sb >> 6] >> (sb & 63)) & 1))) { p->aobsm[(size_t)e * no + j] = 1; nao++; }
        }
        for (int q = 0; q < p->P; q++)
            if (p->aobsm[(size_t)e * no + p->f[F_PAIR_A][q]] || p->aobsm[(size_t)e * no + p->f[F_PAIR_B][q]]) ntp++;
    }
    p->aff = (i32 *)xmalloc(sizeof(i32) * (naff + 1)); p->aobs = (i32 *)xmalloc(sizeof(i32) * (nao + 1));
    p->tp = (i32 *)xmalloc(sizeof(i32) * (ntp + 1));
    naff = nao = ntp = 0;
    for (int e = 0; e < E; e++) {
        for (int v = 0; v < n; v++) if (p->affm[(size_t)e * n + v]) p->aff[naff++] = v;
        p->aff_ptr[e + 1] = (i32)naff;
        for (int j = 0; j < no; j++) if (p->aobsm[(size_t)e * no + j]) p->aobs[nao++] = j;
        p->aobs_ptr[e + 1] = (i32)nao;
        for (int q = 0; q < p->P; q++)
            if (p->aobsm[(size_t)e * no + p->f[F_PAIR_A][q]] || p->aobsm[(size_t)e * no + p->f[F_PAIR_B][q]]) p->tp[ntp++] = q;
        p->tp_ptr[e + 1] = (i32)ntp;
    }
    free(dep);
    return p;
}

/* ---------------------------------------------------------------------------------------- */
/* alleles, ids, codes                                                                       */

static inline int pair_code_kind(int kind, i32 A0, i32 A1, i32 B0, i32 B1) {
    switch (kind) {
    case 0: return (A0 == B0) + 2 * (A0 == B1) + 4 * (A1 == B0) + 8 * (A1 == B1);
    case 1: return (A0 == B0) + (A0 == B1) + 3 * ((A1 == B0) + (A1 == B1));
    case 2: return (B0 == A0) + (B0 == A1) + 3 * ((B1 == A0) + (B1 == A1));
    default:
        if (A0 == A1) { int c = (B0 == A0) + (B1 == A0); return c < 2 ? c : 2; }
        { int c0 = (B0 == A0) | (B1 == A0), c1 = (B0 == A1) | (B1 == A1); return c0 + c1; }
    }
}

/* falconer StateSpace.resolve for one state: F (NF), returns valid */
static int resolve(const plan_t *p, const u64 *s, i32 *F) {
    int valid = 1;
    for (int i = 0; i < p->NF; i++) F[i] = i;
    for (int g = 0; g < p->G; g++) {
        int b0 = p->f[F_GRP_BITS_PTR][g], b1 = p->f[F_GRP_BITS_PTR][g + 1], on = 0;
        for (int k = b0; k < b1; k++) {
            if (!getbit(s, p->f[F_GRP_BITS][k])) continue;
            on++;
            for (int r = p->f[F_RW_PTR][k]; r < p->f[F_RW_PTR][k + 1]; r++) {
                const i32 *rw = p->f[F_RW] + 6 * r;
                int sl = rw[1] ^ (rw[2] >= 0 ? getbit(s, rw[2]) : 0);
                int se = rw[4] ^ (rw[5] >= 0 ? getbit(s, rw[5]) : 0);
                int lr = p->f[F_RAW][2 * rw[0] + sl], er = p->f[F_RAW][2 * rw[3] + se];
                i32 nw = F[er], cur = F[lr];
                if (cur != lr && cur != nw) valid = 0;
                F[lr] = nw;
            }
        }
        if (on > 1) valid = 0;
    }
    return valid;
}

/* every node's alleles (F NULL: no links) */
static void alleles(const plan_t *p, const u64 *s, const i32 *F, i32 *al) {
    for (int v = 0; v < p->n; v++)
        for (int u = 0; u < 2; u++) {
            int k = SRC_KIND(p, v, u), a = SRC_ARG(p, v, u);
            al[2 * v + u] = k == OWN ? (F ? F[a] : a) : (k == PIN ? al[2 * a] : al[2 * a + getbit(s, SRC_BIT(p, v, u))]);
        }
}

static inline void obs_id(const plan_t *p, const u64 *s, const i32 *al, int j, i32 *h) {
    int v = p->f[F_OBS_NODE][j], sb = p->f[F_SBIT][v];
    if (sb >= 0 && !getbit(s, sb)) { h[0] = al[2 * v + 1]; h[1] = al[2 * v]; }
    else { h[0] = al[2 * v]; h[1] = al[2 * v + 1]; }
}

/* constrained pairs ordered as falconer's full check: nonzero codes first (stable) */
static int order_pairs(const plan_t *p, const int8_t *codes, i32 *out) {
    int k = 0;
    for (int q = 0; q < p->P; q++) if (codes[q] > 0) out[k++] = q;
    for (int q = 0; q < p->P; q++) if (codes[q] == 0) out[k++] = q;
    return k;
}

typedef struct { i32 *F, *al, *ids; } scratch_t;

static int consistent1(const plan_t *p, const u64 *s, const int8_t *codes, const i32 *cord, int nc, scratch_t *sc) {
    const i32 *F = NULL;
    if (p->G) { if (!resolve(p, s, sc->F)) return 0; F = sc->F; }
    alleles(p, s, F, sc->al);
    for (int j = 0; j < p->no; j++) obs_id(p, s, sc->al, j, sc->ids + 2 * j);
    for (int t = 0; t < nc; t++) {
        int q = cord[t];
        const i32 *A = sc->ids + 2 * p->f[F_PAIR_A][q], *B = sc->ids + 2 * p->f[F_PAIR_B][q];
        if (pair_code_kind(p->f[F_PAIR_KIND][q], A[0], A[1], B[0], B[1]) != codes[q]) return 0;
    }
    return 1;
}

static void scratch_init(const plan_t *p, scratch_t *sc) {
    sc->F = (i32 *)xmalloc(sizeof(i32) * (p->NF + 1));
    sc->al = (i32 *)xmalloc(sizeof(i32) * (2 * p->n + 1));
    sc->ids = (i32 *)xmalloc(sizeof(i32) * (2 * p->no + 1));
}
static void scratch_free(scratch_t *sc) { free(sc->F); free(sc->al); free(sc->ids); }

/* K2a */
void tm_consistent(const plan_t *p, const u64 *X, i64 k, const int8_t *codes, uint8_t *ok) {
    i32 *cord = (i32 *)xmalloc(sizeof(i32) * (p->P + 1));
    int nc = order_pairs(p, codes, cord);
    scratch_t sc; scratch_init(p, &sc);
    for (i64 i = 0; i < k; i++) ok[i] = (uint8_t)consistent1(p, X + i * p->W, codes, cord, nc, &sc);
    free(cord); scratch_free(&sc);
}

/* ---------------------------------------------------------------------------------------- */
/* incremental single-event checks (K2b, closure)                                             */

typedef struct {
    const plan_t *p;
    const int8_t *codes;
    i32 *cord; int nc;            /* full-check order */
    i32 *dpairs; int nd;          /* constrained pairs whose code differs from prev */
    i32 *ep_ptr, *ep;             /* per event: its constrained pairs (nonzero first), built lazily */
    uint8_t *ep_done;
    i32 *dn_ptr, *dn;             /* per event: changed pairs it does not touch */
    i32 *eptmp;
    /* per source: alleles, ids, valid; computed lazily */
    i64 nsrc;
    i32 *sal, *sids;
    int8_t *sval;                 /* -1 not computed */
    scratch_t sc;
    i32 *nal, *nids;              /* candidate scratch */
} mover_t;

static void mover_init(mover_t *m, const plan_t *p, const int8_t *codes, const int8_t *prev) {
    memset(m, 0, sizeof(*m));
    m->p = p; m->codes = codes;
    m->cord = (i32 *)xmalloc(sizeof(i32) * (p->P + 1));
    m->nc = order_pairs(p, codes, m->cord);
    m->dpairs = (i32 *)xmalloc(sizeof(i32) * (p->P + 1));
    if (prev) for (int q = 0; q < p->P; q++) if (codes[q] >= 0 && prev[q] != codes[q]) m->dpairs[m->nd++] = q;
    m->ep_ptr = (i32 *)xcalloc((size_t)p->E * 2 + 2, sizeof(i32));
    m->dn_ptr = (i32 *)xcalloc((size_t)p->E * 2 + 2, sizeof(i32));
    m->ep_done = (uint8_t *)xcalloc(p->E + 1, 1);
    m->ep = NULL; m->dn = NULL;
    m->eptmp = (i32 *)xmalloc(sizeof(i32) * (p->P + 1));
    scratch_init(p, &m->sc);
    m->nal = (i32 *)xmalloc(sizeof(i32) * (2 * p->n + 1));
    m->nids = (i32 *)xmalloc(sizeof(i32) * (2 * p->no + 1));
}

static void mover_sources(mover_t *m, i64 nsrc) {
    const plan_t *p = m->p;
    free(m->sal); free(m->sids); free(m->sval);
    m->nsrc = nsrc;
    m->sal = (i32 *)xmalloc(sizeof(i32) * (size_t)(nsrc * 2 * p->n + 1));
    m->sids = (i32 *)xmalloc(sizeof(i32) * (size_t)(nsrc * 2 * p->no + 1));
    m->sval = (int8_t *)xmalloc((size_t)nsrc + 1);
    memset(m->sval, -1, (size_t)nsrc + 1);
}

static void mover_free(mover_t *m) {
    free(m->cord); free(m->dpairs); free(m->ep_ptr); free(m->dn_ptr); free(m->ep_done);
    free(m->ep); free(m->dn); free(m->eptmp); free(m->sal); free(m->sids); free(m->sval);
    scratch_free(&m->sc); free(m->nal); free(m->nids);
}

/* per-event pair lists live in growable arrays: ep_ptr[2e], ep_ptr[2e+1] = start, count */
static void mover_event(mover_t *m, int e) {
    if (m->ep_done[e]) return;
    const plan_t *p = m->p;
    int k = 0;
    /* touched constrained pairs, nonzero codes first */
    for (int t = p->tp_ptr[e]; t < p->tp_ptr[e + 1]; t++) { int q = p->tp[t]; if (m->codes[q] > 0) m->eptmp[k++] = q; }
    for (int t = p->tp_ptr[e]; t < p->tp_ptr[e + 1]; t++) { int q = p->tp[t]; if (m->codes[q] == 0) m->eptmp[k++] = q; }
    i64 at = m->ep_ptr[2 * p->E];             /* used length kept in the last slot */
    m->ep = (i32 *)realloc(m->ep, sizeof(i32) * (size_t)(at + k + 1));
    memcpy(m->ep + at, m->eptmp, sizeof(i32) * k);
    m->ep_ptr[2 * e] = (i32)at; m->ep_ptr[2 * e + 1] = k; m->ep_ptr[2 * p->E] = (i32)(at + k);
    /* changed pairs the event does not touch */
    int kd = 0;
    for (int t = 0; t < m->nd; t++) {
        int q = m->dpairs[t];
        if (!(p->aobsm[(size_t)e * p->no + p->f[F_PAIR_A][q]] || p->aobsm[(size_t)e * p->no + p->f[F_PAIR_B][q]])) m->eptmp[kd++] = q;
    }
    i64 ad = m->dn_ptr[2 * p->E];
    m->dn = (i32 *)realloc(m->dn, sizeof(i32) * (size_t)(ad + kd + 1));
    memcpy(m->dn + ad, m->eptmp, sizeof(i32) * kd);
    m->dn_ptr[2 * e] = (i32)ad; m->dn_ptr[2 * e + 1] = kd; m->dn_ptr[2 * p->E] = (i32)(ad + kd);
    m->ep_done[e] = 1;
}

static void mover_source(mover_t *m, i64 si, const u64 *s) {
    if (m->sval[si] >= 0) return;
    const plan_t *p = m->p;
    i32 *al = m->sal + si * 2 * p->n, *ids = m->sids + si * 2 * p->no;
    const i32 *F = NULL;
    int valid = 1;
    if (p->G) { valid = resolve(p, s, m->sc.F); F = m->sc.F; }
    alleles(p, s, F, al);
    for (int j = 0; j < p->no; j++) obs_id(p, s, al, j, ids + 2 * j);
    m->sval[si] = (int8_t)valid;
}

/* candidate t = src ^ ev[e]; the source (index si, state s) matches prev */
static int mover_check(mover_t *m, i64 si, const u64 *s, int e, const u64 *t) {
    const plan_t *p = m->p;
    if (p->G && p->ev_res[e]) return consistent1(p, t, m->codes, m->cord, m->nc, &m->sc);
    mover_source(m, si, s);
    if (!m->sval[si]) return 0;
    mover_event(m, e);
    const i32 *sal = m->sal + si * 2 * p->n, *sids = m->sids + si * 2 * p->no;
    /* changed pairs it does not reach keep the source's code */
    for (int c = 0; c < m->dn_ptr[2 * e + 1]; c++) {
        int q = m->dn[m->dn_ptr[2 * e] + c];
        const i32 *A = sids + 2 * p->f[F_PAIR_A][q], *B = sids + 2 * p->f[F_PAIR_B][q];
        if (pair_code_kind(p->f[F_PAIR_KIND][q], A[0], A[1], B[0], B[1]) != m->codes[q]) return 0;
    }
    int ne = m->ep_ptr[2 * e + 1];
    if (!ne) return 1;
    /* recompute the affected nodes (topological), then the affected observed ids */
    const uint8_t *am = p->affm + (size_t)e * p->n;
    i32 *nal = m->nal;
    for (int x = p->aff_ptr[e]; x < p->aff_ptr[e + 1]; x++) {
        int v = p->aff[x];
        for (int u = 0; u < 2; u++) {
            int k = SRC_KIND(p, v, u), a = SRC_ARG(p, v, u);
            if (k == OWN) { nal[2 * v + u] = sal[2 * v + u]; continue; }
            const i32 *pa = am[a] ? nal + 2 * a : sal + 2 * a;
            nal[2 * v + u] = k == PIN ? pa[0] : pa[getbit(t, SRC_BIT(p, v, u))];
        }
    }
    const uint8_t *om = p->aobsm + (size_t)e * p->no;
    i32 *nids = m->nids;
    for (int x = p->aobs_ptr[e]; x < p->aobs_ptr[e + 1]; x++) {
        int j = p->aobs[x], v = p->f[F_OBS_NODE][j];
        obs_id(p, t, am[v] ? nal : sal, j, nids + 2 * j);
    }
    for (int c = 0; c < ne; c++) {
        int q = m->ep[m->ep_ptr[2 * e] + c];
        int a = p->f[F_PAIR_A][q], b = p->f[F_PAIR_B][q];
        const i32 *A = om[a] ? nids + 2 * a : sids + 2 * a, *B = om[b] ? nids + 2 * b : sids + 2 * b;
        if (pair_code_kind(p->f[F_PAIR_KIND][q], A[0], A[1], B[0], B[1]) != m->codes[q]) return 0;
    }
    return 1;
}

/* K2b */
void tm_check_moves(const plan_t *p, const u64 *src, i64 m_src, const i64 *src_idx, const i64 *ev,
                    i64 k, const int8_t *codes, const int8_t *prev, uint8_t *ok) {
    mover_t m; mover_init(&m, p, codes, prev);
    mover_sources(&m, m_src);
    u64 t[MAXW];
    int W = p->W;
    for (i64 i = 0; i < k; i++) {
        const u64 *s = src + src_idx[i] * W, *mk = p->ev + ev[i] * W;
        for (int w = 0; w < W; w++) t[w] = s[w] ^ mk[w];
        ok[i] = (uint8_t)mover_check(&m, src_idx[i], s, (int)ev[i], t);
    }
    mover_free(&m);
}

/* ---------------------------------------------------------------------------------------- */
/* a hash set of states with a tag                                                           */

typedef struct {
    int W;
    i64 n, cap_states;            /* states stored */
    u64 *st;                      /* n*W */
    uint8_t *tag;
    i64 tcap;                     /* table slots (power of 2) */
    i64 *slot;                    /* -1 empty, else state index */
} hset_t;

static inline u64 hmix(u64 x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return x;
}
static inline u64 hstate(const u64 *s, int W) {
    u64 h = 0x9e3779b97f4a7c15ULL;
    for (int w = 0; w < W; w++) h = hmix(h ^ s[w]) + (u64)w;
    return h;
}
static void hs_init(hset_t *h, int W, i64 hint) {
    h->W = W; h->n = 0; h->cap_states = hint < 16 ? 16 : hint;
    h->st = (u64 *)xmalloc(sizeof(u64) * (size_t)h->cap_states * W);
    h->tag = (uint8_t *)xmalloc((size_t)h->cap_states);
    h->tcap = 32; while (h->tcap < 2 * h->cap_states) h->tcap <<= 1;
    h->slot = (i64 *)xmalloc(sizeof(i64) * (size_t)h->tcap);
    memset(h->slot, -1, sizeof(i64) * (size_t)h->tcap);
}
static void hs_free(hset_t *h) { free(h->st); free(h->tag); free(h->slot); }
static void hs_rehash(hset_t *h) {
    h->tcap <<= 1;
    free(h->slot);
    h->slot = (i64 *)xmalloc(sizeof(i64) * (size_t)h->tcap);
    memset(h->slot, -1, sizeof(i64) * (size_t)h->tcap);
    i64 mask = h->tcap - 1;
    for (i64 i = 0; i < h->n; i++) {
        i64 q = (i64)(hstate(h->st + i * h->W, h->W) & (u64)mask);
        while (h->slot[q] >= 0) q = (q + 1) & mask;
        h->slot[q] = i;
    }
}
/* index of s, or -1; *ins: insert with tag when absent (returns the new index via *created) */
static i64 hs_find(hset_t *h, const u64 *s, int insert, uint8_t tag, int *created) {
    int W = h->W;
    i64 mask = h->tcap - 1, q = (i64)(hstate(s, W) & (u64)mask);
    for (;;) {
        i64 i = h->slot[q];
        if (i < 0) break;
        const u64 *x = h->st + i * W;
        int eq = 1;
        for (int w = 0; w < W; w++) if (x[w] != s[w]) { eq = 0; break; }
        if (eq) { if (created) *created = 0; return i; }
        q = (q + 1) & mask;
    }
    if (!insert) return -1;
    if (h->n == h->cap_states) {
        h->cap_states *= 2;
        h->st = (u64 *)realloc(h->st, sizeof(u64) * (size_t)h->cap_states * W);
        h->tag = (uint8_t *)realloc(h->tag, (size_t)h->cap_states);
    }
    i64 i = h->n++;
    memcpy(h->st + i * W, s, sizeof(u64) * W);
    h->tag[i] = tag;
    h->slot[q] = i;
    if (created) *created = 1;
    if (2 * h->n > h->tcap) hs_rehash(h);
    return i;
}

/* ---------------------------------------------------------------------------------------- */
/* K2c closure                                                                               */

typedef struct { hset_t hs; i64 nS; } closure_t;

void tm_closure_free(closure_t *c) { if (c) { hs_free(&c->hs); free(c); } }

/* returns a handle holding the set (tag 1); info: steps, status, size */
closure_t *tm_closure(const plan_t *p, const u64 *seeds, i64 ns, const int8_t *codes,
                      const i64 *events, i64 ne, i64 budget, i64 cap, i64 *info) {
    int W = p->W;
    closure_t *c = (closure_t *)xcalloc(1, sizeof(closure_t));
    hs_init(&c->hs, W, 4 * ns + 64);
    hset_t *h = &c->hs;
    i64 *front = (i64 *)xmalloc(sizeof(i64) * (size_t)(ns + 1)), nf = 0, cf = ns + 1;
    for (i64 i = 0; i < ns; i++) {
        int cr; i64 x = hs_find(h, seeds + i * W, 1, 1, &cr);
        if (cr) front[nf++] = x;
    }
    i64 nS = nf, steps = 0;
    info[0] = 0; info[1] = 0; info[2] = nS;
    if (nS == 0 || ne == 0) { c->nS = nS; free(front); return c; }
    mover_t m; mover_init(&m, p, codes, NULL);
    /* the incremental check assumes a consistent source: the seeds are checked in full */
    uint8_t *sok = (uint8_t *)xmalloc((size_t)nf + 1);
    for (i64 a = 0; a < nf; a++) sok[a] = (uint8_t)consistent1(p, h->st + front[a] * W, codes, m.cord, m.nc, &m.sc);
    int level0 = 1;
    i64 *cand = NULL, *csrc = NULL; int *cev = NULL; i64 ccap = 0;
    u64 t[MAXW];
    i64 status = 0;
    while (nf) {
        /* the frontier's states are the sources of this level (indices into front) */
        mover_sources(&m, nf);
        i64 nc = 0;
        for (i64 a = 0; a < nf; a++) {
            u64 s[MAXW];             /* a copy: inserting may move h->st */
            memcpy(s, h->st + front[a] * W, sizeof(u64) * W);
            for (i64 q = 0; q < ne; q++) {
                const u64 *mk = p->ev + events[q] * W;
                for (int w = 0; w < W; w++) t[w] = s[w] ^ mk[w];
                int cr; i64 x = hs_find(h, t, 1, 3, &cr);
                if (!cr) continue;
                if (nc == ccap) {
                    ccap = ccap ? 2 * ccap : 1024;
                    cand = (i64 *)realloc(cand, sizeof(i64) * ccap);
                    csrc = (i64 *)realloc(csrc, sizeof(i64) * ccap);
                    cev = (int *)realloc(cev, sizeof(int) * ccap);
                }
                cand[nc] = x; csrc[nc] = a; cev[nc] = (int)events[q]; nc++;
            }
        }
        steps += nc;
        if (budget >= 0 && steps > budget) { status = 1; break; }
        i64 nn = 0;
        for (i64 i = 0; i < nc; i++) {
            /* h->st may have moved: take pointers now */
            const u64 *s = h->st + front[csrc[i]] * W, *tt = h->st + cand[i] * W;
            int ok = (level0 && !sok[csrc[i]]) ? consistent1(p, tt, codes, m.cord, m.nc, &m.sc)
                                                : mover_check(&m, csrc[i], s, cev[i], tt);
            h->tag[cand[i]] = ok ? 1 : 2;
            if (ok) cand[nn++] = cand[i];
        }
        level0 = 0;
        if (!nn) break;
        if (nn > cf) { cf = 2 * nn; front = (i64 *)realloc(front, sizeof(i64) * cf); }
        memcpy(front, cand, sizeof(i64) * nn);
        nf = nn;
        nS += nn;
        if (cap >= 0 && nS > cap) { status = 2; break; }
    }
    mover_free(&m);
    free(sok); free(cand); free(csrc); free(cev); free(front);
    c->nS = nS;
    info[0] = steps; info[1] = status; info[2] = nS;
    return c;
}

/* the set's states (tag 1) into out (nS*W) */
void tm_closure_fetch(const closure_t *c, u64 *out) {
    const hset_t *h = &c->hs;
    i64 k = 0;
    for (i64 i = 0; i < h->n; i++)
        if (h->tag[i] == 1) { memcpy(out + k * h->W, h->st + i * h->W, sizeof(u64) * h->W); k++; }
}

/* ---------------------------------------------------------------------------------------- */
/* K1 the memoized, resumable search                                                         */

typedef struct {
    const plan_t *p;
    i32 *ch_ptr; u64 *ch;          /* per node: choices (W words each) */
    i64 nocomb; u64 *ocomb;        /* orientation combos */
    u64 start[MAXW];
    /* memo: open addressing over entries; key bytes and leaves in arenas */
    i64 tcap, nent;
    i64 *slot;
    u64 *ehash; i64 *ekey_off; i32 *ekey_len; i64 *etotal; i64 *eleaf_off; i32 *enleaf;
    i64 ecap;
    uint8_t *karena; i64 kn, kcap;
    i64 *lt; u64 *ls; i64 ln, lcap;    /* leaf arena: steps offset, suffix */
    i64 *dcount;                       /* entries per depth */
    i64 *dlook, *dhit; uint8_t *doff;  /* lookups, hits per depth; memo off at a depth */
    i64 min_steps;                     /* store subtrees of at least this many steps */
} splan_t;

static void choices_build(const plan_t *p, const u64 *fm, const u64 *fv, i32 **ptr_out, u64 **ch_out,
                          i64 *nocomb, u64 **ocomb, u64 *start) {
    int n = p->n, W = p->W;
    i32 *ptr = (i32 *)xcalloc(n + 1, sizeof(i32));
    i64 cap = 64, at = 0;
    u64 *ch = (u64 *)xmalloc(sizeof(u64) * cap * W);
    int fr[64];
    for (int v = 0; v < n; v++) {
        u64 base[MAXW]; memset(base, 0, sizeof(base));
        int nfr = 0;
        for (int k = p->f[F_UNIT_PTR][v]; k < p->f[F_UNIT_PTR][v + 1]; k++) {
            int b = p->f[F_UNIT_BITS][k];
            if (getbit(fm, b)) { if (getbit(fv, b)) base[b >> 6] |= 1ULL << (b & 63); }
            else fr[nfr++] = b;
        }
        for (i64 c = 0; c < (1LL << nfr); c++) {
            u64 x[MAXW]; memcpy(x, base, sizeof(u64) * W);
            for (int k = 0; k < nfr; k++) if ((c >> k) & 1) x[fr[k] >> 6] |= 1ULL << (fr[k] & 63);
            int keep = 1;
            for (int gi = p->f[F_LATER_PTR][v]; gi < p->f[F_LATER_PTR][v + 1] && keep; gi++) {
                int g = p->f[F_LATER_GRP][gi], cnt = 0;
                for (int q = p->f[F_GRP_BITS_PTR][g]; q < p->f[F_GRP_BITS_PTR][g + 1]; q++) cnt += getbit(x, p->f[F_GRP_BITS][q]);
                if (cnt > 1) keep = 0;
            }
            if (!keep) continue;
            if (at == cap) { cap *= 2; ch = (u64 *)realloc(ch, sizeof(u64) * cap * W); }
            memcpy(ch + at * W, x, sizeof(u64) * W); at++;
        }
        ptr[v + 1] = (i32)at;
    }
    int ofr[64], nof = 0;
    memset(start, 0, sizeof(u64) * MAXW);
    for (int k = 0; k < p->nori; k++) {
        int b = p->f[F_ORIENT_BITS][k];
        if (getbit(fm, b)) { if (getbit(fv, b)) start[b >> 6] |= 1ULL << (b & 63); }
        else ofr[nof++] = b;
    }
    *nocomb = 1LL << nof;
    u64 *oc = (u64 *)xcalloc((size_t)(*nocomb) * W, sizeof(u64));
    for (i64 c = 0; c < *nocomb; c++)
        for (int k = 0; k < nof; k++) if ((c >> k) & 1) oc[c * W + (ofr[k] >> 6)] |= 1ULL << (ofr[k] & 63);
    *ptr_out = ptr; *ch_out = ch; *ocomb = oc;
}

splan_t *tm_splan_new(const plan_t *p, const u64 *fm, const u64 *fv) {
    splan_t *sp = (splan_t *)xcalloc(1, sizeof(splan_t));
    sp->p = p;
    choices_build(p, fm, fv, &sp->ch_ptr, &sp->ch, &sp->nocomb, &sp->ocomb, sp->start);
    sp->tcap = 1024; sp->slot = (i64 *)xmalloc(sizeof(i64) * sp->tcap); memset(sp->slot, -1, sizeof(i64) * sp->tcap);
    sp->dcount = (i64 *)xcalloc(p->n + 2, sizeof(i64));
    sp->dlook = (i64 *)xcalloc(p->n + 2, sizeof(i64)); sp->dhit = (i64 *)xcalloc(p->n + 2, sizeof(i64));
    sp->doff = (uint8_t *)xcalloc(p->n + 2, 1);
    sp->min_steps = MEMO_MIN_STEPS;
    return sp;
}

void tm_splan_free(splan_t *sp) {
    if (!sp) return;
    free(sp->ch_ptr); free(sp->ch); free(sp->ocomb); free(sp->slot); free(sp->ehash); free(sp->ekey_off);
    free(sp->ekey_len); free(sp->etotal); free(sp->eleaf_off); free(sp->enleaf); free(sp->karena);
    free(sp->lt); free(sp->ls); free(sp->dcount); free(sp->dlook); free(sp->dhit); free(sp->doff); free(sp);
}

static u64 hbytes(const uint8_t *b, i64 n) {
    u64 h = 0xcbf29ce484222325ULL ^ (u64)n;
    i64 i = 0;
    for (; i + 8 <= n; i += 8) { u64 x; memcpy(&x, b + i, 8); h = hmix(h ^ x); }
    u64 x = 0;
    if (i < n) { memcpy(&x, b + i, (size_t)(n - i)); h = hmix(h ^ x ^ 0x1234567ULL); }
    return h;
}

static i64 memo_get(splan_t *sp, const uint8_t *key, i32 klen, u64 hh) {
    i64 mask = sp->tcap - 1, q = (i64)(hh & (u64)mask);
    for (;;) {
        i64 e = sp->slot[q];
        if (e < 0) return -1;
        if (sp->ehash[e] == hh && sp->ekey_len[e] == klen && !memcmp(sp->karena + sp->ekey_off[e], key, klen)) return e;
        q = (q + 1) & mask;
    }
}

static int memo_put(splan_t *sp, const uint8_t *key, i32 klen, u64 hh, i64 total,
                    const i64 *lt, const u64 *ls, i32 nl, const u64 *b0) {
    int W = sp->p->W;
    if (memo_get(sp, key, klen, hh) >= 0) return 0;
    if (sp->nent == sp->ecap) {
        sp->ecap = sp->ecap ? 2 * sp->ecap : 1024;
        sp->ehash = (u64 *)realloc(sp->ehash, sizeof(u64) * sp->ecap);
        sp->ekey_off = (i64 *)realloc(sp->ekey_off, sizeof(i64) * sp->ecap);
        sp->ekey_len = (i32 *)realloc(sp->ekey_len, sizeof(i32) * sp->ecap);
        sp->etotal = (i64 *)realloc(sp->etotal, sizeof(i64) * sp->ecap);
        sp->eleaf_off = (i64 *)realloc(sp->eleaf_off, sizeof(i64) * sp->ecap);
        sp->enleaf = (i32 *)realloc(sp->enleaf, sizeof(i32) * sp->ecap);
    }
    if (sp->kn + klen > sp->kcap) { sp->kcap = 2 * (sp->kn + klen) + 4096; sp->karena = (uint8_t *)realloc(sp->karena, sp->kcap); }
    if (sp->ln + nl > sp->lcap) {
        sp->lcap = 2 * (sp->ln + nl) + 1024;
        sp->lt = (i64 *)realloc(sp->lt, sizeof(i64) * sp->lcap);
        sp->ls = (u64 *)realloc(sp->ls, sizeof(u64) * sp->lcap * W);
    }
    i64 e = sp->nent++;
    sp->ehash[e] = hh; sp->ekey_off[e] = sp->kn; sp->ekey_len[e] = klen; sp->etotal[e] = total;
    sp->eleaf_off[e] = sp->ln; sp->enleaf[e] = nl;
    memcpy(sp->karena + sp->kn, key, klen); sp->kn += klen;
    for (i32 k = 0; k < nl; k++) {
        sp->lt[sp->ln + k] = lt[k];
        for (int w = 0; w < W; w++) sp->ls[(sp->ln + k) * W + w] = ls[k * W + w] ^ b0[w];
    }
    sp->ln += nl;
    if (2 * sp->nent > sp->tcap) {
        sp->tcap <<= 1;
        free(sp->slot);
        sp->slot = (i64 *)xmalloc(sizeof(i64) * sp->tcap);
        memset(sp->slot, -1, sizeof(i64) * sp->tcap);
        for (i64 x = 0; x < sp->nent; x++) {
            i64 q = (i64)(sp->ehash[x] & (u64)(sp->tcap - 1));
            while (sp->slot[q] >= 0) q = (q + 1) & (sp->tcap - 1);
            sp->slot[q] = x;
        }
    } else {
        i64 mask = sp->tcap - 1, q = (i64)(hh & (u64)mask);
        while (sp->slot[q] >= 0) q = (q + 1) & mask;
        sp->slot[q] = e;
    }
    return 1;
}

typedef struct {
    splan_t *sp;
    const plan_t *p;
    i32 *chk_start, *chk_len;       /* per node */
    i32 *chk;                        /* 4 ints per check: jb, code, kind, second */
    int8_t *ckey;                    /* codes in pair_order */
    i32 *al, *ids;
    u64 *states;                     /* (n+1)*W */
    i32 *nxt;
    uint8_t *haskey; uint8_t *keys; i32 *klen; u64 *khash; i32 *koff;   /* per depth */
    i64 *enter_steps, *enter_leaves;
    i64 *lt; u64 *ls; i64 nl, lcap;  /* leaves */
    i64 steps; int i; int done;
    i64 hits;                        /* memo hits (diagnostics) */
    i64 *sel; i64 nsel;              /* the last query's states (leaf indices) */
    uint8_t *kbuf;
} cursor_t;

cursor_t *tm_cursor_new(splan_t *sp, const int8_t *codes) {
    const plan_t *p = sp->p;
    int n = p->n, no = p->no, W = p->W;
    cursor_t *c = (cursor_t *)xcalloc(1, sizeof(cursor_t));
    c->sp = sp; c->p = p;
    c->chk_start = (i32 *)xcalloc(n + 1, sizeof(i32)); c->chk_len = (i32 *)xcalloc(n + 1, sizeof(i32));
    c->chk = (i32 *)xmalloc(sizeof(i32) * 4 * ((size_t)no * no + 1));
    int at = 0;
    for (int v = 0; v < n; v++) {
        int j = p->f[F_OBS_POS][v];
        if (j < 0) continue;
        int lv = p->f[F_SBIT][v] != -2;
        c->chk_start[v] = at;
        for (int q = 0; q < p->blen[v]; q++) {
            int jb = p->bpos[p->bstart[v] + q], lb = p->blab[p->bstart[v] + q];
            int e, second, la, lb2;
            if (jb < j) { e = codes[p->f[F_PAIR_OF][jb * no + j]]; second = 1; la = lb; lb2 = lv; }
            else { e = codes[p->f[F_PAIR_OF][j * no + jb]]; second = 0; la = lv; lb2 = lb; }
            if (e < 0) continue;
            int kind = (la && lb2) ? 0 : (la ? 1 : (lb2 ? 2 : 3));
            i32 *r = c->chk + 4 * at; r[0] = jb; r[1] = e; r[2] = kind; r[3] = second; at++;
        }
        c->chk_len[v] = at - c->chk_start[v];
    }
    c->ckey = (int8_t *)xmalloc(p->P + 1);
    for (int q = 0; q < p->P; q++) c->ckey[q] = codes[p->f[F_PAIR_ORDER][q]];
    c->al = (i32 *)xcalloc(2 * n + 1, sizeof(i32)); c->ids = (i32 *)xcalloc(2 * no + 1, sizeof(i32));
    c->states = (u64 *)xmalloc(sizeof(u64) * (n + 1) * W);
    for (int d = 0; d <= n; d++) memcpy(c->states + d * W, sp->start, sizeof(u64) * W);
    c->nxt = (i32 *)xcalloc(n + 1, sizeof(i32));
    c->haskey = (uint8_t *)xcalloc(n + 1, 1);
    c->klen = (i32 *)xcalloc(n + 1, sizeof(i32)); c->khash = (u64 *)xcalloc(n + 1, sizeof(u64));
    c->koff = (i32 *)xcalloc(n + 2, sizeof(i32));
    /* key layout per depth d: int32 d, codes prefix, al side 0, al side 1, ids, bits */
    i64 tot = 0;
    for (int d = 0; d <= n; d++) {
        c->koff[d] = (i32)tot;
        int na = p->f[F_NEED_AL_PTR][d + 1] - p->f[F_NEED_AL_PTR][d];
        int ni = p->f[F_NEED_IDS_PTR][d + 1] - p->f[F_NEED_IDS_PTR][d];
        int nb = p->f[F_NEED_BITS_PTR][d + 1] - p->f[F_NEED_BITS_PTR][d];
        tot += 4 + p->f[F_N_BELOW][d] + 8 * na + 8 * ni + nb;
    }
    c->koff[n + 1] = (i32)tot;
    c->keys = (uint8_t *)xmalloc((size_t)tot + 1);
    c->enter_steps = (i64 *)xcalloc(n + 1, sizeof(i64)); c->enter_leaves = (i64 *)xcalloc(n + 1, sizeof(i64));
    c->lcap = 256; c->lt = (i64 *)xmalloc(sizeof(i64) * c->lcap); c->ls = (u64 *)xmalloc(sizeof(u64) * c->lcap * W);
    return c;
}

void tm_cursor_free(cursor_t *c) {
    if (!c) return;
    free(c->chk_start); free(c->chk_len); free(c->chk); free(c->ckey); free(c->al); free(c->ids);
    free(c->states); free(c->nxt); free(c->haskey); free(c->keys); free(c->klen); free(c->khash);
    free(c->koff); free(c->enter_steps); free(c->enter_leaves); free(c->lt); free(c->ls); free(c->sel);
    free(c);
}

static inline void leaf_push(cursor_t *c, i64 t, const u64 *s) {
    int W = c->p->W;
    if (c->nl == c->lcap) {
        c->lcap *= 2;
        c->lt = (i64 *)realloc(c->lt, sizeof(i64) * c->lcap);
        c->ls = (u64 *)realloc(c->ls, sizeof(u64) * c->lcap * W);
    }
    c->lt[c->nl] = t;
    memcpy(c->ls + c->nl * W, s, sizeof(u64) * W);
    c->nl++;
}

/* falconer _search._apply_links: v's on link values rewrite her alleles a (in place) */
static int apply_links(const plan_t *p, i32 *a, const u64 *s, int v, const i32 *al) {
    for (int gi = p->f[F_LATER_PTR][v]; gi < p->f[F_LATER_PTR][v + 1]; gi++) {
        int g = p->f[F_LATER_GRP][gi], on = -1;
        for (int k = p->f[F_GRP_BITS_PTR][g]; k < p->f[F_GRP_BITS_PTR][g + 1]; k++)
            if (getbit(s, p->f[F_GRP_BITS][k])) { on = k; break; }
        if (on < 0) continue;
        for (int r = p->f[F_RW_PTR][on]; r < p->f[F_RW_PTR][on + 1]; r++) {
            const i32 *rw = p->f[F_RW] + 6 * r;
            int sl = rw[1] ^ (rw[2] >= 0 ? getbit(s, rw[2]) : 0);
            int se = rw[4] ^ (rw[5] >= 0 ? getbit(s, rw[5]) : 0);
            i32 nw = al[2 * rw[3] + se];
            if (a[sl] != SRC_ARG(p, v, sl) && a[sl] != nw) return 0;
            a[sl] = nw;
        }
    }
    return 1;
}

/* the memo key of depth d with entry state s, written at c->keys + c->koff[d]: depth, the
 * codes the subtree checks, the placed alleles, ids and bits it reads */
static i32 cursor_key(cursor_t *c, int d, const u64 *s) {
    const plan_t *p = c->p;
    const i32 *al = c->al, *ids = c->ids;
    uint8_t *kb = c->keys + c->koff[d];
    i32 len = 0;
    i32 dd = d; memcpy(kb, &dd, 4); len += 4;
    int nb = p->f[F_N_BELOW][d];
    memcpy(kb + len, c->ckey, nb); len += nb;
    for (int x = p->f[F_NEED_AL_PTR][d]; x < p->f[F_NEED_AL_PTR][d + 1]; x++) { memcpy(kb + len, al + 2 * p->f[F_NEED_AL][x], 4); len += 4; }
    for (int x = p->f[F_NEED_AL_PTR][d]; x < p->f[F_NEED_AL_PTR][d + 1]; x++) { memcpy(kb + len, al + 2 * p->f[F_NEED_AL][x] + 1, 4); len += 4; }
    for (int x = p->f[F_NEED_IDS_PTR][d]; x < p->f[F_NEED_IDS_PTR][d + 1]; x++) { memcpy(kb + len, ids + 2 * p->f[F_NEED_IDS][x], 8); len += 8; }
    for (int x = p->f[F_NEED_BITS_PTR][d]; x < p->f[F_NEED_BITS_PTR][d + 1]; x++) kb[len++] = (uint8_t)getbit(s, p->f[F_NEED_BITS][x]);
    return len;
}

static void cursor_run(cursor_t *c, i64 max_steps, i64 max_leaves) {
    if (c->done) return;
    splan_t *sp = c->sp;
    const plan_t *p = c->p;
    int n = p->n, W = p->W;
    i64 steps = c->steps;
    int i = c->i;
    i32 *al = c->al, *ids = c->ids;
    while (i >= 0) {
        if (c->nl >= max_leaves) goto out;
        if (i == n) {
            const u64 *st = c->states + (size_t)n * W;
            for (i64 x = 0; x < sp->nocomb; x++) {
                u64 y[MAXW];
                for (int w = 0; w < W; w++) y[w] = st[w] | sp->ocomb[x * W + w];
                leaf_push(c, steps, y);
            }
            i--;
            continue;
        }
        int v = p->f[F_ORDER][i];
        int k = c->nxt[i];
        int nch = sp->ch_ptr[v + 1] - sp->ch_ptr[v];
        if (k >= nch) {
            c->nxt[i] = 0;
            if (c->haskey[i]) {
                c->haskey[i] = 0;
                i64 e0 = c->enter_leaves[i];
                i64 s0 = c->enter_steps[i];
                if (sp->nent < MEMO_MAX_ENTRIES && c->nl - e0 <= MEMO_MAX_LEAVES && steps - s0 >= sp->min_steps && !sp->doff[i]) {
                    /* the key now: the placed nodes' alleles and ids, and states[i], are those
                       of the subtree's entry */
                    const u64 *b0 = c->states + (size_t)i * W;
                    i32 len = cursor_key(c, i, b0);
                    u64 hh = hbytes(c->keys + c->koff[i], len);
                    i64 lt[MEMO_MAX_LEAVES];
                    for (i64 q = e0; q < c->nl; q++) lt[q - e0] = c->lt[q] - s0;
                    if (memo_put(sp, c->keys + c->koff[i], len, hh, steps - s0, lt,
                                 c->ls + e0 * W, (i32)(c->nl - e0), b0))
                        sp->dcount[i]++;
                }
            }
            i--;
            continue;
        }
        if (steps >= max_steps) goto out;
        steps++;
        c->nxt[i] = k + 1;
        u64 s[MAXW];
        const u64 *base = c->states + (size_t)i * W, *cv = sp->ch + ((size_t)sp->ch_ptr[v] + k) * W;
        for (int w = 0; w < W; w++) s[w] = base[w] | cv[w];
        i32 a[2];
        for (int u = 0; u < 2; u++) {
            int kd = SRC_KIND(p, v, u), ar = SRC_ARG(p, v, u);
            a[u] = kd == OWN ? ar : (kd == PIN ? al[2 * ar] : al[2 * ar + getbit(s, SRC_BIT(p, v, u))]);
        }
        if (p->f[F_LATER_PTR][v + 1] > p->f[F_LATER_PTR][v] && !apply_links(p, a, s, v, al)) continue;
        al[2 * v] = a[0]; al[2 * v + 1] = a[1];
        int j = p->f[F_OBS_POS][v];
        if (j >= 0) {
            int sb = p->f[F_SBIT][v];
            i32 h0, h1;
            if (sb < 0 || getbit(s, sb)) { h0 = a[0]; h1 = a[1]; } else { h0 = a[1]; h1 = a[0]; }
            i32 *cl = c->chk + 4 * c->chk_start[v];
            int nc = c->chk_len[v], bad = -1;
            for (int t = 0; t < nc; t++) {
                i32 *r = cl + 4 * t;
                const i32 *o = ids + 2 * r[0];
                int code = r[3] ? pair_code_kind(r[2], o[0], o[1], h0, h1) : pair_code_kind(r[2], h0, h1, o[0], o[1]);
                if (code != r[1]) { bad = t; break; }
            }
            if (bad >= 0) {
                if (bad > 0) {   /* move to front */
                    i32 tmp[4]; memcpy(tmp, cl + 4 * bad, sizeof(tmp));
                    memmove(cl + 4, cl, sizeof(i32) * 4 * bad);
                    memcpy(cl, tmp, sizeof(tmp));
                }
                continue;
            }
            ids[2 * j] = h0; ids[2 * j + 1] = h1;
        }
        int d = i + 1;
        if (d < n) {
            if (sp->dcount[d] && !sp->doff[d]) {   /* look up only at depths that hold entries */
                i32 len = cursor_key(c, d, s);
                u64 hh = hbytes(c->keys + c->koff[d], len);
                i64 e = memo_get(sp, c->keys + c->koff[d], len, hh);
                sp->dlook[d]++;
                if (e >= 0) sp->dhit[d]++;
                if (MEMO_ADAPT && sp->dlook[d] >= 4096 && 64 * sp->dhit[d] < sp->dlook[d]) sp->doff[d] = 1;
                if (e >= 0 && steps + sp->etotal[e] <= max_steps) {
                    for (i32 q = 0; q < sp->enleaf[e]; q++) {
                        u64 y[MAXW];
                        const u64 *suf = sp->ls + (sp->eleaf_off[e] + q) * W;
                        for (int w = 0; w < W; w++) y[w] = s[w] ^ suf[w];
                        leaf_push(c, steps + sp->lt[sp->eleaf_off[e] + q], y);
                    }
                    steps += sp->etotal[e];
                    c->hits++;
                    continue;
                }
            }
            c->haskey[d] = 1;
            c->enter_steps[d] = steps; c->enter_leaves[d] = c->nl;
        }
        memcpy(c->states + (size_t)d * W, s, sizeof(u64) * W);
        i = d;
    }
    c->done = 1;
out:
    c->steps = steps; c->i = i;
}

/* K1 query: returns the number of states; info[0] steps, info[1] stopped (0, 1 cap, 2 steps) */
i64 tm_query(cursor_t *c, i64 cap, i64 max_steps, i64 *info) {
    const i64 INF = INT64_MAX;
    i64 L = cap < 0 ? INF : cap + 1, M = max_steps < 0 ? INF : max_steps;
    cursor_run(c, M, L);
    free(c->sel); c->sel = NULL; c->nsel = 0;
    if (L != INF && c->nl >= L && c->lt[L - 1] <= M) {
        c->nsel = L - 1; info[0] = c->lt[L - 1]; info[1] = 1; return c->nsel;
    }
    if (c->done && c->steps <= M) { c->nsel = c->nl; info[0] = c->steps; info[1] = 0; return c->nsel; }
    c->sel = (i64 *)xmalloc(sizeof(i64) * (c->nl + 1));
    for (i64 q = 0; q < c->nl; q++) if (c->lt[q] <= M) c->sel[c->nsel++] = q;
    info[0] = M; info[1] = 2;
    return -1 - c->nsel;          /* negative: a filtered selection */
}

void tm_fetch(const cursor_t *c, u64 *out) {
    int W = c->p->W;
    if (!c->sel) { memcpy(out, c->ls, sizeof(u64) * c->nsel * W); return; }
    for (i64 q = 0; q < c->nsel; q++) memcpy(out + q * W, c->ls + c->sel[q] * W, sizeof(u64) * W);
}

/* ---------------------------------------------------------------------------------------- */
/* K3 the plain search with a partition observation                                          */

typedef struct { i64 n, cap; u64 *x; int W; } vec_t;
static void vec_push(vec_t *v, const u64 *s) {
    if (v->n == v->cap) { v->cap = v->cap ? 2 * v->cap : 256; v->x = (u64 *)realloc(v->x, sizeof(u64) * v->cap * v->W); }
    memcpy(v->x + v->n * v->W, s, sizeof(u64) * v->W); v->n++;
}

/* group comparison as Python tuples: lexicographic, a prefix first */
static int tcmp(const i32 *a, int na, const i32 *b, int nb) {
    int m = na < nb ? na : nb;
    for (int i = 0; i < m; i++) if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return na < nb ? -1 : (na > nb ? 1 : 0);
}

typedef struct {
    i32 *gid;        /* NF: group of a founder id, -1 */
    i32 *gcodes;     /* groups: codes, up to 2*no each */
    i32 *glen, *gord, *gstart, *used;
    int ng, nused;
} canon_t;

/* the leaf's canonical observed partition equals final (codes, lens) */
static int final_check(const plan_t *p, const u64 *s, const i32 *al, canon_t *cw,
                       const i32 *fc, const i32 *fl, int nfl) {
    int no = p->no;
    cw->ng = 0;
    for (int j = 0; j < no; j++) {
        int v = p->f[F_OBS_NODE][j], sb = p->f[F_SBIT][v];
        i32 h[2]; int code[2];
        if (sb == -2) { h[0] = al[2 * v]; h[1] = al[2 * v + 1]; code[0] = code[1] = 2 * j; }
        else {
            if (sb == -1 || getbit(s, sb)) { h[0] = al[2 * v]; h[1] = al[2 * v + 1]; }
            else { h[0] = al[2 * v + 1]; h[1] = al[2 * v]; }
            code[0] = 2 * j; code[1] = 2 * j + 1;
        }
        for (int u = 0; u < 2; u++) {
            int g = cw->gid[h[u]];
            if (g < 0) { g = cw->gid[h[u]] = cw->ng++; cw->glen[g] = 0; cw->used[cw->nused++] = h[u]; }
            /* insert keeping the group's codes sorted */
            i32 *gc = cw->gcodes + (size_t)g * 2 * no;
            int L = cw->glen[g], x = L;
            while (x > 0 && gc[x - 1] > code[u]) { gc[x] = gc[x - 1]; x--; }
            gc[x] = code[u]; cw->glen[g] = L + 1;
        }
    }
    for (int q = 0; q < cw->nused; q++) cw->gid[cw->used[q]] = -1;
    cw->nused = 0;
    if (cw->ng != nfl) return 0;
    /* sort groups (insertion), then compare with final */
    for (int g = 0; g < cw->ng; g++) cw->gord[g] = g;
    for (int a = 1; a < cw->ng; a++) {
        int x = cw->gord[a], b = a;
        while (b > 0 && tcmp(cw->gcodes + (size_t)cw->gord[b - 1] * 2 * no, cw->glen[cw->gord[b - 1]],
                             cw->gcodes + (size_t)x * 2 * no, cw->glen[x]) > 0) { cw->gord[b] = cw->gord[b - 1]; b--; }
        cw->gord[b] = x;
    }
    int at = 0;
    for (int q = 0; q < cw->ng; q++) {
        int g = cw->gord[q];
        if (cw->glen[g] != fl[q]) return 0;
        if (memcmp(cw->gcodes + (size_t)g * 2 * no, fc + at, sizeof(i32) * fl[q])) return 0;
        at += fl[q];
    }
    return 1;
}

typedef struct { vec_t out; } enum_t;
void tm_enum_free(enum_t *e) { if (e) { free(e->out.x); free(e); } }
void tm_enum_fetch(const enum_t *e, u64 *out) { memcpy(out, e->out.x, sizeof(u64) * e->out.n * e->out.W); }

/* K3: info[0] steps, info[1] stopped (0 end, 1 max_states, 2 steps), info[2] states */
enum_t *tm_enum(const plan_t *p, const u64 *fm, const u64 *fv, const int8_t *exp, const int8_t *si,
                const i32 *fc, const i32 *fl, i64 nfl, i64 max_steps, i64 max_states, i64 *info) {
    int n = p->n, W = p->W, no = p->no;
    enum_t *E = (enum_t *)xcalloc(1, sizeof(enum_t));
    E->out.W = W;
    i32 *chp; u64 *ch, *oc; i64 noc; u64 start[MAXW];
    choices_build(p, fm, fv, &chp, &ch, &noc, &oc, start);
    canon_t cw;
    cw.gid = (i32 *)xmalloc(sizeof(i32) * (p->NF + 1)); for (int q = 0; q <= p->NF; q++) cw.gid[q] = -1;
    cw.gcodes = (i32 *)xmalloc(sizeof(i32) * (size_t)(2 * no + 1) * (2 * no + 1));
    cw.glen = (i32 *)xmalloc(sizeof(i32) * (2 * no + 1)); cw.gord = (i32 *)xmalloc(sizeof(i32) * (2 * no + 1));
    cw.gstart = NULL; cw.used = (i32 *)xmalloc(sizeof(i32) * (2 * no + 1)); cw.nused = 0;
    i32 *al = (i32 *)xcalloc(2 * n + 1, sizeof(i32)), *ids = (i32 *)xcalloc(2 * no + 1, sizeof(i32));
    u64 *states = (u64 *)xmalloc(sizeof(u64) * (n + 1) * W);
    for (int d = 0; d <= n; d++) memcpy(states + d * W, start, sizeof(u64) * W);
    i32 *nxt = (i32 *)xcalloc(n + 1, sizeof(i32));
    i64 budget = max_steps < 0 ? -1 : max_steps, steps = 0;
    int stopped = 0, i = 0;
    while (i >= 0) {
        if (i == n) {
            const u64 *st = states + (size_t)n * W;
            if (!fc || final_check(p, st, al, &cw, fc, fl, (int)nfl)) {
                for (i64 x = 0; x < noc; x++) {
                    u64 y[MAXW];
                    for (int w = 0; w < W; w++) y[w] = st[w] | oc[x * W + w];
                    vec_push(&E->out, y);
                    if (max_states >= 0 && E->out.n >= max_states) { stopped = 1; goto done; }
                }
            }
            i--;
            continue;
        }
        int v = p->f[F_ORDER][i], k = nxt[i];
        if (k >= chp[v + 1] - chp[v]) { nxt[i] = 0; i--; continue; }
        if (budget == 0) { stopped = 2; goto done; }
        budget--; steps++;
        nxt[i] = k + 1;
        u64 s[MAXW];
        const u64 *base = states + (size_t)i * W, *cv = ch + ((size_t)chp[v] + k) * W;
        for (int w = 0; w < W; w++) s[w] = base[w] | cv[w];
        i32 a[2];
        for (int u = 0; u < 2; u++) {
            int kd = SRC_KIND(p, v, u), ar = SRC_ARG(p, v, u);
            a[u] = kd == OWN ? ar : (kd == PIN ? al[2 * ar] : al[2 * ar + getbit(s, SRC_BIT(p, v, u))]);
        }
        if (p->f[F_LATER_PTR][v + 1] > p->f[F_LATER_PTR][v] && !apply_links(p, a, s, v, al)) continue;
        al[2 * v] = a[0]; al[2 * v + 1] = a[1];
        int j = p->f[F_OBS_POS][v];
        if (j >= 0) {
            int sb = p->f[F_SBIT][v];
            i32 h0, h1;
            if (sb < 0 || getbit(s, sb)) { h0 = a[0]; h1 = a[1]; } else { h0 = a[1]; h1 = a[0]; }
            if (si && (h0 == h1) != si[j]) continue;
            int lv = sb != -2, ok = 1;
            for (int q = 0; q < p->blen[v]; q++) {
                int jb = p->bpos[p->bstart[v] + q], lb = p->blab[p->bstart[v] + q];
                const i32 *o = ids + 2 * jb;
                int e, code;
                if (jb < j) {
                    e = exp[p->f[F_PAIR_OF][jb * no + j]];
                    if (e < 0) continue;
                    code = pair_code_kind((lb && lv) ? 0 : (lb ? 1 : (lv ? 2 : 3)), o[0], o[1], h0, h1);
                } else {
                    e = exp[p->f[F_PAIR_OF][j * no + jb]];
                    if (e < 0) continue;
                    code = pair_code_kind((lv && lb) ? 0 : (lv ? 1 : (lb ? 2 : 3)), h0, h1, o[0], o[1]);
                }
                if (code != e) { ok = 0; break; }
            }
            if (!ok) continue;
            ids[2 * j] = h0; ids[2 * j + 1] = h1;
        }
        memcpy(states + (size_t)(i + 1) * W, s, sizeof(u64) * W);
        i++;
    }
done:
    info[0] = steps; info[1] = stopped; info[2] = E->out.n;
    free(chp); free(ch); free(oc); free(cw.gid); free(cw.gcodes); free(cw.glen); free(cw.gord);
    free(cw.used); free(al); free(ids); free(states); free(nxt);
    return E;
}

/* ---------------------------------------------------------------------------------------- */
/* K4 class key rows                                                                         */

void tm_class_rows(const plan_t *p, const u64 *X, i64 k, const i32 *kb, i64 nkb, int16_t *rows, uint8_t *valid) {
    int n = p->n, no = p->no, nt = p->nt, W = p->W;
    int S = 2 * no + 2 * nt, nparts = p->G ? 2 : 1;
    i64 m = (i64)nparts * S + nkb;
    i32 *F = (i32 *)xmalloc(sizeof(i32) * (p->NF + 1)), *al = (i32 *)xmalloc(sizeof(i32) * (2 * n + 1));
    i32 *ids = (i32 *)xmalloc(sizeof(i32) * (S + 1));
    i32 *first = (i32 *)xmalloc(sizeof(i32) * (p->NF + 1));
    for (int q = 0; q <= p->NF; q++) first[q] = -1;
    for (i64 r = 0; r < k; r++) {
        const u64 *s = X + r * W;
        int16_t *row = rows + r * m;
        for (int part = 0; part < nparts; part++) {
            const i32 *Fp = NULL;
            if (part == 0 && p->G) { valid[r] = (uint8_t)resolve(p, s, F); Fp = F; }
            else if (part == 0) valid[r] = 1;
            alleles(p, s, Fp, al);
            for (int j = 0; j < no; j++) obs_id(p, s, al, j, ids + 2 * j);
            for (int t = 0; t < nt; t++) { int v = p->f[F_TARGETS][t]; ids[2 * no + 2 * t] = al[2 * v]; ids[2 * no + 2 * t + 1] = al[2 * v + 1]; }
            for (int q = 0; q < S; q++) { if (first[ids[q]] < 0) first[ids[q]] = q; row[part * S + q] = (int16_t)first[ids[q]]; }
            for (int q = 0; q < S; q++) first[ids[q]] = -1;
        }
        for (i64 q = 0; q < nkb; q++) row[nparts * S + q] = (int16_t)getbit(s, kb[q]);
    }
    free(F); free(al); free(ids); free(first);
}

int tm_maxw(void) { return MAXW; }
i64 tm_cursor_hits(const cursor_t *c) { return c->hits; }
void tm_splan_set_min_steps(splan_t *sp, i64 v) { sp->min_steps = v; }

/* ---------------------------------------------------------------------------------------- */
/* K4b class ids: falconer `_Classes.ids` whole (rows, np.unique per chunk, keys, the table)  */

typedef struct {
    int S, nparts, nkb, m;
    i32 *slot_codes;             /* S */
    i32 *kb;
    /* key -> id */
    i64 tcap, nent;
    i64 *slot;
    u64 *ehash; i64 *koff; i32 *klen;
    uint8_t *karena; i64 kn, kcap;
} ctab_t;

ctab_t *tm_ctab_new(const plan_t *p, const i32 *slot_codes, const i32 *kb, i64 nkb) {
    ctab_t *t = (ctab_t *)xcalloc(1, sizeof(ctab_t));
    t->S = 2 * p->no + 2 * p->nt; t->nparts = p->G ? 2 : 1; t->nkb = (int)nkb;
    t->m = t->nparts * t->S + t->nkb;
    t->slot_codes = (i32 *)xmalloc(sizeof(i32) * (t->S + 1)); memcpy(t->slot_codes, slot_codes, sizeof(i32) * t->S);
    t->kb = (i32 *)xmalloc(sizeof(i32) * (nkb + 1)); if (nkb) memcpy(t->kb, kb, sizeof(i32) * nkb);
    t->tcap = 1024; t->slot = (i64 *)xmalloc(sizeof(i64) * t->tcap); memset(t->slot, -1, sizeof(i64) * t->tcap);
    return t;
}

void tm_ctab_free(ctab_t *t) {
    if (!t) return;
    free(t->slot_codes); free(t->kb); free(t->slot); free(t->ehash); free(t->koff); free(t->klen); free(t->karena);
    free(t);
}

i64 tm_ctab_size(const ctab_t *t) { return t->nent; }

/* id of key (created when absent: *created) */
static i64 ctab_get(ctab_t *t, const uint8_t *key, i32 len, int *created) {
    u64 hh = hbytes(key, len);
    i64 mask = t->tcap - 1, q = (i64)(hh & (u64)mask);
    for (;;) {
        i64 e = t->slot[q];
        if (e < 0) break;
        if (t->ehash[e] == hh && t->klen[e] == len && !memcmp(t->karena + t->koff[e], key, len)) { *created = 0; return e; }
        q = (q + 1) & mask;
    }
    if ((t->nent & (t->nent - 1)) == 0) {          /* grow the entry arrays at powers of 2 */
        i64 c = t->nent ? 2 * t->nent : 1;
        t->ehash = (u64 *)realloc(t->ehash, sizeof(u64) * c); t->koff = (i64 *)realloc(t->koff, sizeof(i64) * c);
        t->klen = (i32 *)realloc(t->klen, sizeof(i32) * c);
    }
    if (t->kn + len > t->kcap) { t->kcap = 2 * (t->kn + len) + 4096; t->karena = (uint8_t *)realloc(t->karena, t->kcap); }
    i64 e = t->nent++;
    t->ehash[e] = hh; t->koff[e] = t->kn; t->klen[e] = len;
    memcpy(t->karena + t->kn, key, len); t->kn += len;
    t->slot[q] = e;
    if (2 * t->nent > t->tcap) {
        t->tcap <<= 1; free(t->slot);
        t->slot = (i64 *)xmalloc(sizeof(i64) * t->tcap); memset(t->slot, -1, sizeof(i64) * t->tcap);
        for (i64 x = 0; x < t->nent; x++) {
            i64 r = (i64)(t->ehash[x] & (u64)(t->tcap - 1));
            while (t->slot[r] >= 0) r = (r + 1) & (t->tcap - 1);
            t->slot[r] = x;
        }
    }
    *created = 1;
    return e;
}

static int rowcmp(const int16_t *a, const int16_t *b, int m) {
    for (int q = 0; q < m; q++) if (a[q] != b[q]) return a[q] < b[q] ? -1 : 1;
    return 0;
}

/* stable merge sort of idx[0..k) by row */
static void sort_rows(i64 *idx, i64 *tmp, i64 k, const int16_t *rows, int m) {
    for (i64 w = 1; w < k; w *= 2) {
        for (i64 lo = 0; lo < k; lo += 2 * w) {
            i64 mid = lo + w < k ? lo + w : k, hi = lo + 2 * w < k ? lo + 2 * w : k;
            i64 a = lo, b = mid, o = lo;
            while (a < mid && b < hi) tmp[o++] = rowcmp(rows + idx[b] * m, rows + idx[a] * m, m) < 0 ? idx[b++] : idx[a++];
            while (a < mid) tmp[o++] = idx[a++];
            while (b < hi) tmp[o++] = idx[b++];
        }
        memcpy(idx, tmp, sizeof(i64) * k);
    }
}

/* falconer `_Classes._partition` of a label row, serialized: groups (len, sorted codes),
 * groups in tuple order, prefixed by the number of groups */
static i32 part_key(const ctab_t *t, const int16_t *r, i32 *buf, i32 *gl, i32 *go, i32 *gs, uint8_t *out) {
    int S = t->S, ng = 0;
    /* groups by label value; labels are first-slot indices so group of label L starts at L */
    for (int s = 0; s < S; s++) gl[s] = 0;
    for (int s = 0; s < S; s++) gl[r[s]]++;
    int at = 0;
    for (int s = 0; s < S; s++) if (gl[s]) { gs[s] = at; at += gl[s]; go[ng++] = s; gl[s] = 0; }
    for (int s = 0; s < S; s++) {
        int L = r[s], c = t->slot_codes[s];
        i32 *g = buf + gs[L];
        int x = gl[L];
        while (x > 0 && g[x - 1] > c) { g[x] = g[x - 1]; x--; }
        g[x] = c; gl[L]++;
    }
    for (int a = 1; a < ng; a++) {
        int x = go[a], b = a;
        while (b > 0 && tcmp(buf + gs[go[b - 1]], gl[go[b - 1]], buf + gs[x], gl[x]) > 0) { go[b] = go[b - 1]; b--; }
        go[b] = x;
    }
    i32 len = 0;
    memcpy(out + len, &ng, 4); len += 4;
    for (int a = 0; a < ng; a++) {
        int g = go[a];
        memcpy(out + len, &gl[g], 4); len += 4;
        memcpy(out + len, buf + gs[g], sizeof(i32) * gl[g]); len += sizeof(i32) * gl[g];
    }
    return len;
}

/* class ids of one chunk of key rows (n rows): ids (n), and the rows whose class is new
 * (newi, chunk positions, in creation order); returns their number.  The distinct rows are
 * keyed in sorted row order, as np.unique gives them to falconer's `_Classes.ids`. */
static i64 ids_chunk(ctab_t *t, const int16_t *rows, const uint8_t *valid, i64 n, i64 *ids, i64 *newi) {
    int m = t->m, S = t->S;
    i64 nnew = 0;
    i64 *idx = (i64 *)xmalloc(sizeof(i64) * (n + 1)), *tmp = (i64 *)xmalloc(sizeof(i64) * (n + 1));
    i64 *gid = (i64 *)xmalloc(sizeof(i64) * (n + 1));
    i32 *buf = (i32 *)xmalloc(sizeof(i32) * (S + 1)), *gl = (i32 *)xmalloc(sizeof(i32) * (S + 1));
    i32 *go = (i32 *)xmalloc(sizeof(i32) * (S + 1)), *gs = (i32 *)xmalloc(sizeof(i32) * (S + 1));
    uint8_t *key = (uint8_t *)xmalloc((size_t)t->nparts * (4 + 8 * S) + 2 * t->nkb + 8);
    i64 hcap = 64; while (hcap < 2 * n) hcap <<= 1;
    i64 *hslot = (i64 *)xmalloc(sizeof(i64) * hcap), *rep = (i64 *)xmalloc(sizeof(i64) * (n + 1));
    i64 *tmp2 = (i64 *)xmalloc(sizeof(i64) * (n + 1));
    u64 *uhash = (u64 *)xmalloc(sizeof(u64) * (n + 1));
    /* distinct rows by hashing (first occurrences, in order), then those sorted: the order
       np.unique gives them */
    i64 nu = 0, hm = hcap - 1;
    memset(hslot, -1, sizeof(i64) * hcap);
    for (i64 i = 0; i < n; i++) {
        const int16_t *r = rows + i * m;
        u64 hh = hbytes((const uint8_t *)r, 2 * (i64)m);
        i64 q = (i64)(hh & (u64)hm);
        for (;;) {
            i64 u = hslot[q];
            if (u < 0) { hslot[q] = nu; uhash[nu] = hh; idx[nu] = i; rep[i] = nu; nu++; break; }
            if (uhash[u] == hh && !rowcmp(rows + idx[u] * m, r, m)) { rep[i] = u; break; }
            q = (q + 1) & hm;
        }
    }
    for (i64 u = 0; u < nu; u++) tmp2[u] = idx[u];
    sort_rows(tmp2, tmp, nu, rows, m);
    for (i64 q = 0; q < nu; q++) {
        i64 i0 = tmp2[q];
        i64 uid = -1;
        if (valid[i0]) {
            const int16_t *r = rows + i0 * m;
            i32 len = 0;
            for (int part = 0; part < t->nparts; part++) len += part_key(t, r + part * S, buf, gl, go, gs, key + len);
            memcpy(key + len, r + t->nparts * S, sizeof(int16_t) * t->nkb); len += 2 * t->nkb;
            int cr; uid = ctab_get(t, key, len, &cr);
            if (cr) newi[nnew++] = i0;
        }
        gid[rep[i0]] = uid;          /* by distinct-row number */
    }
    for (i64 i = 0; i < n; i++) ids[i] = valid[i] ? gid[rep[i]] : -1;
    free(idx); free(tmp); free(gid); free(buf); free(gl); free(go); free(gs); free(key);
    free(hslot); free(rep); free(tmp2); free(uhash);
    return nnew;
}

/* ids (k), the states that become new classes' representatives (new_first, in creation
 * order; returns their number).  chunk: falconer's chunk (20000). */
i64 tm_class_ids(ctab_t *t, const plan_t *p, const u64 *X, i64 k, i64 chunk, i64 *ids, i64 *new_first) {
    int m = t->m;
    i64 cs = chunk < k ? chunk : k, nnew = 0;
    int16_t *rows = (int16_t *)xmalloc(sizeof(int16_t) * (size_t)(cs * m + 1));
    uint8_t *valid = (uint8_t *)xmalloc((size_t)cs + 1);
    i64 *newi = (i64 *)xmalloc(sizeof(i64) * (cs + 1));
    for (i64 a = 0; a < k; a += chunk) {
        i64 n = k - a < chunk ? k - a : chunk;
        tm_class_rows(p, X + a * p->W, n, t->kb, t->nkb, rows, valid);
        i64 nn = ids_chunk(t, rows, valid, n, ids + a, newi);
        for (i64 q = 0; q < nn; q++) new_first[nnew++] = a + newi[q];
    }
    free(rows); free(valid); free(newi);
    return nnew;
}

/* ---------------------------------------------------------------------------------------- */
/* K9 (TM-7) the lumped chain's neighbors (`_Classes._neighbors`, no links): every usable     */
/* event applied to every sampled state, the key rows computed incrementally from each      */
/* state's alleles (only the nodes the event affects), the distinct candidates sorted (as    */
/* falconer's `unique`) and their class ids in falconer's chunks of that order.              */

static void sort_states(i64 *idx, i64 k, const u64 *X, int W);

typedef struct {
    int W, m;
    i64 n, ne, nc;               /* states, events, candidates (n*ne) */
    hset_t h;                    /* distinct candidates, first-occurrence order */
    int16_t *rows;               /* per distinct candidate: its key row */
    i64 rcap;
    i64 *inv;                    /* per candidate: its distinct index (insertion order) */
} nb_t;

void tm_nb_free(nb_t *b) { if (b) { hs_free(&b->h); free(b->rows); free(b->inv); free(b); } }

/* the key row (part 0, then the key bits) of the state with alleles al and observed ids ids */
static void key_row(const plan_t *p, const u64 *s, const i32 *ids_obs, const i32 *al_t, const i32 *kb,
                    i64 nkb, i32 *first, i32 *slot, int16_t *row) {
    int no = p->no, nt = p->nt, S = 2 * no + 2 * nt;
    for (int j = 0; j < 2 * no; j++) slot[j] = ids_obs[j];
    for (int t = 0; t < nt; t++) { slot[2 * no + 2 * t] = al_t[2 * t]; slot[2 * no + 2 * t + 1] = al_t[2 * t + 1]; }
    for (int q = 0; q < S; q++) { if (first[slot[q]] < 0) first[slot[q]] = q; row[q] = (int16_t)first[slot[q]]; }
    for (int q = 0; q < S; q++) first[slot[q]] = -1;
    for (i64 q = 0; q < nkb; q++) row[S + q] = (int16_t)getbit(s, kb[q]);
}

/* info[0]: distinct candidates (the class evaluations falconer counts) */
nb_t *tm_nb_new(const ctab_t *t, const plan_t *p, const u64 *X, i64 n, const i64 *ev, i64 ne, i64 *info) {
    int W = p->W, no = p->no, nt = p->nt, nn = p->n;
    nb_t *b = (nb_t *)xcalloc(1, sizeof(nb_t));
    b->W = W; b->m = t->m; b->n = n; b->ne = ne; b->nc = n * ne;
    hs_init(&b->h, W, n * ne + 16);
    b->rcap = n * ne + 16;
    b->rows = (int16_t *)xmalloc(sizeof(int16_t) * (size_t)b->rcap * b->m);
    b->inv = (i64 *)xmalloc(sizeof(i64) * (size_t)(n * ne + 1));
    i32 *al = (i32 *)xmalloc(sizeof(i32) * (2 * nn + 1)), *nal = (i32 *)xmalloc(sizeof(i32) * (2 * nn + 1));
    i32 *ids = (i32 *)xmalloc(sizeof(i32) * (2 * no + 1)), *nids = (i32 *)xmalloc(sizeof(i32) * (2 * no + 1));
    i32 *alt = (i32 *)xmalloc(sizeof(i32) * (2 * nt + 1));
    i32 *first = (i32 *)xmalloc(sizeof(i32) * (p->NF + 1)), *slot = (i32 *)xmalloc(sizeof(i32) * (2 * no + 2 * nt + 1));
    for (int q = 0; q <= p->NF; q++) first[q] = -1;
    u64 tt[MAXW];
    for (i64 i = 0; i < n; i++) {
        const u64 *s = X + i * W;
        alleles(p, s, NULL, al);
        for (int j = 0; j < no; j++) obs_id(p, s, al, j, ids + 2 * j);
        for (i64 q = 0; q < ne; q++) {
            int e = (int)ev[q];
            const u64 *mk = p->ev + (i64)e * W;
            for (int w = 0; w < W; w++) tt[w] = s[w] ^ mk[w];
            int cr; i64 u = hs_find(&b->h, tt, 1, 0, &cr);
            b->inv[i * ne + q] = u;
            if (!cr) continue;
            /* the new candidate's row, from s's alleles and the nodes e affects */
            const uint8_t *am = p->affm + (size_t)e * nn, *om = p->aobsm + (size_t)e * no;
            for (int x = p->aff_ptr[e]; x < p->aff_ptr[e + 1]; x++) {
                int v = p->aff[x];
                for (int uu = 0; uu < 2; uu++) {
                    int kd = SRC_KIND(p, v, uu), ar = SRC_ARG(p, v, uu);
                    if (kd == OWN) { nal[2 * v + uu] = al[2 * v + uu]; continue; }
                    const i32 *pa = am[ar] ? nal + 2 * ar : al + 2 * ar;
                    nal[2 * v + uu] = kd == PIN ? pa[0] : pa[getbit(tt, SRC_BIT(p, v, uu))];
                }
            }
            for (int j = 0; j < no; j++) {
                if (om[j]) { int v = p->f[F_OBS_NODE][j]; obs_id(p, tt, am[v] ? nal : al, j, nids + 2 * j); }
                else { nids[2 * j] = ids[2 * j]; nids[2 * j + 1] = ids[2 * j + 1]; }
            }
            for (int k = 0; k < nt; k++) {
                int v = p->f[F_TARGETS][k];
                const i32 *src = am[v] ? nal : al;
                alt[2 * k] = src[2 * v]; alt[2 * k + 1] = src[2 * v + 1];
            }
            key_row(p, tt, nids, alt, t->kb, t->nkb, first, slot, b->rows + u * b->m);
        }
    }
    free(al); free(nal); free(ids); free(nids); free(alt); free(first); free(slot);
    info[0] = b->h.n;
    return b;
}

/* the class ids of the candidates (n*ne, by candidate) and the representatives of the classes
 * created (their states, in creation order); returns their number */
i64 tm_nb_ids(nb_t *b, ctab_t *t, i64 chunk, i64 *ids, u64 *new_states) {
    int W = b->W, m = b->m;
    i64 nu = b->h.n, nnew = 0;
    i64 *ord = (i64 *)xmalloc(sizeof(i64) * (size_t)(nu + 1));
    for (i64 u = 0; u < nu; u++) ord[u] = u;
    sort_states(ord, nu, b->h.st, W);
    i64 cs = chunk < nu ? chunk : nu;
    int16_t *rows = (int16_t *)xmalloc(sizeof(int16_t) * (size_t)(cs * m + 1));
    uint8_t *valid = (uint8_t *)xmalloc((size_t)cs + 1);
    memset(valid, 1, (size_t)cs + 1);
    i64 *cid = (i64 *)xmalloc(sizeof(i64) * (cs + 1)), *newi = (i64 *)xmalloc(sizeof(i64) * (cs + 1));
    i64 *uid = (i64 *)xmalloc(sizeof(i64) * (size_t)(nu + 1));
    for (i64 a = 0; a < nu; a += chunk) {
        i64 n = nu - a < chunk ? nu - a : chunk;
        for (i64 r = 0; r < n; r++) memcpy(rows + r * m, b->rows + ord[a + r] * m, sizeof(int16_t) * m);
        i64 nn = ids_chunk(t, rows, valid, n, cid, newi);
        for (i64 r = 0; r < n; r++) uid[ord[a + r]] = cid[r];
        for (i64 q = 0; q < nn; q++) { memcpy(new_states + nnew * W, b->h.st + ord[a + newi[q]] * W, sizeof(u64) * W); nnew++; }
    }
    for (i64 c = 0; c < b->nc; c++) ids[c] = uid[b->inv[c]];
    free(ord); free(rows); free(valid); free(cid); free(newi); free(uid);
    return nnew;
}

/* K2d falconer `StateSpace.pair_codes`: (k, P) int8 pair codes (founder ids with links) */
void tm_pair_codes(const plan_t *p, const u64 *X, i64 k, int8_t *out) {
    scratch_t sc; scratch_init(p, &sc);
    for (i64 r = 0; r < k; r++) {
        const u64 *s = X + r * p->W;
        const i32 *F = NULL;
        if (p->G) { resolve(p, s, sc.F); F = sc.F; }
        alleles(p, s, F, sc.al);
        for (int j = 0; j < p->no; j++) obs_id(p, s, sc.al, j, sc.ids + 2 * j);
        int8_t *o = out + r * p->P;
        for (int q = 0; q < p->P; q++) {
            const i32 *A = sc.ids + 2 * p->f[F_PAIR_A][q], *B = sc.ids + 2 * p->f[F_PAIR_B][q];
            o[q] = (int8_t)pair_code_kind(p->f[F_PAIR_KIND][q], A[0], A[1], B[0], B[1]);
        }
    }
    scratch_free(&sc);
}

/* ---------------------------------------------------------------------------------------- */
/* K5-K7 (TM-7): the chain's set bookkeeping.  Rows are ordered as falconer's packed rows   */
/* compare (bytes, lexicographic): on little-endian words that is the byte-swapped words,    */
/* the first word first.                                                                     */

static inline int keycmp(const u64 *a, const u64 *b, int W) {
    for (int w = 0; w < W; w++) {
        u64 x = __builtin_bswap64(a[w]), y = __builtin_bswap64(b[w]);
        if (x != y) return x < y ? -1 : 1;
    }
    return 0;
}

/* stable merge sort of idx[0..k) by the rows X[idx] */
static void sort_states(i64 *idx, i64 k, const u64 *X, int W) {
    if (k < 2) return;
    i64 *tmp = (i64 *)xmalloc(sizeof(i64) * (size_t)k);
    /* insertion sort of runs of 16, then merges */
    const i64 R = 16;
    for (i64 lo = 0; lo < k; lo += R) {
        i64 hi = lo + R < k ? lo + R : k;
        for (i64 i = lo + 1; i < hi; i++) {
            i64 x = idx[i], j = i;
            while (j > lo && keycmp(X + idx[j - 1] * W, X + x * W, W) > 0) { idx[j] = idx[j - 1]; j--; }
            idx[j] = x;
        }
    }
    for (i64 w = R; w < k; w *= 2) {
        for (i64 lo = 0; lo < k; lo += 2 * w) {
            i64 mid = lo + w < k ? lo + w : k, hi = lo + 2 * w < k ? lo + 2 * w : k;
            i64 a = lo, b = mid, o = lo;
            if (mid >= hi || keycmp(X + idx[mid - 1] * W, X + idx[mid] * W, W) <= 0) {
                memcpy(tmp + lo, idx + lo, sizeof(i64) * (size_t)(hi - lo));
                continue;
            }
            while (a < mid && b < hi) tmp[o++] = keycmp(X + idx[b] * W, X + idx[a] * W, W) < 0 ? idx[b++] : idx[a++];
            while (a < mid) tmp[o++] = idx[a++];
            while (b < hi) tmp[o++] = idx[b++];
        }
        memcpy(idx, tmp, sizeof(i64) * (size_t)k);
    }
    free(tmp);
}

/* K7 falconer `StateSpace.unique`: the sorted distinct rows of X (k rows) into u (nu rows),
 * the first occurrence of each (first), the inverse (inv, k).  Returns nu. */
i64 tm_unique(const u64 *X, i64 k, int W, u64 *u, i64 *first, i64 *inv) {
    if (k <= 0) return 0;
    i64 tcap = 32; while (tcap < 2 * k) tcap <<= 1;
    i64 *slot = (i64 *)xmalloc(sizeof(i64) * (size_t)tcap);
    memset(slot, -1, sizeof(i64) * (size_t)tcap);
    i64 *fo = (i64 *)xmalloc(sizeof(i64) * (size_t)k);      /* first occurrence, insertion order */
    i64 *rep = (i64 *)xmalloc(sizeof(i64) * (size_t)k);
    i64 nu = 0, mask = tcap - 1;
    for (i64 i = 0; i < k; i++) {
        const u64 *s = X + i * W;
        i64 q = (i64)(hstate(s, W) & (u64)mask);
        for (;;) {
            i64 x = slot[q];
            if (x < 0) { slot[q] = nu; fo[nu] = i; rep[i] = nu; nu++; break; }
            const u64 *y = X + fo[x] * W;
            int eq = 1;
            for (int w = 0; w < W; w++) if (y[w] != s[w]) { eq = 0; break; }
            if (eq) { rep[i] = x; break; }
            q = (q + 1) & mask;
        }
    }
    free(slot);
    i64 *ord = (i64 *)xmalloc(sizeof(i64) * (size_t)nu);   /* first occurrences, by key */
    for (i64 x = 0; x < nu; x++) ord[x] = fo[x];
    sort_states(ord, nu, X, W);
    i64 *rank = (i64 *)xmalloc(sizeof(i64) * (size_t)nu);
    for (i64 r = 0; r < nu; r++) {
        i64 i0 = ord[r];
        rank[rep[i0]] = r;
        first[r] = i0;
        memcpy(u + r * W, X + i0 * W, sizeof(u64) * W);
    }
    for (i64 i = 0; i < k; i++) inv[i] = rank[rep[i]];
    free(fo); free(rep); free(ord); free(rank);
    return nu;
}

/* the map index of event e for state s (falconer `_Runner._mapidx`) */
static inline int map_index(const i32 *ev_base, const i32 *ev_orient, const u64 *s, int e) {
    int mi = ev_base[e];
    if (ev_orient[e] >= 0) mi ^= getbit(s, ev_orient[e]);
    return mi;
}

/* K6a `_Runner._mapidx(S)[:, act]`: map indices, event-major (na, k): the (k, na) Fortran
 * layout that falconer's column selection has */
void tm_mapidx(const plan_t *p, const u64 *S, i64 k, const i64 *act, i64 na, const i32 *ev_base,
               const i32 *ev_orient, i64 *out) {
    int W = p->W;
    for (i64 q = 0; q < na; q++)
        for (i64 i = 0; i < k; i++) out[q * k + i] = map_index(ev_base, ev_orient, S + i * W, (int)act[q]);
}

/* K6b the hidden-move generator's off-diagonal entries (`_Runner._hidden`): for each event
 * act[q] in turn and each state i of the sorted set S (n rows) whose flip S[i] ^ ev is in S,
 * the entry (i, index of the flip, q), in that order (the order falconer concatenates them).
 * rows, cols, qs hold up to n*na entries; returns their number. */
i64 tm_flip_entries(const plan_t *p, const u64 *S, i64 n, const i64 *act, i64 na, i64 *rows,
                    i64 *cols, i64 *qs) {
    int W = p->W;
    hset_t h; hs_init(&h, W, n + 16);
    for (i64 i = 0; i < n; i++) hs_find(&h, S + i * W, 1, 0, NULL);
    u64 t[MAXW];
    i64 ne = 0;
    for (i64 q = 0; q < na; q++) {
        const u64 *mk = p->ev + act[q] * W;
        for (i64 i = 0; i < n; i++) {
            const u64 *s = S + i * W;
            for (int w = 0; w < W; w++) t[w] = s[w] ^ mk[w];
            i64 j = hs_find(&h, t, 0, 0, NULL);
            if (j < 0) continue;
            rows[ne] = i; cols[ne] = j; qs[ne] = q; ne++;
        }
    }
    hs_free(&h);
    return ne;
}

/* K5 the chain's breakpoint step (`_Runner._jump`, no lazy links): every single-event move
 * of the live states src (k rows) by the events act whose rate (rates[map index]) is
 * positive; their distinct states, checked against codes incrementally (every source matches
 * prev); the moves into consistent states as matrix entries (source, index among the
 * consistent states in sorted order, rate), in falconer's order (source, then event). */
typedef struct {
    int W;
    hset_t h;                    /* the distinct candidates, first-occurrence order */
    i64 nok, ne;
    i64 *okord;                  /* the consistent candidates (hset indices), sorted */
    i64 *erow, *ecol; double *edat;
} jump_t;

void tm_jump_free(jump_t *j) {
    if (!j) return;
    hs_free(&j->h); free(j->okord); free(j->erow); free(j->ecol); free(j->edat); free(j);
}

/* info: [0] distinct candidates (the steps), [1] consistent ones, [2] entries */
jump_t *tm_jump(const plan_t *p, const u64 *src, i64 k, const i64 *act, i64 na,
                const i32 *ev_base, const i32 *ev_orient, const double *rates,
                const int8_t *codes, const int8_t *prev, i64 *info) {
    int W = p->W;
    jump_t *J = (jump_t *)xcalloc(1, sizeof(jump_t));
    J->W = W;
    i64 cap = k * na + 1;
    hs_init(&J->h, W, (k + 16) * 4);
    i64 *csi = (i64 *)xmalloc(sizeof(i64) * (size_t)cap), *cu = (i64 *)xmalloc(sizeof(i64) * (size_t)cap);
    double *cw = (double *)xmalloc(sizeof(double) * (size_t)cap);
    i64 fcap = 1024, nc = 0;
    i64 *fsi = (i64 *)xmalloc(sizeof(i64) * fcap); int *fev = (int *)xmalloc(sizeof(int) * fcap);
    u64 t[MAXW];
    for (i64 s = 0; s < k; s++) {
        const u64 *x = src + s * W;
        for (i64 q = 0; q < na; q++) {
            int e = (int)act[q];
            double w = rates[map_index(ev_base, ev_orient, x, e)];
            if (!(w > 0)) continue;
            const u64 *mk = p->ev + (i64)e * W;
            for (int b = 0; b < W; b++) t[b] = x[b] ^ mk[b];
            int cr; i64 u = hs_find(&J->h, t, 1, 0, &cr);
            if (cr) {
                if (u >= fcap) {
                    fcap *= 2;
                    fsi = (i64 *)realloc(fsi, sizeof(i64) * fcap); fev = (int *)realloc(fev, sizeof(int) * fcap);
                }
                fsi[u] = s; fev[u] = e;
            }
            csi[nc] = s; cu[nc] = u; cw[nc] = w; nc++;
        }
    }
    i64 nu = J->h.n;
    /* the check: each distinct candidate from its first source and event */
    mover_t m; mover_init(&m, p, codes, prev);
    mover_sources(&m, k);
    uint8_t *ok = (uint8_t *)xmalloc((size_t)nu + 1);
    i64 nok = 0;
    for (i64 u = 0; u < nu; u++) {
        ok[u] = (uint8_t)mover_check(&m, fsi[u], src + fsi[u] * W, fev[u], J->h.st + u * W);
        nok += ok[u];
    }
    mover_free(&m);
    J->okord = (i64 *)xmalloc(sizeof(i64) * (size_t)(nok + 1));
    i64 a = 0;
    for (i64 u = 0; u < nu; u++) if (ok[u]) J->okord[a++] = u;
    sort_states(J->okord, nok, J->h.st, W);
    i64 *newi = (i64 *)xmalloc(sizeof(i64) * (size_t)nu + 8);
    for (i64 u = 0; u < nu; u++) newi[u] = -1;
    for (i64 r = 0; r < nok; r++) newi[J->okord[r]] = r;
    i64 ne = 0;
    for (i64 c = 0; c < nc; c++) if (ok[cu[c]]) ne++;
    J->erow = (i64 *)xmalloc(sizeof(i64) * (size_t)(ne + 1));
    J->ecol = (i64 *)xmalloc(sizeof(i64) * (size_t)(ne + 1));
    J->edat = (double *)xmalloc(sizeof(double) * (size_t)(ne + 1));
    ne = 0;
    for (i64 c = 0; c < nc; c++) {
        if (!ok[cu[c]]) continue;
        J->erow[ne] = csi[c]; J->ecol[ne] = newi[cu[c]]; J->edat[ne] = cw[c]; ne++;
    }
    J->nok = nok; J->ne = ne;
    info[0] = nu; info[1] = nok; info[2] = ne;
    free(csi); free(cu); free(cw); free(fsi); free(fev); free(ok); free(newi);
    return J;
}

/* the consistent states (sorted, nok rows) and the entries */
void tm_jump_fetch(const jump_t *J, u64 *states, i64 *rows, i64 *cols, double *data) {
    int W = J->W;
    for (i64 r = 0; r < J->nok; r++) memcpy(states + r * W, J->h.st + J->okord[r] * W, sizeof(u64) * W);
    memcpy(rows, J->erow, sizeof(i64) * (size_t)J->ne);
    memcpy(cols, J->ecol, sizeof(i64) * (size_t)J->ne);
    memcpy(data, J->edat, sizeof(double) * (size_t)J->ne);
}

/* K6c the closure's states sorted (as falconer's `unique` of them) */
void tm_closure_fetch_sorted(const closure_t *c, u64 *out) {
    const hset_t *h = &c->hs;
    i64 *idx = (i64 *)xmalloc(sizeof(i64) * (size_t)(c->nS + 1));
    i64 k = 0;
    for (i64 i = 0; i < h->n; i++) if (h->tag[i] == 1) idx[k++] = i;
    sort_states(idx, k, h->st, h->W);
    for (i64 r = 0; r < k; r++) memcpy(out + r * h->W, h->st + idx[r] * h->W, sizeof(u64) * h->W);
    free(idx);
}

/* ---------------------------------------------------------------------------------------- */
/* K10 (TM-7) the hidden moves' matrix exponential by uniformization                         */
/*                                                                                           */
/* The generator of the hidden moves (no links) is A = O - diag(L): O the symmetric           */
/* off-diagonal rates of the flips that stay in the closure, L each state's total rate (flips */
/* that leave the closure included).  With mu = max L, P = I + A / mu is nonnegative, and     */
/* exp(A) x = sum_k Pois(k; mu) P^k x: every term is nonnegative, so the sum has no           */
/* cancellation and each entry of the result is accurate to a few ulps relative (a dense      */
/* eigendecomposition is accurate only to ~1e-16 of the largest entry).  The Poisson series   */
/* is cut where its tail is below UEXP_TAIL; a mu above UEXP_CHUNK is split into equal        */
/* chunks, exp(A) = exp(A / m)^m, so that exp(-mu / m) does not underflow.  The arithmetic is */
/* plain C (no BLAS), so the result is the same on every CPU.                                 */

#define UEXP_TAIL 1e-18
#define UEXP_CHUNK 256.0

/* COO entries (r, c, w) -> CSR (ptr (n+1), idx, dat), rows in order, entries of a row in
 * their input order */
void tm_coo_csr(i64 n, i64 ne, const i64 *r, const i64 *c, const double *w, i64 *ptr,
                i64 *idx, double *dat) {
    memset(ptr, 0, sizeof(i64) * (size_t)(n + 1));
    for (i64 j = 0; j < ne; j++) ptr[r[j] + 1]++;
    for (i64 i = 0; i < n; i++) ptr[i + 1] += ptr[i];
    i64 *pos = (i64 *)xmalloc(sizeof(i64) * (size_t)(n + 1));
    memcpy(pos, ptr, sizeof(i64) * (size_t)(n + 1));
    for (i64 j = 0; j < ne; j++) { i64 p = pos[r[j]]++; idx[p] = c[j]; dat[p] = w[j]; }
    free(pos);
}

/* y = exp(A) x for nv vectors (columns of x and y, each n long, stored one after another);
 * returns the number of products by P per vector */
i64 tm_uexp(i64 n, const i64 *ptr, const i64 *idx, const double *dat, const double *L,
            const double *x, double *y, i64 nv) {
    double mu = 0.0;
    for (i64 i = 0; i < n; i++) if (L[i] > mu) mu = L[i];
    if (!(mu > 0.0)) { memcpy(y, x, sizeof(double) * (size_t)(n * nv)); return 0; }
    double inv = 1.0 / mu;
    double *dg = (double *)xmalloc(sizeof(double) * (size_t)(3 * n));
    double *u = dg + n, *v = dg + 2 * n;
    for (i64 i = 0; i < n; i++) dg[i] = 1.0 - L[i] * inv;
    i64 m = (i64)ceil(mu / UEXP_CHUNK);
    double t = mu / (double)m, p0 = exp(-t);
    i64 prods = 0;
    for (i64 q = 0; q < nv; q++) {
        double *yq = y + q * n;
        memcpy(yq, x + q * n, sizeof(double) * (size_t)n);
        for (i64 ch = 0; ch < m; ch++) {
            memcpy(u, yq, sizeof(double) * (size_t)n);
            for (i64 i = 0; i < n; i++) yq[i] = p0 * u[i];
            double p = p0;
            for (i64 k = 1; k < 100000; k++) {
                for (i64 i = 0; i < n; i++) {
                    double s = dg[i] * u[i];
                    for (i64 jj = ptr[i]; jj < ptr[i + 1]; jj++) s += dat[jj] * inv * u[idx[jj]];
                    v[i] = s;
                }
                p *= t / (double)k;
                for (i64 i = 0; i < n; i++) yq[i] += p * v[i];
                double *tmp = u; u = v; v = tmp;
                if (q == 0) prods++;
                if ((double)k > t && p * (double)(k + 1) / ((double)(k + 1) - t) < UEXP_TAIL) break;
            }
        }
    }
    free(dg);
    return prods;
}

/* exp(A) applied to a vector given on some states and read on others: x = 0, x[in_idx] = v,
 * y = exp(A) x, out = y[out_idx] (the hidden-move operator's fwd and back) */
void tm_uexp_io(i64 n, const i64 *ptr, const i64 *idx, const double *dat, const double *L,
                i64 nin, const i64 *in_idx, const double *v, i64 nout, const i64 *out_idx,
                double *out) {
    double *x = (double *)xcalloc((size_t)(2 * n), sizeof(double));
    double *y = x + n;
    for (i64 i = 0; i < nin; i++) x[in_idx[i]] = v[i];
    tm_uexp(n, ptr, idx, dat, L, x, y, 1);
    for (i64 i = 0; i < nout; i++) out[i] = y[out_idx[i]];
    free(x);
}

/* K11 (TM-7) a whole hidden step (`_Runner._hidden`, no links): the closure of src (K2c), its
 * states sorted, the generator's off-diagonal entries as CSR (rows in sorted order, a row's
 * entries in event order: the order tm_coo_csr gives K6b's entries), each state's total rate
 * L (the rates of all active events, in event order), and the index of each source in the
 * sorted set.  info: steps, status (0 done, 1 over budget, 2 over cap), size, non-finite
 * rate (1). */
typedef struct { i64 n, ne, ns; u64 *S; i64 *ptr, *idx, *sidx; double *dat, *L; int W; } hid_t;

void tm_hidden_free(hid_t *H) {
    if (!H) return;
    free(H->S); free(H->ptr); free(H->idx); free(H->sidx); free(H->dat); free(H->L); free(H);
}

hid_t *tm_hidden(const plan_t *p, const u64 *src, i64 ns, const int8_t *codes, const i64 *act,
                 i64 na, const i32 *ev_base, const i32 *ev_orient, const double *lens,
                 i64 budget, i64 cap, i64 *info) {
    int W = p->W;
    i64 ci[3];
    closure_t *c = tm_closure(p, src, ns, codes, act, na, budget, cap, ci);
    info[0] = ci[0]; info[1] = ci[1]; info[2] = ci[2]; info[3] = 0;
    if (ci[1]) { tm_closure_free(c); return NULL; }
    hset_t *h = &c->hs;
    i64 n = c->nS;
    hid_t *H = (hid_t *)xcalloc(1, sizeof(hid_t));
    H->W = W; H->n = n; H->ns = ns;
    i64 *ord = (i64 *)xmalloc(sizeof(i64) * (size_t)(n + 1));
    i64 k = 0;
    for (i64 i = 0; i < h->n; i++) if (h->tag[i] == 1) ord[k++] = i;
    sort_states(ord, k, h->st, W);
    i64 *rank = (i64 *)xmalloc(sizeof(i64) * (size_t)(h->n + 1));
    for (i64 i = 0; i < h->n; i++) rank[i] = -1;
    for (i64 r = 0; r < n; r++) rank[ord[r]] = r;
    H->S = (u64 *)xmalloc(sizeof(u64) * (size_t)(n * W + 1));
    for (i64 r = 0; r < n; r++) memcpy(H->S + r * W, h->st + ord[r] * W, sizeof(u64) * W);
    H->L = (double *)xmalloc(sizeof(double) * (size_t)(n + 1));
    H->ptr = (i64 *)xmalloc(sizeof(i64) * (size_t)(n + 1));
    i64 cap_e = n * na + 1;
    H->idx = (i64 *)xmalloc(sizeof(i64) * (size_t)cap_e);
    H->dat = (double *)xmalloc(sizeof(double) * (size_t)cap_e);
    u64 t[MAXW];
    i64 ne = 0;
    int bad = 0;
    H->ptr[0] = 0;
    for (i64 r = 0; r < n; r++) {
        const u64 *s = H->S + r * W;
        double tot = 0.0;
        for (i64 q = 0; q < na; q++) {
            double l = lens[map_index(ev_base, ev_orient, s, (int)act[q])];
            if (!isfinite(l)) bad = 1;
            tot += l;
            const u64 *mk = p->ev + act[q] * W;
            for (int w = 0; w < W; w++) t[w] = s[w] ^ mk[w];
            i64 j = hs_find(h, t, 0, 0, NULL);
            if (j < 0 || h->tag[j] != 1) continue;
            H->idx[ne] = rank[j]; H->dat[ne] = l; ne++;
        }
        H->L[r] = tot;
        H->ptr[r + 1] = ne;
    }
    H->ne = ne;
    H->sidx = (i64 *)xmalloc(sizeof(i64) * (size_t)(ns + 1));
    for (i64 i = 0; i < ns; i++) {
        i64 j = hs_find(h, src + i * W, 0, 0, NULL);
        H->sidx[i] = j < 0 ? -1 : rank[j];
    }
    info[3] = bad;
    free(ord); free(rank);
    tm_closure_free(c);
    return H;
}

/* sizes (n, ne) and the arrays */
void tm_hidden_fetch(const hid_t *H, u64 *S, i64 *ptr, i64 *idx, double *dat, double *L,
                     i64 *sidx) {
    memcpy(S, H->S, sizeof(u64) * (size_t)(H->n * H->W));
    memcpy(ptr, H->ptr, sizeof(i64) * (size_t)(H->n + 1));
    memcpy(idx, H->idx, sizeof(i64) * (size_t)H->ne);
    memcpy(dat, H->dat, sizeof(double) * (size_t)H->ne);
    memcpy(L, H->L, sizeof(double) * (size_t)H->n);
    memcpy(sidx, H->sidx, sizeof(i64) * (size_t)H->ns);
}
i64 tm_hidden_ne(const hid_t *H) { return H->ne; }

/* K12 (TM-7) the chain's pruning decision (`_Runner._prune`, prune > 0, k > 1), exactly as
 * falconer's numpy code: a stable sort by weight; tie groups (a neighbor more than rtol times
 * the larger weight plus atol above the previous one starts a new group); inside a group the
 * states in index order; the cumulative sum (sequential, as np.cumsum) in that order; the
 * first nd states with cumulative weight <= prune are dropped (nd at most k - 1).  keep
 * receives the kept indices in increasing order; returns their number; *dropped the mass. */
static void msort_w(i64 *o, i64 *tmp, i64 n, const double *a) {
    if (n < 2) return;
    if (n <= 16) {
        for (i64 i = 1; i < n; i++) {
            i64 x = o[i], j = i;
            while (j > 0 && a[o[j - 1]] > a[x]) { o[j] = o[j - 1]; j--; }
            o[j] = x;
        }
        return;
    }
    i64 m = n / 2;
    msort_w(o, tmp, m, a); msort_w(o + m, tmp, n - m, a);
    i64 i = 0, j = m, k = 0;
    while (i < m && j < n) tmp[k++] = (a[o[j]] < a[o[i]]) ? o[j++] : o[i++];
    while (i < m) tmp[k++] = o[i++];
    while (j < n) tmp[k++] = o[j++];
    memcpy(o, tmp, sizeof(i64) * (size_t)n);
}
static int cmp_i64(const void *x, const void *y) {
    i64 a = *(const i64 *)x, b = *(const i64 *)y;
    return (a > b) - (a < b);
}
i64 tm_prune(const double *a, i64 n, double prune, double rtol, double atol, i64 *keep,
             double *dropped) {
    i64 *o = (i64 *)xmalloc(sizeof(i64) * (size_t)(2 * n + 1));
    i64 *tmp = o + n;
    for (i64 i = 0; i < n; i++) o[i] = i;
    msort_w(o, tmp, n, a);
    /* tie groups along the sorted order; inside each, indices ascending */
    i64 g0 = 0;
    for (i64 i = 1; i <= n; i++) {
        int brk = (i == n) || (a[o[i]] - a[o[i - 1]] > rtol * a[o[i]] + atol);
        if (brk) {
            if (i - g0 > 1) qsort(o + g0, (size_t)(i - g0), sizeof(i64), cmp_i64);
            g0 = i;
        }
    }
    double c = 0.0, last = 0.0;
    i64 nd = 0;
    for (i64 i = 0; i < n; i++) {
        c += a[o[i]];
        if (c <= prune) { nd = i + 1; last = c; } else break;
    }
    if (nd > n - 1) {
        nd = n - 1;
        /* the cumulative weight at the cut, recomputed in the same order */
        last = 0.0;
        for (i64 i = 0; i < nd; i++) last += a[o[i]];
    }
    *dropped = nd > 0 ? last : 0.0;
    i64 nk = n - nd;
    memcpy(keep, o + nd, sizeof(i64) * (size_t)nk);
    qsort(keep, (size_t)nk, sizeof(i64), cmp_i64);
    free(o);
    return nk;
}
