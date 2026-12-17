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
typedef uint32_t u32;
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

typedef struct { i32 e; u32 hi; } cslot_t;
typedef struct { u64 hash; i64 koff; i32 klen; } cent_t;

typedef struct {
    int S, nparts, nkb, m;
    i32 *slot_codes;             /* S */
    i32 *kb;
    /* key -> id */
    i64 tcap, nent, ecap;
    cslot_t *slot;
    cent_t *ent;
    uint8_t *karena; i64 kn, kcap;
} ctab_t;

ctab_t *tm_ctab_new(const plan_t *p, const i32 *slot_codes, const i32 *kb, i64 nkb) {
    ctab_t *t = (ctab_t *)xcalloc(1, sizeof(ctab_t));
    t->S = 2 * p->no + 2 * p->nt; t->nparts = p->G ? 2 : 1; t->nkb = (int)nkb;
    t->m = t->nparts * t->S + t->nkb;
    t->slot_codes = (i32 *)xmalloc(sizeof(i32) * (t->S + 1)); memcpy(t->slot_codes, slot_codes, sizeof(i32) * t->S);
    t->kb = (i32 *)xmalloc(sizeof(i32) * (nkb + 1)); if (nkb) memcpy(t->kb, kb, sizeof(i32) * nkb);
    t->tcap = 1024; t->slot = (cslot_t *)xmalloc(sizeof(cslot_t) * t->tcap);
    for (i64 i = 0; i < t->tcap; i++) { t->slot[i].e = -1; t->slot[i].hi = 0; }
    return t;
}

void tm_ctab_free(ctab_t *t) {
    if (!t) return;
    free(t->slot_codes); free(t->kb); free(t->slot); free(t->ent); free(t->karena);
    free(t);
}

i64 tm_ctab_size(const ctab_t *t) { return t->nent; }

/* id of key (created when absent: *created) */
static i64 ctab_get(ctab_t *t, const uint8_t *key, i32 len, int *created) {
    u64 hh = hbytes(key, len);
    u32 hi = (u32)(hh >> 32);
    i64 mask = t->tcap - 1, q = (i64)(hh & (u64)mask);
    for (;;) {
        i32 e = t->slot[q].e;
        if (e < 0) break;
        if (t->slot[q].hi == hi) {
            const cent_t *en = &t->ent[e];
            if (en->hash == hh && en->klen == len && !memcmp(t->karena + en->koff, key, len)) {
                *created = 0; return (i64)e;
            }
        }
        q = (q + 1) & mask;
    }
    if (t->nent == t->ecap) {
        t->ecap = t->ecap ? 2 * t->ecap : 1024;
        t->ent = (cent_t *)realloc(t->ent, sizeof(cent_t) * (size_t)t->ecap);
    }
    if (t->kn + len > t->kcap) { t->kcap = 2 * (t->kn + len) + 4096; t->karena = (uint8_t *)realloc(t->karena, t->kcap); }
    i64 e = t->nent++;
    t->ent[e].hash = hh; t->ent[e].koff = t->kn; t->ent[e].klen = len;
    memcpy(t->karena + t->kn, key, len); t->kn += len;
    t->slot[q].e = (i32)e; t->slot[q].hi = hi;
    if (2 * t->nent > t->tcap) {
        t->tcap <<= 1; free(t->slot);
        t->slot = (cslot_t *)xmalloc(sizeof(cslot_t) * t->tcap);
        for (i64 i = 0; i < t->tcap; i++) { t->slot[i].e = -1; t->slot[i].hi = 0; }
        i64 nm = t->tcap - 1;
        for (i64 x = 0; x < t->nent; x++) {
            u64 hx = t->ent[x].hash;
            i64 r = (i64)(hx & (u64)nm);
            while (t->slot[r].e >= 0) r = (r + 1) & nm;
            t->slot[r].e = (i32)x; t->slot[r].hi = (u32)(hx >> 32);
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

/* reusable workspace for tm_uexp / tm_uexp_io (zero malloc/free inside tm_run_chain) */
typedef struct {
    i64 cap_n, cap_ne;
    double *dg, *u, *v, *x, *y, *sdat;
} uexp_ws_t;

static void uexp_ws_init(uexp_ws_t *ws) { memset(ws, 0, sizeof(*ws)); }
static void uexp_ws_free(uexp_ws_t *ws) {
    free(ws->dg); free(ws->u); free(ws->v); free(ws->x); free(ws->y); free(ws->sdat);
    memset(ws, 0, sizeof(*ws));
}
static void uexp_ws_ensure(uexp_ws_t *ws, i64 n, i64 ne) {
    if (n > ws->cap_n) {
        i64 cn = n < 64 ? 64 : n + n / 2;
        ws->dg = (double *)realloc(ws->dg, sizeof(double) * (size_t)cn);
        ws->u = (double *)realloc(ws->u, sizeof(double) * (size_t)cn);
        ws->v = (double *)realloc(ws->v, sizeof(double) * (size_t)cn);
        ws->x = (double *)realloc(ws->x, sizeof(double) * (size_t)cn);
        ws->y = (double *)realloc(ws->y, sizeof(double) * (size_t)cn);
        ws->cap_n = cn;
    }
    if (ne > ws->cap_ne) {
        i64 cne = ne < 128 ? 128 : ne + ne / 2;
        ws->sdat = (double *)realloc(ws->sdat, sizeof(double) * (size_t)cne);
        ws->cap_ne = cne;
    }
}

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

/* y = exp(A) x for nv vectors, reusing workspace `ws` when non-NULL; exact fast paths for
 * ne == 0, n == 1, and n == 2 (cancellation-free analytical 2x2 exponential), and pre-scaled
 * sdat[jj] = dat[jj] * inv for general n > 2. */
static i64 uexp_core(i64 n, const i64 *ptr, const i64 *idx, const double *dat, const double *L,
                     const double *x, double *y, i64 nv, uexp_ws_t *ws, double tail) {
    double eff_tail = (tail > 0.0) ? tail : UEXP_TAIL;
    if (n <= 0 || nv <= 0) return 0;
    i64 ne = ptr[n];
    /* exact fast path: diagonal generator (includes n == 1 with no self-loop) */
    if (ne == 0) {
        if (nv == 1) {
            for (i64 i = 0; i < n; i++) y[i] = exp(-L[i]) * x[i];
        } else {
            for (i64 i = 0; i < n; i++) {
                double e = exp(-L[i]);
                for (i64 q = 0; q < nv; q++) y[q * n + i] = e * x[q * n + i];
            }
        }
        return 0;
    }
    /* exact fast path: n == 1 (possibly with self-loop) */
    if (n == 1) {
        double d0 = -L[0];
        for (i64 jj = ptr[0]; jj < ptr[1]; jj++) d0 += dat[jj];
        double e = exp(d0);
        for (i64 q = 0; q < nv; q++) y[q] = e * x[q];
        return 0;
    }
    /* exact fast path: n == 2 (cancellation-free analytical 2x2 exponential) */
    if (n == 2) {
        double d0 = -L[0], d1 = -L[1], b = 0.0, c = 0.0;
        for (i64 jj = ptr[0]; jj < ptr[1]; jj++) {
            if (idx[jj] == 1) b += dat[jj]; else if (idx[jj] == 0) d0 += dat[jj];
        }
        for (i64 jj = ptr[1]; jj < ptr[2]; jj++) {
            if (idx[jj] == 0) c += dat[jj]; else if (idx[jj] == 1) d1 += dat[jj];
        }
        double tau = 0.5 * (d0 + d1), delta = 0.5 * (d0 - d1), bc = b * c;
        double disc = delta * delta + bc;
        double Delta = disc > 0.0 ? sqrt(disc) : 0.0;
        double e00, e01, e10, e11;
        if (Delta == 0.0) {
            double et = exp(tau);
            e00 = et; e11 = et; e01 = et * b; e10 = et * c;
        } else {
            double ep = exp(tau + Delta), em = exp(tau - Delta), s0;
            if (Delta > 1e-7) {
                s0 = (-ep * expm1(-2.0 * Delta)) / (2.0 * Delta);
            } else {
                double d2 = Delta * Delta;
                s0 = exp(tau) * (1.0 + d2 * ((1.0 / 6.0) + d2 * (1.0 / 120.0)));
            }
            e01 = s0 * b; e10 = s0 * c;
            if (delta >= 0.0) {
                double wp = 0.5 * (1.0 + delta / Delta);
                double wm = bc / (2.0 * Delta * (Delta + delta));
                e00 = wp * ep + wm * em;
                e11 = wm * ep + wp * em;
            } else {
                double a = -delta;
                double wm = 0.5 * (1.0 + a / Delta);
                double wp = bc / (2.0 * Delta * (Delta + a));
                e00 = wp * ep + wm * em;
                e11 = wm * ep + wp * em;
            }
        }
        for (i64 q = 0; q < nv; q++) {
            double x0 = x[2 * q], x1 = x[2 * q + 1];
            y[2 * q] = e00 * x0 + e01 * x1;
            y[2 * q + 1] = e10 * x0 + e11 * x1;
        }
        return 0;
    }
    double mu = 0.0;
    for (i64 i = 0; i < n; i++) if (L[i] > mu) mu = L[i];
    if (!(mu > 0.0)) { memcpy(y, x, sizeof(double) * (size_t)(n * nv)); return 0; }
    double inv = 1.0 / mu;
    uexp_ws_t local;
    if (!ws) { uexp_ws_init(&local); ws = &local; }
    uexp_ws_ensure(ws, n, ne);
    double *dg = ws->dg, *u = ws->u, *v = ws->v, *sdat = ws->sdat;
    for (i64 i = 0; i < n; i++) dg[i] = 1.0 - L[i] * inv;
    for (i64 jj = 0; jj < ne; jj++) sdat[jj] = dat[jj] * inv;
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
                p *= t / (double)k;
                for (i64 i = 0; i < n; i++) {
                    double s = dg[i] * u[i];
                    i64 j0 = ptr[i], j1 = ptr[i + 1];
                    for (i64 jj = j0; jj < j1; jj++) s += sdat[jj] * u[idx[jj]];
                    v[i] = s;
                    yq[i] += p * s;
                }
                double *tmp = u; u = v; v = tmp;
                if (q == 0) prods++;
                if ((double)k > t && p * (double)(k + 1) / ((double)(k + 1) - t) < eff_tail) break;
            }
        }
    }
    if (ws == &local) uexp_ws_free(&local);
    return prods;
}

/* y = exp(A) x for nv vectors (columns of x and y, each n long, stored one after another);
 * returns the number of products by P per vector */
i64 tm_uexp(i64 n, const i64 *ptr, const i64 *idx, const double *dat, const double *L,
            const double *x, double *y, i64 nv) {
    return uexp_core(n, ptr, idx, dat, L, x, y, nv, NULL, UEXP_TAIL);
}

i64 tm_uexp_tol(i64 n, const i64 *ptr, const i64 *idx, const double *dat, const double *L,
                const double *x, double *y, i64 nv, double tail) {
    return uexp_core(n, ptr, idx, dat, L, x, y, nv, NULL, tail);
}

static void uexp_io_ws(i64 n, const i64 *ptr, const i64 *idx, const double *dat, const double *L,
                       i64 nin, const i64 *in_idx, const double *v, i64 nout, const i64 *out_idx,
                       double *out, uexp_ws_t *ws, double tail) {
    if (n <= 0 || nout <= 0) return;
    uexp_ws_t local;
    if (!ws) { uexp_ws_init(&local); ws = &local; }
    uexp_ws_ensure(ws, n, ptr[n]);
    double *x = ws->x, *y = ws->y;
    memset(x, 0, sizeof(double) * (size_t)n);
    if (in_idx) {
        for (i64 i = 0; i < nin; i++) x[in_idx[i]] = v[i];
    } else {
        memcpy(x, v, sizeof(double) * (size_t)nin);
    }
    uexp_core(n, ptr, idx, dat, L, x, y, 1, ws, tail);
    if (out_idx) {
        for (i64 i = 0; i < nout; i++) out[i] = y[out_idx[i]];
    } else {
        memcpy(out, y, sizeof(double) * (size_t)nout);
    }
    if (ws == &local) uexp_ws_free(&local);
}

/* exp(A) applied to a vector given on some states and read on others: x = 0, x[in_idx] = v,
 * y = exp(A) x, out = y[out_idx] (the hidden-move operator's fwd and back) */
void tm_uexp_io(i64 n, const i64 *ptr, const i64 *idx, const double *dat, const double *L,
                i64 nin, const i64 *in_idx, const double *v, i64 nout, const i64 *out_idx,
                double *out) {
    uexp_io_ws(n, ptr, idx, dat, L, nin, in_idx, v, nout, out_idx, out, NULL, UEXP_TAIL);
}

void tm_uexp_io_tol(i64 n, const i64 *ptr, const i64 *idx, const double *dat, const double *L,
                    i64 nin, const i64 *in_idx, const double *v, i64 nout, const i64 *out_idx,
                    double *out, double tail) {
    uexp_io_ws(n, ptr, idx, dat, L, nin, in_idx, v, nout, out_idx, out, NULL, tail);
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

typedef struct { i64 cap; i64 *o; } prune_ws_t;
static void prune_ws_free(prune_ws_t *ws) { free(ws->o); ws->o = NULL; ws->cap = 0; }

static i64 prune_core(const double *a, i64 n, double prune, i64 beam_k, double rtol, double atol,
                      i64 *keep, double *dropped, prune_ws_t *ws) {
    if (n <= 1) {
        for (i64 i = 0; i < n; i++) keep[i] = i;
        *dropped = 0.0;
        return n;
    }
    int use_beam = (beam_k > 0 && n > beam_k);
    if (prune <= 0.0 && !use_beam) {
        i64 nk = 0; double dr = 0.0;
        for (i64 i = 0; i < n; i++) {
            if (a[i] > 0.0) keep[nk++] = i;
            else dr += a[i];
        }
        *dropped = dr;
        return nk;
    }
    i64 *o;
    if (ws) {
        if (n > ws->cap) {
            i64 cn = n < 64 ? 64 : n + n / 2;
            ws->o = (i64 *)realloc(ws->o, sizeof(i64) * (size_t)(2 * cn + 1));
            ws->cap = cn;
        }
        o = ws->o;
    } else {
        o = (i64 *)xmalloc(sizeof(i64) * (size_t)(2 * n + 1));
    }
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
    if (prune > 0.0) {
        for (i64 i = 0; i < n; i++) {
            c += a[o[i]];
            if (c <= prune) { nd = i + 1; last = c; } else break;
        }
    } else {
        for (i64 i = 0; i < n; i++) {
            if (a[o[i]] <= 0.0) { nd = i + 1; last += a[o[i]]; } else break;
        }
    }
    if (use_beam && n - nd > beam_k) {
        nd = n - beam_k;
        if (nd > n - 1) nd = n - 1;
        last = 0.0;
        for (i64 i = 0; i < nd; i++) last += a[o[i]];
    } else if (nd > n - 1) {
        nd = n - 1;
        /* the cumulative weight at the cut, recomputed in the same order */
        last = 0.0;
        for (i64 i = 0; i < nd; i++) last += a[o[i]];
    }
    *dropped = nd > 0 ? last : 0.0;
    i64 nk = n - nd;
    memcpy(keep, o + nd, sizeof(i64) * (size_t)nk);
    qsort(keep, (size_t)nk, sizeof(i64), cmp_i64);
    if (!ws) free(o);
    return nk;
}

i64 tm_prune(const double *a, i64 n, double prune, double rtol, double atol, i64 *keep,
             double *dropped) {
    return prune_core(a, n, prune, 0, rtol, atol, keep, dropped, NULL);
}

i64 tm_prune_beam(const double *a, i64 n, double prune, i64 beam_k, double rtol, double atol,
                  i64 *keep, double *dropped) {
    return prune_core(a, n, prune, beam_k, rtol, atol, keep, dropped, NULL);
}

/* ---------------------------------------------------------------------------------------- */
/* K13 (FALC-E2) fused no-link exact chain (`_Runner.run` in C): filter(-1) + backward(-1)  */
/* -> filter(+1) starting from pi*e0*msgL[k0] (skipping rerun(+1) for all root sizes) ->    */
/* backward(+1) -> optional rerun(-1) (skipped when n_root == 1 or k0 == K - 1); hoists     */
/* closure + CSR topology across knots within the same interval j; keeps live states as u64 */
/* words in C with reusable uexp/prune workspaces across all K sites.                       */

enum {
    CH_OK = 0,
    CH_LIMIT_LIVE = 1,
    CH_LIMIT_STEPS = 2,
    CH_ERR_CONTRADICTION = 3,
    CH_ERR_IMPOSSIBLE = 4,
    CH_ERR_ZERO_NORM = 5,
    CH_ERR_NONFINITE = 6,
    CH_ERR_RESTART_ZERO = 7
};

enum { OP_ID = 0, OP_UNIF = 1, OP_COO = 2, OP_RESTART = 3 };

typedef struct {
    int j;
    i64 n, ne, na;
    i64 *act;
    u64 *S;
    i64 *ptr, *idx;
    i32 *edge_mi;
    i32 *comp;
    i32 n_comp;
} hid_topo_t;

static void hid_topo_free(hid_topo_t *t) {
    if (!t) return;
    free(t->act); free(t->S); free(t->ptr); free(t->idx); free(t->edge_mi); free(t->comp);
    free(t);
}

typedef struct {
    int kind;
    i64 ns, nd;
    /* OP_UNIF */
    const hid_topo_t *topo;
    double *dat, *L;
    i64 *sidx, *kept;         /* kept == NULL means 0..topo->n - 1 */
    /* OP_COO */
    i64 ne;
    i64 *er, *ec;
    double *ed;
    /* OP_RESTART */
    double *pi;
} ch_op_t;

static void ch_op_free(ch_op_t *op) {
    if (!op) return;
    if (op->kind == OP_UNIF) {
        free(op->dat); free(op->L); free(op->sidx); free(op->kept);
    } else if (op->kind == OP_COO) {
        free(op->er); free(op->ec); free(op->ed);
    } else if (op->kind == OP_RESTART) {
        free(op->pi);
    }
    memset(op, 0, sizeof(*op));
}

static void ch_op_fwd(const ch_op_t *op, const double *v, double *out, uexp_ws_t *uws,
                      double uexp_tail) {
    if (op->kind == OP_ID) {
        memcpy(out, v, sizeof(double) * (size_t)op->nd);
    } else if (op->kind == OP_UNIF) {
        uexp_io_ws(op->topo->n, op->topo->ptr, op->topo->idx, op->dat, op->L,
                   op->ns, op->sidx, v, op->nd, op->kept, out, uws, uexp_tail);
        for (i64 i = 0; i < op->nd; i++) if (out[i] < 0.0) out[i] = 0.0;
    } else if (op->kind == OP_COO) {
        memset(out, 0, sizeof(double) * (size_t)op->nd);
        for (i64 i = 0; i < op->ne; i++) out[op->ec[i]] += op->ed[i] * v[op->er[i]];
        for (i64 i = 0; i < op->nd; i++) if (out[i] < 0.0) out[i] = 0.0;
    } else {
        double s = 0.0;
        for (i64 i = 0; i < op->ns; i++) s += v[i];
        for (i64 i = 0; i < op->nd; i++) out[i] = s * op->pi[i];
    }
}

static void ch_op_back(const ch_op_t *op, const double *v, double *out, uexp_ws_t *uws,
                       double uexp_tail) {
    if (op->kind == OP_ID) {
        memcpy(out, v, sizeof(double) * (size_t)op->ns);
    } else if (op->kind == OP_UNIF) {
        uexp_io_ws(op->topo->n, op->topo->ptr, op->topo->idx, op->dat, op->L,
                   op->nd, op->kept, v, op->ns, op->sidx, out, uws, uexp_tail);
    } else if (op->kind == OP_COO) {
        memset(out, 0, sizeof(double) * (size_t)op->ns);
        for (i64 i = 0; i < op->ne; i++) out[op->er[i]] += op->ed[i] * v[op->ec[i]];
    } else {
        double s = 0.0;
        for (i64 i = 0; i < op->nd; i++) s += op->pi[i] * v[i];
        for (i64 i = 0; i < op->ns; i++) out[i] = s;
    }
}

static void ch_op_restrict(ch_op_t *op, const i64 *keep, i64 nk) {
    if (op->kind == OP_ID) {
        /* identity restricted to keep -> COO (keep[i] -> i, weight 1.0) */
        op->kind = OP_COO;
        op->ne = nk;
        op->er = (i64 *)xmalloc(sizeof(i64) * (size_t)(nk + 1));
        op->ec = (i64 *)xmalloc(sizeof(i64) * (size_t)(nk + 1));
        op->ed = (double *)xmalloc(sizeof(double) * (size_t)(nk + 1));
        for (i64 i = 0; i < nk; i++) { op->er[i] = keep[i]; op->ec[i] = i; op->ed[i] = 1.0; }
        op->nd = nk;
    } else if (op->kind == OP_UNIF) {
        i64 *nk_arr = (i64 *)xmalloc(sizeof(i64) * (size_t)(nk + 1));
        if (op->kept) {
            for (i64 i = 0; i < nk; i++) nk_arr[i] = op->kept[keep[i]];
            free(op->kept);
        } else {
            for (i64 i = 0; i < nk; i++) nk_arr[i] = keep[i];
        }
        op->kept = nk_arr;
        op->nd = nk;
    } else if (op->kind == OP_COO) {
        i64 *newi = (i64 *)xmalloc(sizeof(i64) * (size_t)(op->nd + 1));
        for (i64 i = 0; i < op->nd; i++) newi[i] = -1;
        for (i64 i = 0; i < nk; i++) newi[keep[i]] = i;
        i64 ne = 0;
        for (i64 i = 0; i < op->ne; i++) {
            i64 nc = newi[op->ec[i]];
            if (nc < 0) continue;
            op->er[ne] = op->er[i];
            op->ec[ne] = nc;
            op->ed[ne] = op->ed[i];
            ne++;
        }
        op->ne = ne;
        op->nd = nk;
        free(newi);
    } else {
        double *npi = (double *)xmalloc(sizeof(double) * (size_t)(nk + 1));
        for (i64 i = 0; i < nk; i++) npi[i] = op->pi[keep[i]];
        free(op->pi);
        op->pi = npi;
        op->nd = nk;
    }
}

typedef struct {
    int status;
    int W;
    i64 K, n_root;
    i64 steps, max_live, restarts, total_states;
    double log_z, discarded;
    i64 err_int0, err_int1;
    double err_d0, err_d1;
    i64 *n_live;              /* K */
    u64 **live;               /* K arrays of n_live[k] * W */
    double **post;            /* K arrays of n_live[k] */
    double *msgL0, *msgR0;    /* n_root each */
    i64 n_rpos, cap_rpos;
    double *rpos;             /* 2 * n_rpos: (lo, hi) */
} chain_res_t;

void tm_chain_free(chain_res_t *R) {
    if (!R) return;
    if (R->live) { for (i64 k = 0; k < R->K; k++) free(R->live[k]); free(R->live); }
    if (R->post) { for (i64 k = 0; k < R->K; k++) free(R->post[k]); free(R->post); }
    free(R->n_live); free(R->msgL0); free(R->msgR0); free(R->rpos);
    free(R);
}

static void ch_add_rpos(chain_res_t *R, double lo, double hi) {
    if (R->n_rpos == R->cap_rpos) {
        R->cap_rpos = R->cap_rpos ? 2 * R->cap_rpos : 8;
        R->rpos = (double *)realloc(R->rpos, sizeof(double) * (size_t)(2 * R->cap_rpos));
    }
    R->rpos[2 * R->n_rpos] = lo;
    R->rpos[2 * R->n_rpos + 1] = hi;
    R->n_rpos++;
}

static void ch_compute_pi(const u64 *S, i64 n, int W, double exp_log_prior,
                          int n_const, const i32 *const_bits, const double *const_tab,
                          double *out) {
    if (n_const == 0) {
        for (i64 i = 0; i < n; i++) out[i] = exp_log_prior;
        return;
    }
    for (i64 i = 0; i < n; i++) {
        const u64 *s = S + i * W;
        int code = 0;
        for (int q = 0; q < n_const; q++) code |= getbit(s, const_bits[q]) << q;
        out[i] = exp_log_prior * const_tab[code];
    }
}

static void ch_apply_emit(i64 k, const u64 *S, i64 n, int W,
                          const i32 *evid_ptr, const i32 *evid_b, const i32 *evid_o,
                          const double *evid_pr, double *v) {
    i32 e0 = evid_ptr[k], e1 = evid_ptr[k + 1];
    if (e0 == e1) return;
    for (i32 e = e0; e < e1; e++) {
        int b = evid_b[e], o = evid_o[e];
        double pr = evid_pr[e], q = 1.0 - pr;
        if (o < 0) {
            for (i64 i = 0; i < n; i++) v[i] *= getbit(S + i * W, b) ? pr : q;
        } else {
            for (i64 i = 0; i < n; i++) {
                const u64 *s = S + i * W;
                v[i] *= (getbit(s, b) ^ getbit(s, o)) ? pr : q;
            }
        }
    }
}

/* build hid_topo_t + initial dat/L/sidx from closure of src */
static hid_topo_t *ch_build_topo(const plan_t *p, int j, const u64 *src, i64 ns,
                                 const int8_t *codes, const i64 *act, i64 na,
                                 const i32 *ev_base, const i32 *ev_orient, const double *lens,
                                 i64 budget, i64 cap, i64 *out_steps, int *out_status,
                                 i64 *out_size, int *out_bad,
                                 double **out_dat, double **out_L, i64 **out_sidx) {
    int W = p->W;
    i64 ci[3];
    closure_t *c = tm_closure(p, src, ns, codes, act, na, budget, cap, ci);
    *out_steps = ci[0]; *out_status = (int)ci[1]; *out_size = ci[2]; *out_bad = 0;
    if (ci[1]) { tm_closure_free(c); return NULL; }
    hset_t *h = &c->hs;
    i64 n = c->nS;
    hid_topo_t *T = (hid_topo_t *)xcalloc(1, sizeof(hid_topo_t));
    T->j = j; T->n = n; T->na = na;
    T->act = (i64 *)xmalloc(sizeof(i64) * (size_t)(na + 1));
    memcpy(T->act, act, sizeof(i64) * (size_t)na);
    i64 *ord = (i64 *)xmalloc(sizeof(i64) * (size_t)(n + 1));
    i64 k = 0;
    for (i64 i = 0; i < h->n; i++) if (h->tag[i] == 1) ord[k++] = i;
    sort_states(ord, k, h->st, W);
    i64 *rank = (i64 *)xmalloc(sizeof(i64) * (size_t)(h->n + 1));
    for (i64 i = 0; i < h->n; i++) rank[i] = -1;
    for (i64 r = 0; r < n; r++) rank[ord[r]] = r;
    T->S = (u64 *)xmalloc(sizeof(u64) * (size_t)(n * W + 1));
    for (i64 r = 0; r < n; r++) memcpy(T->S + r * W, h->st + ord[r] * W, sizeof(u64) * W);
    double *L = (double *)xmalloc(sizeof(double) * (size_t)(n + 1));
    T->ptr = (i64 *)xmalloc(sizeof(i64) * (size_t)(n + 1));
    i64 cap_e = n * na + 1;
    T->idx = (i64 *)xmalloc(sizeof(i64) * (size_t)cap_e);
    T->edge_mi = (i32 *)xmalloc(sizeof(i32) * (size_t)cap_e);
    double *dat = (double *)xmalloc(sizeof(double) * (size_t)cap_e);
    u64 t[MAXW];
    i64 ne = 0;
    int bad = 0;
    T->ptr[0] = 0;
    for (i64 r = 0; r < n; r++) {
        const u64 *s = T->S + r * W;
        double tot = 0.0;
        for (i64 q = 0; q < na; q++) {
            int mi = map_index(ev_base, ev_orient, s, (int)act[q]);
            double l = lens[mi];
            if (!isfinite(l)) bad = 1;
            tot += l;
            const u64 *mk = p->ev + act[q] * W;
            for (int w = 0; w < W; w++) t[w] = s[w] ^ mk[w];
            i64 jj = hs_find(h, t, 0, 0, NULL);
            if (jj < 0 || h->tag[jj] != 1) continue;
            T->idx[ne] = rank[jj]; T->edge_mi[ne] = (i32)mi; dat[ne] = l; ne++;
        }
        L[r] = tot;
        T->ptr[r + 1] = ne;
    }
    T->ne = ne;
    /* connected components of the undirected CSR graph */
    T->comp = (i32 *)xmalloc(sizeof(i32) * (size_t)(n + 1));
    for (i64 r = 0; r < n; r++) T->comp[r] = -1;
    i64 *qbuf = (i64 *)xmalloc(sizeof(i64) * (size_t)(n + 1));
    i32 nc = 0;
    for (i64 r = 0; r < n; r++) {
        if (T->comp[r] >= 0) continue;
        i64 qh = 0, qt = 0;
        T->comp[r] = nc; qbuf[qt++] = r;
        while (qh < qt) {
            i64 u = qbuf[qh++];
            for (i64 e = T->ptr[u]; e < T->ptr[u + 1]; e++) {
                i64 v = T->idx[e];
                if (T->comp[v] < 0) { T->comp[v] = nc; qbuf[qt++] = v; }
            }
        }
        nc++;
    }
    T->n_comp = nc;
    free(qbuf);
    i64 *sidx = (i64 *)xmalloc(sizeof(i64) * (size_t)(ns + 1));
    for (i64 i = 0; i < ns; i++) {
        i64 jj = hs_find(h, src + i * W, 0, 0, NULL);
        sidx[i] = jj < 0 ? -1 : rank[jj];
    }
    *out_bad = bad;
    *out_dat = dat; *out_L = L; *out_sidx = sidx;
    free(ord); free(rank);
    tm_closure_free(c);
    return T;
}

typedef struct {
    const plan_t *p;
    splan_t *splan;
    i64 K, J, n_maps;
    const i32 *itv;
    const double *pos;
    const int8_t *codes;
    const int8_t *tr_kind;
    const double *tr_lo, *tr_hi;
    const double *cum;            /* n_maps * K */
    const double *rates;          /* (J - 1) * n_maps */
    const i32 *ev_base, *ev_orient;
    const uint8_t *ev_free;
    const i32 *evid_ptr, *evid_b, *evid_o;
    const double *evid_pr;
    int n_const;
    const i32 *const_bits;
    const double *const_tab;
    double exp_log_prior;
    i64 max_live, max_steps, start_steps, closure_cap, beam_k;
    double prune, tie_rtol, tie_atol, uexp_tail;
    int fail_on_contra;
    /* mutable state */
    chain_res_t *R;
    uexp_ws_t uws;
    prune_ws_t pws;
    hid_topo_t **topos;
    i64 n_topos, cap_topos;
    i64 *act_buf;
    double *lens_buf;
    uint8_t *comp_hit;
    i64 cap_comp_hit;
} ch_ctx_t;

static void ch_push_topo(ch_ctx_t *C, hid_topo_t *t) {
    if (C->n_topos == C->cap_topos) {
        C->cap_topos = C->cap_topos ? 2 * C->cap_topos : 16;
        C->topos = (hid_topo_t **)realloc(C->topos, sizeof(hid_topo_t *) * (size_t)C->cap_topos);
    }
    C->topos[C->n_topos++] = t;
}

static i64 ch_active(const ch_ctx_t *C, const double *vals, i64 *out) {
    int E = C->p->E;
    i64 na = 0;
    for (int e = 0; e < E; e++) {
        if (!C->ev_free[e]) continue;
        int b = C->ev_base[e], o = C->ev_orient[e];
        if (vals[b] > 0.0 || (o >= 0 && vals[b ^ 1] > 0.0)) out[na++] = e;
    }
    return na;
}

static int ch_do_restart(ch_ctx_t *C, i64 ns, i64 jn, double lo, double hi,
                         ch_op_t *op, u64 **out_P, i64 *out_np) {
    if (C->fail_on_contra) {
        C->R->status = CH_ERR_CONTRADICTION;
        C->R->err_d0 = lo; C->R->err_d1 = hi;
        return 0;
    }
    i64 bud = C->max_steps - C->R->steps;
    i64 ms = C->start_steps < bud ? C->start_steps : bud;
    if (ms < 1) ms = 1;
    cursor_t *cur = tm_cursor_new(C->splan, C->codes + jn * C->p->P);
    i64 info[2] = {0, 0};
    i64 r = tm_query(cur, C->max_live, ms, info);
    i64 k = r >= 0 ? r : -1 - r;
    int W = C->p->W;
    u64 *raw = k ? (u64 *)xmalloc(sizeof(u64) * (size_t)(k * W)) : NULL;
    if (k) tm_fetch(cur, raw);
    tm_cursor_free(cur);
    C->R->steps += info[0];
    if (C->R->steps > C->max_steps) {
        free(raw);
        C->R->status = CH_LIMIT_STEPS; C->R->err_int0 = 0;
        return 0;
    }
    if (info[1] != 0) {
        free(raw);
        C->R->status = (info[1] == 1) ? CH_LIMIT_LIVE : CH_LIMIT_STEPS;
        C->R->err_int0 = 3; /* restart */
        return 0;
    }
    if (k == 0) {
        free(raw);
        C->R->status = CH_ERR_IMPOSSIBLE;
        C->R->err_int0 = jn;
        return 0;
    }
    u64 *U = (u64 *)xmalloc(sizeof(u64) * (size_t)(k * W));
    i64 *first = (i64 *)xmalloc(sizeof(i64) * (size_t)k);
    i64 *inv = (i64 *)xmalloc(sizeof(i64) * (size_t)k);
    i64 nu = tm_unique(raw, k, W, U, first, inv);
    free(raw); free(first); free(inv);
    C->R->restarts++;
    ch_add_rpos(C->R, lo, hi);
    double *pi = (double *)xmalloc(sizeof(double) * (size_t)(nu + 1));
    ch_compute_pi(U, nu, W, C->exp_log_prior, C->n_const, C->const_bits, C->const_tab, pi);
    memset(op, 0, sizeof(*op));
    op->kind = OP_RESTART; op->ns = ns; op->nd = nu; op->pi = pi;
    *out_P = U; *out_np = nu;
    return 1;
}

static int ch_filter_branch(ch_ctx_t *C, i64 k0, const double *a0, int dir,
                            ch_op_t *ops, double **alphas) {
    const plan_t *p = C->p;
    int W = p->W;
    chain_res_t *R = C->R;
    i64 n0 = R->n_live[k0];
    double s0 = 0.0;
    for (i64 i = 0; i < n0; i++) s0 += a0[i];
    if (!(s0 > 0.0)) { R->status = CH_ERR_ZERO_NORM; return 0; }
    double *a = (double *)xmalloc(sizeof(double) * (size_t)(n0 + 1));
    for (i64 i = 0; i < n0; i++) a[i] = a0[i] / s0;
    alphas[k0] = a;
    i64 k = k0;
    hid_topo_t *cur_topo = NULL;
    i64 *cur_sidx = NULL;
    i64 cur_sidx_cap = 0;
    int cur_sidx_valid = 0;
    i64 *keep = NULL;
    i64 keep_cap = 0;
    while (k + dir >= 0 && k + dir < C->K) {
        i64 kn = k + dir;
        i64 lo_k = k < kn ? k : kn, hi_k = k < kn ? kn : k;
        i64 ns = R->n_live[k];
        const u64 *src = R->live[k];
        ch_op_t op; memset(&op, 0, sizeof(op));
        u64 *P = NULL;
        i64 np = 0;
        double *an = NULL;
        int used_hoist_topo = 0;
        if (C->itv[lo_k] == C->itv[hi_k]) {
            /* hidden step inside interval j */
            int j = C->itv[lo_k];
            for (i64 m = 0; m < C->n_maps; m++) {
                C->lens_buf[m] = C->cum[m * C->K + lo_k + 1] - C->cum[m * C->K + lo_k];
            }
            i64 na = ch_active(C, C->lens_buf, C->act_buf);
            if (na == 0 || ns == 0) {
                op.kind = OP_ID; op.ns = ns; op.nd = ns;
                P = (u64 *)xmalloc(sizeof(u64) * (size_t)(ns * W + 1));
                if (ns) memcpy(P, src, sizeof(u64) * (size_t)(ns * W));
                np = ns;
                an = (double *)xmalloc(sizeof(double) * (size_t)(ns + 1));
                if (ns) memcpy(an, a, sizeof(double) * (size_t)ns);
                /* keep cur_topo valid if it was valid */
                used_hoist_topo = cur_sidx_valid;
            } else {
                /* check if we can reuse cur_topo (same interval, same active events,
                   every connected component hit by src) */
                int can_reuse = 0;
                if (cur_topo && cur_topo->j == j && cur_sidx_valid && cur_topo->na == na &&
                    memcmp(cur_topo->act, C->act_buf, sizeof(i64) * (size_t)na) == 0) {
                    if (cur_topo->n_comp <= 1) {
                        can_reuse = (ns > 0);
                    } else {
                        if (cur_topo->n_comp > C->cap_comp_hit) {
                            C->cap_comp_hit = cur_topo->n_comp + 16;
                            C->comp_hit = (uint8_t *)realloc(C->comp_hit, (size_t)C->cap_comp_hit);
                        }
                        memset(C->comp_hit, 0, (size_t)cur_topo->n_comp);
                        i32 hits = 0;
                        for (i64 i = 0; i < ns; i++) {
                            i32 cc = cur_topo->comp[cur_sidx[i]];
                            if (!C->comp_hit[cc]) { C->comp_hit[cc] = 1; hits++; }
                        }
                        can_reuse = (hits == cur_topo->n_comp);
                    }
                }
                if (can_reuse) {
                    i64 n = cur_topo->n, ne = cur_topo->ne;
                    double *dat = (double *)xmalloc(sizeof(double) * (size_t)(ne + 1));
                    double *L = (double *)xmalloc(sizeof(double) * (size_t)(n + 1));
                    int bad = 0;
                    for (i64 jj = 0; jj < ne; jj++) {
                        double l = C->lens_buf[cur_topo->edge_mi[jj]];
                        if (!isfinite(l)) bad = 1;
                        dat[jj] = l;
                    }
                    for (i64 r = 0; r < n; r++) {
                        const u64 *s = cur_topo->S + r * W;
                        double tot = 0.0;
                        for (i64 q = 0; q < na; q++) {
                            double l = C->lens_buf[map_index(C->ev_base, C->ev_orient, s, (int)C->act_buf[q])];
                            if (!isfinite(l)) bad = 1;
                            tot += l;
                        }
                        L[r] = tot;
                    }
                    if (bad) {
                        free(dat); free(L);
                        R->status = CH_ERR_NONFINITE;
                        R->err_d0 = C->pos[lo_k]; R->err_d1 = C->pos[lo_k + 1];
                        free(cur_sidx); free(keep);
                        return 0;
                    }
                    i64 *sidx = (i64 *)xmalloc(sizeof(i64) * (size_t)(ns + 1));
                    memcpy(sidx, cur_sidx, sizeof(i64) * (size_t)ns);
                    op.kind = OP_UNIF; op.ns = ns; op.nd = n;
                    op.topo = cur_topo; op.dat = dat; op.L = L; op.sidx = sidx; op.kept = NULL;
                    P = (u64 *)xmalloc(sizeof(u64) * (size_t)(n * W + 1));
                    memcpy(P, cur_topo->S, sizeof(u64) * (size_t)(n * W));
                    np = n;
                    an = (double *)xmalloc(sizeof(double) * (size_t)(n + 1));
                    ch_op_fwd(&op, a, an, &C->uws, C->uexp_tail);
                    used_hoist_topo = 1;
                } else {
                    i64 st = 0, sz = 0; int cstat = 0, bad = 0;
                    double *dat = NULL, *L = NULL; i64 *sidx = NULL;
                    hid_topo_t *T = ch_build_topo(p, j, src, ns, C->codes + (i64)j * p->P,
                                                  C->act_buf, na, C->ev_base, C->ev_orient,
                                                  C->lens_buf, C->max_steps - R->steps,
                                                  C->closure_cap, &st, &cstat, &sz, &bad,
                                                  &dat, &L, &sidx);
                    if (cstat == 1) {
                        R->status = CH_LIMIT_STEPS; R->err_int0 = 1;
                        free(cur_sidx); free(keep); return 0;
                    }
                    if (cstat == 2) {
                        R->status = CH_LIMIT_LIVE; R->err_int0 = 1; R->err_int1 = sz;
                        free(cur_sidx); free(keep); return 0;
                    }
                    R->steps += st;
                    if (R->steps > C->max_steps) {
                        hid_topo_free(T); free(dat); free(L); free(sidx);
                        R->status = CH_LIMIT_STEPS; R->err_int0 = 0;
                        free(cur_sidx); free(keep); return 0;
                    }
                    if (bad) {
                        hid_topo_free(T); free(dat); free(L); free(sidx);
                        R->status = CH_ERR_NONFINITE;
                        R->err_d0 = C->pos[lo_k]; R->err_d1 = C->pos[lo_k + 1];
                        free(cur_sidx); free(keep); return 0;
                    }
                    ch_push_topo(C, T);
                    cur_topo = T;
                    op.kind = OP_UNIF; op.ns = ns; op.nd = T->n;
                    op.topo = T; op.dat = dat; op.L = L; op.sidx = sidx; op.kept = NULL;
                    P = (u64 *)xmalloc(sizeof(u64) * (size_t)(T->n * W + 1));
                    memcpy(P, T->S, sizeof(u64) * (size_t)(T->n * W));
                    np = T->n;
                    an = (double *)xmalloc(sizeof(double) * (size_t)(T->n + 1));
                    ch_op_fwd(&op, a, an, &C->uws, C->uexp_tail);
                    used_hoist_topo = 1;
                }
            }
        } else {
            /* breakpoint transition between intervals */
            cur_topo = NULL; cur_sidx_valid = 0;
            i64 j = (i64)C->itv[lo_k];
            i64 jn = (i64)C->itv[kn];
            if (C->tr_kind[j] == 2) { /* RESTART */
                if (!ch_do_restart(C, ns, jn, C->tr_lo[j], C->tr_hi[j], &op, &P, &np)) {
                    free(cur_sidx); free(keep); return 0;
                }
                an = (double *)xmalloc(sizeof(double) * (size_t)(np + 1));
                ch_op_fwd(&op, a, an, &C->uws, C->uexp_tail);
            } else { /* POINT */
                const double *rt = C->rates + j * C->n_maps;
                i64 na = ch_active(C, rt, C->act_buf);
                int jumped = 0;
                if (na > 0 && ns > 0) {
                    i64 jinfo[3] = {0, 0, 0};
                    jump_t *J = tm_jump(p, src, ns, C->act_buf, na, C->ev_base, C->ev_orient, rt,
                                        C->codes + jn * p->P, C->codes + (i64)C->itv[k] * p->P, jinfo);
                    i64 nu = jinfo[0], nok = jinfo[1], ne = jinfo[2];
                    R->steps += nu;
                    if (R->steps > C->max_steps) {
                        tm_jump_free(J);
                        R->status = CH_LIMIT_STEPS; R->err_int0 = 0;
                        free(cur_sidx); free(keep); return 0;
                    }
                    if (nok > 0) {
                        P = (u64 *)xmalloc(sizeof(u64) * (size_t)(nok * W + 1));
                        i64 *er = (i64 *)xmalloc(sizeof(i64) * (size_t)(ne + 1));
                        i64 *ec = (i64 *)xmalloc(sizeof(i64) * (size_t)(ne + 1));
                        double *ed = (double *)xmalloc(sizeof(double) * (size_t)(ne + 1));
                        tm_jump_fetch(J, P, er, ec, ed);
                        op.kind = OP_COO; op.ns = ns; op.nd = nok;
                        op.ne = ne; op.er = er; op.ec = ec; op.ed = ed;
                        np = nok;
                        an = (double *)xmalloc(sizeof(double) * (size_t)(nok + 1));
                        ch_op_fwd(&op, a, an, &C->uws, C->uexp_tail);
                        jumped = 1;
                    }
                    tm_jump_free(J);
                }
                if (!jumped) {
                    if (!ch_do_restart(C, ns, jn, C->tr_lo[j], C->tr_hi[j], &op, &P, &np)) {
                        free(cur_sidx); free(keep); return 0;
                    }
                    an = (double *)xmalloc(sizeof(double) * (size_t)(np + 1));
                    ch_op_fwd(&op, a, an, &C->uws, C->uexp_tail);
                }
            }
        }
        /* emit at kn */
        ch_apply_emit(kn, P, np, W, C->evid_ptr, C->evid_b, C->evid_o, C->evid_pr, an);
        double s = 0.0;
        for (i64 i = 0; i < np; i++) s += an[i];
        if (!(s > 0.0)) {
            ch_op_free(&op); free(P); free(an);
            cur_topo = NULL; cur_sidx_valid = 0; used_hoist_topo = 0;
            if (!ch_do_restart(C, ns, (i64)C->itv[kn], C->pos[lo_k], C->pos[hi_k], &op, &P, &np)) {
                free(cur_sidx); free(keep); return 0;
            }
            an = (double *)xmalloc(sizeof(double) * (size_t)(np + 1));
            ch_op_fwd(&op, a, an, &C->uws, C->uexp_tail);
            ch_apply_emit(kn, P, np, W, C->evid_ptr, C->evid_b, C->evid_o, C->evid_pr, an);
            s = 0.0;
            for (i64 i = 0; i < np; i++) s += an[i];
            if (!(s > 0.0)) {
                ch_op_free(&op); free(P); free(an);
                R->status = CH_ERR_RESTART_ZERO;
                free(cur_sidx); free(keep); return 0;
            }
        }
        for (i64 i = 0; i < np; i++) an[i] /= s;
        if (np > keep_cap) {
            keep_cap = np < 64 ? 64 : np + np / 2;
            keep = (i64 *)realloc(keep, sizeof(i64) * (size_t)keep_cap);
        }
        double dropped = 0.0;
        i64 nk = prune_core(an, np, C->prune, C->beam_k, C->tie_rtol, C->tie_atol, keep, &dropped, &C->pws);
        if (nk < np) {
            ch_op_restrict(&op, keep, nk);
            u64 *Pk = (u64 *)xmalloc(sizeof(u64) * (size_t)(nk * W + 1));
            double *ak = (double *)xmalloc(sizeof(double) * (size_t)(nk + 1));
            double sk = 0.0;
            for (i64 i = 0; i < nk; i++) {
                memcpy(Pk + i * W, P + keep[i] * W, sizeof(u64) * W);
                ak[i] = an[keep[i]];
                sk += ak[i];
            }
            for (i64 i = 0; i < nk; i++) ak[i] /= sk;
            free(P); free(an);
            P = Pk; an = ak; np = nk;
            R->discarded += dropped;
            if (used_hoist_topo && cur_topo) {
                if (nk > cur_sidx_cap) {
                    cur_sidx_cap = nk < 64 ? 64 : nk + nk / 2;
                    cur_sidx = (i64 *)realloc(cur_sidx, sizeof(i64) * (size_t)cur_sidx_cap);
                }
                if (op.kind == OP_UNIF && op.kept) {
                    memcpy(cur_sidx, op.kept, sizeof(i64) * (size_t)nk);
                    cur_sidx_valid = 1;
                } else {
                    cur_sidx_valid = 0;
                }
            }
        } else if (used_hoist_topo && cur_topo) {
            if (op.kind == OP_UNIF) {
                if (np > cur_sidx_cap) {
                    cur_sidx_cap = np < 64 ? 64 : np + np / 2;
                    cur_sidx = (i64 *)realloc(cur_sidx, sizeof(i64) * (size_t)cur_sidx_cap);
                }
                for (i64 i = 0; i < np; i++) cur_sidx[i] = i;
                cur_sidx_valid = 1;
            }
            /* if op.kind == OP_ID and nk == np, cur_sidx remains unchanged */
        }
        if (np > C->max_live) {
            ch_op_free(&op); free(P); free(an);
            R->status = CH_LIMIT_LIVE; R->err_int0 = 2; R->err_int1 = np; R->err_d0 = (double)kn;
            free(cur_sidx); free(keep); return 0;
        }
        if (np > R->max_live) R->max_live = np;
        R->live[kn] = P;
        R->n_live[kn] = np;
        ops[k] = op;
        alphas[kn] = an;
        a = an;
        k = kn;
    }
    free(cur_sidx); free(keep);
    return 1;
}

static double ch_backward_branch(ch_ctx_t *C, i64 k0, int dir, const ch_op_t *ops, double **msgs) {
    chain_res_t *R = C->R;
    int W = C->p->W;
    i64 kend = dir > 0 ? (C->K - 1) : 0;
    i64 nend = R->n_live[kend];
    msgs[kend] = (double *)xmalloc(sizeof(double) * (size_t)(nend + 1));
    for (i64 i = 0; i < nend; i++) msgs[kend][i] = 1.0;
    double logs = 0.0;
    double *tmp = NULL;
    i64 tmp_cap = 0;
    for (i64 k = kend - dir; dir > 0 ? (k >= k0) : (k <= k0); k -= dir) {
        i64 kn = k + dir;
        i64 n_kn = R->n_live[kn], n_k = R->n_live[k];
        if (n_kn > tmp_cap) {
            tmp_cap = n_kn < 64 ? 64 : n_kn + n_kn / 2;
            tmp = (double *)realloc(tmp, sizeof(double) * (size_t)tmp_cap);
        }
        memcpy(tmp, msgs[kn], sizeof(double) * (size_t)n_kn);
        ch_apply_emit(kn, R->live[kn], n_kn, W, C->evid_ptr, C->evid_b, C->evid_o, C->evid_pr, tmp);
        double *v = (double *)xmalloc(sizeof(double) * (size_t)(n_k + 1));
        ch_op_back(&ops[k], tmp, v, &C->uws, C->uexp_tail);
        double s = 0.0;
        for (i64 i = 0; i < n_k; i++) if (v[i] > s) s = v[i];
        if (!(s > 0.0)) {
            for (i64 i = 0; i < n_k; i++) v[i] = 1.0;
            s = 1.0;
        } else {
            double inv = 1.0 / s;
            for (i64 i = 0; i < n_k; i++) v[i] *= inv;
        }
        logs += log(s);
        msgs[k] = v;
    }
    free(tmp);
    return logs;
}

chain_res_t *tm_run_chain(
    const plan_t *p, splan_t *splan,
    i64 K, i64 J, i64 n_maps,
    const i32 *itv, const double *pos,
    const int8_t *codes, const int8_t *tr_kind, const double *tr_lo, const double *tr_hi,
    const double *cum, const double *rates,
    const i32 *ev_base, const i32 *ev_orient, const uint8_t *ev_free,
    const i32 *evid_ptr, const i32 *evid_b, const i32 *evid_o, const double *evid_pr,
    i64 n_const, const i32 *const_bits, const double *const_tab, double log_prior,
    i64 k0, i64 n_root, const u64 *root_words,
    i64 max_live, i64 max_steps, i64 start_steps, i64 closure_cap, i64 steps_so_far,
    double prune, double tie_rtol, double tie_atol, int fail_on_contra,
    double uexp_tail, i64 beam_k)
{
    int W = p->W;
    chain_res_t *R = (chain_res_t *)xcalloc(1, sizeof(chain_res_t));
    R->status = CH_OK;
    R->W = W; R->K = K; R->n_root = n_root;
    R->steps = steps_so_far;
    R->max_live = n_root;
    R->n_live = (i64 *)xcalloc((size_t)(K + 1), sizeof(i64));
    R->live = (u64 **)xcalloc((size_t)(K + 1), sizeof(u64 *));
    R->post = (double **)xcalloc((size_t)(K + 1), sizeof(double *));

    ch_ctx_t C;
    memset(&C, 0, sizeof(C));
    C.p = p; C.splan = splan; C.K = K; C.J = J; C.n_maps = n_maps;
    C.itv = itv; C.pos = pos; C.codes = codes;
    C.tr_kind = tr_kind; C.tr_lo = tr_lo; C.tr_hi = tr_hi;
    C.cum = cum; C.rates = rates;
    C.ev_base = ev_base; C.ev_orient = ev_orient; C.ev_free = ev_free;
    C.evid_ptr = evid_ptr; C.evid_b = evid_b; C.evid_o = evid_o; C.evid_pr = evid_pr;
    C.n_const = (int)n_const; C.const_bits = const_bits; C.const_tab = const_tab;
    C.exp_log_prior = exp(log_prior);
    C.max_live = max_live; C.max_steps = max_steps;
    C.start_steps = start_steps; C.closure_cap = closure_cap; C.beam_k = beam_k;
    C.prune = prune; C.tie_rtol = tie_rtol; C.tie_atol = tie_atol;
    C.uexp_tail = (uexp_tail > 0.0) ? uexp_tail : UEXP_TAIL;
    C.fail_on_contra = fail_on_contra;
    C.R = R;
    uexp_ws_init(&C.uws);
    C.act_buf = (i64 *)xmalloc(sizeof(i64) * (size_t)(p->E + 1));
    C.lens_buf = (double *)xmalloc(sizeof(double) * (size_t)(n_maps + 1));

    R->live[k0] = (u64 *)xmalloc(sizeof(u64) * (size_t)(n_root * W + 1));
    memcpy(R->live[k0], root_words, sizeof(u64) * (size_t)(n_root * W));
    R->n_live[k0] = n_root;

    double *pi = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
    double *e0 = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
    double *pie0 = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
    ch_compute_pi(R->live[k0], n_root, W, C.exp_log_prior, C.n_const, const_bits, const_tab, pi);
    for (i64 i = 0; i < n_root; i++) e0[i] = 1.0;
    ch_apply_emit(k0, R->live[k0], n_root, W, evid_ptr, evid_b, evid_o, evid_pr, e0);
    for (i64 i = 0; i < n_root; i++) pie0[i] = pi[i] * e0[i];

    ch_op_t *opsL = (ch_op_t *)xcalloc((size_t)(K + 1), sizeof(ch_op_t));
    ch_op_t *opsR = (ch_op_t *)xcalloc((size_t)(K + 1), sizeof(ch_op_t));
    double **alphaL = (double **)xcalloc((size_t)(K + 1), sizeof(double *));
    double **alphaR = (double **)xcalloc((size_t)(K + 1), sizeof(double *));
    double **msgL = (double **)xcalloc((size_t)(K + 1), sizeof(double *));
    double **msgR = (double **)xcalloc((size_t)(K + 1), sizeof(double *));

    /* 1. Left branch: filter(-1) + backward(-1) first */
    if (!ch_filter_branch(&C, k0, pie0, -1, opsL, alphaL)) goto cleanup;
    double lsL = ch_backward_branch(&C, k0, -1, opsL, msgL);

    /* 2. Right branch: filter(+1) starting from pi*e0*msgL[k0] (eliminates rerun(+1)!) */
    double *a0R = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
    for (i64 i = 0; i < n_root; i++) a0R[i] = pie0[i] * msgL[k0][i];
    if (!ch_filter_branch(&C, k0, a0R, +1, opsR, alphaR)) { free(a0R); goto cleanup; }
    free(a0R);
    double lsR = ch_backward_branch(&C, k0, +1, opsR, msgR);

    /* 3. Root normalizer and log_z */
    double *w0 = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
    double z0 = 0.0;
    for (i64 i = 0; i < n_root; i++) {
        w0[i] = pie0[i] * msgR[k0][i] * msgL[k0][i];
        z0 += w0[i];
    }
    if (!(z0 > 0.0)) { free(w0); R->status = CH_ERR_ZERO_NORM; goto cleanup; }
    R->log_z = log(z0) + lsR + lsL;
    R->msgL0 = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
    R->msgR0 = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
    memcpy(R->msgL0, msgL[k0], sizeof(double) * (size_t)n_root);
    memcpy(R->msgR0, msgR[k0], sizeof(double) * (size_t)n_root);

    /* 4. Posteriors at root and right branch (no rerun(+1)!) */
    R->post[k0] = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
    for (i64 i = 0; i < n_root; i++) R->post[k0][i] = w0[i] / z0;
    free(w0);
    for (i64 k = k0 + 1; k < K; k++) {
        i64 nk = R->n_live[k];
        double *pk = (double *)xmalloc(sizeof(double) * (size_t)(nk + 1));
        double gs = 0.0;
        for (i64 i = 0; i < nk; i++) { pk[i] = alphaR[k][i] * msgR[k][i]; gs += pk[i]; }
        if (gs > 0.0) { double inv = 1.0 / gs; for (i64 i = 0; i < nk; i++) pk[i] *= inv; }
        R->post[k] = pk;
    }

    /* 5. Left branch posteriors: skip rerun(-1) when n_root == 1 or k0 == K - 1 */
    int skip_rerun_L = (n_root == 1) || (k0 == K - 1);
    if (!skip_rerun_L) {
        int all_eq = 1;
        double ref_m = -1.0;
        for (i64 i = 0; i < n_root; i++) {
            if (!(pie0[i] > 0.0)) continue;
            if (ref_m < 0.0) ref_m = msgR[k0][i];
            else if (msgR[k0][i] != ref_m) { all_eq = 0; break; }
        }
        if (all_eq) skip_rerun_L = 1;
    }
    if (skip_rerun_L) {
        for (i64 k = 0; k < k0; k++) {
            i64 nk = R->n_live[k];
            double *pk = (double *)xmalloc(sizeof(double) * (size_t)(nk + 1));
            double gs = 0.0;
            for (i64 i = 0; i < nk; i++) { pk[i] = alphaL[k][i] * msgL[k][i]; gs += pk[i]; }
            if (gs > 0.0) { double inv = 1.0 / gs; for (i64 i = 0; i < nk; i++) pk[i] *= inv; }
            R->post[k] = pk;
        }
    } else {
        double *a = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
        double sa = 0.0;
        for (i64 i = 0; i < n_root; i++) { a[i] = pie0[i] * msgR[k0][i]; sa += a[i]; }
        if (sa > 0.0) { double inv = 1.0 / sa; for (i64 i = 0; i < n_root; i++) a[i] *= inv; }
        for (i64 k = k0; k > 0; k--) {
            i64 kn = k - 1;
            i64 nk = R->n_live[kn];
            double *an = (double *)xmalloc(sizeof(double) * (size_t)(nk + 1));
            ch_op_fwd(&opsL[k], a, an, &C.uws, C.uexp_tail);
            free(a);
            ch_apply_emit(kn, R->live[kn], nk, W, evid_ptr, evid_b, evid_o, evid_pr, an);
            double s = 0.0;
            for (i64 i = 0; i < nk; i++) s += an[i];
            if (s > 0.0) { double inv = 1.0 / s; for (i64 i = 0; i < nk; i++) an[i] *= inv; }
            double *pk = (double *)xmalloc(sizeof(double) * (size_t)(nk + 1));
            double gs = 0.0;
            for (i64 i = 0; i < nk; i++) { pk[i] = an[i] * msgL[kn][i]; gs += pk[i]; }
            if (gs > 0.0) { double inv = 1.0 / gs; for (i64 i = 0; i < nk; i++) pk[i] *= inv; }
            R->post[kn] = pk;
            a = an;
        }
        free(a);
    }

    i64 tot = 0;
    for (i64 k = 0; k < K; k++) tot += R->n_live[k];
    R->total_states = tot;

cleanup:
    for (i64 k = 0; k < K; k++) {
        ch_op_free(&opsL[k]); ch_op_free(&opsR[k]);
        free(alphaL[k]); free(alphaR[k]); free(msgL[k]); free(msgR[k]);
    }
    free(opsL); free(opsR); free(alphaL); free(alphaR); free(msgL); free(msgR);
    free(pi); free(e0); free(pie0);
    for (i64 i = 0; i < C.n_topos; i++) hid_topo_free(C.topos[i]);
    free(C.topos);
    uexp_ws_free(&C.uws); prune_ws_free(&C.pws);
    free(C.act_buf); free(C.lens_buf); free(C.comp_hit);
    return R;
}

void tm_chain_meta(const chain_res_t *R, i64 *iinfo, double *dinfo) {
    iinfo[0] = R->status;
    iinfo[1] = R->steps;
    iinfo[2] = R->max_live;
    iinfo[3] = R->restarts;
    iinfo[4] = R->total_states;
    iinfo[5] = R->err_int0;
    iinfo[6] = R->err_int1;
    iinfo[7] = R->n_rpos;
    dinfo[0] = R->log_z;
    dinfo[1] = R->discarded;
    dinfo[2] = R->err_d0;
    dinfo[3] = R->err_d1;
}

void tm_chain_fetch(const chain_res_t *R, i64 *site_off, u64 *all_words, double *all_post,
                    double *msgL0, double *msgR0, double *rpos) {
    i64 off = 0;
    int W = R->W;
    site_off[0] = 0;
    for (i64 k = 0; k < R->K; k++) {
        i64 nk = R->n_live[k];
        if (nk) {
            memcpy(all_words + off * W, R->live[k], sizeof(u64) * (size_t)(nk * W));
            memcpy(all_post + off, R->post[k], sizeof(double) * (size_t)nk);
        }
        off += nk;
        site_off[k + 1] = off;
    }
    if (R->msgL0 && msgL0) memcpy(msgL0, R->msgL0, sizeof(double) * (size_t)R->n_root);
    if (R->msgR0 && msgR0) memcpy(msgR0, R->msgR0, sizeof(double) * (size_t)R->n_root);
    if (R->n_rpos && rpos) memcpy(rpos, R->rpos, sizeof(double) * (size_t)(2 * R->n_rpos));
}

/* ---------------------------------------------------------------------------------------- */
/* K14 (FALC-E2) direct label posteriors and integer canonical config extraction on u64     */
/* live states                                                                              */

void tm_label_post(const u64 *all_words, const double *all_post, const i64 *site_off, i64 K,
                   int W, i64 n_lab, const i32 *bb, const i32 *ob, double *out) {
    for (i64 k = 0; k < K; k++) {
        i64 s0 = site_off[k], s1 = site_off[k + 1];
        for (i64 q = 0; q < n_lab; q++) {
            int b = bb[q], o = ob[q];
            double acc = 0.0;
            if (o < 0) {
                for (i64 r = s0; r < s1; r++) {
                    if (getbit(all_words + r * W, b)) acc += all_post[r];
                }
            } else {
                for (i64 r = s0; r < s1; r++) {
                    const u64 *s = all_words + r * W;
                    if (getbit(s, b) ^ getbit(s, o)) acc += all_post[r];
                }
            }
            out[q * K + k] = acc;
        }
    }
}

typedef struct {
    i64 n_cfg, total_kept;
    int S;
    double dropped_mass;
    i32 *cfg_ncls;
    int16_t *cfg_slots;       /* n_cfg * S */
    i64 *site_ptr;            /* K + 1 */
    i64 *site_cid;            /* total_kept */
    double *site_w;           /* total_kept */
} cfg_ext_t;

void tm_extract_configs_free(cfg_ext_t *E) {
    if (!E) return;
    free(E->cfg_ncls); free(E->cfg_slots);
    free(E->site_ptr); free(E->site_cid); free(E->site_w);
    free(E);
}

typedef struct { i64 cid; double w; } cw_pair_t;
static int cmp_cw_pair(const void *x, const void *y) {
    i64 a = ((const cw_pair_t *)x)->cid, b = ((const cw_pair_t *)y)->cid;
    return (a > b) - (a < b);
}
static int cmp_cw_desc(const void *x, const void *y) {
    double wa = ((const cw_pair_t *)x)->w, wb = ((const cw_pair_t *)y)->w;
    if (wa > wb) return -1;
    if (wa < wb) return 1;
    i64 a = ((const cw_pair_t *)x)->cid, b = ((const cw_pair_t *)y)->cid;
    return (a > b) - (a < b);
}

/* Extract canonical integer configuration tables across all K sites directly from u64 live
 * states (no links, p->G == 0).
 * obs_kind[j]: 0 = unlabeled ('u'), 1 = labeled ('l'), 2 = side-coded ('s').
 * Output cfg_slots row (length S = 2*no + 2*nt):
 *   slots 2*j, 2*j+1: (obs_a[j], obs_b[j]) — for 'u', ordered obs_a <= obs_b; for 'l',
 *                     hap 0 and hap 1; for 's', graph-maternal (label 2) and graph-paternal (3);
 *   slots 2*no + 2*t, 2*no + 2*t + 1: (tgt_a[t], tgt_b[t]) ordered tgt_a <= tgt_b. */
cfg_ext_t *tm_extract_configs(const plan_t *p, const u64 *all_words, const double *all_post,
                              const i64 *site_off, i64 K, const int8_t *obs_kind,
                              double min_weight, double max_cum_mass, int renormalize,
                              i64 *out_info, double *out_dropped) {
    int no = p->no, nt = p->nt, W = p->W, S = 2 * no + 2 * nt;
    cfg_ext_t *E = (cfg_ext_t *)xcalloc(1, sizeof(cfg_ext_t));
    E->S = S;
    E->site_ptr = (i64 *)xcalloc((size_t)(K + 1), sizeof(i64));

    /* global hash table mapping canonical int16[S] row -> raw config id */
    i64 tcap = 1024, nraw = 0, rcap = 256;
    i64 *hslot = (i64 *)xmalloc(sizeof(i64) * (size_t)tcap);
    memset(hslot, -1, sizeof(i64) * (size_t)tcap);
    u64 *rhash = (u64 *)xmalloc(sizeof(u64) * (size_t)rcap);
    int16_t *rslots = (int16_t *)xmalloc(sizeof(int16_t) * (size_t)(rcap * (S ? S : 1)));
    i32 *rncls = (i32 *)xmalloc(sizeof(i32) * (size_t)rcap);
    i64 *out_id = (i64 *)xmalloc(sizeof(i64) * (size_t)rcap); /* raw id -> kept output id or -1 */
    double *acc_w = (double *)xcalloc((size_t)rcap, sizeof(double));
    i32 *seen_stamp = (i32 *)xcalloc((size_t)rcap, sizeof(i32));

    /* per-state scratch */
    i32 *al = (i32 *)xmalloc(sizeof(i32) * (size_t)(2 * p->n + 1));
    i32 *fids = (i32 *)xmalloc(sizeof(i32) * (size_t)(S + 1));
    i32 *mcode = (i32 *)xmalloc(sizeof(i32) * (size_t)(S + 1));
    for (int j = 0; j < no; j++) {
        if (obs_kind[j] == 0) { mcode[2 * j] = 2 * j; mcode[2 * j + 1] = 2 * j; }
        else { mcode[2 * j] = 2 * j; mcode[2 * j + 1] = 2 * j + 1; }
    }
    for (int t = 0; t < nt; t++) {
        mcode[2 * no + 2 * t] = 2 * no + 2 * t;
        mcode[2 * no + 2 * t + 1] = 2 * no + 2 * t;
    }
    i32 *fid_grp = (i32 *)xmalloc(sizeof(i32) * (size_t)(p->NF + 1));
    for (int i = 0; i <= p->NF; i++) fid_grp[i] = -1;
    i32 *g_mem = (i32 *)xmalloc(sizeof(i32) * (size_t)((S + 1) * (S + 1))); /* S <= small */
    i32 *g_len = (i32 *)xmalloc(sizeof(i32) * (size_t)(S + 1));
    i32 *g_ord = (i32 *)xmalloc(sizeof(i32) * (size_t)(S + 1));
    i32 *g_rank = (i32 *)xmalloc(sizeof(i32) * (size_t)(S + 1));
    i32 *s_grp = (i32 *)xmalloc(sizeof(i32) * (size_t)(S + 1));
    int16_t *crow = (int16_t *)xmalloc(sizeof(int16_t) * (size_t)(S + 1));

    i64 *prev_rcid = NULL;
    i64 prev_n = -1, prev_cap = 0, prev_s0 = 0;
    i64 *site_seen = NULL;
    i64 seen_cap = 0;
    cw_pair_t *kept_buf = NULL;
    cw_pair_t *cand_buf = NULL;
    i64 kept_buf_cap = 0;

    i64 tot_kept = 0, tot_cap = 256;
    E->site_cid = (i64 *)xmalloc(sizeof(i64) * (size_t)tot_cap);
    E->site_w = (double *)xmalloc(sizeof(double) * (size_t)tot_cap);
    i64 n_out = 0, out_cap = 64;
    E->cfg_ncls = (i32 *)xmalloc(sizeof(i32) * (size_t)out_cap);
    E->cfg_slots = (int16_t *)xmalloc(sizeof(int16_t) * (size_t)(out_cap * (S ? S : 1)));
    double dropped = 0.0;

    for (i64 k = 0; k < K; k++) {
        i64 s0 = site_off[k], s1 = site_off[k + 1], nk = s1 - s0;
        int same_as_prev = (nk == prev_n) && (nk == 0 ||
            memcmp(all_words + s0 * W, all_words + prev_s0 * W, sizeof(u64) * (size_t)(nk * W)) == 0);
        if (!same_as_prev) {
            if (nk > prev_cap) {
                prev_cap = nk < 64 ? 64 : nk + nk / 2;
                prev_rcid = (i64 *)realloc(prev_rcid, sizeof(i64) * (size_t)prev_cap);
            }
            for (i64 r = 0; r < nk; r++) {
                const u64 *s = all_words + (s0 + r) * W;
                alleles(p, s, NULL, al);
                for (int j = 0; j < no; j++) {
                    obs_id(p, s, al, j, fids + 2 * j);
                    if (obs_kind[j] == 2) {
                        /* side-coded: label 0 held paternal (3), label 1 held maternal (2) */
                        i32 tmp = fids[2 * j]; fids[2 * j] = fids[2 * j + 1]; fids[2 * j + 1] = tmp;
                    }
                }
                for (int t = 0; t < nt; t++) {
                    int v = p->f[F_TARGETS][t];
                    fids[2 * no + 2 * t] = al[2 * v];
                    fids[2 * no + 2 * t + 1] = al[2 * v + 1];
                }
                /* group slots by founder id; since q increases, each group's mcode list is sorted */
                int ng = 0;
                for (int q = 0; q < S; q++) {
                    int f = fids[q];
                    int g = fid_grp[f];
                    if (g < 0) {
                        g = ng++;
                        fid_grp[f] = g;
                        g_len[g] = 0;
                        g_ord[g] = g;
                    }
                    g_mem[g * S + g_len[g]++] = mcode[q];
                    s_grp[q] = g;
                }
                for (int q = 0; q < S; q++) fid_grp[fids[q]] = -1;
                /* insertion-sort groups lexicographically by their mcode tuples */
                for (int a = 1; a < ng; a++) {
                    int x = g_ord[a], b = a;
                    while (b > 0 && tcmp(g_mem + g_ord[b - 1] * S, g_len[g_ord[b - 1]],
                                         g_mem + x * S, g_len[x]) > 0) {
                        g_ord[b] = g_ord[b - 1]; b--;
                    }
                    g_ord[b] = x;
                }
                for (int a = 0; a < ng; a++) g_rank[g_ord[a]] = a;
                for (int j = 0; j < no; j++) {
                    int c0 = g_rank[s_grp[2 * j]], c1 = g_rank[s_grp[2 * j + 1]];
                    if (obs_kind[j] == 0 && c0 > c1) { int t = c0; c0 = c1; c1 = t; }
                    crow[2 * j] = (int16_t)c0; crow[2 * j + 1] = (int16_t)c1;
                }
                for (int t = 0; t < nt; t++) {
                    int c0 = g_rank[s_grp[2 * no + 2 * t]], c1 = g_rank[s_grp[2 * no + 2 * t + 1]];
                    if (c0 > c1) { int u = c0; c0 = c1; c1 = u; }
                    crow[2 * no + 2 * t] = (int16_t)c0; crow[2 * no + 2 * t + 1] = (int16_t)c1;
                }
                /* hash lookup / insert crow */
                u64 hh = S ? hbytes((const uint8_t *)crow, (i64)S * 2) : 0x123456789ULL;
                i64 mask = tcap - 1, q = (i64)(hh & (u64)mask);
                i64 rid = -1;
                for (;;) {
                    i64 e = hslot[q];
                    if (e < 0) break;
                    if (rhash[e] == hh && (S == 0 || memcmp(rslots + e * S, crow, sizeof(int16_t) * (size_t)S) == 0)) {
                        rid = e; break;
                    }
                    q = (q + 1) & mask;
                }
                if (rid < 0) {
                    if (nraw == rcap) {
                        i64 old_cap = rcap;
                        rcap *= 2;
                        rhash = (u64 *)realloc(rhash, sizeof(u64) * (size_t)rcap);
                        rslots = (int16_t *)realloc(rslots, sizeof(int16_t) * (size_t)(rcap * (S ? S : 1)));
                        rncls = (i32 *)realloc(rncls, sizeof(i32) * (size_t)rcap);
                        out_id = (i64 *)realloc(out_id, sizeof(i64) * (size_t)rcap);
                        acc_w = (double *)realloc(acc_w, sizeof(double) * (size_t)rcap);
                        seen_stamp = (i32 *)realloc(seen_stamp, sizeof(i32) * (size_t)rcap);
                        memset(acc_w + old_cap, 0, sizeof(double) * (size_t)(rcap - old_cap));
                        memset(seen_stamp + old_cap, 0, sizeof(i32) * (size_t)(rcap - old_cap));
                    }
                    rid = nraw++;
                    rhash[rid] = hh;
                    if (S) memcpy(rslots + rid * S, crow, sizeof(int16_t) * (size_t)S);
                    rncls[rid] = (i32)ng;
                    out_id[rid] = -1;
                    hslot[q] = rid;
                    if (2 * nraw > tcap) {
                        tcap <<= 1;
                        free(hslot);
                        hslot = (i64 *)xmalloc(sizeof(i64) * (size_t)tcap);
                        memset(hslot, -1, sizeof(i64) * (size_t)tcap);
                        i64 nm = tcap - 1;
                        for (i64 x = 0; x < nraw; x++) {
                            i64 p2 = (i64)(rhash[x] & (u64)nm);
                            while (hslot[p2] >= 0) p2 = (p2 + 1) & nm;
                            hslot[p2] = x;
                        }
                    }
                }
                prev_rcid[r] = rid;
            }
            prev_n = nk; prev_s0 = s0;
        }
        /* accumulate weights for site k */
        i32 stamp = (i32)(k + 1);
        i64 n_seen = 0;
        for (i64 r = 0; r < nk; r++) {
            i64 rid = prev_rcid[r];
            if (seen_stamp[rid] != stamp) {
                seen_stamp[rid] = stamp;
                acc_w[rid] = 0.0;
                if (n_seen == seen_cap) {
                    seen_cap = seen_cap ? 2 * seen_cap : 64;
                    site_seen = (i64 *)realloc(site_seen, sizeof(i64) * (size_t)seen_cap);
                }
                site_seen[n_seen++] = rid;
            }
            acc_w[rid] += all_post[s0 + r];
        }
        if (n_seen > kept_buf_cap) {
            kept_buf_cap = n_seen < 64 ? 64 : n_seen * 2;
            kept_buf = (cw_pair_t *)realloc(kept_buf, sizeof(cw_pair_t) * (size_t)kept_buf_cap);
            cand_buf = (cw_pair_t *)realloc(cand_buf, sizeof(cw_pair_t) * (size_t)kept_buf_cap);
        }
        i64 n_kept = 0;
        double dr_k = 0.0;
        int use_cum = (max_cum_mass > 0.0 && max_cum_mass < 1.0);
        if (!use_cum && !renormalize) {
            i64 best_rid = -1;
            double best_w = -1.0;
            for (i64 i = 0; i < n_seen; i++) {
                i64 rid = site_seen[i];
                double w = acc_w[rid];
                if (w > best_w) { best_w = w; best_rid = rid; }
                if (w >= min_weight) {
                    cand_buf[n_kept].cid = rid;
                    cand_buf[n_kept].w = w;
                    n_kept++;
                } else {
                    dr_k += w;
                }
            }
            if (n_kept == 0 && best_rid >= 0) {
                cand_buf[0].cid = best_rid;
                cand_buf[0].w = best_w;
                n_kept = 1;
                dr_k -= best_w;
                if (dr_k < 0.0) dr_k = 0.0;
            }
            for (i64 i = 0; i < n_kept; i++) {
                i64 rid = cand_buf[i].cid;
                i64 oid = out_id[rid];
                if (oid < 0) {
                    if (n_out == out_cap) {
                        out_cap *= 2;
                        E->cfg_ncls = (i32 *)realloc(E->cfg_ncls, sizeof(i32) * (size_t)out_cap);
                        E->cfg_slots = (int16_t *)realloc(E->cfg_slots, sizeof(int16_t) * (size_t)(out_cap * (S ? S : 1)));
                    }
                    oid = n_out++;
                    out_id[rid] = oid;
                    E->cfg_ncls[oid] = rncls[rid];
                    if (S) memcpy(E->cfg_slots + oid * S, rslots + rid * S, sizeof(int16_t) * (size_t)S);
                }
                kept_buf[i].cid = oid;
                kept_buf[i].w = cand_buf[i].w;
            }
        } else if (n_seen > 0) {
            double tot_w = 0.0, max_w = -1.0;
            for (i64 i = 0; i < n_seen; i++) {
                double w = acc_w[site_seen[i]];
                tot_w += w;
                if (w > max_w) max_w = w;
            }
            double thr = min_weight * tot_w;
            double eff_min = (max_w >= thr) ? thr : (0.5 * max_w);
            i64 n_cand = 0;
            for (i64 i = 0; i < n_seen; i++) {
                i64 rid = site_seen[i];
                double w = acc_w[rid];
                if (w >= eff_min) {
                    cand_buf[n_cand].cid = rid;
                    cand_buf[n_cand].w = w;
                    n_cand++;
                }
            }
            if (use_cum && n_cand > 1) {
                qsort(cand_buf, (size_t)n_cand, sizeof(cw_pair_t), cmp_cw_desc);
                double target = max_cum_mass * tot_w;
                double cum = cand_buf[0].w;
                double cut_w = cand_buf[0].w;
                i64 n_sel = 1;
                for (i64 i = 1; i < n_cand; i++) {
                    double wi = cand_buf[i].w;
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
                n_cand = n_sel;
            }
            double kept_sum = 0.0;
            for (i64 i = 0; i < n_cand; i++) {
                i64 rid = cand_buf[i].cid;
                double w = cand_buf[i].w;
                i64 oid = out_id[rid];
                if (oid < 0) {
                    if (n_out == out_cap) {
                        out_cap *= 2;
                        E->cfg_ncls = (i32 *)realloc(E->cfg_ncls, sizeof(i32) * (size_t)out_cap);
                        E->cfg_slots = (int16_t *)realloc(E->cfg_slots, sizeof(int16_t) * (size_t)(out_cap * (S ? S : 1)));
                    }
                    oid = n_out++;
                    out_id[rid] = oid;
                    E->cfg_ncls[oid] = rncls[rid];
                    if (S) memcpy(E->cfg_slots + oid * S, rslots + rid * S, sizeof(int16_t) * (size_t)S);
                }
                kept_buf[n_kept].cid = oid;
                kept_buf[n_kept].w = w;
                kept_sum += w;
                n_kept++;
            }
            dr_k = tot_w - kept_sum;
            if (dr_k < 0.0) dr_k = 0.0;
            if (renormalize && kept_sum > 0.0) {
                double inv_s = 1.0 / kept_sum;
                for (i64 i = 0; i < n_kept; i++) kept_buf[i].w *= inv_s;
            }
        }
        if (dr_k > dropped) dropped = dr_k;
        if (n_kept > 1) qsort(kept_buf, (size_t)n_kept, sizeof(cw_pair_t), cmp_cw_pair);
        if (tot_kept + n_kept > tot_cap) {
            while (tot_kept + n_kept > tot_cap) tot_cap *= 2;
            E->site_cid = (i64 *)realloc(E->site_cid, sizeof(i64) * (size_t)tot_cap);
            E->site_w = (double *)realloc(E->site_w, sizeof(double) * (size_t)tot_cap);
        }
        for (i64 i = 0; i < n_kept; i++) {
            E->site_cid[tot_kept] = kept_buf[i].cid;
            E->site_w[tot_kept] = kept_buf[i].w;
            tot_kept++;
        }
        E->site_ptr[k + 1] = tot_kept;
    }
    E->n_cfg = n_out;
    E->total_kept = tot_kept;
    E->dropped_mass = dropped;
    out_info[0] = n_out;
    out_info[1] = tot_kept;
    *out_dropped = dropped;

    free(hslot); free(rhash); free(rslots); free(rncls); free(out_id);
    free(acc_w); free(seen_stamp); free(al); free(fids); free(mcode);
    free(fid_grp); free(g_mem); free(g_len); free(g_ord); free(g_rank); free(s_grp);
    free(crow); free(prev_rcid); free(site_seen); free(kept_buf); free(cand_buf);
    return E;
}

void tm_extract_configs_fetch(const cfg_ext_t *E, i64 K, i32 *cfg_ncls, int16_t *cfg_slots,
                              i64 *site_ptr, i64 *site_cid, double *site_w) {
    if (E->n_cfg) {
        memcpy(cfg_ncls, E->cfg_ncls, sizeof(i32) * (size_t)E->n_cfg);
        if (E->S) memcpy(cfg_slots, E->cfg_slots, sizeof(int16_t) * (size_t)(E->n_cfg * E->S));
    }
    memcpy(site_ptr, E->site_ptr, sizeof(i64) * (size_t)(K + 1));
    if (E->total_kept) {
        memcpy(site_cid, E->site_cid, sizeof(i64) * (size_t)E->total_kept);
        memcpy(site_w, E->site_w, sizeof(double) * (size_t)E->total_kept);
    }
}

/* ---------------------------------------------------------------------------------------- */
/* K15 exact C port of `LumpedRunner` (`_lumped.py`, mode='config', no links, no WINDOW /   */
/* MASKED transitions): class table, lazy pair codes, joint-view enumeration, neighbor      */
/* profiling, FSP hidden moves with asymmetric uniformization (_UnifT), jumps, restarts,    */
/* and rooted forward-backward matching Python `LumpedRunner` to ~1e-12.                    */

enum { CH_LIMIT_START = 8 };
enum { LOP_ID = 0, LOP_UNIFT = 1, LOP_COO = 2, LOP_RESTART = 3 };

typedef void (*lump_sample_cb_t)(i64 n, i64 W, i64 *out_idx);

typedef struct {
    i64 n_tr;
    double *stay;             /* Ef */
    i64 *dc;                  /* n_tr, sorted by dc then de */
    i32 *de;                  /* n_tr */
    double *df;               /* n_tr */
    double *bitmean;          /* B */
} lprof_t;

static void lprof_free(lprof_t *pr) {
    if (!pr) return;
    free(pr->stay); free(pr->dc); free(pr->de); free(pr->df); free(pr->bitmean);
    free(pr);
}

typedef struct {
    int kind;
    i64 ns, nd;
    /* LOP_UNIFT */
    i64 n;
    i64 *ptrA, *idxA, *ptrAT, *idxAT, *kept;
    double *datA, *datAT, *L;
    /* LOP_COO */
    i64 ne;
    i64 *er, *ec;
    double *ed;
    /* LOP_RESTART */
    double *pi;
} lump_op_t;

static void lump_op_free(lump_op_t *op) {
    if (!op) return;
    if (op->kind == LOP_UNIFT) {
        free(op->ptrA); free(op->idxA); free(op->datA);
        free(op->ptrAT); free(op->idxAT); free(op->datAT);
        free(op->L); free(op->kept);
    } else if (op->kind == LOP_COO) {
        free(op->er); free(op->ec); free(op->ed);
    } else if (op->kind == LOP_RESTART) {
        free(op->pi);
    }
    memset(op, 0, sizeof(*op));
}

static void lump_op_fwd(const lump_op_t *op, const double *v, double *out, uexp_ws_t *uws,
                        double uexp_tail) {
    if (op->kind == LOP_ID) {
        if (op->nd) memcpy(out, v, sizeof(double) * (size_t)op->nd);
    } else if (op->kind == LOP_UNIFT) {
        uexp_io_ws(op->n, op->ptrAT, op->idxAT, op->datAT, op->L,
                   op->ns, NULL, v, op->nd, op->kept, out, uws, uexp_tail);
        for (i64 i = 0; i < op->nd; i++) if (out[i] < 0.0) out[i] = 0.0;
    } else if (op->kind == LOP_COO) {
        memset(out, 0, sizeof(double) * (size_t)op->nd);
        for (i64 i = 0; i < op->ne; i++) out[op->ec[i]] += op->ed[i] * v[op->er[i]];
        for (i64 i = 0; i < op->nd; i++) if (out[i] < 0.0) out[i] = 0.0;
    } else {
        double s = 0.0;
        for (i64 i = 0; i < op->ns; i++) s += v[i];
        for (i64 i = 0; i < op->nd; i++) out[i] = s * op->pi[i];
    }
}

static void lump_op_back(const lump_op_t *op, const double *v, double *out, uexp_ws_t *uws,
                         double uexp_tail) {
    if (op->kind == LOP_ID) {
        if (op->ns) memcpy(out, v, sizeof(double) * (size_t)op->ns);
    } else if (op->kind == LOP_UNIFT) {
        uexp_io_ws(op->n, op->ptrA, op->idxA, op->datA, op->L,
                   op->nd, op->kept, v, op->ns, NULL, out, uws, uexp_tail);
    } else if (op->kind == LOP_COO) {
        memset(out, 0, sizeof(double) * (size_t)op->ns);
        for (i64 i = 0; i < op->ne; i++) out[op->er[i]] += op->ed[i] * v[op->ec[i]];
    } else {
        double s = 0.0;
        for (i64 i = 0; i < op->nd; i++) s += op->pi[i] * v[i];
        for (i64 i = 0; i < op->ns; i++) out[i] = s;
    }
}

static void lump_op_restrict(lump_op_t *op, const i64 *keep, i64 nk) {
    if (op->kind == LOP_ID) {
        op->kind = LOP_COO;
        op->ne = nk;
        op->er = (i64 *)xmalloc(sizeof(i64) * (size_t)(nk + 1));
        op->ec = (i64 *)xmalloc(sizeof(i64) * (size_t)(nk + 1));
        op->ed = (double *)xmalloc(sizeof(double) * (size_t)(nk + 1));
        for (i64 i = 0; i < nk; i++) { op->er[i] = keep[i]; op->ec[i] = i; op->ed[i] = 1.0; }
        op->nd = nk;
    } else if (op->kind == LOP_UNIFT) {
        i64 *nk_arr = (i64 *)xmalloc(sizeof(i64) * (size_t)(nk + 1));
        if (op->kept) {
            for (i64 i = 0; i < nk; i++) nk_arr[i] = op->kept[keep[i]];
            free(op->kept);
        } else {
            for (i64 i = 0; i < nk; i++) nk_arr[i] = keep[i];
        }
        op->kept = nk_arr;
        op->nd = nk;
    } else if (op->kind == LOP_COO) {
        i64 *newi = (i64 *)xmalloc(sizeof(i64) * (size_t)(op->nd + 1));
        for (i64 i = 0; i < op->nd; i++) newi[i] = -1;
        for (i64 i = 0; i < nk; i++) newi[keep[i]] = i;
        i64 ne = 0;
        for (i64 i = 0; i < op->ne; i++) {
            i64 nc = newi[op->ec[i]];
            if (nc < 0) continue;
            op->er[ne] = op->er[i];
            op->ec[ne] = nc;
            op->ed[ne] = op->ed[i];
            ne++;
        }
        op->ne = ne;
        op->nd = nk;
        free(newi);
    } else {
        double *npi = (double *)xmalloc(sizeof(double) * (size_t)(nk + 1));
        for (i64 i = 0; i < nk; i++) npi[i] = op->pi[keep[i]];
        free(op->pi);
        op->pi = npi;
        op->nd = nk;
    }
}

typedef struct {
    int status;
    int W, B;
    i64 K, j0, n_root;
    i64 steps, max_live, restarts, total_states;
    i64 n_classes, n_profiled, n_sampled, max_enum, c_steps, n_balance, n_guess;
    int root_truncated;
    double log_z, ls_sum, discarded, fsp_lost;
    i64 err_int0, err_int1;
    double err_d0, err_d1;
    i64 *n_live;              /* K */
    u64 **live;               /* K arrays of n_live[k] * W */
    double **post;            /* K arrays of n_live[k] */
    double **bitmean;         /* K arrays of n_live[k] * B */
    double *msgL0, *msgR0;    /* n_root each */
    i64 n_rpos, cap_rpos;
    double *rpos;             /* 2 * n_rpos */
    i64 n_tried, cap_tried;
    i64 *tried;               /* 3 * n_tried: (j, size, stopped_code: 0=None,1='cap',2='steps',3='cap_cl') */
} lump_res_t;

void tm_lumped_free(lump_res_t *R) {
    if (!R) return;
    if (R->live) { for (i64 k = 0; k < R->K; k++) free(R->live[k]); free(R->live); }
    if (R->post) { for (i64 k = 0; k < R->K; k++) free(R->post[k]); free(R->post); }
    if (R->bitmean) { for (i64 k = 0; k < R->K; k++) free(R->bitmean[k]); free(R->bitmean); }
    free(R->n_live); free(R->msgL0); free(R->msgR0); free(R->rpos); free(R->tried);
    free(R);
}

static void lres_add_rpos(lump_res_t *R, double lo, double hi) {
    if (R->n_rpos == R->cap_rpos) {
        R->cap_rpos = R->cap_rpos ? 2 * R->cap_rpos : 8;
        R->rpos = (double *)realloc(R->rpos, sizeof(double) * (size_t)(2 * R->cap_rpos));
    }
    R->rpos[2 * R->n_rpos] = lo;
    R->rpos[2 * R->n_rpos + 1] = hi;
    R->n_rpos++;
}

static void lres_add_tried(lump_res_t *R, i64 j, i64 sz, i64 stop_code) {
    if (R->n_tried == R->cap_tried) {
        R->cap_tried = R->cap_tried ? 2 * R->cap_tried : 16;
        R->tried = (i64 *)realloc(R->tried, sizeof(i64) * (size_t)(3 * R->cap_tried));
    }
    R->tried[3 * R->n_tried] = j;
    R->tried[3 * R->n_tried + 1] = sz;
    R->tried[3 * R->n_tried + 2] = stop_code;
    R->n_tried++;
}

/* Reusable enum workspace for joint-view class enumeration */
typedef struct {
    i32 *al, *ids;
    int8_t *exp, *si;
    canon_t cw;
    i32 *fc, *fl;
    u64 *states;
    i32 *nxt;
    u64 *out_x;
    i64 out_cap;
    /* precomputed choices template (keybits masked out, OR'd from seed per call) */
    i32 *chp;
    u64 *ch, *oc;
    i64 noc;
    u64 base_start[MAXW];
    u64 *kb_v;                /* n * W: keybits in unit_bits[v] */
    u64 kb_ori[MAXW];         /* keybits in orient_bits */
    /* precomputed per-node pair checks: (jb, pair_idx, kind, second) */
    i32 *chk_start, *chk_len, *chk;
} lenum_ws_t;

static void lenum_ws_init(lenum_ws_t *ew, const plan_t *pj, const u64 *base_fm, const u64 *base_fv,
                          const i32 *keybits, i64 n_keybits) {
    int n = pj->n, no = pj->no, W = pj->W;
    memset(ew, 0, sizeof(*ew));
    ew->al = (i32 *)xcalloc((size_t)(2 * n + 1), sizeof(i32));
    ew->ids = (i32 *)xcalloc((size_t)(2 * no + 1), sizeof(i32));
    ew->exp = (int8_t *)xmalloc((size_t)(pj->P + 1));
    ew->si = (int8_t *)xmalloc((size_t)(no + 1));
    ew->cw.gid = (i32 *)xmalloc(sizeof(i32) * (size_t)(pj->NF + 1));
    for (int q = 0; q <= pj->NF; q++) ew->cw.gid[q] = -1;
    ew->cw.gcodes = (i32 *)xmalloc(sizeof(i32) * (size_t)(2 * no + 1) * (size_t)(2 * no + 1));
    ew->cw.glen = (i32 *)xmalloc(sizeof(i32) * (size_t)(2 * no + 1));
    ew->cw.gord = (i32 *)xmalloc(sizeof(i32) * (size_t)(2 * no + 1));
    ew->cw.used = (i32 *)xmalloc(sizeof(i32) * (size_t)(2 * no + 1));
    ew->cw.nused = 0;
    ew->fc = (i32 *)xmalloc(sizeof(i32) * (size_t)(2 * no + 2));
    ew->fl = (i32 *)xmalloc(sizeof(i32) * (size_t)(2 * no + 2));
    ew->states = (u64 *)xmalloc(sizeof(u64) * (size_t)(n + 1) * (size_t)W);
    ew->nxt = (i32 *)xcalloc((size_t)(n + 1), sizeof(i32));
    ew->out_cap = 256;
    ew->out_x = (u64 *)xmalloc(sizeof(u64) * (size_t)ew->out_cap * (size_t)W);
    /* precompute choices with all keybits fixed to 0 */
    u64 fm[MAXW], fv[MAXW], kbm[MAXW];
    memcpy(fm, base_fm, sizeof(u64) * (size_t)W);
    memcpy(fv, base_fv, sizeof(u64) * (size_t)W);
    memset(kbm, 0, sizeof(kbm));
    for (i64 q = 0; q < n_keybits; q++) {
        int b = keybits[q];
        kbm[b >> 6] |= 1ULL << (b & 63);
        fm[b >> 6] |= 1ULL << (b & 63);
        fv[b >> 6] &= ~(1ULL << (b & 63));
    }
    choices_build(pj, fm, fv, &ew->chp, &ew->ch, &ew->noc, &ew->oc, ew->base_start);
    ew->kb_v = (u64 *)xcalloc((size_t)(n * W + 1), sizeof(u64));
    for (int v = 0; v < n; v++) {
        for (int k = pj->f[F_UNIT_PTR][v]; k < pj->f[F_UNIT_PTR][v + 1]; k++) {
            int b = pj->f[F_UNIT_BITS][k];
            if ((kbm[b >> 6] >> (b & 63)) & 1ULL) ew->kb_v[(size_t)v * (size_t)W + (b >> 6)] |= 1ULL << (b & 63);
        }
    }
    memset(ew->kb_ori, 0, sizeof(ew->kb_ori));
    for (int k = 0; k < pj->nori; k++) {
        int b = pj->f[F_ORIENT_BITS][k];
        if ((kbm[b >> 6] >> (b & 63)) & 1ULL) ew->kb_ori[b >> 6] |= 1ULL << (b & 63);
    }
    /* precompute per-node pair checks */
    ew->chk_start = (i32 *)xcalloc((size_t)(n + 1), sizeof(i32));
    ew->chk_len = (i32 *)xcalloc((size_t)(n + 1), sizeof(i32));
    ew->chk = (i32 *)xmalloc(sizeof(i32) * 4 * ((size_t)no * (size_t)no + 1));
    int at = 0;
    for (int v = 0; v < n; v++) {
        int j = pj->f[F_OBS_POS][v];
        if (j < 0) continue;
        int lv = pj->f[F_SBIT][v] != -2;
        ew->chk_start[v] = at;
        for (int q = 0; q < pj->blen[v]; q++) {
            int jb = pj->bpos[pj->bstart[v] + q], lb = pj->blab[pj->bstart[v] + q];
            int pidx, second, la, lb2;
            if (jb < j) { pidx = pj->f[F_PAIR_OF][jb * no + j]; second = 1; la = lb; lb2 = lv; }
            else { pidx = pj->f[F_PAIR_OF][j * no + jb]; second = 0; la = lv; lb2 = lb; }
            int kind = (la && lb2) ? 0 : (la ? 1 : (lb2 ? 2 : 3));
            i32 *r = ew->chk + 4 * at; r[0] = jb; r[1] = pidx; r[2] = kind; r[3] = second; at++;
        }
        ew->chk_len[v] = at - ew->chk_start[v];
    }
}

static void lenum_ws_free(lenum_ws_t *ew) {
    free(ew->al); free(ew->ids); free(ew->exp); free(ew->si);
    free(ew->cw.gid); free(ew->cw.gcodes); free(ew->cw.glen); free(ew->cw.gord); free(ew->cw.used);
    free(ew->fc); free(ew->fl); free(ew->states); free(ew->nxt); free(ew->out_x);
    free(ew->chp); free(ew->ch); free(ew->oc); free(ew->kb_v);
    free(ew->chk_start); free(ew->chk_len); free(ew->chk);
}

/* Reusable neighbor workspace for lump_profile (zero per-call mallocs in steady state) */
typedef struct {
    i32 *al, *nal, *ids, *nids, *alt, *first, *slot;
    i64 *d_buf; i64 d_cap;
    i64 *code_buf; i64 code_cap;
    u64 *xs_buf; i64 xs_cap;
    i64 *samp_idx; i64 samp_cap;
    u64 *new_st; i64 new_st_cap;
    /* reusable candidate dedup & row buffers */
    i64 cand_cap, hcap, n_touched;
    u64 *hst;
    i64 *hslot, *htouched;
    int16_t *hrows;
    i64 *inv, *ord, *uid;
    /* reusable ids_chunk buffers */
    i64 ch_cap, ch_hcap;
    int16_t *crows;
    i64 *cid, *newi, *idx, *tmp, *gid, *ch_slot, *rep, *tmp2;
    u64 *uhash;
    i32 *pbuf, *pgl, *pgo, *pgs;
    uint8_t *pkey;
} lnb_ws_t;

static void lnb_ws_init(lnb_ws_t *nw, const plan_t *p, const ctab_t *ctab) {
    memset(nw, 0, sizeof(*nw));
    int S = ctab->S;
    nw->al = (i32 *)xmalloc(sizeof(i32) * (size_t)(2 * p->n + 1));
    nw->nal = (i32 *)xmalloc(sizeof(i32) * (size_t)(2 * p->n + 1));
    nw->ids = (i32 *)xmalloc(sizeof(i32) * (size_t)(2 * p->no + 1));
    nw->nids = (i32 *)xmalloc(sizeof(i32) * (size_t)(2 * p->no + 1));
    nw->alt = (i32 *)xmalloc(sizeof(i32) * (size_t)(2 * p->nt + 1));
    nw->first = (i32 *)xmalloc(sizeof(i32) * (size_t)(p->NF + 1));
    for (int q = 0; q <= p->NF; q++) nw->first[q] = -1;
    nw->slot = (i32 *)xmalloc(sizeof(i32) * (size_t)(S + 1));
    nw->pbuf = (i32 *)xmalloc(sizeof(i32) * (size_t)(S + 1));
    nw->pgl = (i32 *)xmalloc(sizeof(i32) * (size_t)(S + 1));
    nw->pgo = (i32 *)xmalloc(sizeof(i32) * (size_t)(S + 1));
    nw->pgs = (i32 *)xmalloc(sizeof(i32) * (size_t)(S + 1));
    nw->pkey = (uint8_t *)xmalloc((size_t)ctab->nparts * (4 + 8 * (size_t)S) + 2 * (size_t)ctab->nkb + 8);
}

static void lnb_ws_free(lnb_ws_t *nw) {
    free(nw->al); free(nw->nal); free(nw->ids); free(nw->nids);
    free(nw->alt); free(nw->first); free(nw->slot);
    free(nw->d_buf); free(nw->code_buf); free(nw->xs_buf);
    free(nw->samp_idx); free(nw->new_st);
    free(nw->hst); free(nw->hslot); free(nw->htouched); free(nw->hrows);
    free(nw->inv); free(nw->ord); free(nw->uid);
    free(nw->crows); free(nw->cid); free(nw->newi); free(nw->idx); free(nw->tmp);
    free(nw->gid); free(nw->ch_slot); free(nw->rep); free(nw->tmp2); free(nw->uhash);
    free(nw->pbuf); free(nw->pgl); free(nw->pgo); free(nw->pgs); free(nw->pkey);
}

typedef struct {
    const plan_t *p;
    const plan_t *pj;
    splan_t *splan;
    u64 base_fm[MAXW], base_fv[MAXW];
    const i32 *keybits;
    i64 n_keybits;
    const i64 *ev;
    i64 Ef;
    i64 K, J, n_maps;
    const i32 *itv;
    const double *pos;
    const int8_t *codes;
    const int8_t *tr_kind;
    const double *tr_lo, *tr_hi;
    const double *cum, *rates;
    const i32 *ev_base, *ev_orient;
    const uint8_t *ev_free;
    const i32 *evid_ptr, *evid_b, *evid_o;
    const double *evid_pr;
    int n_const;
    const i32 *const_bits;
    const double *const_tab;
    double log_prior, exp_log_prior;
    i64 max_live, max_steps, start_steps, closure_cap, beam_k;
    i64 lump_seed, lump_enum, lump_enum_steps, lump_samples, lump_max_steps, lump_root_cap;
    double lump_fsp_tol, prune, tie_rtol, tie_atol, uexp_tail;
    int fail_on_contra;
    lump_sample_cb_t sample_cb;
    /* deduplicated interval codes and cached cursors */
    i64 n_ucodes;
    i32 *j_to_u;              /* J -> 0..n_ucodes-1 */
    const int8_t **u_codes;   /* n_ucodes */
    i32 *u_cp_ptr;            /* n_ucodes + 1 */
    i32 *u_cp_idx;            /* constrained pair indices (nonzero first) */
    int8_t *u_cp_val;         /* expected code values */
    cursor_t **u_cur;         /* n_ucodes cached cursors */
    /* class store */
    ctab_t *ctab;
    i64 n_cls, cap_cls;
    u64 *reps;                /* cap_cls * W */
    lprof_t **prof;           /* cap_cls */
    double *log_size;         /* cap_cls */
    int8_t *size_kind;        /* cap_cls: 0=None,1=exact,2=balance,3=guess */
    i32 *pc_idx;              /* cap_cls: -1 or index in pc_arena */
    int8_t *pc_arena;         /* cap_pc * P */
    i64 n_pc, cap_pc;
    /* stamp arrays grown with cap_cls */
    i32 *st_a, *pos_a;        /* for closure / hidden S */
    i32 *st_b, *pos_b;        /* for hidden B / jump dst */
    i32 stamp_a, stamp_b;
    /* scratch & workspaces */
    scratch_t pc_sc;
    lenum_ws_t ews;
    lnb_ws_t nws;
    uexp_ws_t uws;
    prune_ws_t pws;
    double *lens_buf, *lev_buf;
    i64 *act_buf;
    /* results / counters */
    lump_res_t *R;
    i64 **live_cids;          /* K arrays of n_live[k] class ids */
} lctx_t;

static void lump_ensure_cls(lctx_t *C, i64 need) {
    if (need <= C->cap_cls) return;
    i64 old = C->cap_cls;
    i64 nc = old ? old : 256;
    while (nc < need) nc *= 2;
    int W = C->p->W;
    C->reps = (u64 *)realloc(C->reps, sizeof(u64) * (size_t)nc * (size_t)W);
    C->prof = (lprof_t **)realloc(C->prof, sizeof(lprof_t *) * (size_t)nc);
    C->log_size = (double *)realloc(C->log_size, sizeof(double) * (size_t)nc);
    C->size_kind = (int8_t *)realloc(C->size_kind, (size_t)nc);
    C->pc_idx = (i32 *)realloc(C->pc_idx, sizeof(i32) * (size_t)nc);
    C->st_a = (i32 *)realloc(C->st_a, sizeof(i32) * (size_t)nc);
    C->pos_a = (i32 *)realloc(C->pos_a, sizeof(i32) * (size_t)nc);
    C->st_b = (i32 *)realloc(C->st_b, sizeof(i32) * (size_t)nc);
    C->pos_b = (i32 *)realloc(C->pos_b, sizeof(i32) * (size_t)nc);
    for (i64 i = old; i < nc; i++) {
        C->prof[i] = NULL;
        C->log_size[i] = 0.0;
        C->size_kind[i] = 0;
        C->pc_idx[i] = -1;
        C->st_a[i] = 0;
        C->pos_a[i] = -1;
        C->st_b[i] = 0;
        C->pos_b[i] = -1;
    }
    C->cap_cls = nc;
}

static i64 lump_add_class(lctx_t *C, const u64 *row) {
    i64 c = C->n_cls++;
    lump_ensure_cls(C, C->n_cls);
    memcpy(C->reps + c * C->p->W, row, sizeof(u64) * (size_t)C->p->W);
    return c;
}

static int lump_compat_one(lctx_t *C, i64 c, i32 u) {
    if (c < 0) return 0;
    const plan_t *p = C->p;
    if (C->pc_idx[c] < 0) {
        if (C->n_pc == C->cap_pc) {
            C->cap_pc = C->cap_pc ? 2 * C->cap_pc : 256;
            C->pc_arena = (int8_t *)realloc(C->pc_arena, (size_t)C->cap_pc * (size_t)(p->P ? p->P : 1));
        }
        i32 pidx = (i32)(C->n_pc++);
        C->pc_idx[c] = pidx;
        if (p->P > 0) {
            int8_t *o = C->pc_arena + (size_t)pidx * (size_t)p->P;
            const u64 *s = C->reps + c * p->W;
            alleles(p, s, NULL, C->pc_sc.al);
            for (int j = 0; j < p->no; j++) obs_id(p, s, C->pc_sc.al, j, C->pc_sc.ids + 2 * j);
            for (int q = 0; q < p->P; q++) {
                const i32 *A = C->pc_sc.ids + 2 * p->f[F_PAIR_A][q];
                const i32 *B = C->pc_sc.ids + 2 * p->f[F_PAIR_B][q];
                o[q] = (int8_t)pair_code_kind(p->f[F_PAIR_KIND][q], A[0], A[1], B[0], B[1]);
            }
        }
    }
    i32 p0 = C->u_cp_ptr[u], p1 = C->u_cp_ptr[u + 1];
    if (p0 == p1) return 1;
    const int8_t *o = C->pc_arena + (size_t)C->pc_idx[c] * (size_t)p->P;
    for (i32 t = p0; t < p1; t++) {
        if (o[C->u_cp_idx[t]] != C->u_cp_val[t]) return 0;
    }
    return 1;
}

static i64 lump_active(const lctx_t *C, const double *vals, i64 *out) {
    int E = C->p->E;
    i64 na = 0;
    for (int e = 0; e < E; e++) {
        if (!C->ev_free[e]) continue;
        int b = C->ev_base[e], o = C->ev_orient[e];
        if (vals[b] > 0.0 || (o >= 0 && vals[b ^ 1] > 0.0)) out[na++] = e;
    }
    return na;
}

/* Enumerate class c's members on joint view pj into C->ews.out_x; returns nx (>= 1) or -1 on limit */
static i64 lump_members(lctx_t *C, i64 c, int *out_complete) {
    const plan_t *pj = C->pj;
    int n = pj->n, W = pj->W, no = pj->no;
    const u64 *seed = C->reps + c * W;
    lenum_ws_t *ew = &C->ews;
    /* build fm, fv unused now (precomputed in ew) */
    /* compute joint-view exp, si, and final partition directly from seed */
    alleles(pj, seed, NULL, ew->al);
    for (int j = 0; j < no; j++) {
        obs_id(pj, seed, ew->al, j, ew->ids + 2 * j);
        ew->si[j] = (int8_t)(ew->ids[2 * j] == ew->ids[2 * j + 1]);
    }
    for (int q = 0; q < pj->P; q++) {
        const i32 *A = ew->ids + 2 * pj->f[F_PAIR_A][q];
        const i32 *B = ew->ids + 2 * pj->f[F_PAIR_B][q];
        ew->exp[q] = (int8_t)pair_code_kind(pj->f[F_PAIR_KIND][q], A[0], A[1], B[0], B[1]);
    }
    /* build final canonical partition (same as final_check) */
    canon_t *cw = &ew->cw;
    cw->ng = 0;
    for (int j = 0; j < no; j++) {
        int v = pj->f[F_OBS_NODE][j], sb = pj->f[F_SBIT][v];
        i32 h[2]; int code[2];
        if (sb == -2) { h[0] = ew->al[2 * v]; h[1] = ew->al[2 * v + 1]; code[0] = code[1] = 2 * j; }
        else {
            if (sb == -1 || getbit(seed, sb)) { h[0] = ew->al[2 * v]; h[1] = ew->al[2 * v + 1]; }
            else { h[0] = ew->al[2 * v + 1]; h[1] = ew->al[2 * v]; }
            code[0] = 2 * j; code[1] = 2 * j + 1;
        }
        for (int u = 0; u < 2; u++) {
            int g = cw->gid[h[u]];
            if (g < 0) { g = cw->gid[h[u]] = cw->ng++; cw->glen[g] = 0; cw->used[cw->nused++] = h[u]; }
            i32 *gc = cw->gcodes + (size_t)g * (size_t)(2 * no);
            int L = cw->glen[g], x = L;
            while (x > 0 && gc[x - 1] > code[u]) { gc[x] = gc[x - 1]; x--; }
            gc[x] = code[u]; cw->glen[g] = L + 1;
        }
    }
    for (int q = 0; q < cw->nused; q++) cw->gid[cw->used[q]] = -1;
    cw->nused = 0;
    for (int g = 0; g < cw->ng; g++) cw->gord[g] = g;
    for (int a = 1; a < cw->ng; a++) {
        int x = cw->gord[a], b = a;
        while (b > 0 && tcmp(cw->gcodes + (size_t)cw->gord[b - 1] * (size_t)(2 * no), cw->glen[cw->gord[b - 1]],
                             cw->gcodes + (size_t)x * (size_t)(2 * no), cw->glen[x]) > 0) {
            cw->gord[b] = cw->gord[b - 1]; b--;
        }
        cw->gord[b] = x;
    }
    int nfl = cw->ng, fat = 0;
    for (int q = 0; q < nfl; q++) {
        int g = cw->gord[q];
        ew->fl[q] = cw->glen[g];
        memcpy(ew->fc + fat, cw->gcodes + (size_t)g * (size_t)(2 * no), sizeof(i32) * (size_t)ew->fl[q]);
        fat += ew->fl[q];
    }
    /* run tm_enum logic using precomputed choices template and pair-check table */
    i64 cap = C->lump_enum > 1 ? C->lump_enum : 1;
    i64 max_states = cap + 1;
    const i32 *chp = ew->chp;
    const u64 *ch = ew->ch, *oc = ew->oc;
    i64 noc = ew->noc;
    u64 start[MAXW];
    for (int w = 0; w < W; w++) start[w] = ew->base_start[w] | (seed[w] & ew->kb_ori[w]);
    for (int d = 0; d <= n; d++) memcpy(ew->states + (size_t)d * (size_t)W, start, sizeof(u64) * (size_t)W);
    memset(ew->nxt, 0, sizeof(i32) * (size_t)(n + 1));
    i64 budget = C->lump_enum_steps < 0 ? -1 : C->lump_enum_steps;
    i64 steps = 0, out_n = 0;
    int stopped = 0, i = 0;
    while (i >= 0) {
        if (i == n) {
            const u64 *st = ew->states + (size_t)n * (size_t)W;
            if (final_check(pj, st, ew->al, cw, ew->fc, ew->fl, nfl)) {
                for (i64 x = 0; x < noc; x++) {
                    if (out_n >= ew->out_cap) {
                        ew->out_cap *= 2;
                        ew->out_x = (u64 *)realloc(ew->out_x, sizeof(u64) * (size_t)ew->out_cap * (size_t)W);
                    }
                    u64 *dst = ew->out_x + out_n * W;
                    for (int w = 0; w < W; w++) dst[w] = st[w] | oc[x * W + w];
                    out_n++;
                    if (out_n >= max_states) { stopped = 1; goto enum_done; }
                }
            }
            i--;
            continue;
        }
        int v = pj->f[F_ORDER][i], k = ew->nxt[i];
        if (k >= chp[v + 1] - chp[v]) { ew->nxt[i] = 0; i--; continue; }
        if (budget == 0) { stopped = 2; goto enum_done; }
        budget--; steps++;
        ew->nxt[i] = k + 1;
        u64 s[MAXW];
        const u64 *base = ew->states + (size_t)i * (size_t)W;
        const u64 *cv = ch + ((size_t)chp[v] + (size_t)k) * (size_t)W;
        const u64 *kv = ew->kb_v + (size_t)v * (size_t)W;
        for (int w = 0; w < W; w++) s[w] = base[w] | cv[w] | (seed[w] & kv[w]);
        i32 a[2];
        for (int u = 0; u < 2; u++) {
            int kd = SRC_KIND(pj, v, u), ar = SRC_ARG(pj, v, u);
            a[u] = kd == OWN ? ar : (kd == PIN ? ew->al[2 * ar] : ew->al[2 * ar + getbit(s, SRC_BIT(pj, v, u))]);
        }
        ew->al[2 * v] = a[0]; ew->al[2 * v + 1] = a[1];
        int j = pj->f[F_OBS_POS][v];
        if (j >= 0) {
            int sb = pj->f[F_SBIT][v];
            i32 h0, h1;
            if (sb < 0 || getbit(s, sb)) { h0 = a[0]; h1 = a[1]; } else { h0 = a[1]; h1 = a[0]; }
            if ((h0 == h1) != ew->si[j]) continue;
            const i32 *cl = ew->chk + 4 * ew->chk_start[v];
            int nc = ew->chk_len[v], ok = 1;
            for (int t = 0; t < nc; t++) {
                const i32 *r = cl + 4 * t;
                const i32 *o = ew->ids + 2 * r[0];
                int code = r[3] ? pair_code_kind(r[2], o[0], o[1], h0, h1)
                                : pair_code_kind(r[2], h0, h1, o[0], o[1]);
                if (code != ew->exp[r[1]]) { ok = 0; break; }
            }
            if (!ok) continue;
            ew->ids[2 * j] = h0; ew->ids[2 * j + 1] = h1;
        }
        memcpy(ew->states + (size_t)(i + 1) * (size_t)W, s, sizeof(u64) * (size_t)W);
        i++;
    }
enum_done:
    C->R->c_steps += steps;
    *out_complete = (out_n <= cap) && (stopped != 2);
    i64 nx;
    if (out_n > 0) {
        nx = out_n < cap ? out_n : cap;
    } else {
        if (ew->out_cap < 1) {
            ew->out_cap = 16;
            ew->out_x = (u64 *)realloc(ew->out_x, sizeof(u64) * (size_t)ew->out_cap * (size_t)W);
        }
        memcpy(ew->out_x, seed, sizeof(u64) * (size_t)W);
        nx = 1;
    }
    C->R->c_steps += nx;
    if (C->R->c_steps > C->lump_max_steps) {
        C->R->status = CH_LIMIT_STEPS;
        C->R->err_int0 = 4;
        C->R->err_int1 = C->R->c_steps;
        return -1;
    }
    /* ensure seed is present (prepend if absent) */
    int has_seed = 0;
    for (i64 r = 0; r < nx; r++) {
        const u64 *x = ew->out_x + r * W;
        int eq = 1;
        for (int w = 0; w < W; w++) if (x[w] != seed[w]) { eq = 0; break; }
        if (eq) { has_seed = 1; break; }
    }
    if (!has_seed) {
        if (nx + 1 > ew->out_cap) {
            ew->out_cap = (nx + 1) * 2;
            ew->out_x = (u64 *)realloc(ew->out_x, sizeof(u64) * (size_t)ew->out_cap * (size_t)W);
        }
        memmove(ew->out_x + W, ew->out_x, sizeof(u64) * (size_t)(nx * W));
        memcpy(ew->out_x, seed, sizeof(u64) * (size_t)W);
        nx++;
    }
    return nx;
}

/* Profile class c (cached in C->prof[c]); returns NULL on LimitExceeded */
static lprof_t *lump_profile(lctx_t *C, i64 c) {
    if (C->prof[c]) return C->prof[c];
    const plan_t *p = C->p;
    int W = p->W, B = p->B;
    i64 Ef = C->Ef;
    int complete = 0;
    i64 n = lump_members(C, c, &complete);
    if (n < 0) return NULL;
    if (n > C->R->max_enum) C->R->max_enum = n;
    if (!complete) C->R->n_sampled++;
    i64 Ws = C->lump_samples > 1 ? C->lump_samples : 1;
    lnb_ws_t *nw = &C->nws;
    const u64 *Xs;
    i64 ns;
    if (n <= Ws) {
        Xs = C->ews.out_x;
        ns = n;
    } else {
        if (Ws > nw->samp_cap) {
            nw->samp_cap = Ws;
            nw->samp_idx = (i64 *)realloc(nw->samp_idx, sizeof(i64) * (size_t)Ws);
        }
        if (Ws > nw->xs_cap) {
            nw->xs_cap = Ws;
            nw->xs_buf = (u64 *)realloc(nw->xs_buf, sizeof(u64) * (size_t)Ws * (size_t)W);
        }
        C->sample_cb(n, Ws, nw->samp_idx);
        for (i64 i = 0; i < Ws; i++) {
            memcpy(nw->xs_buf + i * W, C->ews.out_x + nw->samp_idx[i] * W, sizeof(u64) * (size_t)W);
        }
        Xs = nw->xs_buf;
        ns = Ws;
    }
    lprof_t *pr = (lprof_t *)xcalloc(1, sizeof(lprof_t));
    pr->stay = (double *)xcalloc((size_t)(Ef + 1), sizeof(double));
    pr->bitmean = (double *)xcalloc((size_t)(B + 1), sizeof(double));
    double inv_ns = 1.0 / (double)ns;
    for (int b = 0; b < B; b++) {
        i64 cnt = 0;
        for (i64 i = 0; i < ns; i++) cnt += getbit(Xs + i * W, b);
        pr->bitmean[b] = (double)cnt * inv_ns;
    }
    if (Ef > 0) {
        /* Workspace-reusing equivalent of tm_nb_new + tm_nb_ids (exact same order/chunking) */
        i64 nc = ns * Ef;
        int m_row = C->ctab->m;
        if (nc > nw->cand_cap) {
            nw->cand_cap = nc < 256 ? 256 : nc * 2;
            nw->hst = (u64 *)realloc(nw->hst, sizeof(u64) * (size_t)nw->cand_cap * (size_t)W);
            nw->hrows = (int16_t *)realloc(nw->hrows, sizeof(int16_t) * (size_t)nw->cand_cap * (size_t)m_row);
            nw->inv = (i64 *)realloc(nw->inv, sizeof(i64) * (size_t)nw->cand_cap);
            nw->ord = (i64 *)realloc(nw->ord, sizeof(i64) * (size_t)nw->cand_cap);
            nw->uid = (i64 *)realloc(nw->uid, sizeof(i64) * (size_t)nw->cand_cap);
            nw->htouched = (i64 *)realloc(nw->htouched, sizeof(i64) * (size_t)nw->cand_cap);
        }
        i64 need_hcap = 64;
        while (need_hcap < 2 * nc) need_hcap <<= 1;
        if (need_hcap > nw->hcap) {
            free(nw->hslot);
            nw->hcap = need_hcap;
            nw->hslot = (i64 *)xmalloc(sizeof(i64) * (size_t)nw->hcap);
            memset(nw->hslot, -1, sizeof(i64) * (size_t)nw->hcap);
        }
        i64 hmask = nw->hcap - 1, nu = 0;
        int no = p->no, nt = p->nt, nn_p = p->n;
        u64 tt[MAXW];
        for (i64 i = 0; i < ns; i++) {
            const u64 *s = Xs + i * W;
            alleles(p, s, NULL, nw->al);
            for (int j = 0; j < no; j++) obs_id(p, s, nw->al, j, nw->ids + 2 * j);
            for (i64 q = 0; q < Ef; q++) {
                int e = (int)C->ev[q];
                const u64 *mk = p->ev + (i64)e * W;
                for (int w = 0; w < W; w++) tt[w] = s[w] ^ mk[w];
                i64 hq = (i64)(hstate(tt, W) & (u64)hmask);
                i64 u = -1;
                for (;;) {
                    i64 cur = nw->hslot[hq];
                    if (cur < 0) break;
                    const u64 *xx = nw->hst + cur * W;
                    int eq = 1;
                    for (int w = 0; w < W; w++) if (xx[w] != tt[w]) { eq = 0; break; }
                    if (eq) { u = cur; break; }
                    hq = (hq + 1) & hmask;
                }
                if (u >= 0) {
                    nw->inv[i * Ef + q] = u;
                    continue;
                }
                u = nu++;
                nw->hslot[hq] = u;
                nw->htouched[u] = hq;
                memcpy(nw->hst + u * W, tt, sizeof(u64) * (size_t)W);
                nw->inv[i * Ef + q] = u;
                const uint8_t *am = p->affm + (size_t)e * (size_t)nn_p;
                const uint8_t *om = p->aobsm + (size_t)e * (size_t)no;
                for (int x = p->aff_ptr[e]; x < p->aff_ptr[e + 1]; x++) {
                    int v = p->aff[x];
                    for (int uu = 0; uu < 2; uu++) {
                        int kd = SRC_KIND(p, v, uu), ar = SRC_ARG(p, v, uu);
                        if (kd == OWN) { nw->nal[2 * v + uu] = nw->al[2 * v + uu]; continue; }
                        const i32 *pa = am[ar] ? nw->nal + 2 * ar : nw->al + 2 * ar;
                        nw->nal[2 * v + uu] = kd == PIN ? pa[0] : pa[getbit(tt, SRC_BIT(p, v, uu))];
                    }
                }
                for (int j = 0; j < no; j++) {
                    if (om[j]) { int v = p->f[F_OBS_NODE][j]; obs_id(p, tt, am[v] ? nw->nal : nw->al, j, nw->nids + 2 * j); }
                    else { nw->nids[2 * j] = nw->ids[2 * j]; nw->nids[2 * j + 1] = nw->ids[2 * j + 1]; }
                }
                for (int k = 0; k < nt; k++) {
                    int v = p->f[F_TARGETS][k];
                    const i32 *src = am[v] ? nw->nal : nw->al;
                    nw->alt[2 * k] = src[2 * v]; nw->alt[2 * k + 1] = src[2 * v + 1];
                }
                key_row(p, tt, nw->nids, nw->alt, C->ctab->kb, C->ctab->nkb, nw->first, nw->slot,
                        nw->hrows + u * m_row);
            }
        }
        /* clear touched hash slots in O(nu) */
        for (i64 u = 0; u < nu; u++) nw->hslot[nw->htouched[u]] = -1;
        if (nu > 0) {
            C->R->c_steps += nu;
            if (C->R->c_steps > C->lump_max_steps) {
                lprof_free(pr);
                C->R->status = CH_LIMIT_STEPS;
                C->R->err_int0 = 4;
                C->R->err_int1 = C->R->c_steps;
                return NULL;
            }
        }
        if (nc > nw->d_cap) {
            nw->d_cap = nc < 256 ? 256 : nc * 2;
            nw->d_buf = (i64 *)realloc(nw->d_buf, sizeof(i64) * (size_t)nw->d_cap);
            nw->code_buf = (i64 *)realloc(nw->code_buf, sizeof(i64) * (size_t)nw->d_cap);
        }
        for (i64 u = 0; u < nu; u++) nw->ord[u] = u;
        sort_states(nw->ord, nu, nw->hst, W);
        i64 cs = 20000 < nu ? 20000 : nu;
        if (cs > nw->ch_cap) {
            nw->ch_cap = cs < 256 ? 256 : cs * 2;
            nw->crows = (int16_t *)realloc(nw->crows, sizeof(int16_t) * (size_t)nw->ch_cap * (size_t)m_row);
            nw->cid = (i64 *)realloc(nw->cid, sizeof(i64) * (size_t)nw->ch_cap);
            nw->newi = (i64 *)realloc(nw->newi, sizeof(i64) * (size_t)nw->ch_cap);
            nw->idx = (i64 *)realloc(nw->idx, sizeof(i64) * (size_t)nw->ch_cap);
            nw->tmp = (i64 *)realloc(nw->tmp, sizeof(i64) * (size_t)nw->ch_cap);
            nw->gid = (i64 *)realloc(nw->gid, sizeof(i64) * (size_t)nw->ch_cap);
            nw->rep = (i64 *)realloc(nw->rep, sizeof(i64) * (size_t)nw->ch_cap);
            nw->tmp2 = (i64 *)realloc(nw->tmp2, sizeof(i64) * (size_t)nw->ch_cap);
            nw->uhash = (u64 *)realloc(nw->uhash, sizeof(u64) * (size_t)nw->ch_cap);
        }
        i64 need_ch_h = 64;
        while (need_ch_h < 2 * cs) need_ch_h <<= 1;
        if (need_ch_h > nw->ch_hcap) {
            free(nw->ch_slot);
            nw->ch_hcap = need_ch_h;
            nw->ch_slot = (i64 *)xmalloc(sizeof(i64) * (size_t)nw->ch_hcap);
            memset(nw->ch_slot, -1, sizeof(i64) * (size_t)nw->ch_hcap);
        }
        ctab_t *ct = C->ctab;
        i64 ch_hm = nw->ch_hcap - 1;
        for (i64 a = 0; a < nu; a += 20000) {
            i64 cn = nu - a < 20000 ? nu - a : 20000;
            for (i64 r = 0; r < cn; r++) {
                memcpy(nw->crows + r * m_row, nw->hrows + nw->ord[a + r] * m_row,
                       sizeof(int16_t) * (size_t)m_row);
            }
            /* ids_chunk inline using reusable nw buffers (all valid = 1) */
            i64 rnu = 0;
            for (i64 i = 0; i < cn; i++) {
                const int16_t *r = nw->crows + i * m_row;
                u64 hh = hbytes((const uint8_t *)r, 2 * (i64)m_row);
                i64 q = (i64)(hh & (u64)ch_hm);
                for (;;) {
                    i64 u = nw->ch_slot[q];
                    if (u < 0) {
                        nw->ch_slot[q] = rnu; nw->newi[rnu] = q; /* reuse newi to record touched slot */
                        nw->uhash[rnu] = hh; nw->idx[rnu] = i; nw->rep[i] = rnu; rnu++; break;
                    }
                    if (nw->uhash[u] == hh && !rowcmp(nw->crows + nw->idx[u] * m_row, r, m_row)) {
                        nw->rep[i] = u; break;
                    }
                    q = (q + 1) & ch_hm;
                }
            }
            for (i64 u = 0; u < rnu; u++) nw->ch_slot[nw->newi[u]] = -1;
            for (i64 u = 0; u < rnu; u++) nw->tmp2[u] = nw->idx[u];
            sort_rows(nw->tmp2, nw->tmp, rnu, nw->crows, m_row);
            for (i64 q = 0; q < rnu; q++) {
                i64 i0 = nw->tmp2[q];
                const int16_t *r = nw->crows + i0 * m_row;
                i32 len = part_key(ct, r, nw->pbuf, nw->pgl, nw->pgo, nw->pgs, nw->pkey);
                if (ct->nkb) {
                    memcpy(nw->pkey + len, r + ct->S, sizeof(int16_t) * (size_t)ct->nkb);
                    len += 2 * ct->nkb;
                }
                int cr;
                i64 uid_q = ctab_get(ct, nw->pkey, len, &cr);
                if (cr) lump_add_class(C, nw->hst + nw->ord[a + i0] * W);
                nw->gid[nw->rep[i0]] = uid_q;
            }
            for (i64 r = 0; r < cn; r++) nw->uid[nw->ord[a + r]] = nw->gid[nw->rep[r]];
        }
        for (i64 k = 0; k < nc; k++) nw->d_buf[k] = nw->uid[nw->inv[k]];
        /* aggregate D (ns x Ef) */
        i64 nm = 0;
        for (i64 i = 0; i < ns; i++) {
            const i64 *row = nw->d_buf + i * Ef;
            for (i64 q = 0; q < Ef; q++) {
                i64 d = row[q];
                if (d == c) pr->stay[q] += 1.0;
                else if (d >= 0) nw->code_buf[nm++] = d * Ef + q;
            }
        }
        for (i64 q = 0; q < Ef; q++) pr->stay[q] *= inv_ns;
        if (nm > 0) {
            qsort(nw->code_buf, (size_t)nm, sizeof(i64), cmp_i64);
            i64 ntr = 1;
            for (i64 i = 1; i < nm; i++) if (nw->code_buf[i] != nw->code_buf[i - 1]) ntr++;
            pr->n_tr = ntr;
            pr->dc = (i64 *)xmalloc(sizeof(i64) * (size_t)ntr);
            pr->de = (i32 *)xmalloc(sizeof(i32) * (size_t)ntr);
            pr->df = (double *)xmalloc(sizeof(double) * (size_t)ntr);
            i64 out_i = 0;
            i64 i = 0;
            while (i < nm) {
                i64 code = nw->code_buf[i];
                i64 j = i + 1;
                while (j < nm && nw->code_buf[j] == code) j++;
                pr->dc[out_i] = code / Ef;
                pr->de[out_i] = (i32)(code % Ef);
                pr->df[out_i] = (double)(j - i) * inv_ns;
                out_i++;
                i = j;
            }
        }
    }
    C->prof[c] = pr;
    C->R->n_profiled++;
    if (complete) {
        C->log_size[c] = log((double)n);
        C->size_kind[c] = 1; /* exact */
    }
    return pr;
}

static int lump_log_size(lctx_t *C, i64 c, double *out) {
    lprof_t *p = lump_profile(C, c);
    if (!p) return 0;
    if (C->size_kind[c] != 0) { *out = C->log_size[c]; return 1; }
    double sum_est = 0.0;
    i64 n_est = 0;
    i64 t = 0;
    while (t < p->n_tr) {
        i64 d = p->dc[t];
        double f = 0.0;
        while (t < p->n_tr && p->dc[t] == d) { f += p->df[t]; t++; }
        if (C->size_kind[d] == 0 || !C->prof[d] || !(f > 0.0)) continue;
        const lprof_t *q = C->prof[d];
        /* binary search for c in q->dc */
        i64 lo = 0, hi = q->n_tr;
        while (lo < hi) {
            i64 mid = lo + (hi - lo) / 2;
            if (q->dc[mid] < c) lo = mid + 1; else hi = mid;
        }
        double back = 0.0;
        while (lo < q->n_tr && q->dc[lo] == c) { back += q->df[lo]; lo++; }
        if (back > 0.0) {
            sum_est += C->log_size[d] + log(back) - log(f);
            n_est++;
        }
    }
    if (n_est > 0) {
        C->log_size[c] = sum_est / (double)n_est;
        C->size_kind[c] = 2; /* balance */
    } else {
        i64 cap = C->lump_enum > 1 ? C->lump_enum : 1;
        C->log_size[c] = log((double)cap);
        C->size_kind[c] = 3; /* guess */
    }
    *out = C->log_size[c];
    return 1;
}

static int lump_compute_pi(lctx_t *C, const i64 *cids, i64 n, double *out) {
    int W = C->p->W;
    for (i64 i = 0; i < n; i++) {
        i64 c = cids[i];
        double ls = 0.0;
        if (!lump_log_size(C, c, &ls)) return 0;
        double cw = 1.0;
        if (C->n_const > 0) {
            const u64 *s = C->reps + c * W;
            int code = 0;
            for (int q = 0; q < C->n_const; q++) code |= getbit(s, C->const_bits[q]) << q;
            cw = C->const_tab[code];
        }
        out[i] = exp(C->log_prior + ls) * cw;
    }
    return 1;
}

static void lump_apply_emit(const lctx_t *C, i64 k, const i64 *cids, i64 n, double *v) {
    i32 e0 = C->evid_ptr[k], e1 = C->evid_ptr[k + 1];
    if (e0 == e1) return;
    int W = C->p->W;
    for (i32 e = e0; e < e1; e++) {
        int b = C->evid_b[e], o = C->evid_o[e];
        double pr = C->evid_pr[e], q = 1.0 - pr;
        if (o < 0) {
            for (i64 i = 0; i < n; i++) v[i] *= getbit(C->reps + cids[i] * W, b) ? pr : q;
        } else {
            for (i64 i = 0; i < n; i++) {
                const u64 *s = C->reps + cids[i] * W;
                v[i] *= (getbit(s, b) ^ getbit(s, o)) ? pr : q;
            }
        }
    }
}

/* Class closure compatible with interval j from seed cids; returns allocated S via *out_S,
 * length via *out_n, complete via *out_complete. Returns 0 on error/LimitExceeded. */
static int lump_closure(lctx_t *C, const i64 *seeds, i64 n_seeds, i64 j, i64 cap,
                        i64 **out_S, i64 *out_n, int *out_complete) {
    i32 u = C->j_to_u[j];
    i32 st = ++C->stamp_a;
    i64 scap = n_seeds < 64 ? 64 : n_seeds * 2;
    i64 *S = (i64 *)xmalloc(sizeof(i64) * (size_t)scap);
    i64 nS = 0;
    for (i64 i = 0; i < n_seeds; i++) {
        i64 c = seeds[i];
        if (C->st_a[c] != st) { C->st_a[c] = st; S[nS++] = c; }
    }
    i64 idx = 0;
    while (idx < nS) {
        if (cap >= 0 && nS > cap) {
            *out_S = S; *out_n = nS; *out_complete = 0;
            return 1;
        }
        lprof_t *p = lump_profile(C, S[idx]);
        if (!p) { free(S); return 0; }
        idx++;
        i64 t = 0;
        while (t < p->n_tr) {
            i64 x = p->dc[t];
            while (t < p->n_tr && p->dc[t] == x) t++;
            if (C->st_a[x] == st) continue;
            if (lump_compat_one(C, x, u)) {
                if (nS == scap) { scap *= 2; S = (i64 *)realloc(S, sizeof(i64) * (size_t)scap); }
                S[nS++] = x;
                C->st_a[x] = st;
            }
        }
        if (nS > C->closure_cap) {
            free(S);
            C->R->status = CH_LIMIT_LIVE;
            C->R->err_int0 = 1;
            C->R->err_int1 = nS;
            return 0;
        }
    }
    *out_S = S; *out_n = nS; *out_complete = 1;
    return 1;
}

/* Interval classes of interval j; returns 1 on success, 0 on error/LimitExceeded */
static int lump_interval_classes(lctx_t *C, i64 j, i64 max_steps, i64 cap,
                                 i64 **out_S, i64 *out_n, int *out_stopped, int *out_complete) {
    const plan_t *p = C->p;
    int W = p->W;
    i32 u = C->j_to_u[j];
    if (!C->u_cur[u]) C->u_cur[u] = tm_cursor_new(C->splan, C->u_codes[u]);
    i64 qinfo[2] = {0, 0};
    i64 r = tm_query(C->u_cur[u], C->lump_seed, max_steps, qinfo);
    i64 k = r >= 0 ? r : -1 - r;
    int stopped = (int)qinfo[1];
    C->R->steps += qinfo[0];
    if (C->R->steps > C->max_steps) {
        C->R->status = CH_LIMIT_STEPS; C->R->err_int0 = 0;
        return 0;
    }
    if (k == 0) {
        *out_S = NULL; *out_n = 0; *out_stopped = stopped; *out_complete = 1;
        return 1;
    }
    u64 *raw = (u64 *)xmalloc(sizeof(u64) * (size_t)(k * W));
    tm_fetch(C->u_cur[u], raw);
    u64 *U = (u64 *)xmalloc(sizeof(u64) * (size_t)(k * W));
    i64 *first = (i64 *)xmalloc(sizeof(i64) * (size_t)k);
    i64 *inv = (i64 *)xmalloc(sizeof(i64) * (size_t)k);
    i64 nu = tm_unique(raw, k, W, U, first, inv);
    free(raw); free(first); free(inv);
    /* C.ids(U) */
    C->R->c_steps += nu;
    if (C->R->c_steps > C->lump_max_steps) {
        free(U);
        C->R->status = CH_LIMIT_STEPS; C->R->err_int0 = 4; C->R->err_int1 = C->R->c_steps;
        return 0;
    }
    i64 *cids = (i64 *)xmalloc(sizeof(i64) * (size_t)nu);
    i64 *new_f = (i64 *)xmalloc(sizeof(i64) * (size_t)(nu + 1));
    i64 nn = tm_class_ids(C->ctab, p, U, nu, 20000, cids, new_f);
    for (i64 q = 0; q < nn; q++) lump_add_class(C, U + new_f[q] * W);
    free(U); free(new_f);
    /* unique cids >= 0 ascending, filtered by compat(j) */
    i64 nv = 0;
    for (i64 i = 0; i < nu; i++) if (cids[i] >= 0) cids[nv++] = cids[i];
    if (nv > 1) qsort(cids, (size_t)nv, sizeof(i64), cmp_i64);
    i64 nc = 0;
    for (i64 i = 0; i < nv; i++) {
        if (i > 0 && cids[i] == cids[i - 1]) continue;
        if (lump_compat_one(C, cids[i], u)) cids[nc++] = cids[i];
    }
    if (nc == 0) {
        free(cids);
        *out_S = NULL; *out_n = 0; *out_stopped = stopped; *out_complete = 1;
        return 1;
    }
    int ok = lump_closure(C, cids, nc, j, cap, out_S, out_n, out_complete);
    free(cids);
    *out_stopped = stopped;
    return ok;
}

static int lump_choose_root(lctx_t *C, const i64 *root_cands, i64 n_rc,
                            i64 *out_j0, i64 **out_S, i64 *out_n) {
    i64 best_j = -1, best_n = 0, *best_S = NULL;
    i64 part_j = -1, part_n = 0, *part_S = NULL;
    int all_empty_unstopped = 1;
    for (i64 r = 0; r < n_rc; r++) {
        i64 j = root_cands[r];
        i64 cap = (best_j < 0) ? C->lump_root_cap : (C->lump_root_cap < best_n ? C->lump_root_cap : best_n);
        i64 bud = C->max_steps - C->R->steps;
        i64 ms = C->start_steps < bud ? C->start_steps : bud;
        if (ms < 1) ms = 1;
        i64 *S = NULL, nS = 0;
        int stopped = 0, complete = 0;
        if (!lump_interval_classes(C, j, ms, cap, &S, &nS, &stopped, &complete)) {
            free(best_S); free(part_S);
            return 0;
        }
        i64 scode = complete ? stopped : 3;
        lres_add_tried(C->R, j, nS, scode);
        if (!(nS == 0 && scode == 0)) all_empty_unstopped = 0;
        if (nS == 0) { free(S); continue; }
        if (complete && nS <= C->max_live && (best_j < 0 || nS < best_n)) {
            free(best_S); best_S = S; best_j = j; best_n = nS;
        } else if (!complete && (part_j < 0 || nS < part_n)) {
            free(part_S); part_S = S; part_j = j; part_n = nS;
        } else {
            free(S);
        }
    }
    C->R->root_truncated = (best_j < 0 && part_j >= 0);
    if (best_j < 0) { best_j = part_j; best_S = part_S; best_n = part_n; part_S = NULL; }
    free(part_S);
    if (best_j < 0) {
        if (all_empty_unstopped) {
            C->R->status = CH_ERR_IMPOSSIBLE;
            C->R->err_int0 = -1;
        } else {
            C->R->status = CH_LIMIT_START;
        }
        return 0;
    }
    *out_j0 = best_j; *out_S = best_S; *out_n = best_n;
    return 1;
}

static int lump_do_restart(lctx_t *C, i64 ns, i64 jn, double lo, double hi,
                           lump_op_t *op, i64 **out_cids, i64 *out_np) {
    if (C->fail_on_contra) {
        C->R->status = CH_ERR_CONTRADICTION;
        C->R->err_d0 = lo; C->R->err_d1 = hi;
        return 0;
    }
    i64 bud = C->max_steps - C->R->steps;
    i64 ms = C->start_steps < bud ? C->start_steps : bud;
    if (ms < 1) ms = 1;
    i64 *S = NULL, nS = 0;
    int stopped = 0, complete = 0;
    if (!lump_interval_classes(C, jn, ms, C->lump_root_cap, &S, &nS, &stopped, &complete)) return 0;
    C->R->root_truncated = C->R->root_truncated || !complete;
    if (nS == 0) {
        free(S);
        if (stopped != 0) {
            C->R->status = CH_LIMIT_STEPS; C->R->err_int0 = 3;
        } else {
            C->R->status = CH_ERR_IMPOSSIBLE; C->R->err_int0 = jn;
        }
        return 0;
    }
    if (nS > C->max_live) {
        free(S);
        C->R->status = CH_LIMIT_LIVE; C->R->err_int0 = 3;
        return 0;
    }
    C->R->restarts++;
    lres_add_rpos(C->R, lo, hi);
    double *pi = (double *)xmalloc(sizeof(double) * (size_t)(nS + 1));
    if (!lump_compute_pi(C, S, nS, pi)) { free(S); free(pi); return 0; }
    memset(op, 0, sizeof(*op));
    op->kind = LOP_RESTART; op->ns = ns; op->nd = nS; op->pi = pi;
    *out_cids = S; *out_np = nS;
    return 1;
}

/* Lumped hidden step with FSP (`_lumped._hidden`) */
static int lump_hidden(lctx_t *C, i64 lo_k, const i64 *src_cids, i64 ns, const double *alpha,
                       lump_op_t *op, i64 **out_cids, i64 *out_np, double **out_an) {
    i64 j = (i64)C->itv[lo_k];
    i32 u = C->j_to_u[j];
    for (i64 m = 0; m < C->n_maps; m++) {
        C->lens_buf[m] = C->cum[m * C->K + lo_k + 1] - C->cum[m * C->K + lo_k];
    }
    if (lump_active(C, C->lens_buf, C->act_buf) == 0 || ns == 0) {
        memset(op, 0, sizeof(*op));
        op->kind = LOP_ID; op->ns = ns; op->nd = ns;
        i64 *dst = (i64 *)xmalloc(sizeof(i64) * (size_t)(ns + 1));
        if (ns) memcpy(dst, src_cids, sizeof(i64) * (size_t)ns);
        double *an = (double *)xmalloc(sizeof(double) * (size_t)(ns + 1));
        if (ns) memcpy(an, alpha, sizeof(double) * (size_t)ns);
        *out_cids = dst; *out_np = ns; *out_an = an;
        return 1;
    }
    int W = C->p->W;
    i64 Ef = C->Ef;
    double sa = 0.0;
    for (i64 i = 0; i < ns; i++) sa += alpha[i];
    double *a0 = (double *)xmalloc(sizeof(double) * (size_t)(ns + 1));
    if (sa > 0.0) { for (i64 i = 0; i < ns; i++) a0[i] = alpha[i] / sa; }
    else { memcpy(a0, alpha, sizeof(double) * (size_t)ns); }

    i64 scap = ns < 64 ? 64 : ns * 2;
    i64 *S = (i64 *)xmalloc(sizeof(i64) * (size_t)scap);
    memcpy(S, src_cids, sizeof(i64) * (size_t)ns);
    i64 n = ns;
    i32 st_s = ++C->stamp_a;
    for (i64 i = 0; i < n; i++) { C->st_a[S[i]] = st_s; C->pos_a[S[i]] = (i32)i; }

    double tol = C->lump_fsp_tol < C->prune ? C->lump_fsp_tol : C->prune;
    double lost = 0.0;

    i64 *ar = NULL, *ac = NULL; double *av = NULL; i64 na_e = 0, cap_a = 0;
    i64 *br = NULL, *bc = NULL; double *bv = NULL; i64 nb_e = 0, cap_b = 0;
    double *L_gen = NULL; i64 cap_L = 0;
    i64 *B = NULL; i64 cap_B = 0;

    for (;;) {
        if (n > cap_L) {
            cap_L = n < 64 ? 64 : n * 2;
            L_gen = (double *)realloc(L_gen, sizeof(double) * (size_t)cap_L);
        }
        na_e = 0; nb_e = 0;
        for (i64 i = 0; i < n; i++) {
            i64 c = S[i];
            lprof_t *p = lump_profile(C, c);
            if (!p) {
                free(a0); free(S); free(ar); free(ac); free(av);
                free(br); free(bc); free(bv); free(L_gen); free(B);
                return 0;
            }
            const u64 *rep = C->reps + c * W;
            double s_all = 0.0, s_stay = 0.0;
            for (i64 q = 0; q < Ef; q++) {
                double l = C->lens_buf[map_index(C->ev_base, C->ev_orient, rep, (int)C->ev[q])];
                C->lev_buf[q] = l;
                s_all += l;
                s_stay += l * p->stay[q];
            }
            double lg = s_all - s_stay;
            L_gen[i] = lg > 0.0 ? lg : 0.0;
            i64 t = 0;
            while (t < p->n_tr) {
                i64 d = p->dc[t];
                double v = 0.0;
                while (t < p->n_tr && p->dc[t] == d) { v += C->lev_buf[p->de[t]] * p->df[t]; t++; }
                if (C->st_a[d] == st_s) {
                    if (na_e == cap_a) {
                        cap_a = cap_a ? 2 * cap_a : 256;
                        ar = (i64 *)realloc(ar, sizeof(i64) * (size_t)cap_a);
                        ac = (i64 *)realloc(ac, sizeof(i64) * (size_t)cap_a);
                        av = (double *)realloc(av, sizeof(double) * (size_t)cap_a);
                    }
                    ar[na_e] = i; ac[na_e] = C->pos_a[d]; av[na_e] = v; na_e++;
                } else if (v > 0.0 && lump_compat_one(C, d, u)) {
                    if (nb_e == cap_b) {
                        cap_b = cap_b ? 2 * cap_b : 256;
                        br = (i64 *)realloc(br, sizeof(i64) * (size_t)cap_b);
                        bc = (i64 *)realloc(bc, sizeof(i64) * (size_t)cap_b);
                        bv = (double *)realloc(bv, sizeof(double) * (size_t)cap_b);
                    }
                    br[nb_e] = i; bc[nb_e] = d; bv[nb_e] = v; nb_e++;
                }
            }
        }
        if (nb_e == 0) { lost = 0.0; break; }
        /* unique sorted boundary classes B */
        if (nb_e > cap_B) { cap_B = nb_e * 2; B = (i64 *)realloc(B, sizeof(i64) * (size_t)cap_B); }
        i32 st_b = ++C->stamp_b;
        i64 nb = 0;
        for (i64 e = 0; e < nb_e; e++) {
            i64 d = bc[e];
            if (C->st_b[d] != st_b) { C->st_b[d] = st_b; B[nb++] = d; }
        }
        if (nb > 1) qsort(B, (size_t)nb, sizeof(i64), cmp_i64);
        for (i64 q = 0; q < nb; q++) C->pos_b[B[q]] = (i32)q;
        /* build CSR of Aext^T of size N = n + nb */
        i64 N = n + nb, ne_ext = na_e + nb_e;
        i64 *er = (i64 *)xmalloc(sizeof(i64) * (size_t)(ne_ext + 1));
        i64 *ec = (i64 *)xmalloc(sizeof(i64) * (size_t)(ne_ext + 1));
        double *ev_d = (double *)xmalloc(sizeof(double) * (size_t)(ne_ext + 1));
        for (i64 e = 0; e < na_e; e++) { er[e] = ac[e]; ec[e] = ar[e]; ev_d[e] = av[e]; }
        for (i64 e = 0; e < nb_e; e++) {
            er[na_e + e] = n + C->pos_b[bc[e]];
            ec[na_e + e] = br[e];
            ev_d[na_e + e] = bv[e];
        }
        i64 *ptrT = (i64 *)xmalloc(sizeof(i64) * (size_t)(N + 1));
        i64 *idxT = (i64 *)xmalloc(sizeof(i64) * (size_t)(ne_ext + 1));
        double *datT = (double *)xmalloc(sizeof(double) * (size_t)(ne_ext + 1));
        tm_coo_csr(N, ne_ext, er, ec, ev_d, ptrT, idxT, datT);
        free(er); free(ec); free(ev_d);
        double *Lext = (double *)xcalloc((size_t)(N + 1), sizeof(double));
        memcpy(Lext, L_gen, sizeof(double) * (size_t)n);
        double *x = (double *)xcalloc((size_t)(N + 1), sizeof(double));
        memcpy(x, a0, sizeof(double) * (size_t)ns);
        double *y = (double *)xmalloc(sizeof(double) * (size_t)(N + 1));
        uexp_core(N, ptrT, idxT, datT, Lext, x, y, 1, &C->uws, C->uexp_tail);
        free(ptrT); free(idxT); free(datT); free(Lext); free(x);
        lost = 0.0;
        double *yb = y + n;
        for (i64 q = 0; q < nb; q++) {
            if (yb[q] < 0.0) yb[q] = 0.0;
            lost += yb[q];
        }
        if (lost <= tol || n >= C->closure_cap) { free(y); break; }
        double thr = tol / (double)(nb > 1 ? nb : 1);
        i64 added = 0;
        for (i64 q = 0; q < nb; q++) {
            if (yb[q] > thr) {
                if (n == scap) { scap *= 2; S = (i64 *)realloc(S, sizeof(i64) * (size_t)scap); }
                C->st_a[B[q]] = st_s; C->pos_a[B[q]] = (i32)n;
                S[n++] = B[q];
                added++;
            }
        }
        if (added == 0) {
            double ym = yb[0];
            for (i64 q = 1; q < nb; q++) if (yb[q] > ym) ym = yb[q];
            double cut = ym - (C->tie_rtol * ym + C->tie_atol);
            for (i64 q = 0; q < nb; q++) {
                if (yb[q] >= cut) {
                    if (n == scap) { scap *= 2; S = (i64 *)realloc(S, sizeof(i64) * (size_t)scap); }
                    C->st_a[B[q]] = st_s; C->pos_a[B[q]] = (i32)n;
                    S[n++] = B[q];
                    break;
                }
            }
        }
        free(y);
        if (n > C->closure_cap) {
            free(a0); free(S); free(ar); free(ac); free(av);
            free(br); free(bc); free(bv); free(L_gen); free(B);
            C->R->status = CH_LIMIT_LIVE; C->R->err_int0 = 1; C->R->err_int1 = n;
            return 0;
        }
    }
    free(a0); free(br); free(bc); free(bv); free(B);
    C->R->discarded += lost;
    C->R->fsp_lost += lost;

    memset(op, 0, sizeof(*op));
    op->kind = LOP_UNIFT; op->ns = ns; op->nd = n; op->n = n;
    op->ptrA = (i64 *)xmalloc(sizeof(i64) * (size_t)(n + 1));
    op->idxA = (i64 *)xmalloc(sizeof(i64) * (size_t)(na_e + 1));
    op->datA = (double *)xmalloc(sizeof(double) * (size_t)(na_e + 1));
    tm_coo_csr(n, na_e, ar, ac, av, op->ptrA, op->idxA, op->datA);
    op->ptrAT = (i64 *)xmalloc(sizeof(i64) * (size_t)(n + 1));
    op->idxAT = (i64 *)xmalloc(sizeof(i64) * (size_t)(na_e + 1));
    op->datAT = (double *)xmalloc(sizeof(double) * (size_t)(na_e + 1));
    tm_coo_csr(n, na_e, ac, ar, av, op->ptrAT, op->idxAT, op->datAT);
    op->L = (double *)xmalloc(sizeof(double) * (size_t)(n + 1));
    memcpy(op->L, L_gen, sizeof(double) * (size_t)n);
    op->kept = NULL;
    free(ar); free(ac); free(av); free(L_gen);

    double *an = (double *)xmalloc(sizeof(double) * (size_t)(n + 1));
    lump_op_fwd(op, alpha, an, &C->uws, C->uexp_tail);
    *out_cids = S; *out_np = n; *out_an = an;
    return 1;
}

/* Lumped point jump (`_lumped._jump`); returns 1 if jumped, 0 if no compatible target (restart),
 * -1 on error/LimitExceeded. */
static int lump_jump(lctx_t *C, const i64 *src_cids, i64 ns, const double *alpha,
                     i64 j_next, const double *rt,
                     lump_op_t *op, i64 **out_cids, i64 *out_np, double **out_an) {
    if (ns == 0 || lump_active(C, rt, C->act_buf) == 0) return 0;
    int W = C->p->W;
    i64 Ef = C->Ef;
    i32 u_next = C->j_to_u[j_next];
    i64 ne = 0, ecap = ns * 4 + 64;
    i64 *er = (i64 *)xmalloc(sizeof(i64) * (size_t)ecap);
    i64 *ec = (i64 *)xmalloc(sizeof(i64) * (size_t)ecap);
    double *ed = (double *)xmalloc(sizeof(double) * (size_t)ecap);
    for (i64 i = 0; i < ns; i++) {
        i64 c = src_cids[i];
        lprof_t *p = lump_profile(C, c);
        if (!p) { free(er); free(ec); free(ed); return -1; }
        const u64 *rep = C->reps + c * W;
        double st = 0.0;
        for (i64 q = 0; q < Ef; q++) {
            double r = rt[map_index(C->ev_base, C->ev_orient, rep, (int)C->ev[q])];
            C->lev_buf[q] = r;
            st += r * p->stay[q];
        }
        if (st > 0.0 && lump_compat_one(C, c, u_next)) {
            if (ne == ecap) {
                ecap *= 2;
                er = (i64 *)realloc(er, sizeof(i64) * (size_t)ecap);
                ec = (i64 *)realloc(ec, sizeof(i64) * (size_t)ecap);
                ed = (double *)realloc(ed, sizeof(double) * (size_t)ecap);
            }
            er[ne] = i; ec[ne] = c; ed[ne] = st; ne++;
        }
        i64 t = 0;
        while (t < p->n_tr) {
            i64 d = p->dc[t];
            double w = 0.0;
            while (t < p->n_tr && p->dc[t] == d) { w += C->lev_buf[p->de[t]] * p->df[t]; t++; }
            if (w > 0.0 && lump_compat_one(C, d, u_next)) {
                if (ne == ecap) {
                    ecap *= 2;
                    er = (i64 *)realloc(er, sizeof(i64) * (size_t)ecap);
                    ec = (i64 *)realloc(ec, sizeof(i64) * (size_t)ecap);
                    ed = (double *)realloc(ed, sizeof(double) * (size_t)ecap);
                }
                er[ne] = i; ec[ne] = d; ed[ne] = w; ne++;
            }
        }
    }
    if (ne == 0) { free(er); free(ec); free(ed); return 0; }
    /* unique sorted destination classes */
    i32 st_d = ++C->stamp_b;
    i64 *dst = (i64 *)xmalloc(sizeof(i64) * (size_t)(ne + 1));
    i64 nd = 0;
    for (i64 e = 0; e < ne; e++) {
        i64 d = ec[e];
        if (C->st_b[d] != st_d) { C->st_b[d] = st_d; dst[nd++] = d; }
    }
    if (nd > 1) qsort(dst, (size_t)nd, sizeof(i64), cmp_i64);
    for (i64 q = 0; q < nd; q++) C->pos_b[dst[q]] = (i32)q;
    for (i64 e = 0; e < ne; e++) ec[e] = C->pos_b[ec[e]];
    memset(op, 0, sizeof(*op));
    op->kind = LOP_COO; op->ns = ns; op->nd = nd;
    op->ne = ne; op->er = er; op->ec = ec; op->ed = ed;
    double *an = (double *)xmalloc(sizeof(double) * (size_t)(nd + 1));
    lump_op_fwd(op, alpha, an, &C->uws, C->uexp_tail);
    *out_cids = dst; *out_np = nd; *out_an = an;
    return 1;
}

static int lump_filter_branch(lctx_t *C, i64 k0, const double *a0, int dir,
                              lump_op_t *ops, double **alphas) {
    lump_res_t *R = C->R;
    i64 n0 = R->n_live[k0];
    double s0 = 0.0;
    for (i64 i = 0; i < n0; i++) s0 += a0[i];
    if (!(s0 > 0.0)) { R->status = CH_ERR_ZERO_NORM; return 0; }
    double *a = (double *)xmalloc(sizeof(double) * (size_t)(n0 + 1));
    for (i64 i = 0; i < n0; i++) a[i] = a0[i] / s0;
    alphas[k0] = a;
    i64 k = k0;
    i64 *keep = NULL, keep_cap = 0;
    while (k + dir >= 0 && k + dir < C->K) {
        i64 kn = k + dir;
        i64 lo_k = k < kn ? k : kn, hi_k = k < kn ? kn : k;
        i64 ns = R->n_live[k];
        const i64 *src_cids = C->live_cids[k];
        lump_op_t op; memset(&op, 0, sizeof(op));
        i64 *dst_cids = NULL, np = 0;
        double *an = NULL;
        if (C->itv[lo_k] == C->itv[hi_k]) {
            if (!lump_hidden(C, lo_k, src_cids, ns, a, &op, &dst_cids, &np, &an)) {
                free(keep); return 0;
            }
        } else {
            i64 j = (i64)C->itv[lo_k], jn = (i64)C->itv[kn];
            if (C->tr_kind[j] == 2) { /* RESTART */
                if (!lump_do_restart(C, ns, jn, C->tr_lo[j], C->tr_hi[j], &op, &dst_cids, &np)) {
                    free(keep); return 0;
                }
                an = (double *)xmalloc(sizeof(double) * (size_t)(np + 1));
                lump_op_fwd(&op, a, an, &C->uws, C->uexp_tail);
            } else { /* POINT */
                const double *rt = C->rates + j * C->n_maps;
                int jr = lump_jump(C, src_cids, ns, a, jn, rt, &op, &dst_cids, &np, &an);
                if (jr < 0) { free(keep); return 0; }
                if (jr == 0) {
                    if (!lump_do_restart(C, ns, jn, C->tr_lo[j], C->tr_hi[j], &op, &dst_cids, &np)) {
                        free(keep); return 0;
                    }
                    an = (double *)xmalloc(sizeof(double) * (size_t)(np + 1));
                    lump_op_fwd(&op, a, an, &C->uws, C->uexp_tail);
                }
            }
        }
        /* emit at kn */
        lump_apply_emit(C, kn, dst_cids, np, an);
        double s = 0.0;
        for (i64 i = 0; i < np; i++) s += an[i];
        if (!(s > 0.0)) {
            lump_op_free(&op); free(dst_cids); free(an);
            if (!lump_do_restart(C, ns, (i64)C->itv[kn], C->pos[lo_k], C->pos[hi_k], &op, &dst_cids, &np)) {
                free(keep); return 0;
            }
            an = (double *)xmalloc(sizeof(double) * (size_t)(np + 1));
            lump_op_fwd(&op, a, an, &C->uws, C->uexp_tail);
            lump_apply_emit(C, kn, dst_cids, np, an);
            s = 0.0;
            for (i64 i = 0; i < np; i++) s += an[i];
            if (!(s > 0.0)) {
                lump_op_free(&op); free(dst_cids); free(an); free(keep);
                R->status = CH_ERR_RESTART_ZERO;
                return 0;
            }
        }
        for (i64 i = 0; i < np; i++) an[i] /= s;
        if (np > keep_cap) {
            keep_cap = np < 64 ? 64 : np + np / 2;
            keep = (i64 *)realloc(keep, sizeof(i64) * (size_t)keep_cap);
        }
        double dropped = 0.0;
        i64 nk = prune_core(an, np, C->prune, C->beam_k, C->tie_rtol, C->tie_atol, keep, &dropped, &C->pws);
        if (nk < np) {
            lump_op_restrict(&op, keep, nk);
            i64 *dk = (i64 *)xmalloc(sizeof(i64) * (size_t)(nk + 1));
            double *ak = (double *)xmalloc(sizeof(double) * (size_t)(nk + 1));
            double sk = 0.0;
            for (i64 i = 0; i < nk; i++) {
                dk[i] = dst_cids[keep[i]];
                ak[i] = an[keep[i]];
                sk += ak[i];
            }
            for (i64 i = 0; i < nk; i++) ak[i] /= sk;
            free(dst_cids); free(an);
            dst_cids = dk; an = ak; np = nk;
            R->discarded += dropped;
        }
        if (np > C->max_live) {
            lump_op_free(&op); free(dst_cids); free(an); free(keep);
            R->status = CH_LIMIT_LIVE; R->err_int0 = 2; R->err_int1 = np; R->err_d0 = (double)kn;
            return 0;
        }
        if (np > R->max_live) R->max_live = np;
        C->live_cids[kn] = dst_cids;
        R->n_live[kn] = np;
        ops[k] = op;
        alphas[kn] = an;
        a = an;
        k = kn;
    }
    free(keep);
    return 1;
}

static double lump_backward_branch(lctx_t *C, i64 k0, int dir, const lump_op_t *ops, double **msgs) {
    lump_res_t *R = C->R;
    i64 kend = dir > 0 ? (C->K - 1) : 0;
    i64 nend = R->n_live[kend];
    msgs[kend] = (double *)xmalloc(sizeof(double) * (size_t)(nend + 1));
    for (i64 i = 0; i < nend; i++) msgs[kend][i] = 1.0;
    double logs = 0.0;
    double *tmp = NULL; i64 tmp_cap = 0;
    for (i64 k = kend - dir; dir > 0 ? (k >= k0) : (k <= k0); k -= dir) {
        i64 kn = k + dir;
        i64 n_kn = R->n_live[kn], n_k = R->n_live[k];
        if (n_kn > tmp_cap) {
            tmp_cap = n_kn < 64 ? 64 : n_kn + n_kn / 2;
            tmp = (double *)realloc(tmp, sizeof(double) * (size_t)tmp_cap);
        }
        memcpy(tmp, msgs[kn], sizeof(double) * (size_t)n_kn);
        lump_apply_emit(C, kn, C->live_cids[kn], n_kn, tmp);
        double *v = (double *)xmalloc(sizeof(double) * (size_t)(n_k + 1));
        lump_op_back(&ops[k], tmp, v, &C->uws, C->uexp_tail);
        double s = 0.0;
        for (i64 i = 0; i < n_k; i++) if (v[i] > s) s = v[i];
        if (!(s > 0.0)) {
            for (i64 i = 0; i < n_k; i++) v[i] = 1.0;
            s = 1.0;
        } else {
            double inv = 1.0 / s;
            for (i64 i = 0; i < n_k; i++) v[i] *= inv;
        }
        logs += log(s);
        msgs[k] = v;
    }
    free(tmp);
    return logs;
}

lump_res_t *tm_run_lumped(
    const plan_t *p, const plan_t *pj, splan_t *splan,
    const u64 *fixed_mask, const u64 *fixed_val,
    const i32 *slot_codes, const i32 *keybits, i64 n_keybits,
    const i64 *ev, i64 Ef,
    i64 K, i64 J, i64 n_maps,
    const i32 *itv, const double *pos,
    const int8_t *codes, const int8_t *tr_kind, const double *tr_lo, const double *tr_hi,
    const double *cum, const double *rates,
    const i64 *root_cands, i64 n_rc,
    const i32 *ev_base, const i32 *ev_orient, const uint8_t *ev_free,
    const i32 *evid_ptr, const i32 *evid_b, const i32 *evid_o, const double *evid_pr,
    i64 n_const, const i32 *const_bits, const double *const_tab, double log_prior,
    i64 max_live, i64 max_steps, i64 start_steps, i64 closure_cap, i64 beam_k,
    i64 lump_seed, i64 lump_enum, i64 lump_enum_steps, i64 lump_samples,
    i64 lump_max_steps, i64 lump_root_cap,
    double lump_fsp_tol, double prune, double tie_rtol, double tie_atol, double uexp_tail,
    int fail_on_contra, lump_sample_cb_t sample_cb)
{
    int W = p->W, B = p->B;
    lump_res_t *R = (lump_res_t *)xcalloc(1, sizeof(lump_res_t));
    R->status = CH_OK;
    R->W = W; R->B = B; R->K = K;
    R->n_live = (i64 *)xcalloc((size_t)(K + 1), sizeof(i64));
    R->live = (u64 **)xcalloc((size_t)(K + 1), sizeof(u64 *));
    R->post = (double **)xcalloc((size_t)(K + 1), sizeof(double *));
    R->bitmean = (double **)xcalloc((size_t)(K + 1), sizeof(double *));

    lctx_t C;
    memset(&C, 0, sizeof(C));
    C.p = p; C.pj = pj; C.splan = splan;
    memcpy(C.base_fm, fixed_mask, sizeof(u64) * (size_t)W);
    memcpy(C.base_fv, fixed_val, sizeof(u64) * (size_t)W);
    C.keybits = keybits; C.n_keybits = n_keybits;
    C.ev = ev; C.Ef = Ef;
    C.K = K; C.J = J; C.n_maps = n_maps;
    C.itv = itv; C.pos = pos; C.codes = codes;
    C.tr_kind = tr_kind; C.tr_lo = tr_lo; C.tr_hi = tr_hi;
    C.cum = cum; C.rates = rates;
    C.ev_base = ev_base; C.ev_orient = ev_orient; C.ev_free = ev_free;
    C.evid_ptr = evid_ptr; C.evid_b = evid_b; C.evid_o = evid_o; C.evid_pr = evid_pr;
    C.n_const = (int)n_const; C.const_bits = const_bits; C.const_tab = const_tab;
    C.log_prior = log_prior; C.exp_log_prior = exp(log_prior);
    C.max_live = max_live; C.max_steps = max_steps;
    C.start_steps = start_steps; C.closure_cap = closure_cap; C.beam_k = beam_k;
    C.lump_seed = lump_seed; C.lump_enum = lump_enum; C.lump_enum_steps = lump_enum_steps;
    C.lump_samples = lump_samples; C.lump_max_steps = lump_max_steps;
    C.lump_root_cap = lump_root_cap; C.lump_fsp_tol = lump_fsp_tol;
    C.prune = prune; C.tie_rtol = tie_rtol; C.tie_atol = tie_atol;
    C.uexp_tail = (uexp_tail > 0.0) ? uexp_tail : UEXP_TAIL;
    C.fail_on_contra = fail_on_contra;
    C.sample_cb = sample_cb;
    C.R = R;

    /* deduplicate interval codes and precompute constrained pair lists */
    C.j_to_u = (i32 *)xmalloc(sizeof(i32) * (size_t)(J + 1));
    C.u_codes = (const int8_t **)xmalloc(sizeof(const int8_t *) * (size_t)(J + 1));
    C.n_ucodes = 0;
    for (i64 j = 0; j < J; j++) {
        const int8_t *cj = codes + j * p->P;
        i32 hit = -1;
        for (i64 u = 0; u < C.n_ucodes; u++) {
            if (p->P == 0 || memcmp(C.u_codes[u], cj, (size_t)p->P) == 0) { hit = (i32)u; break; }
        }
        if (hit < 0) { hit = (i32)C.n_ucodes++; C.u_codes[hit] = cj; }
        C.j_to_u[j] = hit;
    }
    C.u_cp_ptr = (i32 *)xcalloc((size_t)(C.n_ucodes + 1), sizeof(i32));
    i64 tot_cp = 0;
    for (i64 u = 0; u < C.n_ucodes; u++) {
        for (int q = 0; q < p->P; q++) if (C.u_codes[u][q] >= 0) tot_cp++;
    }
    C.u_cp_idx = (i32 *)xmalloc(sizeof(i32) * (size_t)(tot_cp + 1));
    C.u_cp_val = (int8_t *)xmalloc((size_t)(tot_cp + 1));
    i64 at_cp = 0;
    for (i64 u = 0; u < C.n_ucodes; u++) {
        /* nonzero codes first for fast rejection */
        for (int q = 0; q < p->P; q++) if (C.u_codes[u][q] > 0) {
            C.u_cp_idx[at_cp] = q; C.u_cp_val[at_cp] = C.u_codes[u][q]; at_cp++;
        }
        for (int q = 0; q < p->P; q++) if (C.u_codes[u][q] == 0) {
            C.u_cp_idx[at_cp] = q; C.u_cp_val[at_cp] = 0; at_cp++;
        }
        C.u_cp_ptr[u + 1] = (i32)at_cp;
    }
    C.u_cur = (cursor_t **)xcalloc((size_t)(C.n_ucodes + 1), sizeof(cursor_t *));

    C.ctab = tm_ctab_new(p, slot_codes, keybits, n_keybits);
    scratch_init(p, &C.pc_sc);
    lenum_ws_init(&C.ews, pj, C.base_fm, C.base_fv, keybits, n_keybits);
    lnb_ws_init(&C.nws, p, C.ctab);
    uexp_ws_init(&C.uws);
    C.lens_buf = (double *)xmalloc(sizeof(double) * (size_t)(n_maps + 1));
    C.lev_buf = (double *)xmalloc(sizeof(double) * (size_t)(Ef + 1));
    C.act_buf = (i64 *)xmalloc(sizeof(i64) * (size_t)(p->E + 1));
    C.live_cids = (i64 **)xcalloc((size_t)(K + 1), sizeof(i64 *));

    lump_op_t *opsL = (lump_op_t *)xcalloc((size_t)(K + 1), sizeof(lump_op_t));
    lump_op_t *opsR = (lump_op_t *)xcalloc((size_t)(K + 1), sizeof(lump_op_t));
    double **alphaL = (double **)xcalloc((size_t)(K + 1), sizeof(double *));
    double **alphaR = (double **)xcalloc((size_t)(K + 1), sizeof(double *));
    double **msgL = (double **)xcalloc((size_t)(K + 1), sizeof(double *));
    double **msgR = (double **)xcalloc((size_t)(K + 1), sizeof(double *));
    double *pi = NULL, *e0 = NULL, *pie0 = NULL;

    /* 1. Choose root */
    i64 j0 = -1, n_root = 0, *root_cids = NULL;
    if (!lump_choose_root(&C, root_cands, n_rc, &j0, &root_cids, &n_root)) goto cleanup;
    i64 k0 = 0;
    for (i64 k = 0; k < K; k++) if (itv[k] == j0) { k0 = k; break; }
    R->j0 = j0; R->n_root = n_root; R->max_live = n_root;
    C.live_cids[k0] = root_cids;
    R->n_live[k0] = n_root;

    pi = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
    if (!lump_compute_pi(&C, root_cids, n_root, pi)) goto cleanup;
    e0 = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
    pie0 = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
    for (i64 i = 0; i < n_root; i++) e0[i] = 1.0;
    lump_apply_emit(&C, k0, root_cids, n_root, e0);
    for (i64 i = 0; i < n_root; i++) pie0[i] = pi[i] * e0[i];

    /* 2. Left branch */
    if (!lump_filter_branch(&C, k0, pie0, -1, opsL, alphaL)) goto cleanup;
    double lsL = lump_backward_branch(&C, k0, -1, opsL, msgL);

    /* 3. Right branch */
    double *a0R = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
    for (i64 i = 0; i < n_root; i++) a0R[i] = pie0[i] * msgL[k0][i];
    if (!lump_filter_branch(&C, k0, a0R, +1, opsR, alphaR)) { free(a0R); goto cleanup; }
    free(a0R);
    double lsR = lump_backward_branch(&C, k0, +1, opsR, msgR);

    /* 4. Root normalizer & log_z */
    double *w0 = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
    double z0 = 0.0;
    for (i64 i = 0; i < n_root; i++) {
        w0[i] = pie0[i] * msgR[k0][i] * msgL[k0][i];
        z0 += w0[i];
    }
    if (!(z0 > 0.0)) { free(w0); R->status = CH_ERR_ZERO_NORM; goto cleanup; }
    R->ls_sum = lsR + lsL;
    R->log_z = log(z0) + R->ls_sum;
    R->msgL0 = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
    R->msgR0 = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
    memcpy(R->msgL0, msgL[k0], sizeof(double) * (size_t)n_root);
    memcpy(R->msgR0, msgR[k0], sizeof(double) * (size_t)n_root);

    /* 5. Posteriors at root and right branch */
    R->post[k0] = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
    for (i64 i = 0; i < n_root; i++) R->post[k0][i] = w0[i] / z0;
    free(w0);
    for (i64 k = k0 + 1; k < K; k++) {
        i64 nk = R->n_live[k];
        double *pk = (double *)xmalloc(sizeof(double) * (size_t)(nk + 1));
        double gs = 0.0;
        for (i64 i = 0; i < nk; i++) { pk[i] = alphaR[k][i] * msgR[k][i]; gs += pk[i]; }
        if (gs > 0.0) { double inv = 1.0 / gs; for (i64 i = 0; i < nk; i++) pk[i] *= inv; }
        R->post[k] = pk;
    }

    /* 6. Left branch posteriors (skip rerun when trivial) */
    int skip_L = (n_root == 1) || (k0 == K - 1);
    if (!skip_L) {
        int all_eq = 1;
        double ref_m = -1.0;
        for (i64 i = 0; i < n_root; i++) {
            if (!(pie0[i] > 0.0)) continue;
            if (ref_m < 0.0) ref_m = msgR[k0][i];
            else if (msgR[k0][i] != ref_m) { all_eq = 0; break; }
        }
        if (all_eq) skip_L = 1;
    }
    if (skip_L) {
        for (i64 k = 0; k < k0; k++) {
            i64 nk = R->n_live[k];
            double *pk = (double *)xmalloc(sizeof(double) * (size_t)(nk + 1));
            double gs = 0.0;
            for (i64 i = 0; i < nk; i++) { pk[i] = alphaL[k][i] * msgL[k][i]; gs += pk[i]; }
            if (gs > 0.0) { double inv = 1.0 / gs; for (i64 i = 0; i < nk; i++) pk[i] *= inv; }
            R->post[k] = pk;
        }
    } else {
        double *a = (double *)xmalloc(sizeof(double) * (size_t)(n_root + 1));
        double sa = 0.0;
        for (i64 i = 0; i < n_root; i++) { a[i] = pie0[i] * msgR[k0][i]; sa += a[i]; }
        if (sa > 0.0) { double inv = 1.0 / sa; for (i64 i = 0; i < n_root; i++) a[i] *= inv; }
        for (i64 k = k0; k > 0; k--) {
            i64 kn = k - 1;
            i64 nk = R->n_live[kn];
            double *an = (double *)xmalloc(sizeof(double) * (size_t)(nk + 1));
            lump_op_fwd(&opsL[k], a, an, &C.uws, C.uexp_tail);
            free(a);
            lump_apply_emit(&C, kn, C.live_cids[kn], nk, an);
            double s = 0.0;
            for (i64 i = 0; i < nk; i++) s += an[i];
            if (s > 0.0) { double inv = 1.0 / s; for (i64 i = 0; i < nk; i++) an[i] *= inv; }
            double *pk = (double *)xmalloc(sizeof(double) * (size_t)(nk + 1));
            double gs = 0.0;
            for (i64 i = 0; i < nk; i++) { pk[i] = an[i] * msgL[kn][i]; gs += pk[i]; }
            if (gs > 0.0) { double inv = 1.0 / gs; for (i64 i = 0; i < nk; i++) pk[i] *= inv; }
            R->post[kn] = pk;
            a = an;
        }
        free(a);
    }

    /* 7. Materialize live representative words and bitmean (calls profile on any unprofiled live class, matching _lump_extras) */
    i64 tot = 0;
    for (i64 k = 0; k < K; k++) {
        i64 nk = R->n_live[k];
        tot += nk;
        u64 *lw = (u64 *)xmalloc(sizeof(u64) * (size_t)(nk * W + 1));
        double *bm = (double *)xmalloc(sizeof(double) * (size_t)(nk * B + 1));
        for (i64 i = 0; i < nk; i++) {
            i64 cid = C.live_cids[k][i];
            lprof_t *pr = lump_profile(&C, cid);
            if (!pr) { free(lw); free(bm); goto cleanup; }
            memcpy(lw + i * W, C.reps + cid * W, sizeof(u64) * (size_t)W);
            if (B > 0) memcpy(bm + i * B, pr->bitmean, sizeof(double) * (size_t)B);
        }
        R->live[k] = lw;
        R->bitmean[k] = bm;
    }
    R->total_states = tot;
    R->n_classes = C.n_cls;
    i64 n_bal = 0, n_g = 0;
    for (i64 c = 0; c < C.n_cls; c++) {
        if (C.size_kind[c] == 2) n_bal++;
        else if (C.size_kind[c] == 3) n_g++;
    }
    R->n_balance = n_bal;
    R->n_guess = n_g;

cleanup:
    for (i64 k = 0; k < K; k++) {
        lump_op_free(&opsL[k]); lump_op_free(&opsR[k]);
        free(alphaL[k]); free(alphaR[k]); free(msgL[k]); free(msgR[k]);
        free(C.live_cids[k]);
    }
    free(opsL); free(opsR); free(alphaL); free(alphaR); free(msgL); free(msgR);
    free(C.live_cids); free(pi); free(e0); free(pie0);
    for (i64 u = 0; u < C.n_ucodes; u++) tm_cursor_free(C.u_cur[u]);
    free(C.u_cur); free(C.j_to_u); free(C.u_codes);
    free(C.u_cp_ptr); free(C.u_cp_idx); free(C.u_cp_val);
    for (i64 c = 0; c < C.n_cls; c++) lprof_free(C.prof[c]);
    free(C.prof); free(C.reps); free(C.log_size); free(C.size_kind);
    free(C.pc_idx); free(C.pc_arena);
    free(C.st_a); free(C.pos_a); free(C.st_b); free(C.pos_b);
    tm_ctab_free(C.ctab);
    scratch_free(&C.pc_sc); lenum_ws_free(&C.ews); lnb_ws_free(&C.nws);
    uexp_ws_free(&C.uws); prune_ws_free(&C.pws);
    free(C.lens_buf); free(C.lev_buf); free(C.act_buf);
    return R;
}

void tm_lumped_meta(const lump_res_t *R, i64 *iinfo, double *dinfo) {
    iinfo[0] = R->status;
    iinfo[1] = R->steps;
    iinfo[2] = R->max_live;
    iinfo[3] = R->restarts;
    iinfo[4] = R->total_states;
    iinfo[5] = R->err_int0;
    iinfo[6] = R->err_int1;
    iinfo[7] = R->n_rpos;
    iinfo[8] = R->j0;
    iinfo[9] = R->n_root;
    iinfo[10] = R->n_tried;
    iinfo[11] = R->n_classes;
    iinfo[12] = R->n_profiled;
    iinfo[13] = R->n_sampled;
    iinfo[14] = R->max_enum;
    iinfo[15] = R->c_steps;
    iinfo[16] = R->n_balance;
    iinfo[17] = R->n_guess;
    iinfo[18] = R->root_truncated;
    dinfo[0] = R->log_z;
    dinfo[1] = R->discarded;
    dinfo[2] = R->err_d0;
    dinfo[3] = R->err_d1;
    dinfo[4] = R->fsp_lost;
    dinfo[5] = R->ls_sum;
}

void tm_lumped_fetch(const lump_res_t *R, i64 *site_off, u64 *all_words, double *all_post,
                     double *all_bitmean, double *msgL0, double *msgR0, double *rpos, i64 *tried) {
    if (R->n_tried && tried) memcpy(tried, R->tried, sizeof(i64) * (size_t)(3 * R->n_tried));
    if (R->status != CH_OK) return;
    i64 off = 0;
    int W = R->W, B = R->B;
    site_off[0] = 0;
    for (i64 k = 0; k < R->K; k++) {
        i64 nk = R->n_live[k];
        if (nk) {
            memcpy(all_words + off * W, R->live[k], sizeof(u64) * (size_t)(nk * W));
            memcpy(all_post + off, R->post[k], sizeof(double) * (size_t)nk);
            if (B > 0) memcpy(all_bitmean + off * B, R->bitmean[k], sizeof(double) * (size_t)(nk * B));
        }
        off += nk;
        site_off[k + 1] = off;
    }
    if (R->msgL0 && msgL0) memcpy(msgL0, R->msgL0, sizeof(double) * (size_t)R->n_root);
    if (R->msgR0 && msgR0) memcpy(msgR0, R->msgR0, sizeof(double) * (size_t)R->n_root);
    if (R->n_rpos && rpos) memcpy(rpos, R->rpos, sizeof(double) * (size_t)(2 * R->n_rpos));
}
