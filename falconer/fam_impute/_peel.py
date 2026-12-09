r"""The exact Mendelian relatives' prior of `snipar_rel` (`prior='mendelian'`, the default on a
pedigree; hybrid design section 2.5; task HB-5).  The module keeps its historical name.

`snipar_rel` multiplies snipar's likelihood of a nuclear family's genotyped children,
$L(G_M,G_F)$, into the relatives' prior $\pi(G_M,G_F)=\Pr(G_M,G_F\mid D_{\rm rel})$.  The linear
prior (`prior='linear'`, `_messages`) is the tempered tilt of glaive's Gaussian message.  With a
known pedigree, this module computes $\pi$ exactly instead: at one locus,
$\Pr(G_M,G_F,D_{\rm rel})$ is a pedigree likelihood (Hardy-Weinberg founders, Mendelian
transmissions, the relatives' calls as evidence), and variable elimination over the latent
nodes of the relatives' subpedigree returns the $3\times3$ table.  No Gaussian approximation and
no tempering ($\kappa$) are involved: the relatives' information is a mixture over their IBD
states with the parents, which the elimination sums exactly.

Terms.  A *nuclear family* is a couple and their children; a *family* is the whole related
network.  The *evidence* of a couple is its conditioning set in the Gaussian form
(`_messages._sets`): the genotyped relatives within `degree` of a latent parent, without the
couple's genotyped children and their descendants (design 2.1), capped at `max_relatives`.  A
genotyped parent of a one-parent family is not evidence: she is in $L$.

The subpedigree of a couple.  The query nodes $Q$ are the couple's two parents (both, even a
genotyped one: the posterior conditions the joint table on her call where she is called and
uses the joint where her call is missing, as `_snipar_lik.ParentPrior` does).  The relevant
nodes are the ancestors of $Q$ and of the evidence (nothing else changes
$\Pr(Q, D_{\rm rel})$: every other node is barren), restricted to the nodes within `degree` of
a latent parent (`degree=None`: no restriction).  A parent outside that set is kept as a
founder (her own parents are not visited), so that her children stay full sibs; the
restriction drops only relatedness through ancestors more distant than `degree` (background
kinship, distant loops), which the evidence set already leaves out.  `ancestors` sets the
restriction: 'degree' (default) as just described; 'all' the whole ancestry of $Q$ and the
evidence; 'auto' checks the restricted subpedigree's implied kinships against
`fam.kinship` and takes the whole ancestry where they differ (counted, `n_extended`).  On
the HB-5 populations 'degree' was as well calibrated as 'all' and 'auto' and cheaper: the
whole ancestry widens dense pedigrees past `max_width` (more fallback) for no measurable
gain.  Two exact reductions follow: a latent founder with one child is summed out (the
child's allele from her is then drawn at the allele frequency), repeatedly; and nodes not
connected to $Q$ are dropped (a constant factor).  A couple whose evidence is not connected to
$Q$ gets Hardy-Weinberg, as in snipar.

Factors on $\{0,1,2\}$ per SNP: Hardy-Weinberg at the run's frequency for a founder; the
Mendelian $3\times3\times3$ table for a node with two parents in the subpedigree; with one
parent, the transmission from her and an allele at the population frequency from the unknown
one; the evidence indicator of a relative's call (all ones where the call is missing, so a
missing call is handled exactly; the product of the members' indicators for an MZ group).  A
relative whose calls are Mendelian-inconsistent with the others makes
$\Pr(D_{\rm rel})=0$ at that SNP: the prior there is Hardy-Weinberg (counted,
`inconsistent_cells`).  The base is Hardy-Weinberg at the run's pooled frequency (random
mating), as for the linear prior; an inbred parent's excess homozygosity and a related
couple's correlation come out of the pedigree exactly.  Under the PC mean (`priors(pc=...)`,
`snipar_rel:mean=pc`) each founder is at her own node's frequency and the unknown parent of a
one-parent node at that parent's (`freq_nodes`).

Elimination.  Per couple, the latent and evidence nodes outside $Q$ are eliminated in a
greedy order (fewest neighbors, then least fill-in).  Its width (the most variables in one
intermediate table) is 3 on trees (Elston-Stewart); loops (a related couple, consanguinity)
make it wider.  A couple whose width exceeds `max_width` (default 7, tables of $3^7$ entries
per SNP) is left to the Gaussian prior (`fallback`, counted).  The work is vectorized over the
SNPs of a block (genotype axes first, SNPs innermost), and couples whose
subpedigrees have the same shape (the same program, found by color refinement of the
subpedigree) are batched together.

Usage:

    pp = peel_plan(fam, couples)                    # couples: indices into fam.couples()
    # per block: g (len(pp.rows), b) dosages of pp.rows (NaN missing); mu (b,) = 2 p
    joint, n_bad = pp.priors(g, mu, targets=pp.peel_t)     # (len(targets), b, 3, 3)
"""
from dataclasses import dataclass, field

import numpy as np

from ._ensemble import FamilyEnsemble
from ._gaussian import MAX_RELATIVES
from ._messages import SIDE_MESSAGE, _couple_targets, hwe

__all__ = ['PeelPlan', 'peel_plan', 'MAX_WIDTH', 'mendel', 'one_parent']

MAX_WIDTH = 7                   # widest elimination table (variables) before the Gaussian fallback
_CHUNK = 1 << 22                # floats in one intermediate table of a batch (32 MB)
_K3 = np.arange(3)

STATUS_NONE, STATUS_PEEL, STATUS_FALLBACK, STATUS_GIVEN = 0, 1, 2, 3


def mendel():
    r"""The Mendelian table $T[a,b,c]=\Pr(G_{\rm child}=c\mid G_M=a,G_F=b)$, (3, 3, 3)."""
    t = np.array([0.0, 0.5, 1.0])
    pa, pb = t[:, None], t[None, :]
    T = np.empty((3, 3, 3))
    T[:, :, 0] = (1 - pa) * (1 - pb)
    T[:, :, 1] = pa * (1 - pb) + (1 - pa) * pb
    T[:, :, 2] = pa * pb
    return T


def one_parent(p):
    r"""$\Pr(G_{\rm child}=c\mid G_{\rm parent}=a)$ with the other parent unknown (an allele at
    frequency p): (b, 3, 3) [a, c] for frequencies p (b,)."""
    p = np.asarray(p, dtype=np.float64)[:, None]
    x = np.array([0.0, 0.5, 1.0])[None, :]
    out = np.empty((p.shape[0], 3, 3))
    out[:, :, 0] = (1 - x) * (1 - p)
    out[:, :, 1] = x * (1 - p) + (1 - x) * p
    out[:, :, 2] = x * p
    return out


_T3 = mendel()


# ---- one couple's subpedigree ------------------------------------------------------------------

def _subpedigree(fam, q, ev, allowed):
    """The pruned subpedigree of query nodes q (2,) and evidence nodes ev: (nodes (n,), mo (n,),
    fa (n,) local parents or -1, obs (n,) bool, qloc (2,)), or None when no evidence is
    connected to q.  allowed: a set of nodes the upward walk may enter (None: all)."""
    mo_g, fa_g = fam.mother, fam.father
    keep = set(int(v) for v in q) | set(int(v) for v in ev)
    stack = list(keep)
    while stack:
        v = stack.pop()
        for p in (int(mo_g[v]), int(fa_g[v])):
            if p >= 0 and p not in keep:
                keep.add(p)
                # a parent outside `allowed` is kept as a founder (her own parents are not
                # visited), so that her children stay full sibs; with one child she is
                # summed out below
                if allowed is None or p in allowed:
                    stack.append(p)
    nodes = np.array(sorted(keep), dtype=np.int64)
    n = nodes.size
    loc = {int(v): i for i, v in enumerate(nodes)}
    mo = np.array([loc.get(int(mo_g[v]), -1) for v in nodes], dtype=np.int64)
    fa = np.array([loc.get(int(fa_g[v]), -1) for v in nodes], dtype=np.int64)
    evs = set(int(v) for v in ev)
    obs = np.array([int(v) in evs for v in nodes], dtype=bool)
    isq = np.zeros(n, dtype=bool)
    qloc = np.array([loc[int(v)] for v in q], dtype=np.int64)
    isq[qloc] = True
    alive = np.ones(n, dtype=bool)
    # latent founders with at most one child: summed out (the child's allele from them is
    # drawn at the allele frequency), repeatedly
    while True:
        nch = np.zeros(n, dtype=np.int64)
        for par in (mo, fa):
            ok = alive & (par >= 0)
            np.add.at(nch, par[ok], 1)
        drop = alive & ~isq & ~obs & (mo < 0) & (fa < 0) & (nch <= 1)
        if not drop.any():
            break
        alive &= ~drop
        mo = np.where((mo >= 0) & drop[np.maximum(mo, 0)], -1, mo)
        fa = np.where((fa >= 0) & drop[np.maximum(fa, 0)], -1, fa)
    # the connected part of q (undirected parent-child edges among the alive nodes)
    lab = np.arange(n)

    def find(x):
        while lab[x] != x:
            lab[x] = lab[lab[x]]
            x = lab[x]
        return x
    for v in np.flatnonzero(alive):
        for p in (mo[v], fa[v]):
            if p >= 0 and alive[p]:
                a, b = find(v), find(p)
                if a != b:
                    lab[max(a, b)] = min(a, b)
    roots = {find(int(x)) for x in qloc}
    conn = alive & np.array([find(i) in roots for i in range(n)])
    if not (conn & obs).any():
        return None
    idx = np.flatnonzero(conn)
    new = np.full(n, -1, dtype=np.int64)
    new[idx] = np.arange(idx.size)
    remap = (lambda a: np.where(a >= 0, new[np.maximum(a, 0)], -1))
    return nodes[idx], remap(mo[idx]), remap(fa[idx]), obs[idx], new[qloc]


def _complete(fam, sub, q, ev):
    """Whether a subpedigree keeps every path of relatedness among the couple and the evidence:
    the kinship it implies (Q and its evidence nodes, inbreeding included) equals the graph's,
    and evidence it dropped is unrelated to what it kept.  A cut-off common ancestor always
    shows up there, so a complete subpedigree gives the same prior as the whole ancestry."""
    nodes, mo, fa, obs, _ = sub
    n = nodes.size
    K = np.zeros((n, n))
    for i in np.argsort(fam.depth[nodes], kind='stable').tolist():
        m, f = mo[i], fa[i]
        row = 0.5 * ((K[m] if m >= 0 else 0.0) + (K[f] if f >= 0 else 0.0))
        K[i, :] = row
        K[:, i] = row
        K[i, i] = 0.5 * (1.0 + (K[m, f] if (m >= 0 and f >= 0) else 0.0))
    keep = np.flatnonzero(obs | np.isin(nodes, q))
    S = nodes[keep]
    a, b = np.repeat(S, S.size), np.tile(S, S.size)
    if np.abs(fam.kinship(a, b) - K[np.ix_(keep, keep)].ravel()).max() > 1e-9:
        return False
    lost = np.setdiff1d(ev, nodes)
    if lost.size:
        if fam.kinship(np.repeat(lost, S.size), np.tile(S, lost.size)).max() > 1e-12:
            return False
    return True


def _canonical(mo, fa, obs, qloc, palette):
    """A canonical node order of a subpedigree (color refinement: query role, evidence, the
    parents' colors and the children's colors with the parent's role; ties by index), so that
    couples with the same shape share a program.  `palette` maps color tuples to integers
    across couples."""
    n = mo.size
    role = np.zeros(n, dtype=np.int64)
    role[qloc[0]], role[qloc[1]] = 1, 2
    kids = [[] for _ in range(n)]
    for v in range(n):
        if mo[v] >= 0:
            kids[mo[v]].append((v, 0))
        if fa[v] >= 0:
            kids[fa[v]].append((v, 1))
    col = [palette.setdefault(('init', int(role[v]), bool(obs[v]), bool(mo[v] >= 0),
                               bool(fa[v] >= 0)), len(palette)) for v in range(n)]
    nc = len(set(col))
    for _ in range(n):
        new = [palette.setdefault((col[v], col[mo[v]] if mo[v] >= 0 else -1,
                                   col[fa[v]] if fa[v] >= 0 else -1,
                                   tuple(sorted((col[c], r) for c, r in kids[v]))), len(palette))
               for v in range(n)]
        k = len(set(new))
        col = new
        if k == nc:
            break
        nc = k
    return np.array(sorted(range(n), key=lambda v: (col[v], v)), dtype=np.int64)


@dataclass
class _Program:
    """Variable elimination for one subpedigree shape: `factors` (kind, variables, evidence
    slot); `steps`, one per eliminated variable, (alignment, number of variables of the
    result), an alignment being a list of (factor id, axis permutation, broadcast shape) that
    puts each input factor on the step's variables with the eliminated one last; `final`, the
    alignment of the remaining factors on (G_M, G_F); `width`; the number of evidence slots."""
    factors: list
    steps: list
    final: tuple
    width: int
    n_ev: int


def _compile(n, mo, fa, obs, qloc):
    """The elimination program of a canonical subpedigree (see `_Program`)."""
    factors = []
    k = 0
    for v in range(n):
        if mo[v] >= 0 and fa[v] >= 0:
            factors.append(('T', (int(mo[v]), int(fa[v]), v), -1))
        elif mo[v] >= 0 or fa[v] >= 0:
            factors.append(('T1', (int(mo[v] if mo[v] >= 0 else fa[v]), v), -1))
        else:
            factors.append(('H', (v,), -1))
        if obs[v]:
            factors.append(('E', (v,), k))
            k += 1
    scopes = [set(f[1]) for f in factors]
    adj = [set() for _ in range(n)]
    for s in scopes:
        for a in s:
            adj[a] |= s - {a}
    q = set(int(x) for x in qloc)
    todo = [v for v in range(n) if v not in q]
    live = list(range(len(factors)))
    var_of = [tuple(f[1]) for f in factors]
    steps = []
    width = 1
    while todo:
        dmin = min(len(adj[v]) for v in todo)
        cand = [v for v in todo if len(adj[v]) == dmin]
        if len(cand) > 1:
            def fill(v):
                nb = list(adj[v])
                return sum(1 for i in range(len(nb)) for j in range(i) if nb[j] not in adj[nb[i]])
            v = min(cand, key=lambda u: (fill(u), u))
        else:
            v = cand[0]
        todo.remove(v)
        ids = [f for f in live if v in var_of[f]]
        out = sorted(set().union(*[var_of[f] for f in ids]) - {v})
        width = max(width, len(out) + 1)
        steps.append((ids, out, v))
        live = [f for f in live if f not in ids] + [len(var_of)]
        var_of.append(tuple(out))
        nb = adj[v]
        for a in nb:
            adj[a] |= nb - {a}
            adj[a].discard(v)
        adj[v] = set()
    def align(ids, order):
        # per input factor: the permutation of its variable axes into `order` and its
        # broadcast shape there (3 where the factor has the variable, 1 where not)
        al = []
        for f in ids:
            vs = var_of[f]
            perm = tuple(vs.index(u) for u in order if u in vs)
            shp = tuple(3 if u in vs else 1 for u in order)
            if perm == tuple(range(len(vs))) and len(shp) == len(vs):
                perm = None                                  # already aligned
            al.append((f, perm, shp))
        return al
    compiled = [(align(ids, [v] + list(out)), len(out)) for ids, out, v in steps]
    qa, qb = int(qloc[0]), int(qloc[1])
    return _Program(factors=factors, steps=compiled, final=align(live, [qa, qb]), width=width,
                    n_ev=k)


_NORM_EVERY = 6                 # rescale the intermediate tables every this many eliminations


def _aligned(arr, al):
    out = []
    for f, perm, shp in al:
        a = arr[f]
        if perm is None:
            out.append(a)
            continue
        nv = len(perm)
        out.append(a.transpose(perm + (nv, nv + 1)).reshape(shp + a.shape[-2:]))
    return out


def _run(prog, ev, Tb, Hb, own=None):
    """Run a program on a batch: ev (B, n_ev, b, 3) evidence indicators, Tb (b, 3, 3) the
    one-parent transmissions, Hb (b, 3) Hardy-Weinberg.  Returns (B, b, 3, 3) unnormalized
    joint tables of (G_M, G_F).  Tables keep their variable axes first and two trailing axes
    (batch or 1, SNP or 1), so the SNP loop is innermost; an elimination sums, over the
    eliminated node's three genotypes, the product of its factors' slices.  own: optional
    {factor id: (B, b) allele frequency} of 'H' and 'T1' factors with a frequency per batch
    member (the PC mean: a founder's own, or the unknown parent's), in place of Tb and Hb."""
    T3 = _T3[..., None, None]
    Tc = np.ascontiguousarray(Tb.transpose(1, 2, 0))[:, :, None, :]          # (3, 3, 1, b)
    Hc = np.ascontiguousarray(Hb.T)[:, None, :]                               # (3, 1, b)
    Ec = np.ascontiguousarray(ev.transpose(1, 3, 0, 2))                       # (n_ev, 3, B, b)
    arr = []
    for i, (kind, _, k) in enumerate(prog.factors):
        if own is not None and i in own:
            f = own[i]                                                        # (B, b)
            if kind == 'H':
                arr.append(np.ascontiguousarray(np.moveaxis(hwe(f), -1, 0)))  # (3, B, b)
            else:
                t1 = one_parent(f.ravel()).reshape(f.shape + (3, 3))
                arr.append(np.ascontiguousarray(np.moveaxis(t1, (-2, -1), (0, 1))))
            continue
        arr.append(T3 if kind == 'T' else Tc if kind == 'T1' else Hc if kind == 'H' else Ec[k])
    for j, (al, nout) in enumerate(prog.steps):
        A = _aligned(arr, al)
        r = None
        for g in range(3):
            t = None
            for a in A:
                x = a[g] if a.shape[0] == 3 else a[0]
                t = x if t is None else t * x
            r = t if r is None else r + t
        if nout and (j + 1) % _NORM_EVERY == 0:
            m = r.max(axis=tuple(range(nout)), keepdims=True)
            r = r / np.where(m > 0, m, 1.0)
        arr.append(r)
    A = _aligned(arr, prog.final)
    out = A[0]
    for a in A[1:]:
        out = out * a
    out = np.moveaxis(out, (0, 1), (-2, -1))                                  # (B|1, b|1, 3, 3)
    return np.broadcast_to(out, (ev.shape[0], Hb.shape[0], 3, 3))


# ---- the plan ----------------------------------------------------------------------------------

@dataclass
class PeelPlan:
    r"""The exact relatives' priors of a set of couples (see the module docstring).

    couples   (t,) couple index of each target in `fam.couples()`
    status    (t,) STATUS_PEEL (an exact prior), STATUS_NONE (no evidence connected to the
              couple: Hardy-Weinberg), STATUS_FALLBACK (too wide: the Gaussian prior),
              STATUS_GIVEN (both parents genotyped: nothing to impute)
    peel_t    (k,) targets with STATUS_PEEL
    fallback_t  targets with STATUS_FALLBACK
    rows      (r,) sorted genotype rows the plan reads (the block's `g` rows)
    groups    list of (program, targets (B,), evidence node positions (B, n_ev) into `ev_nodes`,
              frequency nodes (B, n_f) positions into `freq_nodes` of the program's 'H' and
              'T1' factors in factor order)
    freq_nodes  (f,) graph nodes whose allele frequency a founder or one-parent factor reads
              under the PC mean: a founder's own node; for a node with one parent in the
              subpedigree, her other parent in the graph (the node itself when she has none)
    ev_nodes  (e,) evidence nodes; ev_indptr, ev_pos: CSR of the positions in `rows` of each
              node's genotype rows (an MZ group has several)
    width     (t,) elimination width (0 where not peeled)
    n_nodes   (t,) subpedigree nodes (0 where none)
    n_evidence (t,) evidence nodes connected to the couple
    diagnostics dict of counts"""
    couples: np.ndarray
    status: np.ndarray
    rows: np.ndarray
    groups: list
    ev_nodes: np.ndarray
    ev_indptr: np.ndarray
    ev_pos: np.ndarray
    width: np.ndarray
    n_nodes: np.ndarray
    n_evidence: np.ndarray
    diagnostics: dict = field(default_factory=dict)
    freq_nodes: np.ndarray = None

    @property
    def n_targets(self):
        return int(self.couples.size)

    @property
    def peel_t(self):
        return np.flatnonzero(self.status == STATUS_PEEL)

    @property
    def fallback_t(self):
        return np.flatnonzero(self.status == STATUS_FALLBACK)

    def evidence(self, g):
        """(e, b, 3) evidence indicators of the evidence nodes: the product over a node's
        genotype rows of the indicator of the call (all ones where a call is missing).
        g: (len(rows), b) dosages, NaN missing; calls are rounded, values outside 0..2 are
        missing."""
        g = np.asarray(g, dtype=np.float64)
        if g.ndim != 2 or g.shape[0] != self.rows.size:
            raise ValueError('g must have shape (%d, b)' % self.rows.size)
        with np.errstate(invalid='ignore'):
            c = np.rint(g)
        ok = np.isfinite(c) & (c >= 0) & (c <= 2)
        ind = np.where(ok[..., None], (c[..., None] == _K3).astype(np.float64), 1.0)
        e = self.ev_nodes.size
        out = np.ones((e, g.shape[1], 3))
        cnt = np.diff(self.ev_indptr)
        one = cnt == 1
        out[one] = ind[self.ev_pos[self.ev_indptr[:-1][one]]]
        for i in np.flatnonzero(~one & (cnt > 0)).tolist():
            out[i] = np.prod(ind[self.ev_pos[self.ev_indptr[i]:self.ev_indptr[i + 1]]], axis=0)
        return out

    def priors(self, g, mu, targets=None, pc=None):
        r"""The exact priors of a block: (joint (len(targets), b, 3, 3) laws of (G_M, G_F),
        number of inconsistent cells).  targets: indices (default `peel_t`); a target that is
        not peeled gets Hardy-Weinberg on both sides.  g: (len(rows), b) dosages (NaN
        missing); mu: (b,) expected dosage 2 p (non-finite: treated as p = 1/2).  pc: None,
        or (node_p (len(freq_nodes), b), side_p (len(targets), b, 2)) the PC mean's allele
        frequencies of `freq_nodes` (each founder at her own, each one-parent transmission at
        the unknown parent's) and of each target's two parents (the Hardy-Weinberg law of a
        target that is not peeled or whose relatives' calls are inconsistent)."""
        mu = np.asarray(mu, dtype=np.float64).reshape(-1)
        mu = np.where(np.isfinite(mu), mu, 1.0)
        p = np.clip(0.5 * mu, 0.0, 1.0)
        H = hwe(p)                                                    # (b, 3)
        Tb = one_parent(p)
        ts = self.peel_t if targets is None else np.asarray(targets, dtype=np.int64).ravel()
        b = mu.size
        if pc is None:
            hh = H[:, :, None] * H[:, None, :]                        # (b, 3, 3)
            out = np.broadcast_to(hh, (ts.size, b, 3, 3)).copy()
        else:
            node_p = np.clip(np.asarray(pc[0], dtype=np.float64), 0.0, 1.0)
            side_p = np.clip(np.asarray(pc[1], dtype=np.float64), 0.0, 1.0)
            if side_p.shape != (ts.size, b, 2):
                raise ValueError('pc side_p must have shape (%d, %d, 2)' % (ts.size, b))
            hs = hwe(side_p)                                          # (t, b, 2, 3)
            out = hs[:, :, 0, :, None] * hs[:, :, 1, None, :]          # (t, b, 3, 3)
        at = np.full(self.n_targets, -1, dtype=np.int64)
        at[ts] = np.arange(ts.size)
        ev = self.evidence(g)
        n_bad = 0
        for prog, tg, evp, fnp in self.groups:
            sel = np.flatnonzero(at[tg] >= 0)
            if not sel.size:
                continue
            fid = None
            if pc is not None:
                fid = [i for i, f in enumerate(prog.factors) if f[0] in ('H', 'T1')]
            per = max(1, _CHUNK // max(1, b * 3 ** prog.width))
            for s in range(0, sel.size, per):
                q = sel[s:s + per]
                own = None
                if fid is not None:
                    own = {i: node_p[fnp[q, j]] for j, i in enumerate(fid)}
                J = _run(prog, ev[evp[q]], Tb, H, own)                # (B, b, 3, 3)
                z = J.sum(axis=(2, 3))
                bad = ~(z > 0)
                n_bad += int(bad.sum())
                with np.errstate(invalid='ignore', divide='ignore'):
                    J = J / np.where(bad, 1.0, z)[:, :, None, None]
                dest = at[tg[q]]
                hb = hh[None] if pc is None else out[dest]
                J = np.where(bad[:, :, None, None], hb, J)
                out[dest] = J
        return out, n_bad


def peel_plan(fam, couples, *, degree=3, max_relatives=MAX_RELATIVES, max_width=MAX_WIDTH,
              ancestors='degree'):
    r"""The exact relatives' priors of `couples` (indices into `fam.couples()`): a `PeelPlan`.

    degree         evidence: genotyped relatives within this degree of a latent parent; the
                   subpedigree: nodes within this degree of a latent parent (default 3, as the
                   Gaussian prior); None: the whole pedigree component
    max_relatives  cap on the evidence set, as the Gaussian prior's (default 200)
    max_width      the widest elimination table, in variables (default 7); wider couples are
                   STATUS_FALLBACK (the caller gives them the Gaussian prior)
    ancestors      the subpedigree's ancestry: 'degree' (default; nodes within `degree` of a
                   latent parent), 'all' (the whole ancestry), or 'auto' ('degree', extended
                   to the whole ancestry where its implied kinships differ from `fam.kinship`)

    Needs a pedigree: a FamilyGraph from `from_pedigree`, `from_parents`, `from_table` or
    `from_pairs` (whose latent nodes are pedigree nodes).  Moment tables (`from_structure`) and
    ensembles carry no single pedigree: use the Gaussian prior there."""
    if isinstance(fam, FamilyEnsemble) or getattr(fam, 'moments', None) is not None:
        raise NotImplementedError("prior='mendelian' needs a pedigree (from_pedigree, "
                                  "from_parents, "
                                  "from_table or from_pairs); moment tables and ensembles use "
                                  "prior='linear'")
    if degree is not None and int(degree) < 1:
        raise ValueError('degree must be a positive integer or None')
    if ancestors not in ('auto', 'degree', 'all'):
        raise ValueError("ancestors must be 'auto', 'degree' or 'all'")
    if int(max_width) < 2:
        raise ValueError('max_width must be at least 2')
    couples = np.asarray(couples, dtype=np.int64).reshape(-1)
    tg = _couple_targets(fam, couples)
    t = couples.size
    status = np.full(t, STATUS_NONE, dtype=np.int8)
    width = np.zeros(t, dtype=np.int64)
    n_nodes = np.zeros(t, dtype=np.int64)
    n_ev = np.zeros(t, dtype=np.int64)
    msg = tg.side == SIDE_MESSAGE
    status[~msg.any(axis=1)] = STATUS_GIVEN
    # each latent parent's relatives within `degree` (latent ones too: the nodes the upward
    # walk may enter) with their kinship; degree None: her pedigree component
    lat = np.unique(tg.slots[msg])
    gen = fam.genotyped
    near = {}
    if lat.size and degree is not None:
        rel = fam.relatives(lat, int(degree), min_degree=1, genotyped_only=False)
        for k, v in enumerate(lat.tolist()):
            nd, phi = rel.of(k)[0], rel.kinship[rel.indptr[k]:rel.indptr[k + 1]]
            near[v] = (nd, phi)
    elif lat.size:
        comp = fam.components()
        for v in lat.tolist():
            nd = comp.nodes_of(int(comp.label[v]))
            near[v] = (nd[nd != v], None)
    n_capped, n_extended = 0, 0
    palette, programs, members = {}, {}, {}
    for i in range(t):
        if status[i] == STATUS_GIVEN:
            continue
        q = tg.slots[i]
        ls = [int(v) for v, s in zip(q, msg[i]) if s]
        allp = np.unique(np.concatenate([near[v][0] for v in ls]))
        # the evidence: the Gaussian prior's conditioning set without the genotyped parent
        # (`_messages._sets`; on a pedigree its kinship test for descendants adds nothing to
        # the exclusion of the genotyped children's descendants)
        ev = allp[gen[allp]]
        ev = np.setdiff1d(np.setdiff1d(ev, tg.excl[i], assume_unique=True), q)
        if max_relatives is not None and ev.size > int(max_relatives):
            n_capped += 1
            sc = np.zeros(ev.size)
            for v in ls:
                sc += fam.kinship(np.full(ev.size, v), ev)
            ev = np.sort(ev[np.lexsort((ev, -sc))[:int(max_relatives)]])
        if not ev.size:
            continue
        allowed = None if (degree is None or ancestors == 'all') else set(allp.tolist())
        sub = _subpedigree(fam, q, ev, allowed)
        if allowed is not None and ancestors == 'auto' and (
                sub is None or not _complete(fam, sub, q, ev)):
            # relatedness through ancestors beyond `degree` (loops, background kinship): the
            # whole ancestry, as the Gaussian prior's kinship sees it
            sub = _subpedigree(fam, q, ev, None)
            n_extended += 1
        if sub is None:
            continue
        nodes, mo, fa, obs, qloc = sub
        order = _canonical(mo, fa, obs, qloc, palette)
        inv = np.empty_like(order)
        inv[order] = np.arange(order.size)
        mo_c = np.where(mo[order] >= 0, inv[np.maximum(mo[order], 0)], -1)
        fa_c = np.where(fa[order] >= 0, inv[np.maximum(fa[order], 0)], -1)
        obs_c = obs[order]
        q_c = inv[qloc]
        key = (order.size, tuple(mo_c.tolist()), tuple(fa_c.tolist()),
               tuple(np.flatnonzero(obs_c).tolist()), int(q_c[0]), int(q_c[1]))
        prog = programs.get(key)
        if prog is None:
            prog = _compile(order.size, mo_c, fa_c, obs_c, q_c)
            programs[key] = prog
        n_nodes[i] = order.size
        n_ev[i] = int(obs_c.sum())
        width[i] = prog.width
        if prog.width > int(max_width):
            status[i] = STATUS_FALLBACK
            continue
        status[i] = STATUS_PEEL
        # the graph nodes of the program's founder and one-parent factors (the PC mean's
        # frequencies): a founder's own node; a one-parent node's other parent in the graph
        cn = nodes[order]
        fn = []
        for kind, var, _ in prog.factors:
            if kind == 'H':
                fn.append(int(cn[var[0]]))
            elif kind == 'T1':
                child, par = int(cn[var[1]]), int(cn[var[0]])
                m_, f_ = int(fam.mother[child]), int(fam.father[child])
                other = f_ if m_ == par else m_
                fn.append(other if other >= 0 else child)
        members.setdefault(key, []).append((i, cn[obs_c], fn))
    # evidence nodes and their rows
    allev = [e for lst in members.values() for _, e, _ in lst]
    ev_nodes = (np.unique(np.concatenate(allev)).astype(np.int64) if allev
                else np.zeros(0, np.int64))
    cnt = fam.member_indptr[ev_nodes + 1] - fam.member_indptr[ev_nodes]
    starts = np.repeat(fam.member_indptr[ev_nodes], cnt)
    off = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    mrows = fam.member_rows[starts + off].astype(np.int64)
    rows = np.unique(mrows)
    ev_indptr = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    ev_pos = np.searchsorted(rows, mrows)
    allf = [x[2] for lst in members.values() for x in lst]
    freq_nodes = (np.unique(np.concatenate([np.asarray(f, dtype=np.int64) for f in allf]))
                  if allf else np.zeros(0, np.int64))
    groups = []
    for key in sorted(members, key=lambda k: members[k][0][0]):
        lst = members[key]
        tgt = np.array([x[0] for x in lst], dtype=np.int64)
        evp = np.stack([np.searchsorted(ev_nodes, x[1]) for x in lst]).astype(np.int64)
        fnp = np.searchsorted(freq_nodes, np.array([x[2] for x in lst], dtype=np.int64)
                              .reshape(len(lst), -1)).astype(np.int64)
        groups.append((programs[key], tgt, evp, fnp))
    pe = status == STATUS_PEEL
    wh = np.bincount(width[pe | (status == STATUS_FALLBACK)], minlength=1)
    diag = {'degree': None if degree is None else int(degree), 'max_width': int(max_width),
            'ancestors': ancestors,
            'n_targets': int(t), 'n_exact': int(pe.sum()),
            'n_no_relatives': int(np.sum(status == STATUS_NONE)),
            'n_fallback': int(np.sum(status == STATUS_FALLBACK)),
            'n_both_given': int(np.sum(status == STATUS_GIVEN)),
            'n_shapes': len(groups), 'n_sets_capped': int(n_capped),
            'n_extended': int(n_extended),
            'width': {int(w): int(c) for w, c in enumerate(wh) if c},
            'nodes_mean': float(n_nodes[pe].mean()) if pe.any() else 0.0,
            'evidence_mean': float(n_ev[pe].mean()) if pe.any() else 0.0}
    return PeelPlan(couples=couples, status=status, rows=rows, groups=groups, ev_nodes=ev_nodes,
                    ev_indptr=ev_indptr, ev_pos=ev_pos, width=width, n_nodes=n_nodes,
                    n_evidence=n_ev, diagnostics=diag, freq_nodes=freq_nodes)
