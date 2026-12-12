r"""The `lin` family: linear imputation of the parental sum from relatives (design 5.3).

Keys (each takes `weights=blup|equal`, BLUP by default: `lin_eq2:weights=equal`; and
`mean=pop|pc`, the population mean by default: `lin_eq4:mean=pc` applies the same BLUP weights to
genotypes centered at the PC mean of task FI-4, as `glaive:mean=pc`, label `lin_eq4[blup,pc]`;
BLUP weights only):

    lin_FS            the proband's genotyped full sibs
    lin_eq2 .. lin_eq4    genotyped relatives of degree exactly $K$
    lin_leq1 .. lin_leq4  genotyped full sibs and relatives of degree $2..K$

The label (`method`, `source`) carries the weights mode, `lin_eq2[blup]` or `lin_eq2[equal]`, so
a number labeled `lin_FS` is never mistaken for h2est's.  All plans are on the mean-parent
scale $T=(G_m+G_f)/2$ (the engine stores $S=2T$).

Strict sets (D-0154)
--------------------
Both weight modes condition on the same set, one target **per proband**: the proband and its
genotyped relatives of the key's class (`_class_rule`), nothing else.  A genotyped parent is
never a member (observed data, another rung), and neither is the proband's offspring: without
inbreeding a child carries nothing about the proband's parents beyond what the proband passed
on, so full sibs are the only informative degree-1 relatives (`lin_FS`; there is no `lin_eq1`).
Siblings may have different sets, hence different imputed parents.  A proband is covered when
its set holds a relative besides itself, and, with BLUP weights, both its parents are defined in
the graph (a latent parent counts).  An MZ group is one node and one column of $K_{AA}$.

Equal weights (h2est's lin)
---------------------------
$$\hat T=\sum_{\ell\in A}g_\ell\,o_\ell\Big/\sum_{\ell\in A}o_\ell ,$$
the mean over the members called at the SNP ($o_\ell=1$ if called), and $\mu_T=2p$ when no member
is called (mode `'renormalized'`, the only mode that renormalizes per SNP).  The accuracies are
those of the complete-data estimator $\hat T=w^\top g_A$ with $w=1/|A|$ on the kinship model of
the graph:

$$\tau^2=V_T-2w^\top s+w^\top K_{AA}w,$$

the mean squared error, so $\theta=1-\tau^2/V_T$ is not the squared correlation (the estimate
is not a Berkson one; Table A1 lists the slope), and it can be near zero or below.  They are NaN
for a proband with an unknown parent.

BLUP weights (default)
----------------------
With $K_{AA}=2\Phi_{AA}$ from the pedigree kinship and $s_\ell=\phi_{m\ell}+\phi_{f\ell}$ from
the proband's parents (a latent parent included),

$$w=K_{AA}^{-1}s,\qquad \hat T=\mu_T+w^\top(g_A-\mu_A),\qquad \tau^2=V_T-s^\top w,$$

$\theta=1-\tau^2/V_T$, $\theta^\perp=1-\tau^2/\tau^2_{\rm self}$ (`parent_moments`).  The
parents' `status` is 1 (imputed) in both modes.

Closed forms (Table A1; outbred, $\sigma^2$ units, proband plus the relatives):

| set | weights | $\theta$ | $\theta^\perp$ |
|---|---|---|---|
| $N$ full sibs in total | $\frac1{N+1}$ each | $\frac N{N+1}$ | $\frac{N-1}{N+1}$ |
| $n$ unrelated non-descendants of degree $d$, $c=2^{-d}$ | $w_i=\frac{1/2-nc^2}{1-nc^2}$, $w_\ell=\frac{c}{2(1-nc^2)}$ | $\frac{1/2}{1-nc^2}$ | $\frac{nc^2}{1-nc^2}$ |

and for the proband $i$ with non-descendant, non-parent relatives (a one-target solve),
$w=e_i-\tfrac12K^{-1}e_i$, $\tau^2=\tfrac12-\tfrac14(K^{-1})_{ii}$, $\theta^\perp=(K^{-1})_{ii}-1$.

Repairs by cause
----------------
$K_{AA}$ comes from the pedigree and is positive semidefinite, so a repair never happens with a
pedigree; `blup_solve` (also usable with a kinship built from pair-table degrees, FI-6) checks
and records, per target, by cause (`diagnostics['repairs']`, counts per cause, and
`repair_targets`, the first target ids):

  * `nonfinite`: a kinship entry is not finite; the target gets zero weights (frequency only);
  * `indefinite`: a negative eigenvalue (inconsistent pairwise degrees); the eigenvalues are
    clipped at zero and the solve uses the pseudo-inverse of the clipped matrix;
  * `singular`: a zero eigenvalue (redundant members); pseudo-inverse, exact when $s$ lies in
    the range of $K_{AA}$;
  * `tau2_clipped`: $s^\top w>V_T$ after the repair; $\tau^2$ is set to 0.

With pedImpute input the counts should be zero; a nonzero count is a bug report.  In realized
mode (`kinship='realized'`, `_structure.realized_set_solve`) the counts also include
`mendel_bound` and `ill_conditioned`, the repairs of noisy realized moments (`_structure`).
"""
import re

import numpy as np

from .._plan import LinearPlan, accuracy, assemble, node_entries, parent_moments
from .._registry import Coverage, Method, register
from .._structure import realized_set_solve, soft_equal_plan, soft_relatives

__all__ = ['Lin', 'blup_solve', 'REPAIR_CAUSES']

_KEYS = (['lin_FS'] + ['lin_eq%d' % k for k in range(2, 5)]
         + ['lin_leq%d' % k for k in range(1, 5)])
REPAIR_CAUSES = ('nonfinite', 'indefinite', 'singular', 'tau2_clipped')
_RTOL = 1e-9                 # eigenvalues within RTOL * the largest are zero
_PAIR_BUDGET = 1 << 21       # kinship entries per batch of targets
_PRUNE = 1e-13               # weights below this are dropped from W
_REPAIR_IDS = 20             # repair_targets lists at most this many ids per cause


# ---- the solve ---------------------------------------------------------------------------------

def blup_solve(K, s, v_t, rtol=_RTOL):
    r"""BLUP weights of a batch of targets (see the module docstring).

    K     (B, n, n) relationship matrices ($K_{AA}$, sigma^2 units) of the conditioning sets
    s     (B, n) covariances of each member with the target $T$
    v_t   (B,) $\mathrm{Var}(T)$

    Returns (w, tau2, causes): w (B, n) weights $K^{-1}s$ (pseudo-inverse after repair),
    tau2 (B,) $V_T-s^\top w$, causes a dict cause -> (B,) bool (REPAIR_CAUSES)."""
    K = np.asarray(K, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    v_t = np.asarray(v_t, dtype=np.float64)
    B, n = s.shape
    causes = {c: np.zeros(B, dtype=bool) for c in REPAIR_CAUSES}
    if B == 0 or n == 0:
        return np.zeros((B, n)), v_t.copy(), causes
    bad = ~(np.isfinite(K).all(axis=(1, 2)) & np.isfinite(s).all(axis=1))
    causes['nonfinite'] = bad
    K = np.where(bad[:, None, None], np.eye(n)[None], 0.5 * (K + K.swapaxes(1, 2)))
    s = np.where(bad[:, None], 0.0, s)
    lam, V = np.linalg.eigh(K)
    tol = rtol * np.maximum(lam[:, -1], 1.0)
    lam_min = lam[:, 0]
    causes['indefinite'] = lam_min < -tol
    causes['singular'] = (lam_min >= -tol) & (lam_min <= tol)
    keep = lam > tol[:, None]
    inv = np.where(keep, 1.0 / np.where(keep, lam, 1.0), 0.0)
    proj = np.einsum('bij,bi->bj', V, s)                     # V' s
    w = np.einsum('bij,bj->bi', V, inv * proj)
    tau2 = v_t - np.einsum('bi,bi->b', s, w)
    over = tau2 < 0
    causes['tau2_clipped'] = over & ~bad & (tau2 < -1e-9 * np.maximum(v_t, 1e-300))
    tau2 = np.where(over, 0.0, tau2)
    return w, tau2, causes


# ---- conditioning sets -----------------------------------------------------------------------

def _csr_from_coo(n_targets, target, node, n_nodes):
    """(indptr, nodes) of the sorted distinct (target, node) entries."""
    key = np.unique(np.asarray(target, dtype=np.int64) * int(n_nodes)
                    + np.asarray(node, dtype=np.int64))
    tgt, nod = key // n_nodes, key % n_nodes
    indptr = np.concatenate([[0], np.cumsum(np.bincount(tgt, minlength=n_targets))])
    return indptr.astype(np.int64), nod.astype(np.int64)


def _ranges(indptr, idx):
    """Positions (concatenated) of the CSR slices idx, and the owner (index into idx) of each."""
    idx = np.asarray(idx, dtype=np.int64)
    cnt = indptr[idx + 1] - indptr[idx]
    owner = np.repeat(np.arange(idx.size, dtype=np.int64), cnt)
    first = np.repeat(np.cumsum(cnt) - cnt, cnt)
    pos = np.repeat(indptr[idx], cnt) + (np.arange(int(cnt.sum()), dtype=np.int64) - first)
    return pos, owner


def _relatives_entries(fam, query, lo, hi):
    """(owner index into `query`, relative node) of the genotyped relatives of degree lo..hi."""
    rel = fam.relatives(query, hi, min_degree=lo, genotyped_only=True)
    owner = np.repeat(np.arange(query.size, dtype=np.int64), np.diff(rel.indptr))
    return owner, rel.nodes


class _Class:
    """The relative class of a key (`_class_rule`): kind 'FS' (full sibs), 'deg' (degree
    exactly lo = hi >= 2) or 'leq' (full sibs and degrees lo = 2 .. hi)."""

    def __init__(self, kind, lo, hi):
        self.kind, self.lo, self.hi = kind, lo, hi


def _parse_key(key):
    m = re.fullmatch(r'lin_(FS|eq([2-4])|leq([1-4]))', key or '')
    if not m:
        raise ValueError('not a lin key: %r (lin_FS, lin_eq2..4, lin_leq1..4)' % (key,))
    if m.group(1) == 'FS':
        return _Class('FS', 0, 0), frozenset({'FS'})
    if m.group(2):
        k = int(m.group(2))
        return _Class('deg', k, k), frozenset({'deg_eq%d' % k})
    k = int(m.group(3))
    return _Class('leq', 2, k), frozenset({'deg_leq%d' % k})


def _soft(fam, cls, weights):
    """True when lin reads the pair table's soft membership (FamilyGraph.from_structure with
    a pair table): degree classes in both modes, full sibs with equal weights."""
    return (getattr(fam, 'pair_dist', None) is not None
            and (cls.kind != 'FS' or weights == 'equal'))


def _soft_counts(fam, probands, cls):
    """(p,) number of soft members of the class besides the proband and its genotyped
    parents (the parent mass excluded)."""
    pp = fam.parents_of(probands)
    indptr, rel, _ = soft_relatives(fam, probands, cls.kind, cls.lo, cls.hi, True)
    owner = np.repeat(np.arange(probands.size), np.diff(indptr))
    ok = (rel != probands[owner]) & (rel != pp.mother_row[owner]) & (rel != pp.father_row[owner])
    return np.bincount(owner[ok], minlength=probands.size)


def _class_rule(cls):
    """The one definition of a key's strict class (D-0154), shared by both weight modes,
    `covers`, the plans and the information split: (full_sibs, lo, hi), whether the proband's
    genotyped full sibs join it, and the degree range lo..hi of the further genotyped relatives
    (empty when lo > hi).  A genotyped parent is never a member (observed data, another rung),
    and neither is the proband's offspring: without inbreeding a child carries nothing about
    the proband's parents beyond what the proband passed on, so full sibs are the only
    informative degree-1 relatives (lin_FS; there is no lin_eq1)."""
    if cls.kind == 'FS':
        return True, 1, 0
    if cls.kind == 'deg':
        return False, cls.lo, cls.hi
    return True, 2, cls.hi                                         # 'leq': sibs + 2..K


def _strict_sets(fam, probands, cls, soft=False):
    """The strict conditioning sets, one per proband (D-0154): the proband and its genotyped
    relatives of the class (`_class_rule`).  soft: the degree part from the pair table's soft
    membership (every relative with a positive probability of the class; for 'leq' the
    pair table's full sibs too).  Returns (pp, indptr, nodes), sorted distinct nodes per
    proband; a proband that is not in the graph has an empty set."""
    pp = fam.parents_of(probands)
    p = probands.size
    inn = np.flatnonzero(pp.node >= 0)
    tgt, nod = [inn], [pp.node[inn]]                                       # the proband itself
    fs, lo, hi = _class_rule(cls)
    if soft and inn.size and cls.kind != 'FS':
        ip, rrow, _ = soft_relatives(fam, probands[inn], cls.kind, cls.lo, cls.hi, True)
        own = inn[np.repeat(np.arange(inn.size), np.diff(ip))]
        rel = fam.row_node[rrow]
        ok = rel >= 0
        tgt.append(own[ok])
        nod.append(rel[ok])
    else:
        if fs:
            cp = fam.couples()
            withc = inn[pp.couple[inn] >= 0]
            pos, owner = _ranges(cp.indptr, pp.couple[withc])
            kids = cp.children[pos]
            gen = fam.genotyped[kids]
            tgt.append(withc[owner[gen]])
            nod.append(kids[gen])
        if inn.size and lo <= hi:
            owner, rel = _relatives_entries(fam, pp.node[inn], lo, hi)
            tgt.append(inn[owner])
            nod.append(rel)
    t, n = np.concatenate(tgt), np.concatenate(nod)
    keep = (n != pp.mother[t]) & (n != pp.father[t])                # never a parent
    indptr, nodes = _csr_from_coo(p, t[keep], n[keep], fam.n_nodes)
    return pp, indptr, nodes


def _cached_sets(fam, probands, key, cls, soft=False):
    """`_strict_sets` computed once per (graph, probands, key, soft): `covers` and `plan`
    share it."""
    probands = np.ascontiguousarray(np.asarray(probands, dtype=np.int64).reshape(-1))
    store = fam.__dict__.setdefault('_lin_set_cache', {})
    k = (key, bool(soft), probands.size, probands.tobytes())
    if k not in store:
        if len(store) >= 4:
            store.pop(next(iter(store)))
        store[k] = _strict_sets(fam, probands, cls, soft)
    return store[k]


# ---- the batched statistics of the sets --------------------------------------------------------

def _solve_sets(fam, mother, father, indptr, nodes, weights):
    """Weights and accuracies of the sets (one per target, nodes of `fam`) for the target
    mean parent of couples (mother, father).

    weights 'blup': $K^{-1}s$; 'equal': $1/|A|$.  A target with an undefined parent (-1) gets
    NaN accuracies (equal) and is not solved.  Returns (w (entries,), tau2 (T,), v_t, tau2_self,
    repairs): repairs maps cause -> target indices."""
    T = indptr.size - 1
    sizes = np.diff(indptr)
    tab = getattr(fam, 'table_couple', None)
    if tab is not None:
        # FamilyGraph.from_structure: the couple's moments from the tables (_structure)
        cid = tab(mother, father)
        ok = cid >= 0
        v_t, tau2_self = np.full(T, np.nan), np.full(T, np.nan)
        if ok.any():
            v_t[ok], tau2_self[ok] = fam.couple_var(cid[ok])
    else:
        v_t, tau2_self, _ = parent_moments(fam, mother, father)
        ok = (mother >= 0) & (father >= 0)
    tgt = np.repeat(np.arange(T), sizes)
    s = np.zeros(nodes.size)
    e = ok[tgt]
    if e.any() and tab is not None:
        s[e] = fam.cross_pairs(cid[tgt[e]], fam.row[nodes[e]])
    elif e.any():
        s[e] = (fam.kinship(mother[tgt[e]], nodes[e]) + fam.kinship(father[tgt[e]], nodes[e]))
    w = np.zeros(nodes.size)
    if weights == 'equal':
        w = 1.0 / np.maximum(sizes[tgt], 1)
    tau2 = np.full(T, np.nan)
    repairs = {c: [] for c in REPAIR_CAUSES}
    for n in np.unique(sizes[ok]):
        if n == 0:
            continue
        idx = np.flatnonzero(ok & (sizes == n))
        step = max(1, _PAIR_BUDGET // int(n * n))
        for a in range(0, idx.size, step):
            ii = idx[a:a + step]
            pos = indptr[ii][:, None] + np.arange(n)[None, :]
            N = nodes[pos]
            K = 2.0 * fam.kinship(N[:, :, None], N[:, None, :])
            S = s[pos]
            if weights == 'equal':
                tau2[ii] = (v_t[ii] - 2.0 * S.sum(1) / n + K.sum(axis=(1, 2)) / (n * n))
            else:
                W, t2, causes = blup_solve(K, S, v_t[ii])
                w[pos] = W
                tau2[ii] = t2
                for c in REPAIR_CAUSES:
                    repairs[c].append(ii[causes[c]])
    repairs = {c: (np.concatenate(v) if v else np.zeros(0, dtype=np.int64))
               for c, v in repairs.items()}
    return w, tau2, v_t, tau2_self, repairs


def _effective_n(indptr, w):
    """(sum |w|)^2 / sum w^2 per target."""
    tgt = np.repeat(np.arange(indptr.size - 1), np.diff(indptr))
    a = np.bincount(tgt, weights=np.abs(w), minlength=indptr.size - 1)
    b = np.bincount(tgt, weights=w * w, minlength=indptr.size - 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(b > 0, a * a / b, 0.0)


# ---- the method --------------------------------------------------------------------------------

@register(_KEYS)
class Lin(Method):
    kind = 'linear'
    requires = frozenset()
    targets = frozenset({'par_sum'})
    params = {'weights': (str, 'blup'), 'mean': (str, 'pop')}

    def __init__(self, key=None, **params):
        super().__init__(key, **params)
        if self.options['weights'] not in ('blup', 'equal'):
            raise ValueError("weights must be 'blup' or 'equal', got %r" % (self.options['weights'],))
        self.options['mean'] = str(self.options['mean']).strip().lower()
        if self.options['mean'] not in ('pop', 'pc'):
            raise ValueError("mean must be 'pop' or 'pc', got %r" % (self.options['mean'],))
        if self.options['mean'] == 'pc' and self.options['weights'] != 'blup':
            raise ValueError('mean=pc needs weights=blup (equal weights are not centered)')
        self._cls, self.requires = _parse_key(self.key)
        if self.options['mean'] == 'pc':
            # the engine builds the PC mean when a method asks for the 'pcs' token; the BLUP
            # weights stay those of the pooled kinship model, applied to g - mu_l (_pcfreq)
            self.requires = frozenset(self.requires | {'pcs'})

    @property
    def weights(self):
        return self.options['weights']

    @property
    def label(self):
        return ('%s[%s]' % (self.key, self.weights) if self.options['mean'] == 'pop'
                else '%s[%s,pc]' % (self.key, self.weights))

    def _soft_blup(self, fam):
        """BLUP with a pair table and a degree class: the sets take the soft membership."""
        return self.weights == 'blup' and _soft(fam, self._cls, 'blup')

    def covers(self, fam, probands):
        """At least one genotyped relative of the strict class besides the proband (its
        genotyped parents are never members, so a lone genotyped parent does not cover); with
        BLUP weights also both parents defined in the graph (a latent parent counts)."""
        probands = np.asarray(probands, dtype=np.int64).reshape(-1)
        if self.weights == 'equal' and _soft(fam, self._cls, 'equal'):
            return _soft_counts(fam, probands, self._cls) > 0
        pp, indptr, _ = _cached_sets(fam, probands, self.key, self._cls, self._soft_blup(fam))
        out = np.diff(indptr) > 1
        if self.weights == 'blup':
            out &= pp.couple >= 0
        return out

    def plan(self, ctx):
        fam, probands = ctx.fam, ctx.probands
        if self.weights == 'equal':
            if _soft(fam, self._cls, 'equal'):
                return soft_equal_plan(fam, probands, self._cls.kind, self._cls.lo,
                                       self._cls.hi, self.label)
            return self._plan_equal(fam, probands)
        return self._plan_blup(fam, probands, (ctx.options or {}).get('kinship', 'expected'))

    # -- equal weights: one target per proband ------------------------------------------------

    def _plan_equal(self, fam, probands):
        p = probands.size
        pp, indptr, nodes = _cached_sets(fam, probands, self.key, self._cls)
        sizes = np.diff(indptr)
        if p and sizes.min() < 2:
            raise ValueError("%s needs a genotyped relative of the class (besides a parent) for "
                             "every proband; give the probands covers() selects, or use a "
                             "cascade" % self.label)
        w, tau2, v_t, tau2_self, _ = _solve_sets(fam, pp.mother, pp.father, indptr, nodes,
                                                 'equal')
        tgt = np.repeat(np.arange(p, dtype=np.int64), sizes)
        i_n, rows, wts = node_entries(fam, nodes, w)
        rows_u, W = assemble(p, tgt[i_n], rows, wts)
        theta, theta_perp = accuracy(tau2, v_t, tau2_self)
        status = np.where(pp.status >= 0, 1, -1).astype(np.int8)      # a genotyped parent is
        return LinearPlan(                                            # excluded: imputed
            key=self.label, rows=rows_u, W=W, probands=probands, target=np.arange(p),
            theta=theta, theta_perp=theta_perp, tau2=tau2, var_target=v_t, status=status,
            n_relatives=sizes.astype(np.float64), eff_n_relatives=_effective_n(indptr, w),
            target_ids=np.array(['p%d' % r for r in probands]), mode='renormalized',
            weights='equal', diagnostics={'weights': 'equal'})

    # -- BLUP weights: one target per proband (D-0154) ----------------------------------------

    def _plan_blup(self, fam, probands, kinship='expected'):
        p = probands.size
        soft = self._soft_blup(fam)
        pp, indptr, nodes = _cached_sets(fam, probands, self.key, self._cls, soft)
        sizes = np.diff(indptr)
        if p and (np.any(pp.couple < 0) or sizes.min() < 2):
            raise ValueError("%s needs every proband in the graph with both parents defined "
                             "(a latent parent counts) and a genotyped relative of the class "
                             "(besides a parent); give the probands covers() selects, or use a "
                             "cascade" % self.label)
        extra = {}
        if kinship == 'realized':
            w, tau2, v_t, tau2_self, repairs, extra = realized_set_solve(
                fam, pp.mother, pp.father, indptr, nodes)
        elif kinship == 'expected':
            w, tau2, v_t, tau2_self, repairs = _solve_sets(fam, pp.mother, pp.father,
                                                           indptr, nodes, 'blup')
        else:
            raise ValueError("kinship must be 'expected' or 'realized', got %r" % (kinship,))
        tgt = np.repeat(np.arange(p, dtype=np.int64), sizes)
        i_n, rows, wts = node_entries(fam, nodes, w)
        big = np.abs(wts) > _PRUNE
        rows_u, W = assemble(p, tgt[i_n][big], rows[big], wts[big])
        theta, theta_perp = accuracy(tau2, v_t, tau2_self)
        tids = np.array(['p%d' % r for r in probands])
        diag = {'weights': 'blup', 'kinship': kinship,
                'repairs': {c: int(v.size) for c, v in repairs.items()},
                'repair_targets': {c: tids[v[:_REPAIR_IDS]].tolist()
                                   for c, v in repairs.items() if v.size}}
        diag.update(extra)
        if soft:
            diag['membership'] = 'soft'
        split = None
        if kinship == 'expected':
            split = self._info_split(fam, probands, pp, theta_perp, soft)
        status = np.where(pp.status >= 0, 1, -1).astype(np.int8)      # a genotyped parent is
        return LinearPlan(                                            # never a member: imputed
            key=self.label, rows=rows_u, W=W, probands=probands, target=np.arange(p),
            theta=theta, theta_perp=theta_perp, tau2=tau2, var_target=v_t, status=status,
            n_relatives=sizes.astype(np.float64), eff_n_relatives=_effective_n(indptr, w),
            target_ids=tids, mode='centered', weights='blup', diagnostics=diag,
            info_split=split)

    def _info_split(self, fam, probands, pp, total, soft=False):
        """(p, 4) theta_perp split [nuclear, deg2, deg3, deg4+] (`_profile`) from cumulative
        theta_perp over the members of degree <= 1, <= 2, <= 3.  lin_FS is all nuclear (the
        full sibs), lin_eqK all in its own degree's column; lin_leqK takes nested solves of
        lin_FS, lin_leq2, lin_leq3."""
        from .._profile import split_from_cumulative
        cls = self._cls
        total = np.asarray(total, dtype=np.float64)
        if cls.kind == 'FS':
            return split_from_cumulative(np.column_stack([total] * 3), total)
        cum = []
        for d in (1, 2, 3):
            if d >= cls.hi:
                cum.append(total)
            elif cls.kind == 'deg':
                cum.append(np.zeros_like(total))     # no member of degree <= d: proband alone
            else:
                sub = _Class('FS', 0, 0) if d == 1 else _Class('leq', 2, d)
                _, ip, nd = _strict_sets(fam, probands, sub, soft and d > 1)
                _, t2, v_t, t2s, _ = _solve_sets(fam, pp.mother, pp.father, ip, nd, 'blup')
                cum.append(accuracy(t2, v_t, t2s)[1])
        return split_from_cumulative(np.column_stack(cum), total)
