"""LinearPlan: what every linear method returns (design sections 3.4 and 9).

Every method except snipar is linear in the genotypes.  A linear method reduces, once per
run, to a sparse weight matrix W and a mean model, and the engine applies it to blocks of
SNPs:

    T_hat = mu_T + W (g - mu)            (mean parent T, on 0..2; missing calls: g - mu = 0)
    stored value = plan.scale * T_hat    (scale = 2: the parental sum S = 2 T on 0..4)

with mu = 2 p from the run's mean model (uniform: the same for every individual, so mu_T is
the same too).  Targets are rows of W.  A target is a couple (full sibs share it) for a
couple-level method, or one proband (equal-weight lin_*, uaf); `target` maps each proband the
plan serves to its target.

Modes.
  'centered'      the formula above; a missing call is filled with mu (2 p).
  'renormalized'  exact per-SNP missingness (equal-weight lin_*, design 5.3): with non-negative
                  weights, T_hat = sum_l W_tl g_l o_l / sum_l W_tl o_l over the called
                  members (o_l = 1 if called), and mu_T when no member is called.  The only
                  mode that renormalizes per SNP.

Accuracy fields, in sigma^2 = 2 p (1 - p) units (design section 2), per target:
tau2 (posterior variance of T), theta = 1 - tau2 / Var(T), theta_perp = 1 - tau2 / tau2_self
where tau2_self is the variance given the proband's own genotype alone (1/4 for an outbred
couple).  `parent_moments` gives Var(T) and tau2_self from a FamilyGraph.

How a method builds a plan: see falconer/fam_impute/methods/observed.py and freq.py.
`LinearPlan` validates its arrays on construction.
"""
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

__all__ = ['LinearPlan', 'BlockPlan', 'parent_moments', 'accuracy', 'stack_plans', 'MODES',
           'node_entries', 'assemble']

MODES = ('centered', 'renormalized')
NOT_IMPUTED = -1        # status of a parent nothing is imputed for


def _vec(x, name, n, dtype):
    a = np.ascontiguousarray(np.asarray(x, dtype=dtype).reshape(-1))
    if a.size != n:
        raise ValueError('%s must have %d entries, got %d' % (name, n, a.size))
    return a


@dataclass
class LinearPlan:
    """A linear method's plan for a run (see the module docstring).

    key         label of the method with its weights mode, e.g. 'uaf_pop', 'lin_eq2[blup]';
                it is the `source` of the probands the plan serves unless `source` is given
    rows        (r,) int64 sorted distinct genotype rows the plan reads
    W           (t, r) CSR float64 weights on the mean-parent scale; column c is rows[c]
    probands    (p,) int64 sorted distinct genotype rows of the probands the plan serves
    target      (p,) int64 target (row of W) of each proband
    theta, theta_perp, tau2
                (t,) float64 accuracies per target (NaN where unknown)
    status      (p, 2) int8 [mother, father] per proband: 0 the genotyped parent enters
                exactly (observed), 1 imputed, -1 none; 0 only when the plan passes that
                parent's genotype through exactly (BLUP with a genotyped parent, observed)
    var_target  (t,) Var(T) in sigma^2 units, optional
    n_relatives, eff_n_relatives
                (t,) optional counts of the genotyped relatives used and their effective
                number
    source      (p,) str per proband, default `key`
    target_ids  (t,) str names of the targets (the v1 `targets.tsv` target_id), optional
    scale       stored value = scale * (mu_T + W (g - mu)); 2.0 for parental sums
    mode        'centered' or 'renormalized'
    weights     weights mode recorded in the manifest ('blup', 'equal', or None)
    pcov        optional block-diagonal posterior covariance over targets (CSR)
    info_split  optional (t, 4) theta_perp of each target split by source as successive
                increments [nuclear family, degree-2, degree-3, degree-4+ relatives]
                (`_profile`); None: the engine derives it where it can (glaive's
                `theta_perp_by`), else NaN
    count_filled
                the engine counts the target cells in which a member's call was missing
                (diagnostic 'filled_cells'), costing one more decode per block
    diagnostics dict of method-specific counts, merged into the result's diagnostics

    Plans compose: `stack_plans` concatenates plans of the same mode (a cascade is a
    row-wise selection of probands over several plans; a mixture over pedigrees is
    sum_k pi_k W_k on a shared target set)."""
    key: str
    rows: np.ndarray
    W: sp.spmatrix
    probands: np.ndarray
    target: np.ndarray
    theta: np.ndarray
    theta_perp: np.ndarray
    tau2: np.ndarray
    status: np.ndarray
    var_target: np.ndarray = None
    n_relatives: np.ndarray = None
    eff_n_relatives: np.ndarray = None
    source: np.ndarray = None
    target_ids: np.ndarray = None
    scale: float = 2.0
    mode: str = 'centered'
    weights: str = None
    pcov: object = None
    count_filled: bool = False
    info_split: np.ndarray = None
    diagnostics: dict = field(default_factory=dict)
    kind = 'linear'

    def __post_init__(self):
        self.rows = _vec(self.rows, 'rows', np.size(self.rows), np.int64)
        if self.rows.size and (np.any(np.diff(self.rows) <= 0) or self.rows[0] < 0):
            raise ValueError('rows must be sorted, distinct and non-negative')
        W = self.W if sp.issparse(self.W) else sp.csr_matrix(np.asarray(self.W, dtype=np.float64))
        self.W = sp.csr_matrix(W, dtype=np.float64)
        self.W.sum_duplicates()
        t = self.W.shape[0]
        if self.W.shape[1] != self.rows.size:
            raise ValueError('W must have one column per row of `rows` (%d), got %d'
                             % (self.rows.size, self.W.shape[1]))
        self.probands = _vec(self.probands, 'probands', np.size(self.probands), np.int64)
        p = self.probands.size
        if p and np.any(np.diff(self.probands) <= 0):
            raise ValueError('probands must be sorted and distinct')
        self.target = _vec(self.target, 'target', p, np.int64)
        if p and (self.target.min() < 0 or self.target.max() >= t):
            raise ValueError('target must index the rows of W')
        for name in ('theta', 'theta_perp', 'tau2'):
            setattr(self, name, _vec(getattr(self, name), name, t, np.float64))
        for name in ('var_target', 'n_relatives', 'eff_n_relatives'):
            v = getattr(self, name)
            if v is not None:
                setattr(self, name, _vec(v, name, t, np.float64))
        self.status = np.asarray(self.status, dtype=np.int8)
        if self.status.shape != (p, 2):
            raise ValueError('status must have shape (%d, 2)' % p)
        self.source = (np.full(p, self.key) if self.source is None
                       else np.asarray(self.source).astype(str).reshape(-1))
        if self.source.size != p:
            raise ValueError('source must have %d entries' % p)
        if self.target_ids is not None:
            self.target_ids = np.asarray(self.target_ids).astype(str).reshape(-1)
            if self.target_ids.size != t:
                raise ValueError('target_ids must have %d entries' % t)
        if self.mode not in MODES:
            raise ValueError('mode must be one of %s' % (MODES,))
        if self.mode == 'renormalized' and self.W.nnz and self.W.data.min() < 0:
            raise ValueError("a 'renormalized' plan needs non-negative weights")
        self.scale = float(self.scale)

    @property
    def n_targets(self):
        return int(self.W.shape[0])

    @property
    def n_probands(self):
        return int(self.probands.size)

    def weights_of(self, i):
        """(rows, weights) of target i: the genotype rows it reads and their weights."""
        s = slice(self.W.indptr[i], self.W.indptr[i + 1])
        return self.rows[self.W.indices[s]], self.W.data[s]

    def neff(self, r=0.0, log=None):
        """The a-priori cohort N_eff table of this plan (tier A of the N_eff design; see
        `fam_impute.plan_neff`), as a pandas DataFrame; headline lines to `log`."""
        from ._neff_stage import plan_table
        return plan_table(self, r=r, log=log)


@dataclass
class BlockPlan:
    """What a block method's `prepare` returns (provisional until task FI-5, which may extend
    it): the same bookkeeping as a LinearPlan without W, plus `state`, the method's own
    object passed back to `impute_block`.

    key, rows, probands, target, theta, theta_perp, tau2, status, source, target_ids
                as LinearPlan (theta and friends are usually NaN for a block method)
    n_targets   number of targets
    state       whatever `impute_block` needs
    scale       the stored scale, as LinearPlan.scale (impute_block returns the final values,
                so this only documents the quantity)
    halo        SNPs of context the method needs on each side of a block (a phased haplotype
                window): the engine decodes them too, clamped to the chromosome run, and the
                method returns values for the block's own SNPs only (see `Block`)
    split_chrom the engine ends a block at every change of chromosome (it needs `chrom`),
                so a block lies in one chromosome and `Block.run` is that chromosome's span
    min_snps    a floor on the default block size (a per-call overhead or a halo to
                amortize); an explicit `block_snps` wins
    pcov_sums   None, or a dict the method fills during the pass and the engine turns into
                the targets' posterior variances (the diagonal of `pcov`) after it:
                'v' (t,) the sum over valid SNPs of the per-cell posterior variance of the
                mean parent, in sigma^2 = 2p(1-p) units, at the cells the method imputed;
                'nan' (t,) the number of valid cells it left NaN (the prior variance 1/2
                there, or a cascade's fallback); 'n' the number of valid SNPs.  Optional:
                'off' {(t1, t2): sum} of off-diagonal sums on the same scale; other keys are
                diagnostics.  P_tt = (v_t + fill or 1/2 per NaN cell) / n"""
    key: str
    rows: np.ndarray
    n_targets: int
    probands: np.ndarray
    target: np.ndarray
    status: np.ndarray
    theta: np.ndarray = None
    theta_perp: np.ndarray = None
    tau2: np.ndarray = None
    source: np.ndarray = None
    target_ids: np.ndarray = None
    state: object = None
    weights: str = None
    diagnostics: dict = field(default_factory=dict)
    halo: int = 0
    split_chrom: bool = False
    min_snps: int = 0
    pcov_sums: dict = None
    kind = 'block'

    def __post_init__(self):
        t = int(self.n_targets)
        self.rows = _vec(self.rows, 'rows', np.size(self.rows), np.int64)
        self.probands = _vec(self.probands, 'probands', np.size(self.probands), np.int64)
        p = self.probands.size
        self.target = _vec(self.target, 'target', p, np.int64)
        if p and (self.target.min() < 0 or self.target.max() >= t):
            raise ValueError('target must index the %d targets' % t)
        for name in ('theta', 'theta_perp', 'tau2'):
            v = getattr(self, name)
            setattr(self, name, np.full(t, np.nan) if v is None else _vec(v, name, t, np.float64))
        self.status = np.asarray(self.status, dtype=np.int8)
        if self.status.shape != (p, 2):
            raise ValueError('status must have shape (%d, 2)' % p)
        self.source = (np.full(p, self.key) if self.source is None
                       else np.asarray(self.source).astype(str).reshape(-1))
        if self.target_ids is not None:
            self.target_ids = np.asarray(self.target_ids).astype(str).reshape(-1)

    def neff(self, r=0.0, log=None):
        """The a-priori cohort N_eff table of this plan (tier A of the N_eff design; see
        `fam_impute.plan_neff`), as a pandas DataFrame; headline lines to `log`."""
        from ._neff_stage import plan_table
        return plan_table(self, r=r, log=log)


# ---- moments of the mean parent --------------------------------------------------------------

def parent_moments(fam, mother, father, child_inbreeding=None):
    """Var(T) and the variance of T given a child's own genotype, for couples given as
    node arrays (`mother`, `father`: nodes of `fam`, -1 = unknown or not in the graph; an
    unknown parent is a distinct non-inbred founder), in sigma^2 units under the kinship
    model:

        Var(T)   = (phi_mm + phi_ff + 2 phi_mf) / 2
        tau2_self = Var(T) - Var(T)^2 / (1 + F_child),     F_child = phi_mf

    (the child's genotype has variance 1 + F_child and covariance Var(T) with T).  Returns
    (var_t, tau2_self, f_child): 1/2, 1/4, 0 for an outbred, unrelated couple."""
    mother = np.asarray(mother, dtype=np.int64).reshape(-1)
    father = np.asarray(father, dtype=np.int64).reshape(-1)
    n = mother.size
    phi_mm = np.full(n, 0.5)
    phi_ff = np.full(n, 0.5)
    phi_mf = np.zeros(n)
    if fam is not None and n:
        hm, hf = mother >= 0, father >= 0
        if hm.any():
            phi_mm[hm] = fam.kinship(mother[hm], mother[hm])
        if hf.any():
            phi_ff[hf] = fam.kinship(father[hf], father[hf])
        both = hm & hf
        if both.any():
            phi_mf[both] = fam.kinship(mother[both], father[both])
    var_t = 0.5 * (phi_mm + phi_ff + 2.0 * phi_mf)
    f_child = phi_mf
    tau2_self = var_t - var_t ** 2 / (1.0 + f_child)
    return var_t, tau2_self, f_child


def accuracy(tau2, var_t, tau2_self):
    """(theta, theta_perp) = (1 - tau2 / Var(T), 1 - tau2 / tau2_self) in sigma^2 units."""
    tau2, var_t, tau2_self = (np.asarray(x, dtype=np.float64) for x in (tau2, var_t, tau2_self))
    with np.errstate(divide='ignore', invalid='ignore'):
        return 1.0 - tau2 / var_t, 1.0 - tau2 / tau2_self


# ---- building W -----------------------------------------------------------------------------

def node_entries(fam, nodes, weight):
    """Weight entries of graph nodes on genotype rows: for each position i of `nodes` (a
    node index, or -1 for none, which gets no entry), its genotype rows with `weight[i]`
    split equally among them (an MZ group is one node with several rows: its genotype is
    the mean of its *called* members; the equal split is right when all are called and the
    engine corrects it per SNP otherwise, see `attach_mz`).  A latent node has no rows and no
    entry.  Returns (index into `nodes`, genotype rows, weights)."""
    nodes = np.asarray(nodes, dtype=np.int64).reshape(-1)
    weight = np.broadcast_to(np.asarray(weight, dtype=np.float64), nodes.shape)
    ok = nodes >= 0
    nn = np.where(ok, nodes, 0)
    cnt = np.where(ok, fam.member_indptr[nn + 1] - fam.member_indptr[nn], 0)
    tot = int(cnt.sum())
    idx = np.repeat(np.arange(nodes.size, dtype=np.int64), cnt)
    first = np.repeat(np.cumsum(cnt) - cnt, cnt)
    rows = fam.member_rows[np.repeat(fam.member_indptr[nn], cnt) + (np.arange(tot) - first)]
    w = np.repeat(weight / np.maximum(cnt, 1), cnt)
    return idx, rows.astype(np.int64), w


def assemble(n_targets, target, rows, weight):
    """(rows_union, W) from COO entries (target, genotype row, weight): the sorted distinct
    rows and the (n_targets, len(rows_union)) CSR matrix, duplicates summed."""
    target = np.asarray(target, dtype=np.int64)
    rows = np.asarray(rows, dtype=np.int64)
    union = np.unique(rows)
    cols = np.searchsorted(union, rows)
    W = sp.csr_matrix((np.asarray(weight, dtype=np.float64), (target, cols)),
                      shape=(int(n_targets), union.size))
    W.sum_duplicates()
    return union, W


# ---- composition ----------------------------------------------------------------------------

@dataclass
class Stacked:
    """Plans of one mode stacked into one product (what the engine applies).

    rows     (r,) union of the plans' genotype rows
    W        (t, r) CSR float32, plan k's targets in rows offset[k]:offset[k + 1]
    scale    (t,) float32 per-target stored scale
    mode     'centered' or 'renormalized'
    offset   (K + 1,) first stacked target of each plan
    plans    the plans, in stacking order
    W0, mz   set by `attach_mz` (None until then): W0 is W without the entries of MZ groups
             and `mz` an `MZGroups` (None when no target holds a whole MZ group); W itself
             stays the all-called linear form, which the non-uniform mean models apply"""
    rows: np.ndarray
    W: sp.csr_matrix
    scale: np.ndarray
    mode: str
    offset: np.ndarray
    plans: list
    W0: object = None
    mz: object = None


def stack_plans(plans):
    """Stack LinearPlans of the same mode: union of their rows, vertically stacked W (float32
    for application), per-target scale."""
    plans = list(plans)
    if not plans:
        raise ValueError('nothing to stack')
    mode = plans[0].mode
    if any(p.mode != mode for p in plans):
        raise ValueError('plans of different modes cannot be stacked')
    union = np.unique(np.concatenate([p.rows for p in plans]))
    blocks, scale, offset = [], [], [0]
    for p in plans:
        W = p.W.tocsr()
        cols = np.searchsorted(union, p.rows)
        blocks.append(sp.csr_matrix((W.data, cols[W.indices], W.indptr),
                                    shape=(W.shape[0], union.size)))
        scale.append(np.full(W.shape[0], p.scale))
        offset.append(offset[-1] + W.shape[0])
    W = sp.vstack(blocks, format='csr') if len(blocks) > 1 else blocks[0]
    W = sp.csr_matrix(W, dtype=np.float32)
    return Stacked(rows=union, W=W, scale=np.concatenate(scale).astype(np.float32), mode=mode,
                   offset=np.array(offset, dtype=np.int64), plans=plans)


# ---- MZ groups: the mean of the called members ----------------------------------------------

@dataclass
class MZGroups:
    """The MZ groups held by a stacked group's targets.  A twin group is one node whose
    genotype is the mean of its *called* members' genotypes (the mean model's 2p when none is
    called); `node_entries` splits the node's weight w over its member rows, which is right
    when all are called, so the engine applies each held group separately: target t's value is
    (the sum over non-group entries, in W's order) plus, for each of its groups in order, the
    group's weight times the mean of the called members' values (nothing when none is called).

    target   (G,) stacked target of each group, sorted (then by node)
    weight   (G,) float32 the group's whole weight (the sum of its members' entries)
    members  (G, kmax) int64 columns of W (indices into the stacked `rows`), -1 padded
    k        (G,) int64 number of members
    rank     list over q of the (distinct-target) group indices that are the q-th group of
             their target, so a vectorized pass keeps each target's order of additions
    tptr     (t + 1,) first group of each target"""
    target: np.ndarray
    weight: np.ndarray
    members: np.ndarray
    k: np.ndarray
    rank: list
    tptr: np.ndarray


def attach_mz(stk, fam):
    """Set `stk.W0` and `stk.mz` for the MZ groups of the graph `fam` (see `MZGroups`).

    A group counts for a target when W holds all of its members' rows there with one weight
    (what `node_entries` writes); a partial or unequal set of entries is left in W0 as it is.
    Without such a group W0 is W, so non-MZ runs are untouched."""
    W = stk.W.tocsr()
    stk.W0, stk.mz = W, None
    cnt = np.diff(fam.member_indptr)
    if not (cnt > 1).any() or not stk.rows.size or not W.nnz:
        return stk
    node_of_row = np.full(fam.n_rows, -1, dtype=np.int64)
    for v in np.flatnonzero(cnt > 1):
        node_of_row[fam.member_rows[fam.member_indptr[v]:fam.member_indptr[v + 1]]] = v
    colnode = node_of_row[stk.rows]
    t = W.shape[0]
    e_row = np.repeat(np.arange(t, dtype=np.int64), np.diff(W.indptr))
    e_node = colnode[W.indices]
    pos = np.flatnonzero(e_node >= 0)
    if not pos.size:
        return stk
    order = pos[np.lexsort((W.indices[pos], e_node[pos], e_row[pos]))]
    key_r, key_n = e_row[order], e_node[order]
    new = np.ones(order.size, dtype=bool)
    new[1:] = (key_r[1:] != key_r[:-1]) | (key_n[1:] != key_n[:-1])
    starts = np.flatnonzero(new)
    ends = np.append(starts[1:], order.size)
    kk = cnt[key_n[starts]]
    data = W.data
    g_r, g_w, g_mem = [], [], []
    drop = np.zeros(W.nnz, dtype=bool)
    for s0, e0, k0 in zip(starts, ends, kk):
        ent = order[s0:e0]
        if e0 - s0 != k0 or not np.all(data[ent] == data[ent[0]]):
            continue
        drop[ent] = True
        g_r.append(key_r[s0])
        g_w.append(float(data[ent].astype(np.float64).sum()))
        g_mem.append(W.indices[ent])
    if not g_r:
        return stk
    G = len(g_r)
    members = np.full((G, max(len(x) for x in g_mem)), -1, dtype=np.int64)
    for i, x in enumerate(g_mem):
        members[i, :x.size] = x
    g_r = np.asarray(g_r, dtype=np.int64)
    tptr = np.concatenate([[0], np.cumsum(np.bincount(g_r, minlength=t))])
    within = np.arange(G) - tptr[g_r]
    rank = [np.flatnonzero(within == q) for q in range(int(within.max()) + 1)]
    stk.mz = MZGroups(target=g_r, weight=np.asarray(g_w, dtype=np.float32), members=members,
                      k=np.array([x.size for x in g_mem], dtype=np.int64), rank=rank, tptr=tptr)
    keep = ~drop
    indptr = np.concatenate([[0], np.cumsum(np.bincount(e_row[keep], minlength=t))])
    stk.W0 = sp.csr_matrix((W.data[keep], W.indices[keep], indptr), shape=W.shape)
    return stk


def mz_add(mz, Z, D, O, cnt=None):
    """Add the MZ groups' terms to Z, the (b, t) float32 product of W0 with the block.

    D (b, r) float32 values of the stacked rows (centered, or raw dosages; a missing call is
    0 in both); O (b, r) float32, 1 where called.  The term of a group is weight * (sum of
    its called members' values / number called), 0 when none is called, added to its target
    in the group order.  With `cnt` (the (b, t) called weight of the renormalized form) the
    weight of each group with a called member is added there too."""
    f0 = np.float32(0.0)
    for gi in mz.rank:
        tg = mz.target[gi]
        b = D.shape[0]
        s = np.zeros((b, gi.size), dtype=np.float32)
        n = np.zeros((b, gi.size), dtype=np.float32)
        kg = mz.k[gi]
        for j in range(int(kg.max())):
            sel = np.flatnonzero(kg > j)
            cj = mz.members[gi[sel], j]
            s[:, sel] += D[:, cj]
            n[:, sel] += O[:, cj]
        w = mz.weight[gi][None, :]
        with np.errstate(divide='ignore', invalid='ignore'):
            term = np.where(n > 0, w * (s / n), f0).astype(np.float32)
        Z[:, tg] += term
        if cnt is not None:
            cnt[:, tg] += np.where(n > 0, w, f0).astype(np.float32)
    return Z


def mz_all_missing(mz, M):
    """(b, G) bool: every member of the group is missing; M (b, r) is 1 where missing."""
    out = np.zeros((M.shape[0], mz.target.size), dtype=np.int64)
    for j in range(mz.members.shape[1]):
        ok = mz.k > j
        out[:, ok] += (M[:, mz.members[ok, j]] > 0)
    return out == mz.k[None, :]
