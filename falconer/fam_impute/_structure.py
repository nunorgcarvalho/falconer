r"""pedImpute's hand-over as fam_impute input: `FamilyGraph.from_structure` (design 3.2 and
8.1-8.3; task FI-6).

`falconer.ped_impute`'s `FamilyStructure` (its design section 7) holds, by genotype row, the
first-degree skeleton, the pair table, the pedigree sets, and five second-moment tables
(`couples`, `proband_couple`, `couple_relative`, `couple_couple`, `kinship_expected`).
`from_structure(fs)` turns it into a `StructureGraph`:

  * a FamilyGraph over the skeleton (`FamilyGraph.from_parents` with one sibship per couple of
    `proband_couple`, a latent parent node for each parent slot that is not genotyped), so
    observed, snipar, uaf and the coverage tokens see the first-degree structure;
  * whose **kinship queries are answered by the moment tables**: between genotype rows from
    `kinship_expected`, between a latent parent slot and a row from `couple_relative`, within
    a couple from `couples`, and between latent slots of two couples from `couple_couple`.
    Pairs the tables do not list have kinship 0.  So `kinship`, `relatives`, `components`
    and the degree tokens use the pedigree-expected kinship $\bar\Phi$, and lin and glaive's
    grouping run unchanged on it.  There is no single pedigree: `henderson` and `a_inverse`
    raise;
  * and whose **couple moments come from the tables themselves** (`table_couple`, `cross`,
    `couple_var`, `couple_cov`): a genotyped parent is both a row and a slot of her couple,
    and when the skeleton is uncertain the tables average over pedigrees in which she is or is
    not that slot, so a couple's $\bar s$, $\mathrm{Var}(T)$ and cross-couple covariance are
    never read through the slot node.  lin and glaive use these.

The other attributes (`structure`, `iids`, `couple_id`, `oriented`, `realized`,
`pair_dist`, `ensemble`) are listed in `StructureGraph`.

The parental path (design 8.2, `structure_plan`, used by glaive)
----------------------------------------------------------------
For a couple target $t$ (the mean parent $T=\tfrac12(G_M+G_F)$ of a couple of
`proband_couple`) and its conditioning set $O$ (the genotyped rows of its group: the
connected component of genotyped rows linked by expected relationships of degree at most
`degree`, as glaive), in $\sigma^2$ units,
$$\bar K=2\bar\Phi_{OO},\qquad \bar s_\ell=\overline{\phi_{\ell M}}+\overline{\phi_{\ell F}},\qquad
\bar M_{tt'}=\tfrac12\big(\overline{\phi_{MM'}}+\overline{\phi_{MF'}}
+\overline{\phi_{FM'}}+\overline{\phi_{FF'}}\big),$$
$$\hat T=\mu_T+\bar s^\top\bar K^{-1}(g_O-\mu_O),\qquad P=\bar M-\bar S\bar K^{-1}\bar S^\top .$$
This is the best linear predictor under pedigree uncertainty, with no loop over pedigrees,
and its variance; $P$'s off-diagonal entries between couples of one group come from
`couple_couple`.  On the tables of one known pedigree (`FamilyStructure.from_pedigree`) it is
exactly glaive on that pedigree (the parity test).  Groups larger than `max_component`
genotyped rows are solved per target on its neighborhood, as glaive: the capped-neighborhood
solve of design 8.6 (`max_relatives`, keeping the highest $\bar s$), with $P$ between two
neighborhood targets by the two-conditioning-set formula (`_neighborhood`, task FI-7).

`kinship='expected'` (the default) uses the tables as they are.  The Schur check stays on:
the joint matrix is PSD within a block by construction (pedImpute 7.2), but relatives known
only by degree make it approximate across blocks.  Repairs are counted per target by cause
(`diagnostics['repairs']`), with the causes of `methods/lin.py` (`REPAIR_CAUSES`):
`nonfinite` (zero weights), `indefinite` and `singular` ($\bar K$ eigenvalues clipped, a
pseudo-inverse), `tau2_clipped` ($\tau^2<0$ set to 0).

`kinship='realized'` (review S2; the rule below is decision D-0054) uses the realized
kinship of **genotyped full sibs** only, where the target's covariances stay known.  It needs
the realized kinship among genotyped rows (`from_structure(fs, realized=...)`).
  * For each pair of genotyped full sibs $i,j$ of the skeleton (two children of one couple, a
    latent parent included) in the set, the realized deviation
    $\delta_{ij}=K^{\rm real}_{ij}-\bar K_{ij}$ is read as the covariance of their Mendelian
    sampling terms (a sib pair that the input does not list has $\delta=0$, counted in
    `realized_missing_pairs`).
  * It reaches every member that descends from a sib through the skeleton's gene flow $L$
    ($L_{ax}$ = the expected share of $x$'s genome in $a$, $(\tfrac12)^{\rm generations}$
    summed over descent paths, $L_{xx}=1$), with $\Delta$ the matrix of the $\delta_{ij}$:
    $$K=\bar K+L\Delta L^\top,\qquad s_t=\bar s_t+\tfrac12(L_{M_t}+L_{F_t})\Delta L^\top,\qquad
    M_{tt'}=\bar M_{tt'}+\tfrac14(L_{M_t}+L_{F_t})\Delta(L_{M_{t'}}+L_{F_{t'}})^\top,$$
    $M_t,F_t$ the target's parent slots (a latent slot has no ancestors in the skeleton, so
    only a genotyped parent carries a deviation).  `realized_descendants` counts the members
    that receive a deviation of their ancestors' sib pairs.  All other moments stay expected.
  * A couple with **both parents genotyped** is observed exactly, $T=\tfrac12(g_M+g_F)$, with
    its moments read off the $K$ used, so its BLUP is $\tfrac12(g_M+g_F)$ with $\tau^2=0$, as
    in expected mode.

So the joint moments are those of the pedigree with the sibs' realized Mendelian
covariances: e.g. a genotyped mother's realized sharing with her sister moves the kinship of
the mother's children with the aunt by half of it and $s$ of the aunt by half of it, and
given the mother the aunt still carries no information about $T$.

Why only sibs.  A child of the couple has $s_c=\mathrm{Cov}(T,g_c)=\tfrac12$ in every
realization (it carries one allele of each parent), so the realized sharing within a
sibship (the sharing of the sibs' Mendelian sampling terms) enters with known moments, and
the realized-mode BLUP of a sibship is exact and calibrated.  For any other relative $\ell$,
$s_\ell=\phi_{M\ell}+\phi_{F\ell}$ needs the parents' realized kinship, which the data do not
give: a child's realized $K_{c\ell}=s_\ell+\mathrm{Cov}(m_c,g_\ell)$ also carries the child's own
transmission, and $K^{-1}$ amplifies the error of any plug-in (the first design's rule
$s_\ell=\operatorname{mean}_cK^{\rm real}_{c\ell}$ made realized mode worse than expected mode
on the true pedigree; BEN-1 S5).  Mixing a relative's realized row of $K$ with its expected
$s$ is no better.  A target whose set holds no pair of genotyped full sibs is solved exactly
as in expected mode.

For $N$ genotyped full sibs alone ($K=K^{\rm real}_{CC}$, $s=\tfrac12\mathbf1$),
$$w=\tfrac12K^{-1}\mathbf1,\qquad\tau^2=\tfrac12-\tfrac14\,\mathbf1^\top K^{-1}\mathbf1,$$
valid while $\mathbf1^\top K^{-1}\mathbf1\le2$ (Mendel's bound; for two sibs, a realized sharing
$k\ge0$).  **Repair** (cause `mendel_bound`): a group whose realized moments fail (a $K$ that is
not positive definite, or $\tau^2_t<0$ for a target) is shrunk toward its expected moments,
$K(\alpha)=\bar K+\alpha(K^{\rm real}-\bar K)$ (and $s$, $M$ alike, i.e. $\Delta\to\alpha\Delta$),
at the largest $\alpha\in[0,1]$ that passes (bisection); `realized_alpha_min` reports the
smallest $\alpha$ used.

**Conditioning guard** (cause `ill_conditioned`).  When $K^{\rm real}$ is not positive definite,
$K(\alpha)$ turns singular at some $\alpha_s\le1$, and the largest $\alpha$ that passes the
Mendel bound lies just below $\alpha_s$: there $\tau^2=0$ and the weights along the vanishing
eigenvector grow like $\sqrt{V_T/\lambda_{\min}}$ (in a group, also for the targets whose own
$\tau^2$ is not at the bound).  $\tau^2_t\ge0$ is $w_t^\top K(\alpha)w_t\le V_t$: the estimate varies
no more than the target under the moments used.  The guard asks the same under the expected
kinship, $w_t^\top\bar Kw_t\le V_t$ for every target that is not observed exactly, so a direction
that only the realized matrix declares nearly invariant cannot carry a large weight.  When the
check fails at the $\alpha$ the Mendel bound allows, $\alpha$ is lowered (bisection) to the largest
value that passes both.  It holds at $\alpha=0$ ($\bar w^\top\bar K\bar w=\bar s^\top\bar w\le V$),
it has no tuning constant, and it never acts in expected mode.

Soft pair membership for lin (design 5.3)
-----------------------------------------
With a pair table (`fs.pairs`, by ids: pass `iids`), `pair_dist` holds the probability of each
type for each pair.  For a proband $i$ and the class of a lin key (degree exactly $K$, degrees
$1..K$, or full sib), a relative's membership is
$P_\ell=\Pr(\text{the type of }\ell\text{ from }i\text{ is in the class})$, without the mass of
"$\ell$ is $i$'s parent" for equal weights.
Equal weights: $\hat T=\sum_{\ell\in A}P_\ell g_\ell o_\ell/\sum_{\ell\in A}P_\ell o_\ell$ with
$P_i=1$ (`soft_equal_plan`); BLUP weights: every relative with $P_\ell>0$ of any of the couple's
genotyped children enters through the expected kinship (`soft_relatives`).

The pedigree-set path (design 8.3)
----------------------------------
With pedigree sets (`fs.pedigrees`, `fs.pedigree_weights`; ids: pass `iids`), `ensemble` is a
FamilyEnsemble with one component per block and one member per pedigree, plus one component of
lone rows for rows in no block.  `fi.plan(fam.ensemble, 'glaive')` gives the mixture
$W_{\rm mix}=\sum_k\pi_kW_k$ (`_ensemble.mixture_plan`), and `mixture_variance` the per-SNP
mixture variance $\tau^2_{\rm mix}=\sum_k\pi_k\tau^2_k\sigma_j^2+\sum_k\pi_k(\hat t_k-\bar t)^2$.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from ..ped_impute import types as _types
from ..ped_impute.schema import OTHER
from ._family import Components, FamilyGraph, Relatives
from ._gaussian import (GaussianPlan, MAX_COMPONENT, THETA_PERP_CLASSES,
                        _group_phis, _groups, _nb_pairs, _solver_diagnostics, _two_set,
                        _uncapped_sets, classify, targets_of)
from ._kinship import degree_of_kinship
from ._neighborhood import cap_groups, structure_score
from ._plan import LinearPlan, accuracy, assemble, node_entries, parent_moments

__all__ = ['StructureGraph', 'from_structure', 'structure_plan', 'soft_equal_plan',
           'soft_relatives', 'realized_set_solve', 'mixture_variance', 'member_plans',
           'KINSHIP_MODES', 'REPAIR_CAUSES']

KINSHIP_MODES = ('expected', 'realized')
REPAIR_CAUSES = ('nonfinite', 'indefinite', 'singular', 'tau2_clipped', 'mendel_bound',
                 'ill_conditioned')
_RTOL = 1e-9                # eigenvalues within RTOL * the largest are zero (as lin)
_EPS_TAU2 = 1e-12           # tau2 down to -EPS counts as 0, not as a failure
_SPREAD_RTOL = 1e-9         # the conditioning guard's relative tolerance
_W_EPS = 1e-12              # weights at or below this are dropped from W (as glaive)
_N_REL_EPS = 1e-8
_BISECT = 60
_REPAIR_IDS = 20
_PARENT = 'u1v0a1'          # "id2 is id1's parent"
_FS = 'u1v1a2'
_CAT = {c: k for k, c in enumerate(THETA_PERP_CLASSES)}
_TYPE_CAT = {'FS': 'FS', 'parent': 'par', 'offspring': 'offspring', 'avuncular': 'avuncular',
             'grandparent': 'grandparent', 'half_sib': 'half_sib',
             'first_cousin': 'first_cousin'}
_MAX_CLASS_DEGREE = 4


# ---- a symmetric sparse lookup ------------------------------------------------------------------

class _SymLookup:
    """Values of unordered pairs (a, b) over [0, N), by sorted int64 keys min * N + max."""

    def __init__(self, N, a, b, v):
        self.N = int(N)
        a = np.asarray(a, dtype=np.int64).ravel()
        b = np.asarray(b, dtype=np.int64).ravel()
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        key = lo * self.N + hi
        o = np.argsort(key, kind='stable')
        key, v = key[o], np.asarray(v, dtype=np.float64).ravel()[o]
        if key.size and np.any(key[1:] == key[:-1]):
            raise ValueError('a pair is listed twice')
        self.key, self.val = key, v

    def find(self, a, b):
        """(values, found) of the pairs (a, b) (arrays broadcast); 0 where not found."""
        a, b = np.broadcast_arrays(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
        key = np.minimum(a, b) * self.N + np.maximum(a, b)
        if not self.key.size:
            return np.zeros(key.shape), np.zeros(key.shape, dtype=bool)
        pos = np.minimum(np.searchsorted(self.key, key), self.key.size - 1)
        found = self.key[pos] == key
        return np.where(found, self.val[pos], 0.0), found


def _first_by_priority(a, b, v, prio):
    """Canonical (a <= b) entries, one per pair: the one of lowest priority value."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    o = np.lexsort((np.asarray(prio), hi, lo))
    lo, hi, v = lo[o], hi[o], np.asarray(v, dtype=np.float64)[o]
    first = np.ones(lo.size, dtype=bool)
    if lo.size:
        first[1:] = (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])
    return lo[first], hi[first], v[first]


def _table(t, *cols):
    return [np.asarray(t[c]) for c in cols]


# ---- the graph ----------------------------------------------------------------------------------

class _NoPedigree:
    """The `henderson` of a StructureGraph: no gene-flow matrix, and an error for anything
    else."""
    L = None

    def __getattr__(self, name):
        raise ValueError('a FamilyGraph from a FamilyStructure has no single pedigree: its '
                         'kinship comes from the moment tables (use fam.ensemble for the '
                         'pedigree sets)')


_NO_PEDIGREE = _NoPedigree()


class StructureGraph(FamilyGraph):
    """The FamilyGraph of a FamilyStructure (see the module docstring): the skeleton, with
    kinship answered by the moment tables.

    Extra attributes:
      structure      the FamilyStructure
      iids           (n,) str ids of the rows (for the pair table and the pedigree sets)
      couple_id      (C,) int64 the FamilyStructure couple_id of each skeleton couple
                     (`couples()`), -1 for a skeleton couple with no table row
      oriented       (C,) bool per skeleton couple (False: the data do not say which slot is
                     the mother)
      realized       a lookup of realized kinship among rows, or None
      pair_dist      the pair table by rows (`_pair_dist`), or None
      ensemble       the pedigree sets as a FamilyEnsemble, or None
      moments        True: glaive takes the moment-table path (`structure_plan`)"""

    moments = None

    # -- kinship from the tables ----------------------------------------------------------------

    def _attach(self, fs, phi_entries, realized, pair_dist, ensemble, couple_id, oriented, iids):
        a, b, v = phi_entries
        N = self.n_nodes
        n = self.n_rows
        cid, mm, ff, mf = _table(fs.couples, 'couple_id', 'phi_mm', 'phi_ff', 'phi_mf')
        C = int(cid.max()) + 1 if cid.size else 0
        self._cpos = np.full(max(C, 1), -1, dtype=np.int64)
        self._cpos[cid] = np.arange(cid.size)
        self._cmm, self._cff, self._cmf = (x.astype(np.float64) for x in (mm, ff, mf))
        cc, rr, pm, pf = _table(fs.couple_relative, 'couple_id', 'genotyped_row', 'phi_mother',
                                'phi_father')
        self._cr = sp.csr_matrix((pm + pf, (self._cpos[cc], rr)), shape=(cid.size, n))
        if fs.couple_couple is not None:
            c1, c2, w1, w2, w3, w4 = _table(fs.couple_couple, 'couple_id1', 'couple_id2',
                                            'phi_mm', 'phi_mf', 'phi_fm', 'phi_ff')
            self._ccov = _SymLookup(max(C, 1), c1, c2, 0.5 * (w1 + w2 + w3 + w4))
        else:
            self._ccov = _SymLookup(max(C, 1), [], [], [])
        self.structure = fs
        self.iids = iids
        self._phi = _SymLookup(N, a, b, v)
        off = a != b
        ra = np.concatenate([a, b[off]])
        rb = np.concatenate([b, a[off]])
        rv = np.concatenate([v, v[off]])
        self._phi_csr = sp.csr_matrix((rv, (ra, rb)), shape=(N, N))
        self._phi_csr.sort_indices()
        self.realized = realized
        self.pair_dist = pair_dist
        self._ensemble = ensemble
        self._ensemble_built = (ensemble is not None or iids is None
                                or fs.pedigrees is None or fs.pedigree_weights is None)
        self.couple_id = couple_id
        self.oriented = oriented
        self.moments = True
        self._components = None

    @property
    def ensemble(self):
        """The pedigree sets as a FamilyEnsemble, built lazily on first access (None without
        pedigrees, pedigree_weights, or iids)."""
        if not self._ensemble_built:
            self._ensemble = _ensemble_of_sets(self.structure, self.iids, self.n_rows)
            self._ensemble_built = True
        return self._ensemble

    @ensemble.setter
    def ensemble(self, value):
        self._ensemble = value
        self._ensemble_built = True

    @property
    def henderson(self):
        """No Henderson record: there is no single pedigree (`_NoPedigree`; its `L` is None,
        which the covariance form reads only for phantom parents, and there are none)."""
        return _NO_PEDIGREE

    @property
    def inbreeding(self):
        return 2.0 * self.kinship(np.arange(self.n_nodes), np.arange(self.n_nodes)) - 1.0

    def kinship(self, a, b):
        """Expected kinship of node pairs, from the moment tables (0 for unlisted pairs)."""
        v, _ = self._phi.find(a, b)
        return v

    def kinship_matrix(self, nodes=None, sparse=False):
        nodes = np.arange(self.n_nodes) if nodes is None else np.asarray(nodes, dtype=np.int64)
        M = self._phi_csr[nodes][:, nodes]
        return M.tocsr() if sparse else M.toarray()

    def relatives(self, nodes, max_degree, min_degree=1, genotyped_only=False):
        """As FamilyGraph.relatives, on the expected kinship of the tables."""
        nodes = np.asarray(nodes, dtype=np.int64).ravel()
        if np.any((nodes < 0) | (nodes >= self.n_nodes)):
            raise ValueError('nodes out of range')
        lo = 2.0 ** -(int(max_degree) + 1.5)
        R = self._phi_csr[nodes]
        R.sort_indices()
        rows = np.repeat(np.arange(nodes.size), np.diff(R.indptr))
        cols, vals = R.indices.astype(np.int64), R.data
        keep = vals >= lo
        if genotyped_only:
            keep &= self.genotyped[cols]
        d = degree_of_kinship(vals)
        keep &= (d >= int(min_degree)) & (d <= int(max_degree))
        if int(min_degree) > 0:
            keep &= cols != nodes[rows]
        rows, cols, vals, d = rows[keep], cols[keep], vals[keep], d[keep]
        indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=nodes.size))])
        return Relatives(query=nodes, indptr=indptr.astype(np.int64), nodes=cols,
                         kinship=vals, degree=d)

    def components(self):
        """Connected components of the graph of nonzero expected kinship (parent-child links
        included, since their kinship is nonzero)."""
        if self._components is None:
            n = self.n_nodes
            r = np.concatenate([np.flatnonzero(self.mother >= 0), np.flatnonzero(self.father >= 0)])
            c = np.concatenate([self.mother[self.mother >= 0], self.father[self.father >= 0]])
            g = self._phi_csr + sp.csr_matrix((np.ones(r.size), (r, c)), shape=(n, n))
            k, lab = connected_components(g, directed=False) if n else (0, np.zeros(0, int))
            first = np.full(k, n, dtype=np.int64)
            np.minimum.at(first, lab, np.arange(n, dtype=np.int64))
            rank = np.empty(k, dtype=np.int64)
            rank[np.argsort(first, kind='stable')] = np.arange(k)
            label = rank[lab].astype(np.int64)
            o = np.lexsort((np.arange(n), label))
            counts = np.bincount(label, minlength=k)
            self._components = Components(
                label=label, indptr=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                nodes=o.astype(np.int64))
        return self._components

    def a_inverse(self):
        raise ValueError('a FamilyGraph from a FamilyStructure has no single pedigree (no '
                         'A^-1); use a pedigree form (fam.ensemble, or FamilyGraph.from_pedigree)')

    # -- couple moments straight from the tables (slot semantics) -------------------------------
    #
    # A genotyped parent is both a person (a row) and a slot of her couple.  When the skeleton
    # is certain the two agree; otherwise (pedImpute's p_skeleton < 1) the tables are averaged
    # over pedigrees in which she is or is not that slot, so the couple's moments are read from
    # `couples`, `couple_relative` and `couple_couple`, never through the slot node.

    def table_couple(self, mother, father):
        """FamilyStructure couple_id of the couples (mother, father) (nodes; -1 none)."""
        mother = np.asarray(mother, dtype=np.int64).ravel()
        father = np.asarray(father, dtype=np.int64).ravel()
        cp = self.couples()
        key = mother * self.n_nodes + father
        ck = cp.mother * self.n_nodes + cp.father
        pos = np.minimum(np.searchsorted(ck, key), max(ck.size - 1, 0))
        hit = (ck[pos] == key) & (mother >= 0) & (father >= 0) if ck.size else \
            np.zeros(key.size, bool)
        return np.where(hit, self.couple_id[pos] if ck.size else -1, -1).astype(np.int64)

    def cross(self, cids, rows):
        r"""(len(cids), len(rows)) $\bar s=\overline{\phi_{M\ell}}+\overline{\phi_{F\ell}}$ of each
        couple with each genotype row (`couple_relative`; 0 where not listed)."""
        cids = np.asarray(cids, dtype=np.int64).ravel()
        rows = np.asarray(rows, dtype=np.int64).ravel()
        return self._cr[self._cpos[cids]][:, rows].toarray()

    def cross_pairs(self, cids, rows):
        """Elementwise $\bar s$ of couple cids[k] with genotype row rows[k]."""
        cids = np.asarray(cids, dtype=np.int64).ravel()
        rows = np.asarray(rows, dtype=np.int64).ravel()
        if not cids.size:
            return np.zeros(0)
        return np.asarray(self._cr[self._cpos[cids], rows]).ravel()

    def couple_var(self, cids):
        r"""(Var(T), tau2_self) of the couples' mean parents from `couples`:
        $V=\tfrac12(\phi_{MM}+\phi_{FF}+2\phi_{MF})$, $\tau^2_{\rm self}=V-V^2/(1+\phi_{MF})$."""
        k = self._cpos[np.asarray(cids, dtype=np.int64).ravel()]
        mm, ff, mf = self._cmm[k], self._cff[k], self._cmf[k]
        v = 0.5 * (mm + ff + 2.0 * mf)
        return v, v - v ** 2 / (1.0 + mf)

    def couple_cov(self, cids):
        r"""(t, t) covariance of the couples' mean parents, $\tfrac12$ the sum of the four
        parent kinships (`couples` on the diagonal, `couple_couple` off it; 0 unlisted)."""
        cids = np.asarray(cids, dtype=np.int64).ravel()
        t = cids.size
        a, b = np.meshgrid(cids, cids, indexing='ij')
        M, _ = self._ccov.find(a, b)
        v, _ = self.couple_var(cids)
        M[np.arange(t), np.arange(t)] = v
        same = (a == b) & ~np.eye(t, dtype=bool)
        M[same] = np.broadcast_to(v[None, :], (t, t))[same]
        return M

    def realized_rows(self, r1, r2, fallback):
        """Realized kinship of genotype-row pairs (arrays), `fallback` where not listed; also
        returns the found mask."""
        v, found = self.realized.find(r1, r2)
        return np.where(found, v, fallback), found

    def __repr__(self):
        return 'StructureGraph(%s)' % FamilyGraph.__repr__(self)


# ---- from_structure ---------------------------------------------------------------------------

def _realized_lookup(realized, n):
    """A _SymLookup over rows from a table (row1, row2, phi) or an (n, n) kinship matrix."""
    if realized is None:
        return None
    if sp.issparse(realized):
        M = sp.coo_matrix(realized)
        if M.shape != (n, n):
            raise ValueError('a realized kinship matrix must be (%d, %d)' % (n, n))
        keep = M.row <= M.col
        a, b, v = M.row[keep], M.col[keep], M.data[keep]
    elif hasattr(realized, 'keys') or hasattr(realized, 'columns'):
        a, b, v = _table(realized, 'row1', 'row2', 'phi')
    else:
        M = np.asarray(realized, dtype=np.float64)
        if M.shape != (n, n):
            raise ValueError('a realized kinship matrix must be (%d, %d)' % (n, n))
        if not np.allclose(M, M.T, equal_nan=True):
            raise ValueError('a realized kinship matrix must be symmetric')
        a, b = np.triu_indices(n)
        v = M[a, b]
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    if a.size and (min(a.min(), b.min()) < 0 or max(a.max(), b.max()) >= n):
        raise ValueError('realized kinship: row out of range')
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo * n + hi
    if np.unique(key).size != key.size:
        raise ValueError('realized kinship: a pair is listed twice')
    return _SymLookup(n, lo, hi, v)


def _row_index(iids, n):
    ids = np.asarray(iids).astype(str).ravel()
    if ids.size != n:
        raise ValueError('iids must have one id per row (%d)' % n)
    if np.unique(ids).size != n:
        raise ValueError('iids must be distinct')
    o = np.argsort(ids, kind='stable')
    return ids, ids[o], o


def _rows_of(ids_sorted, order, x):
    x = np.asarray(x).astype(str)
    pos = np.minimum(np.searchsorted(ids_sorted, x), max(ids_sorted.size - 1, 0))
    hit = (ids_sorted[pos] == x) if ids_sorted.size else np.zeros(x.size, bool)
    return np.where(hit, order[pos], -1)


def _pair_dist(pairs, ids_sorted, order):
    """The pair table by rows, both directions: dict of arrays q, l (rows), code (from q's
    view), deg (-1 none), p; sorted by (q, l).  'other' rows and pairs with an id that is not
    a row are dropped."""
    id1, id2, ty, p = _table(pairs, 'id1', 'id2', 'type', 'p')
    keep = ty.astype(str) != OTHER
    r1, r2 = _rows_of(ids_sorted, order, id1[keep]), _rows_of(ids_sorted, order, id2[keep])
    ty, p = ty[keep].astype(str), p[keep].astype(np.float64)
    ok = (r1 >= 0) & (r2 >= 0)
    r1, r2, ty, p = r1[ok], r2[ok], ty[ok], p[ok]
    if ty.size:
        u_ty, inv_ty = np.unique(ty, return_inverse=True)
        inv_ty = inv_ty.ravel()
        u_code = np.array([_types.get_type(c).code for c in u_ty.tolist()], dtype=str)
        u_rev = np.array([_types.reverse(c) for c in u_code.tolist()], dtype=str)
        u_deg = np.array([_types.NO_DEGREE if _types.get_type(c).degree is None
                          else _types.get_type(c).degree for c in u_code.tolist()],
                         dtype=np.int64)
        ty_c = u_code[inv_ty]
        rev_c = u_rev[inv_ty]
        deg_c = u_deg[inv_ty]
        q = np.concatenate([r1, r2])
        l_ = np.concatenate([r2, r1])
        code = np.concatenate([ty_c, rev_c])
        pp = np.concatenate([p, p])
        deg = np.concatenate([deg_c, deg_c])
    else:
        q = l_ = np.zeros(0, np.int64)
        code = ty
        pp = np.zeros(0, np.float64)
        deg = np.zeros(0, np.int64)
    o = np.lexsort((l_, q))
    return {'q': q[o].astype(np.int64), 'l': l_[o].astype(np.int64), 'code': code[o],
            'deg': deg[o], 'p': pp[o]}


_SEX_NAME_MAP = {'female': 0, 'male': 1, 'unknown': -1}


def _ensemble_of_sets(fs, ids, n_rows):
    """The pedigree sets as a FamilyEnsemble (one component per block, plus one of lone rows)."""
    from ._ensemble import FamilyEnsemble
    ped, w = fs.pedigrees, fs.pedigree_weights
    if ped is None or w is None:
        return None
    blk, pdg, iid, fa, mo, sx = _table(ped, 'block', 'pedigree', 'iid', 'father', 'mother', 'sex')
    wb, wp, wv = _table(w, 'block', 'pedigree', 'p')
    members, comp, covered = [], [], np.zeros(n_rows, dtype=bool)
    weight = {(int(b), int(k)): float(v) for b, k, v in zip(wb.tolist(), wp.tolist(), wv.tolist())}
    n_ped_rows = blk.size
    if n_ped_rows:
        sorted_ok = (n_ped_rows == 1) or bool(
            ((blk[1:] > blk[:-1]) | ((blk[1:] == blk[:-1]) & (pdg[1:] >= pdg[:-1]))).all()
        )
        if sorted_ok:
            sb, sp_ = blk, pdg
            si = iid.astype(str).tolist()
            sf = fa.astype(str).tolist()
            sm = mo.astype(str).tolist()
            ss = sx.astype(str).tolist()
        else:
            o = np.lexsort((pdg, blk))
            sb, sp_ = blk[o], pdg[o]
            si = iid[o].astype(str).tolist()
            sf = fa[o].astype(str).tolist()
            sm = mo[o].astype(str).tolist()
            ss = sx[o].astype(str).tolist()
        starts = np.empty(n_ped_rows, dtype=np.bool_)
        starts[0] = True
        if n_ped_rows > 1:
            starts[1:] = (sb[1:] != sb[:-1]) | (sp_[1:] != sp_[:-1])
        cuts = np.flatnonzero(starts).tolist()
        ends = cuts[1:] + [n_ped_rows]
        id_to_row = {x: i for i, x in enumerate(ids.tolist())}
        sex_map = _SEX_NAME_MAP
        for lo, hi in zip(cuts, ends):
            b = int(sb[lo])
            k = int(sp_[lo])
            s_iid = si[lo:hi]
            s_fa = sf[lo:hi]
            s_mo = sm[lo:hi]
            s_sx = ss[lo:hi]
            pos_in = {x: idx for idx, x in enumerate(s_iid)}
            extra_set = set()
            for p_id in s_fa:
                if p_id != '' and p_id != '0' and p_id not in pos_in:
                    extra_set.add(p_id)
            for p_id in s_mo:
                if p_id != '' and p_id != '0' and p_id not in pos_in:
                    extra_set.add(p_id)
            if extra_set:
                extra = sorted(extra_set)
                base_n = len(s_iid)
                for j, p_id in enumerate(extra):
                    pos_in[p_id] = base_n + j
                all_ids = s_iid + extra
                n_ex = len(extra)
                mother_l = [pos_in[m] if (m != '' and m != '0') else -1 for m in s_mo] + [-1] * n_ex
                father_l = [pos_in[f] if (f != '' and f != '0') else -1 for f in s_fa] + [-1] * n_ex
                sex_l = [sex_map[s] for s in s_sx] + [-1] * n_ex
            else:
                all_ids = s_iid
                mother_l = [pos_in[m] if (m != '' and m != '0') else -1 for m in s_mo]
                father_l = [pos_in[f] if (f != '' and f != '0') else -1 for f in s_fa]
                sex_l = [sex_map[s] for s in s_sx]
            row_l = [id_to_row.get(x, -1) for x in all_ids]
            g = FamilyGraph(mother_l, father_l, row_l, np.array(sex_l, dtype=np.int8),
                            np.array(all_ids, dtype=str), n_rows=n_rows)
            members.append((g, weight[(b, k)]))
            comp.append(b)
            covered[g.member_rows] = True
    lone = np.flatnonzero(~covered)
    if lone.size:
        # each lone row with its own two latent parents, one component
        L = lone.size
        mo_ = np.concatenate([L + np.arange(L), np.full(2 * L, -1)])
        fa_ = np.concatenate([2 * L + np.arange(L), np.full(2 * L, -1)])
        row = np.concatenate([lone, np.full(2 * L, -1)])
        members.append((FamilyGraph.from_pedigree(mo_, fa_, row, n_rows=n_rows), 1.0))
        comp.append(max(comp, default=-1) + 1)
    return FamilyEnsemble(members, comp)


def from_structure(fs, *, iids=None, realized=None):
    r"""The FamilyGraph of a pedImpute `FamilyStructure` (a `StructureGraph`; see the module
    docstring).

    fs        falconer.ped_impute.result.FamilyStructure (validated here); its moment tables
              `couples`, `proband_couple`, `couple_relative` and `kinship_expected` are needed
              (`couple_couple` is optional: without it, parents of different couples are
              unrelated)
    iids      (n,) ids of the genotype rows, needed to read the pair table and the pedigree
              sets (keyed by ids); without them those parts are ignored
    realized  realized kinship among genotype rows, for `kinship='realized'`: a table
              (row1, row2, phi) or an (n, n) kinship matrix (dense or sparse; $\phi$, not
              $2\phi$).  A pair not listed keeps its expected value; a row without its own
              entry keeps its expected self-kinship.

    The skeleton has one sibship per couple of `proband_couple`; `mother_row` / `father_row`
    give its genotyped parents.  A row without a couple has no parents in the graph."""
    fs.validate()
    n = fs.n
    for name in ('couples', 'proband_couple', 'couple_relative', 'kinship_expected'):
        if getattr(fs, name) is None:
            raise ValueError('from_structure needs the moment table %r of the FamilyStructure'
                             % name)
    cid, = _table(fs.couples, 'couple_id')
    C = int(cid.max()) + 1 if cid.size else 0
    pos_c = np.full(C, -1, dtype=np.int64)
    pos_c[cid] = np.arange(cid.size)
    pr, pc = _table(fs.proband_couple, 'row', 'couple_id')
    family = np.full(n, -1, dtype=np.int64)
    family[pr] = pc
    mrow = np.where(family >= 0, np.asarray(fs.mother_row, dtype=np.int64), -1)
    frow = np.where(family >= 0, np.asarray(fs.father_row, dtype=np.int64), -1)
    ids = ids_sorted = order = None
    if iids is not None:
        ids, ids_sorted, order = _row_index(iids, n)
    g = StructureGraph.from_parents(mrow, frow, family=family, sex=np.asarray(fs.sex),
                                    labels=ids, probands=family >= 0)
    N = g.n_nodes
    if np.any(g.row[:n] != np.arange(n)):
        raise AssertionError('from_parents must put the rows first')

    # slot nodes of every table couple, from its first row
    first = np.full(C, n, dtype=np.int64)
    np.minimum.at(first, pc, pr)
    has = first < n
    slot = np.full((C, 2), -1, dtype=np.int64)
    slot[has, 0] = g.mother[first[has]]
    slot[has, 1] = g.father[first[has]]
    cp = g.couples()
    couple_id = np.full(cp.n, -1, dtype=np.int64)
    if cp.n:
        kid_first = cp.children[cp.indptr[:-1]]
        couple_id = np.where(kid_first < n, family[np.minimum(kid_first, n - 1)], -1)
        if np.unique(couple_id[couple_id >= 0]).size != int((couple_id >= 0).sum()):
            raise ValueError('two couples of the FamilyStructure have the same genotyped '
                             'parents')
    oriented_c = np.ones(cp.n, dtype=bool)
    ori, = _table(fs.couples, 'oriented')
    ok = couple_id >= 0
    oriented_c[ok] = ori[pos_c[couple_id[ok]]].astype(bool)

    # kinship entries over nodes, by priority: rows (0), couple_relative (1), couples (2),
    # couple_couple (3); a pair of two genotyped nodes is only read from kinship_expected
    gen = g.genotyped
    A, B, V, P = [], [], [], []
    r1, r2, ph = _table(fs.kinship_expected, 'row1', 'row2', 'phi')
    A.append(g.row_node[r1])
    B.append(g.row_node[r2])
    V.append(ph)
    P.append(np.zeros(r1.size))
    cc, rr, pm, pf = _table(fs.couple_relative, 'couple_id', 'genotyped_row', 'phi_mother',
                            'phi_father')
    for side, val in ((0, pm), (1, pf)):
        s = slot[cc, side]
        lat = (s >= 0) & ~gen[np.maximum(s, 0)]
        A.append(s[lat])
        B.append(g.row_node[rr[lat]])
        V.append(val[lat])
        P.append(np.ones(int(lat.sum())))
    cmm, cff, cmf = _table(fs.couples, 'phi_mm', 'phi_ff', 'phi_mf')
    sl = slot[cid]
    for (x, y), val in (((0, 0), cmm), ((1, 1), cff), ((0, 1), cmf)):
        a_, b_ = sl[:, x], sl[:, y]
        use = (a_ >= 0) & (b_ >= 0) & ~(gen[np.maximum(a_, 0)] & gen[np.maximum(b_, 0)])
        A.append(a_[use])
        B.append(b_[use])
        V.append(val[use])
        P.append(np.full(int(use.sum()), 2))
    if fs.couple_couple is not None:
        c1, c2, vmm, vmf, vfm, vff = _table(fs.couple_couple, 'couple_id1', 'couple_id2',
                                            'phi_mm', 'phi_mf', 'phi_fm', 'phi_ff')
        for (x, y), val in (((0, 0), vmm), ((0, 1), vmf), ((1, 0), vfm), ((1, 1), vff)):
            a_, b_ = slot[c1, x], slot[c2, y]
            use = ((a_ >= 0) & (b_ >= 0) & ~gen[np.maximum(a_, 0)] & ~gen[np.maximum(b_, 0)])
            A.append(a_[use])
            B.append(b_[use])
            V.append(val[use])
            P.append(np.full(int(use.sum()), 3))
    # a node without a self entry: a non-inbred person
    a, b, v = _first_by_priority(np.concatenate(A), np.concatenate(B), np.concatenate(V),
                                 np.concatenate(P))
    has_self = np.zeros(N, dtype=bool)
    has_self[a[a == b]] = True
    miss = np.flatnonzero(~has_self)
    a = np.concatenate([a, miss])
    b = np.concatenate([b, miss])
    v = np.concatenate([v, np.full(miss.size, 0.5)])
    o = np.lexsort((b, a))
    a, b, v = a[o], b[o], v[o]
    nz = (v != 0) | (a == b)

    pair_dist = None
    if fs.pairs is not None and ids is not None:
        pair_dist = _pair_dist(fs.pairs, ids_sorted, order)
    g._attach(fs, (a[nz], b[nz], v[nz]), _realized_lookup(realized, n), pair_dist, None, couple_id,
              oriented_c, ids)
    return g


# ---- solves --------------------------------------------------------------------------------------

def _solve_checked(K, S, M):
    """B = S K^{-1} with the Schur check (expected mode): (B (t, o), tau2 (t,), causes dict
    cause -> (t,) bool)."""
    t, o = S.shape
    causes = {c: np.zeros(t, dtype=bool) for c in REPAIR_CAUSES}
    v = np.diag(M)
    if not (np.isfinite(K).all() and np.isfinite(S).all()):
        causes['nonfinite'][:] = True
        return np.zeros((t, o)), v.copy(), causes
    K = 0.5 * (K + K.T)
    try:
        np.linalg.cholesky(K)
        B = np.linalg.solve(K, S.T).T
    except np.linalg.LinAlgError:
        lam, U = np.linalg.eigh(K)
        tol = _RTOL * max(lam[-1], 1.0)
        if lam[0] < -tol:
            causes['indefinite'][:] = True
        else:
            causes['singular'][:] = True
        keep = lam > tol
        inv = np.where(keep, 1.0 / np.where(keep, lam, 1.0), 0.0)
        B = ((S @ U) * inv) @ U.T
    tau2 = v - np.einsum('to,to->t', B, S)
    over = tau2 < 0
    causes['tau2_clipped'] = over & (tau2 < -1e-9 * np.maximum(v, 1e-300))
    return B, np.where(over, 0.0, tau2), causes


def _attempt(K, S, M):
    """(B, tau2) when K is positive definite and every tau2 >= -EPS, else None."""
    try:
        np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return None
    B = np.linalg.solve(K, S.T).T
    tau2 = np.diag(M) - np.einsum('to,to->t', B, S)
    if tau2.min() < -_EPS_TAU2:
        return None
    return B, np.maximum(tau2, 0.0)


def _exact_moments(K, S, M, exact):
    r"""Moments of targets observed exactly (both parents genotyped, positions i and j of the
    set): $T=\tfrac12(g_i+g_j)$, so $s=\tfrac12(K_{i\cdot}+K_{j\cdot})$,
    $V=\tfrac14(K_{ii}+K_{jj}+2K_{ij})$ and $\mathrm{Cov}(T,T')=\tfrac12(s'_i+s'_j)$, on the K
    used: the BLUP is then $\tfrac12(g_i+g_j)$ with $\tau^2=0$ and no covariance with the other
    targets' errors, in either mode."""
    if not exact:
        return S, M
    S = S.copy()
    M = M.copy()
    for k, i, j in exact:
        S[k] = 0.5 * (K[i] + K[j])
    for k, i, j in exact:
        row = 0.5 * (S[:, i] + S[:, j])
        M[k, :] = row
        M[:, k] = row
        M[k, k] = 0.25 * (K[i, i] + K[j, j] + 2.0 * K[i, j])
    return S, M


def _spread_ok(B, Kb, M, free):
    r"""The conditioning guard: $b_t^\top\bar Kb_t\le V_t$ for the targets `free` (rows of B),
    the variance of the estimate under the expected kinship at most that of the target."""
    if not free.any():
        return True
    Bf = B[free]
    q = np.einsum('to,op,tp->t', Bf, Kb, Bf)
    v = np.diag(M)[free]
    return bool(np.all(q <= v * (1.0 + _SPREAD_RTOL) + _EPS_TAU2))


def _bisect(ok_at, lo, hi, best):
    """Largest alpha in [lo, hi) at which ok_at(alpha) returns a solve, given best =
    ok_at(lo) (not None): returns (alpha, best)."""
    for _ in range(_BISECT):
        mid = 0.5 * (lo + hi)
        r = ok_at(mid)
        if r is None:
            hi = mid
        else:
            lo, best = mid, r
        if hi - lo < 1e-12:
            break
    return lo, best


def _solve_realized(Kb, Sb, Kr, Sr, M, exact=(), Mr=None):
    """The realized solve with the Mendel-bound repair and the conditioning guard (module
    docstring): returns (B, tau2, K, S, M, alpha, causes) with the moments used.  `exact`:
    (target, i, j) of the targets whose two parents are genotyped at positions i and j
    (`_exact_moments`); `Mr` the realized target covariances (default M)."""
    t = Sb.shape[0]
    causes = {c: np.zeros(t, dtype=bool) for c in REPAIR_CAUSES}
    if not (np.isfinite(Kr).all() and np.isfinite(Sr).all()):
        causes['nonfinite'][:] = True
        Kr, Sr = Kb, Sb
    Kr = 0.5 * (Kr + Kr.T)
    Mr = M if Mr is None else 0.5 * (Mr + Mr.T)
    free = np.ones(t, dtype=bool)                # targets whose weights are solved for
    for k, _, _ in exact:
        free[k] = False

    def at(a):
        K = Kb + a * (Kr - Kb)
        S, Ma = _exact_moments(K, Sb + a * (Sr - Sb), M + a * (Mr - M), exact)
        return K, S, Ma

    def mendel(a):
        return _attempt(*at(a))

    def guarded(a):
        K, S, Ma = at(a)
        r = _attempt(K, S, Ma)
        return r if r is not None and _spread_ok(r[0], Kb, Ma, free) else None

    alpha, best = 1.0, mendel(1.0)
    if best is None:
        causes['mendel_bound'][:] = True
        best = mendel(0.0)
        if best is None:
            # the expected moments themselves fail: their repaired solve
            K0, S0, M0 = at(0.0)
            B, tau2, c2 = _solve_checked(K0, S0, M0)
            for c in c2:
                causes[c] |= c2[c]
            return B, tau2, K0, S0, M0, 0.0, causes
        alpha, best = _bisect(mendel, 0.0, 1.0, best)
    if not _spread_ok(best[0], Kb, at(alpha)[2], free):
        causes['ill_conditioned'][:] = True
        b0 = guarded(0.0)
        if b0 is None:                           # the expected moments: never guarded
            alpha, best = 0.0, mendel(0.0)
        else:
            alpha, best = _bisect(guarded, 0.0, alpha, b0)
    K, S, Ma = at(alpha)
    return best[0], best[1], K, S, Ma, alpha, causes


def _gene_flow(fam, nodes, sources):
    r"""(len(nodes), len(sources)) gene flow on the skeleton: $L_{ax}$ is the expected share of
    source $x$'s genome in node $a$, the sum over the descent paths from $x$ to $a$ of
    $(\tfrac12)^{\rm generations}$ ($L_{xx}=1$; 0 when $a$ does not descend from $x$; a node
    of -1 has a zero row)."""
    src = {int(x): j for j, x in enumerate(sources)}
    L = np.zeros((len(nodes), len(src)))
    for i, a in enumerate(nodes):
        level = {int(a): 1.0} if a >= 0 else {}
        while level:
            up = {}
            for u, c in level.items():
                j = src.get(u)
                if j is not None:
                    L[i, j] += c
                for q in (int(fam.mother[u]), int(fam.father[u])):
                    if q >= 0:
                        up[q] = up.get(q, 0.0) + 0.5 * c
            level = up
    return L


def _realize(fam, obs, Kb, Sb, M, slots):
    r"""Realized moments of a conditioning set `obs` (sorted nodes) for targets with parent
    slots `slots[k]` (nodes, -1 none) (module docstring): the realized deviations
    $\delta_{ij}=K^{\rm real}_{ij}-\bar K_{ij}$ of the pairs of genotyped full sibs, as the
    covariances of their Mendelian sampling terms, pushed through the skeleton's gene flow $L$
    (`_gene_flow`): $K=\bar K+L\Delta L^\top$, $s_t=\bar s_t+\tfrac12(L_{M_t}+L_{F_t})\Delta L^\top$,
    $M_{tt'}=\bar M_{tt'}+\tfrac14(L_{M_t}+L_{F_t})\Delta(L_{M_{t'}}+L_{F_{t'}})^\top$.  Returns
    (Kr, Sr, Mr, n_missing_pairs, n_descendants): n_descendants counts the members of the set
    that receive the deviation of a sib pair of their ancestors."""
    rows = fam.row[obs]
    a, b = np.triu_indices(rows.size, 1)
    na, nb = obs[a], obs[b]
    sib = ((fam.mother[na] >= 0) & (fam.mother[na] == fam.mother[nb])
           & (fam.father[na] >= 0) & (fam.father[na] == fam.father[nb]))
    a, b = a[sib], b[sib]
    if not a.size:
        return Kb.copy(), Sb.copy(), M.copy(), 0, 0
    vr, found = fam.realized_rows(rows[a], rows[b], 0.5 * Kb[a, b])
    pos = np.unique(np.concatenate([a, b]))                 # the sib nodes, positions in obs
    D = np.zeros((pos.size, pos.size))
    ia, ib = np.searchsorted(pos, a), np.searchsorted(pos, b)
    D[ia, ib] = 2.0 * vr - Kb[a, b]
    D[ib, ia] = D[ia, ib]
    src = obs[pos]
    L = _gene_flow(fam, obs, src)
    LS = np.stack([_gene_flow(fam, np.asarray(sl, dtype=np.int64), src).sum(axis=0)
                   for sl in slots])                         # (t, sources): L_M + L_F
    LD = L @ D
    Kr = Kb + LD @ L.T
    Sr = Sb + 0.5 * LS @ LD.T
    Mr = M + 0.25 * LS @ D @ LS.T
    desc = (L > 0) & (obs[:, None] != src[None, :])
    return Kr, Sr, Mr, int((~found).sum()), int(desc.any(axis=1).sum())


def _decompose(fam, obs, Kc, K, s, rep, slots, var_t, tau2_self, assumed=None):
    """theta_perp per class (glaive's decomposition) for one target: classes from the
    skeleton (types through genotyped intermediaries) and the expected degrees `Kc`; the
    per-class solves on the mode's K and s."""
    i = int(np.flatnonzero(obs == rep)[0])
    others = np.flatnonzero((obs != rep) & (Kc[:, i] > 1e-6))
    deg, types = classify(fam, rep, slots, obs[others], Kc[others, i], assumed)
    members = {c: [] for c in THETA_PERP_CLASSES}
    classes = {'self'}
    for k, (d, ty) in enumerate(zip(deg, types)):
        j = int(others[k])
        if ty is not None:
            classes.add(ty)
            members[_TYPE_CAT[ty]].append(j)
        if 1 <= d <= _MAX_CLASS_DEGREE:
            members['deg_eq%d' % d].append(j)
            for kk in range(d, _MAX_CLASS_DEGREE + 1):
                members['deg_leq%d' % kk].append(j)
            if ty is None:
                classes.add('deg%d' % d)
    out = np.zeros(len(THETA_PERP_CLASSES))
    done = {}
    for c, js in members.items():
        if not js:
            continue
        key = tuple(sorted(js))
        if key not in done:
            idx = np.array([i] + list(key))
            sv = s[idx]
            try:
                x = np.linalg.solve(K[np.ix_(idx, idx)], sv)
            except np.linalg.LinAlgError:
                x = np.linalg.lstsq(K[np.ix_(idx, idx)], sv, rcond=None)[0]
            done[key] = min(max(1.0 - (var_t - float(sv @ x)) / tau2_self, 0.0), 1.0)
        out[_CAT[c]] = done[key]
    return out, ';'.join(sorted(classes))


# ---- the parental path ---------------------------------------------------------------------------

def _check_mode(fam, kinship):
    if kinship not in KINSHIP_MODES:
        raise ValueError("kinship must be 'expected' or 'realized', got %r" % (kinship,))
    if kinship == 'realized':
        if not isinstance(fam, StructureGraph):
            raise ValueError("kinship='realized' needs a FamilyGraph from a FamilyStructure with "
                             "realized kinship: FamilyGraph.from_structure(fs, realized=...)")
        if fam.realized is None:
            raise ValueError("kinship='realized' needs the realized kinship among genotyped "
                             "rows: FamilyGraph.from_structure(fs, realized=...)")


def structure_plan(fam, probands, *, kinship='expected', degree=3, max_component=MAX_COMPONENT,
                   decompose=True, pcov=True, key='glaive', max_relatives=None):
    """The moment-table plan (a GaussianPlan) of `probands` (sorted distinct genotype rows) on
    a StructureGraph: see the module docstring.  The arguments are those of
    `_gaussian.covariance_plan` (`max_relatives` caps the neighborhood sets), plus `kinship`
    ('expected' or 'realized')."""
    _check_mode(fam, kinship)
    if not isinstance(fam, StructureGraph):
        raise ValueError('structure_plan needs FamilyGraph.from_structure(...)')
    probands = np.asarray(probands, dtype=np.int64).reshape(-1)
    tg = targets_of(fam, probands)
    t = tg.n
    if np.any(tg.slots < 0):
        raise ValueError('a proband has no couple in the FamilyStructure (proband_couple): '
                         'it cannot be a parental target')
    groups = _groups(fam, tg, degree, int(max_component))
    uncapped = _uncapped_sets(groups)
    groups, n_capped = cap_groups(groups, tg.rep, structure_score(fam, tg), max_relatives)
    realized = kinship == 'realized'

    tau2 = np.empty(t)
    var_t = np.empty(t)
    tau2_self = np.empty(t)
    group = np.empty(t, dtype=np.int64)
    solver = np.empty(t, dtype=object)
    by = np.full((t, len(THETA_PERP_CLASSES)), np.nan) if decompose else None
    classes = np.empty(t, dtype=object) if decompose else None
    rep_causes = {c: np.zeros(t, dtype=bool) for c in REPAIR_CAUSES}
    ent_t, ent_n, ent_w = [], [], []
    p_rows, p_cols, p_vals = [], [], []
    n_rel = np.zeros(t)
    eff_n = np.zeros(t)
    n_miss = n_desc = 0
    alpha_min = 1.0
    nb_t, nb_nodes, nb_w = [], [], []

    cid_t = fam.couple_id[tg.couple]
    phis = _group_phis(fam, [obs for obs, _, _ in groups])
    mom = []
    for g, (obs, ts, how) in enumerate(groups):
        mom.append((obs, 2.0 * phis[g], fam.cross(cid_t[ts], fam.row[obs]),
                    fam.couple_cov(cid_t[ts])))
    # expected mode: batched Cholesky by shape; failures (and realized mode) one group at a time
    solved = [None] * len(groups)
    if not realized:
        shape_of = {}
        for g, (_, K, S, _) in enumerate(mom):
            shape_of.setdefault(S.shape, []).append(g)
        for shp, gs in sorted(shape_of.items()):
            Ks = np.stack([mom[g][1] for g in gs])
            Ss = np.stack([mom[g][2] for g in gs])
            try:
                if not (np.isfinite(Ks).all() and np.isfinite(Ss).all()):
                    raise np.linalg.LinAlgError
                np.linalg.cholesky(Ks)
                Bb = np.linalg.solve(Ks, Ss.transpose(0, 2, 1)).transpose(0, 2, 1)
            except np.linalg.LinAlgError:
                continue
            for k, g in enumerate(gs):
                M = mom[g][3]
                v = np.diag(M)
                t2 = v - np.einsum('to,to->t', Bb[k], Ss[k])
                if t2.min() < 0:
                    continue                    # the checked solve records the clip
                solved[g] = (Bb[k], t2, mom[g][1], mom[g][2], None)

    for g, ((obs, ts, how), (obs_n, K, S, M)) in enumerate(zip(groups, mom)):
        Kc = K                                  # expected moments: classes and degrees
        if solved[g] is not None:
            B, t2, Ku, Su, causes = solved[g]
        elif not realized:
            B, t2, causes = _solve_checked(K, S, M)
            Ku, Su = K, S
        else:
            pars = []
            for tt in ts:
                sl = tg.slots[tt]
                sl = sl[(sl >= 0)]
                sl = sl[fam.row[sl] >= 0]
                pars.append(np.searchsorted(obs_n, sl[np.isin(sl, obs_n)]))
            Kr, Sr, Mr, nm, nd = _realize(fam, obs_n, K, S, M, [tg.slots[tt] for tt in ts])
            n_miss += nm
            n_desc += nd
            exact = [(k, int(pars[k][0]), int(pars[k][1])) for k in range(ts.size)
                     if pars[k].size == 2]
            B, t2, Ku, Su, M, alpha, causes = _solve_realized(K, S, Kr, Sr, M, exact, Mr)
            alpha_min = min(alpha_min, alpha)
        if causes is not None:
            for c in REPAIR_CAUSES:
                rep_causes[c][ts] |= causes[c]
        P = M - B @ Su.T
        P = 0.5 * (P + P.T)
        P[np.diag_indices_from(P)] = t2
        rep_pos = np.searchsorted(obs_n, tg.rep[ts])
        v = np.diag(M).copy()
        s_rep = Su[np.arange(ts.size), rep_pos]
        k_rep = Ku[rep_pos, rep_pos]
        tau2[ts] = t2
        var_t[ts] = v
        tau2_self[ts] = v - s_rep ** 2 / k_rep
        group[ts] = g
        solver[ts] = how
        for k, tt in enumerate(ts):
            w = B[k]
            keep = np.abs(w) > _W_EPS
            ent_t.append(np.full(int(keep.sum()), tt))
            ent_n.append(obs_n[keep])
            ent_w.append(w[keep])
            used = np.abs(w) > _N_REL_EPS
            n_rel[tt] = used.sum()
            eff_n[tt] = (w.sum() ** 2) / (np.sum(w ** 2) + 1e-30) if used.any() else 0.0
            if decompose:
                by[tt], classes[tt] = _decompose(fam, obs_n, Kc, Ku, Su[k], int(tg.rep[tt]),
                                                 tg.slots[tt], v[k], tau2_self[tt])
        if pcov:
            if how == 'component':
                r, c = np.meshgrid(ts, ts, indexing='ij')
                p_rows.append(r.ravel())
                p_cols.append(c.ravel())
                p_vals.append(P.ravel())
            else:
                p_rows.append(ts)
                p_cols.append(ts)
                p_vals.append(np.diag(P))
                nb_t.append(int(ts[0]))
                nb_nodes.append(obs_n)
                nb_w.append(B[0])
    n_pairs = n_skipped = 0
    if pcov and len(nb_t) > 1:
        if realized:
            r_, c_, v_, n_skipped = _realized_two_set(fam, tg, degree, nb_t, nb_nodes, nb_w,
                                                      rep_causes, uncapped)
        else:
            r_, c_, v_ = _two_set(fam, tg, degree, nb_t, nb_nodes, nb_w, structure=True,
                                  uncapped=uncapped)
        p_rows += [r_, c_]
        p_cols += [c_, r_]
        p_vals += [v_, v_]
        n_pairs = r_.size

    if ent_t:
        et, en, ew = np.concatenate(ent_t), np.concatenate(ent_n), np.concatenate(ent_w)
    else:
        et, en, ew = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))
    idx, rows, w = node_entries(fam, en, ew)
    rows_u, W = assemble(t, et[idx], rows, w)
    theta, theta_perp = accuracy(tau2, var_t, tau2_self)
    pc = None
    if pcov:
        pc = sp.csr_matrix((np.concatenate(p_vals) if p_vals else np.zeros(0),
                            (np.concatenate(p_rows) if p_rows else np.zeros(0, np.int64),
                             np.concatenate(p_cols) if p_cols else np.zeros(0, np.int64))),
                           shape=(t, t))
        pc.sort_indices()
    sl = tg.slots[tg.target]
    status = np.where((sl >= 0) & fam.genotyped[np.maximum(sl, 0)], 0, 1).astype(np.int8)
    rep_row = fam.row[tg.rep]
    tid = np.where(tg.couple >= 0, np.char.add('c', rep_row.astype(str)),
                   np.char.add('p', rep_row.astype(str)))
    n_nb = int(np.sum(solver == 'neighborhood'))
    cp = fam.couples()
    unori = int(np.sum((tg.couple >= 0) & ~fam.oriented[np.maximum(tg.couple, 0)])) if cp.n else 0
    diag = {'path': 'moments', 'kinship': kinship, 'n_groups': len(groups),
            'max_group_obs': int(max((g_[0].size for g_ in groups), default=0)),
            'n_targets_neighborhood': n_nb,
            'degree': None if degree is None else int(degree),
            'n_targets_unoriented': unori,
            'repairs': {c: int(rep_causes[c].sum()) for c in REPAIR_CAUSES},
            'repair_targets': {c: tid[rep_causes[c]][:_REPAIR_IDS].tolist()
                               for c in REPAIR_CAUSES if rep_causes[c].any()}}
    if realized:
        diag.update(realized_missing_pairs=n_miss, realized_descendants=n_desc,
                    realized_alpha_min=float(alpha_min))
        if n_skipped:
            diag['pcov_offdiag_skipped_repaired'] = int(n_skipped)
    diag.update(_solver_diagnostics(groups, max_relatives, n_capped, n_pairs))
    return GaussianPlan(
        key=key, rows=rows_u, W=W, probands=probands, target=tg.target, theta=theta,
        theta_perp=theta_perp, tau2=tau2, status=status, var_target=var_t,
        n_relatives=n_rel, eff_n_relatives=eff_n, target_ids=tid, weights='blup', pcov=pc,
        diagnostics=diag, slots=tg.slots, rep=tg.rep, rep_row=rep_row, group=group,
        solver=solver.astype(str), tau2_self=tau2_self, theta_perp_by=by,
        classes=None if classes is None else classes.astype(str))


def _realized_two_set(fam, tg, degree, nb_t, nb_nodes, nb_w, rep_causes, uncapped=None):
    r"""Realized-mode two-set P between neighborhood targets (`_neighborhood`), pair by pair
    on the union $U=A_t\cup A_{t'}$: the realized $K_{UU}$, the $s$ of both targets and
    their $M$ (`_realize`), then
    $P_{tt'}=M_{tt'}-w_t^\top s_{t'}-w_{t'}^\top s_t+w_t^\top K w_{t'}$.  A pair with a
    target whose own solve was repaired is skipped (its weights are not those of the realized
    moments).  Returns (rows, cols, values, number skipped)."""
    ts = np.asarray(nb_t, dtype=np.int64)
    a, b = _nb_pairs(fam, tg, degree, ts, uncapped)
    repaired = np.zeros(tg.n, dtype=bool)
    for c in REPAIR_CAUSES:
        repaired |= rep_causes[c]
    cid = fam.couple_id[tg.couple[ts]]
    keep = ~(repaired[ts[a]] | repaired[ts[b]])
    vals = np.empty(int(keep.sum()))
    for j, (x, y) in enumerate(zip(a[keep], b[keep])):
        U = np.union1d(nb_nodes[x], nb_nodes[y])
        Kb = 2.0 * fam.kinship(U[:, None], U[None, :])
        Sb = fam.cross(cid[[x, y]], fam.row[U])
        M = fam.couple_cov(cid[[x, y]])
        pr = []
        for z in (x, y):
            sl = tg.slots[ts[z]]
            sl = sl[(sl >= 0)]
            sl = sl[(fam.row[sl] >= 0) & np.isin(sl, nb_nodes[z])]
            pr.append(np.searchsorted(U, sl))
        Kr, Sr, M, _, _ = _realize(fam, U, Kb, Sb, M, [tg.slots[ts[z]] for z in (x, y)])
        Kr = 0.5 * (Kr + Kr.T)
        exact = [(k, int(pr[k][0]), int(pr[k][1])) for k in range(2) if pr[k].size == 2]
        Sr, M = _exact_moments(Kr, Sr, M, exact)
        wx = np.zeros(U.size)
        wy = np.zeros(U.size)
        wx[np.searchsorted(U, nb_nodes[x])] = nb_w[x]
        wy[np.searchsorted(U, nb_nodes[y])] = nb_w[y]
        vals[j] = M[0, 1] - wx @ Sr[1] - wy @ Sr[0] + wx @ Kr @ wy
    return ts[a[keep]], ts[b[keep]], vals, int((~keep).sum())


# ---- lin: realized mode --------------------------------------------------------------------------

def realized_set_solve(fam, mother, father, indptr, nodes):
    """lin's BLUP solve in realized mode: for each target (couple `mother[t]`, `father[t]`,
    nodes of a StructureGraph) and its conditioning set `nodes[indptr[t]:indptr[t+1]]`, the
    realized moments and the Mendel-bound repair of the module docstring.  Returns (w (entries,),
    tau2 (T,), v_t, tau2_self, repairs cause -> target indices, diagnostics)."""
    _check_mode(fam, 'realized')
    T = indptr.size - 1
    cid = fam.table_couple(mother, father)
    v_t = np.full(T, np.nan)
    ok = cid >= 0
    v_t[ok] = fam.couple_var(cid[ok])[0]
    tau2_self = np.full(T, np.nan)
    tau2 = np.full(T, np.nan)
    w = np.zeros(nodes.size)
    cp = fam.couples()
    couple_of = {(int(a), int(b)): c for c, (a, b) in enumerate(zip(cp.mother, cp.father))}
    rep = {c: [] for c in REPAIR_CAUSES}
    n_miss = n_desc = 0
    for t in range(T):
        N = nodes[indptr[t]:indptr[t + 1]]
        if not N.size or cid[t] < 0:
            continue
        Kb = 2.0 * fam.kinship(N[:, None], N[None, :])
        Sb = fam.cross([cid[t]], fam.row[N])
        M = np.array([[v_t[t]]])
        c = couple_of.get((int(mother[t]), int(father[t])), -1)
        kids_all = (np.intersect1d(N, cp.children_of(c)) if c >= 0
                    else np.zeros(0, dtype=np.int64))
        par = np.array([x for x in (mother[t], father[t]) if fam.row[x] >= 0 and x in N],
                       dtype=np.int64)
        pars = [np.searchsorted(N, par)]
        Kr, Sr, Mr, nm, nd = _realize(fam, N, Kb, Sb, M, [np.array([mother[t], father[t]])])
        n_miss += nm
        n_desc += nd
        exact = [(0, int(pars[0][0]), int(pars[0][1]))] if pars[0].size == 2 else []
        B, t2, Ku, Su, Mu, _, causes = _solve_realized(Kb, Sb, Kr, Sr, M, exact, Mr)
        w[indptr[t]:indptr[t + 1]] = B[0]
        tau2[t] = t2[0]
        v_t[t] = Mu[0, 0]
        if kids_all.size:
            i = int(np.searchsorted(N, kids_all[0]))
            tau2_self[t] = v_t[t] - Su[0, i] ** 2 / Ku[i, i]
        for c in REPAIR_CAUSES:
            if causes[c][0]:
                rep[c].append(t)
    repairs = {c: np.asarray(v, dtype=np.int64) for c, v in rep.items()}
    return w, tau2, v_t, tau2_self, repairs, {'realized_missing_pairs': n_miss,
                                              'realized_descendants': n_desc}


# ---- lin: soft pair membership -------------------------------------------------------------------

def _class_mask(pd, kind, lo, hi, exclude_parent):
    """Pair types of a lin class: 'FS' full sibs, 'deg' degrees lo..hi, 'leq' full sibs and
    degrees lo..hi (lin_leqK: lo = 2, D-0154)."""
    if kind == 'FS':
        return pd['code'] == _FS
    m = (pd['deg'] >= lo) & (pd['deg'] <= hi)
    if kind == 'leq':
        m = m | (pd['code'] == _FS)
    return m & (pd['code'] != _PARENT) if exclude_parent else m


def soft_relatives(fam, rows, kind, lo, hi, exclude_parent=True):
    """Soft membership of the pair table: for each genotype row in `rows`, its relatives of the
    class (kind 'FS', 'deg' with degrees lo..hi, or 'leq' full sibs and degrees lo..hi; with exclude_parent, the mass of the type
    "is the row's parent" does not count) and their membership probability.  Returns (indptr
    over rows, relative rows, P)."""
    pd = fam.pair_dist
    rows = np.asarray(rows, dtype=np.int64).ravel()
    if np.unique(rows).size != rows.size:
        raise ValueError('soft_relatives: rows must be distinct')
    m = _class_mask(pd, kind, lo, hi, exclude_parent) & (pd['p'] > 0)
    q, l_, p = pd['q'][m], pd['l'][m], pd['p'][m]
    o = np.argsort(rows, kind='stable')
    rs = rows[o]
    pos = np.minimum(np.searchsorted(rs, q), max(rs.size - 1, 0))
    hit = (rs[pos] == q) if rs.size else np.zeros(q.size, bool)
    own, rel, pv = o[pos[hit]].astype(np.int64), l_[hit], p[hit]
    # sum over types per (owner, relative)
    key = own.astype(np.int64) * max(fam.n_rows, 1) + rel
    uk, inv = np.unique(key, return_inverse=True)
    psum = np.bincount(inv.ravel(), weights=pv, minlength=uk.size)
    own_u, rel_u = uk // max(fam.n_rows, 1), uk % max(fam.n_rows, 1)
    indptr = np.concatenate([[0], np.cumsum(np.bincount(own_u, minlength=rows.size))])
    return indptr.astype(np.int64), rel_u.astype(np.int64), np.minimum(psum, 1.0)


def soft_equal_plan(fam, probands, kind, lo, hi, label):
    r"""lin with equal weights and soft membership (module docstring): one target per proband,
    W = the membership probabilities (the proband 1), mode 'renormalized'.  Accuracies of the
    complete-data estimator $w=P/\sum P$ on the expected kinship,
    $\tau^2=V_T-2w^\top s+w^\top Kw$."""
    probands = np.asarray(probands, dtype=np.int64).reshape(-1)
    p = probands.size
    pp = fam.parents_of(probands)
    indptr, rel, P = soft_relatives(fam, probands, kind, lo, hi)
    owner = np.repeat(np.arange(p), np.diff(indptr))
    par = (rel == pp.mother_row[owner]) | (rel == pp.father_row[owner]) | (rel == probands[owner])
    keep = ~par
    owner, rel, P = owner[keep], rel[keep], P[keep]
    tgt = np.concatenate([np.arange(p), owner])
    rws = np.concatenate([probands, rel])
    wts = np.concatenate([np.ones(p), P])
    o = np.lexsort((rws, tgt))
    tgt, rws, wts = tgt[o], rws[o], wts[o]
    sizes = np.bincount(tgt, minlength=p)
    if p and sizes.min() < 2:
        raise ValueError("%s needs a genotyped relative of the class (besides a parent) for "
                         "every proband; give the probands covers() selects, or use a "
                         "cascade" % label)
    rows_u, W = assemble(p, tgt, rws, wts)
    tab = getattr(fam, 'table_couple', None)
    if tab is not None:
        cid = tab(pp.mother, pp.father)
        v_t, tau2_self = np.full(p, np.nan), np.full(p, np.nan)
        if (cid >= 0).any():
            v_t[cid >= 0], tau2_self[cid >= 0] = fam.couple_var(cid[cid >= 0])
    else:
        cid = None
        v_t, tau2_self, _ = parent_moments(fam, pp.mother, pp.father)
    tau2 = np.full(p, np.nan)
    eff = np.zeros(p)
    ptr = np.concatenate([[0], np.cumsum(sizes)])
    for k in range(p):
        r = rws[ptr[k]:ptr[k + 1]]
        w = wts[ptr[k]:ptr[k + 1]]
        w = w / w.sum()
        eff[k] = w.sum() ** 2 / np.sum(w ** 2)
        if pp.mother[k] < 0 or pp.father[k] < 0:
            continue
        nd = fam.row_node[r]
        if cid is not None:
            if cid[k] < 0:
                continue
            s = fam.cross([cid[k]], r)[0]
        else:
            s = fam.kinship(pp.mother[k], nd) + fam.kinship(pp.father[k], nd)
        K = 2.0 * fam.kinship(nd[:, None], nd[None, :])
        tau2[k] = v_t[k] - 2.0 * w @ s + w @ K @ w
    theta, theta_perp = accuracy(tau2, v_t, tau2_self)
    status = np.where(pp.status >= 0, 1, -1).astype(np.int8)
    return LinearPlan(
        key=label, rows=rows_u, W=W, probands=probands, target=np.arange(p), theta=theta,
        theta_perp=theta_perp, tau2=tau2, var_target=v_t, status=status,
        n_relatives=sizes.astype(np.float64), eff_n_relatives=eff,
        target_ids=np.array(['p%d' % r for r in probands]), mode='renormalized',
        weights='equal', diagnostics={'weights': 'equal', 'membership': 'soft'})


# ---- the pedigree-set path: members and the per-SNP mixture variance -----------------------------

def member_plans(ens, probands, **kw):
    """Per-member plans of a FamilyEnsemble for `probands` (one target per proband): a list,
    per component, of (proband positions, union rows U, [(pi_k, W_k (p_c, |U|) dense,
    tau2_k (p_c,))]).  A proband missing from a member is a lone person there ($W=\tfrac12$
    on its own row, $\tau^2=\tfrac14$).  `kw` goes to `covariance_plan`."""
    from ._gaussian import covariance_plan
    probands = np.asarray(probands, dtype=np.int64).reshape(-1)
    comp_of = ens.row_component[probands]
    if np.any(comp_of < 0):
        raise ValueError('a proband is in no member of the ensemble')
    out = []
    for c in np.unique(comp_of):
        pi = np.flatnonzero(comp_of == c)
        pc = probands[pi]
        per = []
        for k in np.flatnonzero(ens.component == c):
            g = ens.graphs[k]
            inn = g.row_node[pc] >= 0
            Wd, t2 = {}, np.full(pc.size, 0.25)
            if inn.any():
                pl = covariance_plan(g, pc[inn], decompose=False, pcov=False, **kw)
                Wp = pl.W.tocsr()
                for j, pr in enumerate(np.flatnonzero(inn)):
                    t = pl.target[j]
                    s = slice(Wp.indptr[t], Wp.indptr[t + 1])
                    Wd[pr] = (pl.rows[Wp.indices[s]], Wp.data[s])
                    t2[pr] = pl.tau2[t]
            for pr in np.flatnonzero(~inn):
                Wd[pr] = (np.array([pc[pr]]), np.array([0.5]))
            per.append((float(ens.weights[k]), Wd, t2))
        U = np.unique(np.concatenate([Wd[j][0] for _, Wd, _ in per for j in range(pc.size)]))
        mem = []
        for wk, Wd, t2 in per:
            Wk = np.zeros((pc.size, U.size))
            for j in range(pc.size):
                r, v = Wd[j]
                Wk[j, np.searchsorted(U, r)] += v
            mem.append((wk, Wk, t2))
        out.append((pi, U, mem))
    return out


def mixture_variance(ens, probands, G, freq=None, **kw):
    r"""Per-SNP mixture mean and variance of the mean parents of `probands` over the pedigree
    sets of a FamilyEnsemble (design 8.3):
    $$\bar t_j=\sum_k\pi_k\hat t_{kj},\qquad
    \tau^2_{{\rm mix},j}=\sigma_j^2\sum_k\pi_k\tau^2_k+\sum_k\pi_k(\hat t_{kj}-\bar t_j)^2,$$
    with $\hat t_k=\mu+W_k(g-\mu)$ member $k$'s BLUP (missing calls filled with $\mu=2p$) and
    $\sigma_j^2=2p_j(1-p_j)$.  The single locus's update of the pedigree weights is ignored.

    G     (n_rows, m) dense dosages of A1 (NaN = missing)
    freq  (m,) A1 frequencies (default: in-sample over the called entries of G)

    Returns (t_bar (p, m), var (p, m)) on the mean-parent scale (0..2)."""
    probands = np.asarray(probands, dtype=np.int64).reshape(-1)
    G = np.asarray(G, dtype=np.float64)
    if freq is None:
        with np.errstate(invalid='ignore'):
            freq = np.nanmean(G, axis=0) / 2.0
    freq = np.asarray(freq, dtype=np.float64)
    mu = 2.0 * freq
    sig2 = 2.0 * freq * (1.0 - freq)
    m = G.shape[1]
    tbar = np.empty((probands.size, m))
    var = np.empty((probands.size, m))
    for pi, U, mem in member_plans(ens, probands, **kw):
        X = G[U] - mu[None, :]
        X = np.where(np.isfinite(X), X, 0.0)
        hats = [(wk, mu[None, :] + Wk @ X, t2) for wk, Wk, t2 in mem]
        tb = sum(wk * h for wk, h, _ in hats)
        within = sum(wk * t2 for wk, _, t2 in hats)
        between = sum(wk * (h - tb) ** 2 for wk, h, _ in hats)
        tbar[pi] = tb
        var[pi] = within[:, None] * sig2[None, :] + between
    return tbar, var
