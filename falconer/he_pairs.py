r"""Haseman-Elston regression over a set of pairs, with pair-level regressors.

    from falconer import he
    res = he.fit_pairs([R_oo, R_pp, R_op], y, X)                   # sparse (or dense) matrices
    res = he.fit_pairs({'D_TT': (i, x, d_tt), 'D_UT': (i, x, d_ut)}, y, pairs=focal,
                       groups=family)                               # a pair table, D-0190 pairs
    res.get('var', 'D_TT'), res.get('intercept'), res.get('var_e'), res.loo

Model and estimator
-------------------
For a set of pairs of distinct people and K pair-level regressors x_k,ij (the entries of K
symmetric relationship matrices, or columns of a pair table),

    E[r_i r_j]  =  b_0 + sum_k b_k x_k,ij        for every pair {i, j} in the set,

where r = P y is the phenotype residualized on the covariates (an intercept is added unless
add_intercept=False).  The b_k are estimated by least squares over the pairs of the set, one
equation per unordered pair, with the intercept b_0.  This is the classic cross-product
Haseman-Elston regression with an intercept.  The intercept makes the slopes invariant to
adding a constant to a regressor over the set, so the regressors need not be centered (the
mean kinship K0 of RDR-IBD drops out; its scale factor 1 / (1 - K0) does not).  It also
absorbs the small common shift of E[r_i r_j] that residualization causes (of order var(y) /
n), which `falconer.he.fit` instead handles exactly through the projection; the two agree
to that order.

**Regressors.**  A matrix (dense, or any scipy.sparse format) lists the value of every pair;
entries it does not store are zero.  A pair table is a triple (i, x, values) of row indices
into y and the pair's value, one row per unordered pair (i != x, no pair twice); pairs it
does not list are zero.  Several components can mix the two forms; their stored pairs are
merged.  Only the upper triangle of a matrix is read; a matrix that is not symmetric is an
error.

**The set of pairs** (`pairs=`):

* None (default): all pairs of distinct people among the individuals used;
* a boolean (n,) `focal` mask: the pairs with at least one focal member (design D-0190 (2):
  "pairs with at least one covered member"), the others being partners only;
* 'listed': only the pairs some regressor stores (a pair table's rows);
* (i, x): an explicit list of pairs.

For None and a focal mask the pairs with all regressors zero are never listed: their count
and the sum of their products r_i r_j have closed forms in per-person sums, so the cost is
O(n + stored pairs) whatever the size of the set.

`exclude_within=labels` removes from the set the pairs whose two members share a label (for
example the pairs within one extended family).  The labels must nest within the jackknife
units (each label in one block); by default the units are those labels.

Variance terms
--------------
`var_y` is the residual variance r'r / (n - c), c the covariate columns.  With the diagonal
d_k of every regressor known (a matrix's own diagonal; for a pair table, `diag=`), the error
variance is var_e = var_y - sum_k b_k mean(d_k) - b_0 (NaN otherwise).  `var` holds the K
slopes followed by var_e, the layout of `falconer.he.HEResult`, so `falconer.rdr.fit` can
use this fit for sparse matrices.

Standard errors
---------------
Every pair that shares a person is correlated with the others, so least-squares errors over
pairs are wrong.  Both methods account for it:

* se='jackknife': delete-one-block jackknife over blocks of **individuals**.  Deleting
  a block removes every pair with a member in it (from the stored sums and from the closed
  forms), with the full-sample residuals kept, as `falconer.he.fit` does.  Blocks are
  contiguous runs of individuals, whole groups (`groups=`, e.g. families), by default placed
  in blocks by `falconer.relreg.assign_blocks` ('hash': crc32 of the label mod n_blocks), so
  that the delete-one-block values line up with those of `falconer.sibreg` / `relreg` fits
  on the same labels and can be combined with them; or given directly (an integer array).
  The delete-one-block values of every estimate are kept (`loo`).
* se='sandwich' (default): the Gaussian sandwich.  Each normal-equation sum is a quadratic form
  h_a = r'C_a r (C_a = half the symmetric matrix of the a-th regressor on the set; the
  intercept's is the indicator of the set), and for Gaussian r with covariance W = P V P,
  cov(h_a, h_b) = 2 tr(C_a W C_b W), with V the fitted model (the slopes on the stored
  pairs, var_y on the diagonal).  The traces come from n_probes Rademacher probes (default
  200, fixed seed), or exactly (n_probes=0, dense, small n only).  The jackknife values are
  computed as well (`loo`, `cov_jackknife`), for combinations with other jackknifed fits.

As for `falconer.he.fit`, the jackknife of a pair statistic tends to overstate the SE where
pair-level noise dominates (weak relatedness); the sandwich assumes a Gaussian phenotype.

Scale: everything is O(n + stored pairs) except the sandwich probes, which cost
O(n_probes (K + 2)^2 stored pairs).  The stored pairs are held in memory (indices and K
values per pair).
"""
import time
from dataclasses import dataclass, field

import numpy as np

from .results import Result

__all__ = ['HEPairsResult', 'SparseGRMs', 'fit_pairs', 'table_regressors', 'group_matrix',
           'sibling_matrix']

_EXACT_SANDWICH_MAX_N = 6000


def _sparse():
    import scipy.sparse as sp
    return sp


def _issparse(M):
    try:
        return _sparse().issparse(M)
    except ImportError:          # pragma: no cover
        return False


@dataclass
class HEPairsResult(Result):
    """The result of `fit_pairs`.

    table() estimates:
        var[<component>]    the slope of the residual products on each regressor
        var_e               var_y - sum_k var[k] mean(diag_k) - intercept (NaN without the
                            diagonals)
        var_y               residual variance of the phenotype
        intercept           the products' expectation at zero regressors
    `var` / `var_se` / `cov` hold the K slopes and var_e (the layout of he.HEResult);
    `estimates` / `estimates_cov` hold [intercept, slopes, var_y, var_e]; `loo` their
    delete-one-block values (B, K + 3); `jackknife` the (B, K + 1) delete-one-block values
    of `var` (as he.HEResult)."""
    components: list
    covariates: list
    n: int
    n_pairs: int
    n_stored: int
    pair_set: str
    var: np.ndarray
    var_se: np.ndarray
    cov: np.ndarray
    intercept: float
    intercept_se: float
    var_y: float
    var_y_se: float
    se_method: str
    estimates: np.ndarray = None
    estimates_cov: np.ndarray = None
    cov_jackknife: np.ndarray = None
    cov_sandwich: np.ndarray = None
    n_blocks: int = 0
    block_method: str = None
    loo: np.ndarray = field(default=None, repr=False)
    jackknife: np.ndarray = field(default=None, repr=False)
    se_probes: int = 0
    se_seed: int = None
    block: np.ndarray = field(default=None, repr=False)          # (n,) block of each individual used
    individuals: np.ndarray = field(default=None, repr=False)    # rows of the input used

    _dict_exclude = ('loo', 'jackknife', 'block', 'individuals')

    @property
    def var_e(self):
        return float(self.var[-1])

    @property
    def var_e_se(self):
        return float(self.var_se[-1])

    def _params(self):
        K = len(self.components)
        for i, nm in enumerate(self.components):
            yield 'var', nm, (), self.var[i], self.var_se[i]
        yield 'var_e', None, (), self.var[K], self.var_se[K]
        yield 'var_y', None, (), self.var_y, self.var_y_se
        yield 'intercept', None, (), self.intercept, self.intercept_se


class SparseGRMs(object):
    """A list of K symmetric (n, n) scipy.sparse relationship matrices with names, with the few
    methods `falconer.rdr.fit` uses (K, n, names, subset, symv).  `fit_pairs` accepts it as
    `regressors`."""

    def __init__(self, mats, names=None):
        sp = _sparse()
        self.mats = [sp.csr_matrix(M, dtype=np.float64) for M in mats]
        if not self.mats:
            raise ValueError('no matrices')
        n = self.mats[0].shape[0]
        for M in self.mats:
            if M.shape != (n, n):
                raise ValueError('every matrix must be (n, n) with the same n')
        self.n, self.K = n, len(self.mats)
        self.names = ['grm%d' % (k + 1) for k in range(self.K)] if names is None else [str(v) for v in names]
        if len(self.names) != self.K:
            raise ValueError('names must name each matrix')

    def subset(self, idx):
        idx = np.asarray(idx)
        return SparseGRMs([M[idx][:, idx] for M in self.mats], self.names)

    def symv(self, k, A):
        return np.asarray(self.mats[k] @ np.asarray(A, dtype=np.float64))


def table_regressors(i, x, columns):
    """{name: (i, x, values)} from one pair table: the row indices i, x (one row per unordered
    pair) and a mapping of column name to (n_pairs,) values (a dict, or a pandas DataFrame
    with the columns to use)."""
    i = np.asarray(i)
    x = np.asarray(x)
    return {str(k): (i, x, np.asarray(columns[k], dtype=np.float64)) for k in columns}


def group_matrix(labels, *, diag=1.0):
    """Sparse (n, n) indicator of pairs with the same label (diagonal `diag`; None / NaN /
    negative integer labels belong to no group): a sibship, household or mate-pair component."""
    sp = _sparse()
    lab = np.asarray(labels, dtype=object)
    n = len(lab)
    ok = np.array([not (v is None or (isinstance(v, float) and np.isnan(v))
                        or (isinstance(v, (int, np.integer)) and v < 0)) for v in lab], dtype=bool)
    rows, cols = [], []
    if ok.any():
        import pandas as pd
        code = pd.factorize(lab[ok])[0]
        idx = np.flatnonzero(ok)
        order = np.argsort(code, kind='stable')
        code_s, idx_s = code[order], idx[order]
        starts = np.flatnonzero(np.r_[True, code_s[1:] != code_s[:-1]])
        ends = np.r_[starts[1:], len(code_s)]
        for a, b in zip(starts, ends):
            if b - a < 2:
                continue
            m = idx_s[a:b]
            r_, c_ = np.meshgrid(m, m, indexing='ij')
            off = r_ != c_
            rows.append(r_[off])
            cols.append(c_[off])
    r = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    c = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
    M = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()
    if diag:
        M = M + float(diag) * sp.identity(n, format='csr')
    return M


def sibling_matrix(mother, father, *, diag=1.0):
    """Sparse (n, n) indicator of full siblings (the same two known parents), diagonal `diag`.
    mother, father: (n,) parent labels (row indices, IDs, ...; None / NaN / negative = unknown)."""
    mo = np.asarray(mother, dtype=object)
    fa = np.asarray(father, dtype=object)

    def known(v):
        return not (v is None or (isinstance(v, float) and np.isnan(v))
                    or (isinstance(v, (int, np.integer)) and v < 0))
    lab = np.array([(str(a), str(b)) if known(a) and known(b) else None for a, b in zip(mo, fa)],
                   dtype=object)
    lab = np.array([None if v is None else '%s|%s' % v for v in lab], dtype=object)
    return group_matrix(lab, diag=diag)


# ---------------------------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------------------------

def _is_triple(v):
    return (isinstance(v, (tuple, list)) and len(v) == 3 and np.ndim(v[0]) == 1 and np.ndim(v[1]) == 1
            and not _issparse(v[0]))


def _components(regressors, names):
    """[(name, spec)], spec a matrix (dense / sparse) or a triple (i, x, values)."""
    if isinstance(regressors, SparseGRMs):
        items = list(zip(regressors.names, regressors.mats))
        if names is not None:
            items = [(str(nm), m) for nm, (_, m) in zip(names, items)]
    elif isinstance(regressors, dict):
        items = [(str(k), v) for k, v in regressors.items()]
    elif _is_triple(regressors):
        items = [('x1', regressors)]
    elif _issparse(regressors) or (isinstance(regressors, np.ndarray) and regressors.ndim == 2):
        items = [('grm1', regressors)]
    else:
        items = [('grm%d' % (k + 1), v) for k, v in enumerate(regressors)]
    if names is not None:
        names = [str(v) for v in names]
        if len(names) != len(items):
            raise ValueError('names must name each regressor (%d), got %d' % (len(items), len(names)))
        items = [(nm, v) for nm, (_, v) in zip(names, items)]
    if not items:
        raise ValueError('no regressors')
    if len({nm for nm, _ in items}) != len(items):
        raise ValueError('the regressor names must be distinct: %s' % [nm for nm, _ in items])
    return items


def _upper(spec, n, name):
    """(row, col, val, diag or None) of one component: row < col, unique pairs, nonzero."""
    sp = _sparse()
    if _is_triple(spec):
        i = np.asarray(spec[0])
        x = np.asarray(spec[1])
        v = np.asarray(spec[2], dtype=np.float64).reshape(-1)
        if not (len(i) == len(x) == len(v)):
            raise ValueError('%s: i, x and values must have the same length' % name)
        if i.dtype.kind not in 'iu' or x.dtype.kind not in 'iu':
            if len(i) and not (np.all(np.equal(np.mod(i, 1), 0)) and np.all(np.equal(np.mod(x, 1), 0))):
                raise ValueError('%s: i and x must be integer row indices' % name)
            i, x = i.astype(np.int64), x.astype(np.int64)
        if len(i) and (min(i.min(), x.min()) < 0 or max(i.max(), x.max()) >= n):
            raise ValueError('%s: row indices must lie in [0, %d)' % (name, n))
        if np.any(i == x):
            raise ValueError('%s: a pair table lists pairs of distinct people (i == x found)' % name)
        if not np.all(np.isfinite(v)):
            raise ValueError('%s: values must be finite (0 for no value)' % name)
        r, c = np.minimum(i, x).astype(np.int64), np.maximum(i, x).astype(np.int64)
        key = r * n + c
        if len(np.unique(key)) < len(key):
            raise ValueError('%s: a pair is listed twice (list each unordered pair once)' % name)
        return r, c, v, None
    M = spec
    if _issparse(M):
        M = sp.csr_matrix(M, dtype=np.float64)
    else:
        M = np.asarray(M, dtype=np.float64)
        if M.ndim != 2:
            raise ValueError('%s: a matrix must be (n, n)' % name)
    if M.shape != (n, n):
        raise ValueError('%s: the matrix must be (%d, %d), got %s' % (name, n, n, M.shape))
    if _issparse(M):
        D = M - M.T
        scale = abs(M).max() if M.nnz else 0.0
        if D.nnz and abs(D).max() > 1e-6 * max(scale, 1e-300):
            raise ValueError('%s: the matrix is not symmetric' % name)
        d = np.asarray(M.diagonal(), dtype=np.float64)
        U = sp.triu(M, k=1).tocoo()
        U.sum_duplicates()
        keep = U.data != 0
        return U.row[keep].astype(np.int64), U.col[keep].astype(np.int64), U.data[keep], d
    if not np.all(np.isfinite(M)):
        raise ValueError('%s: the matrix must be finite' % name)
    if np.abs(M - M.T).max() > 1e-6 * max(np.abs(M).max(), 1e-300):
        raise ValueError('%s: the matrix is not symmetric' % name)
    r, c = np.triu_indices(n, k=1)
    v = M[r, c]
    keep = v != 0
    return r[keep].astype(np.int64), c[keep].astype(np.int64), v[keep], np.diag(M).copy()


def _diag_arg(diag, names, n):
    """{name: (n,) diagonal or None} from the diag= argument."""
    out = {nm: None for nm in names}
    if diag is None:
        return out
    if isinstance(diag, dict):
        items = diag.items()
    elif isinstance(diag, (list, tuple)):
        if len(diag) != len(names):
            raise ValueError('diag as a list needs one entry per regressor (%d)' % len(names))
        items = zip(names, diag)
    else:                                   # a number or an (n,) array for every regressor
        items = [(nm, diag) for nm in names]
    for nm, v in items:
        nm = str(nm)
        if nm not in out:
            raise ValueError('diag names an unknown regressor %r' % nm)
        if v is None:
            continue
        a = np.asarray(v, dtype=np.float64)
        out[nm] = np.full(n, float(a)) if a.ndim == 0 else a.reshape(-1)
        if out[nm].shape != (n,):
            raise ValueError('diag[%s] must be a number or one value per individual (%d)' % (nm, n))
    return out


def _labels_codes(labels, n, what):
    import pandas as pd
    lab = np.asarray(labels)
    if lab.shape != (n,):
        raise ValueError('%s must have one label per individual (%d), got shape %s' % (what, n, lab.shape))
    obj = lab.astype(object)
    miss = np.array([v is None or (isinstance(v, float) and np.isnan(v)) for v in obj], dtype=bool)
    code = np.full(n, -1, dtype=np.int64)
    if (~miss).any():
        code[~miss] = pd.factorize(obj[~miss])[0]
    top = int(code.max()) + 1 if n else 0
    code[miss] = top + np.arange(int(miss.sum()))          # a missing label: a group of its own
    return code, miss


# ---------------------------------------------------------------------------------------------
# closed forms for the pairs no regressor stores
# ---------------------------------------------------------------------------------------------

def _pairsum_parts(r, g, w=None):
    """(count, sum of r_i r_j) over the pairs i < j of the individuals with weight w (default
    all) that have at least one member with g = False (g: not focal)."""
    w = np.ones(len(r), dtype=bool) if w is None else w
    rr = r[w]
    gg = g[w]
    n_, ng = float(len(rr)), float(gg.sum())
    S, Q = rr.sum(), (rr * rr).sum()
    Sg, Qg = rr[gg].sum(), (rr[gg] ** 2).sum()
    cnt = n_ * (n_ - 1) / 2 - ng * (ng - 1) / 2
    sp_ = 0.5 * (S * S - Q) - 0.5 * (Sg * Sg - Qg)
    return cnt, sp_


def _group_parts(r, g, code, n_codes):
    """Per group: (count, sum of products) of its within-group pairs in the set."""
    cnt_n = np.bincount(code, minlength=n_codes).astype(float)
    cnt_g = np.bincount(code, weights=g.astype(float), minlength=n_codes)
    S = np.bincount(code, weights=r, minlength=n_codes)
    Q = np.bincount(code, weights=r * r, minlength=n_codes)
    Sg = np.bincount(code, weights=r * g, minlength=n_codes)
    Qg = np.bincount(code, weights=r * r * g, minlength=n_codes)
    cnt = cnt_n * (cnt_n - 1) / 2 - cnt_g * (cnt_g - 1) / 2
    s = 0.5 * (S * S - Q) - 0.5 * (Sg * Sg - Qg)
    return cnt, s


def _block_complement(r, g, block, B):
    """For each block b: (count, sum of products) of the set's pairs with no member in b."""
    n_all = float(len(r))
    nb = np.bincount(block, minlength=B).astype(float)
    gb = np.bincount(block, weights=g.astype(float), minlength=B)
    S, Q = r.sum(), (r * r).sum()
    Sg, Qg = (r * g).sum(), (r * r * g).sum()
    Sb = np.bincount(block, weights=r, minlength=B)
    Qb = np.bincount(block, weights=r * r, minlength=B)
    Sgb = np.bincount(block, weights=r * g, minlength=B)
    Qgb = np.bincount(block, weights=r * r * g, minlength=B)
    ng = float(g.sum())
    n1, ng1 = n_all - nb, ng - gb
    cnt = n1 * (n1 - 1) / 2 - ng1 * (ng1 - 1) / 2
    s = 0.5 * ((S - Sb) ** 2 - (Q - Qb)) - 0.5 * ((Sg - Sgb) ** 2 - (Qg - Qgb))
    return cnt, s


# ---------------------------------------------------------------------------------------------
# the fit
# ---------------------------------------------------------------------------------------------

def _blocks_of(n, groups, blocks, n_blocks, say):
    """(block per individual (n,), B, method)."""
    from .he import _blocks
    if blocks is not None and not isinstance(blocks, str):
        blk = np.asarray(blocks)
        if blk.shape != (n,) or blk.dtype.kind not in 'iu':
            raise ValueError('blocks must be "hash", "contiguous" or one integer block per individual (%d)' % n)
        if n and blk.min() < 0:
            raise ValueError('block numbers must be non-negative')
        B = max(int(blk.max()) + 1 if n else 0, int(n_blocks) if n_blocks else 0)
        if B < 2:
            raise ValueError('the jackknife needs at least two blocks')
        return blk.astype(np.int64), B, 'given'
    method = blocks if blocks is not None else ('hash' if groups is not None else 'contiguous')
    if method == 'hash':
        if groups is None:
            raise ValueError("blocks='hash' places groups (families) in blocks: give groups=")
        from .relreg import assign_blocks
        B = int(n_blocks)
        return assign_blocks(groups, n_blocks=B, method='hash'), B, 'hash'
    if method == 'contiguous':
        blk = _blocks(n, n_blocks, groups)
        return blk, int(blk.max()) + 1, 'contiguous'
    raise ValueError("blocks must be 'hash', 'contiguous' or an integer array, got %r" % (blocks,))


def fit_pairs(regressors, y, X=None, *, pairs=None, exclude_within=None, names=None, grm_names=None,
              diag=None, groups=None, blocks=None, n_blocks=100, se='sandwich', n_probes=200, seed=0,
              add_intercept=True, covariate_names=None, log=None, n_threads=None):
    """Haseman-Elston regression of residualized phenotype products on pair-level regressors,
    over a set of pairs.  Returns an HEPairsResult (see the module docstring).

    regressors  a list or dict {name: spec} of K components; a spec is a symmetric (n, n)
                matrix (dense or scipy.sparse; unstored entries are 0) or a pair table
                (i, x, values) (one row per unordered pair; unlisted pairs are 0); or a
                SparseGRMs.  `table_regressors(i, x, columns)` builds the dict of a pair table
    y           (n,) phenotype; NaN = missing
    X           (n, c) covariates or None (an intercept is added unless add_intercept=False)
    pairs       None (all pairs), a boolean (n,) focal mask (pairs with at least one focal
                member), 'listed' (the pairs some regressor stores) or (i, x) (an explicit
                list of pairs)
    exclude_within
                (n,) labels: pairs whose members share a label are left out of the set
    names       names of the components (grm_names is an alias, as in he.fit)
    diag        a pair table's self-value, for var_e: a number, (n,), a list per component or
                {name: value}; a matrix uses its own diagonal
    groups      (n,) jackknife units (families); default exclude_within's labels, else each
                individual
    blocks      'hash' (default with groups: relreg.assign_blocks, aligned with sibreg /
                relreg fits on the same labels), 'contiguous' (default without groups), or an
                integer block per individual
    n_blocks    jackknife blocks (hash: the modulus; contiguous: at most this many)
    se          'sandwich' (default; Gaussian) or 'jackknife'; the delete-one-block values are
                computed either way (result.loo, cov_jackknife)
    n_probes, seed
                probes of the sandwich (0: exact, dense, n <= 6000)
    log         callable for the progress lines

    Individuals with a missing phenotype, covariate, focal flag or label are dropped with
    their pairs; result.individuals gives the rows used."""
    t_start = time.time()
    msgs = []

    def say(*a):
        line = ' '.join(str(v) for v in a)
        msgs.append(line)
        if log is not None:
            log(line)

    from scipy.linalg import qr
    from ._tools import import_tool
    sp = _sparse()
    if se not in ('jackknife', 'sandwich'):
        raise ValueError("se must be 'jackknife' or 'sandwich', got %r" % (se,))
    if names is not None and grm_names is not None:
        raise ValueError('give names or grm_names, not both')
    names = grm_names if names is None else names
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1:
        raise ValueError('y must be (n,), got shape %s' % (y.shape,))
    n_all = len(y)
    items = _components(regressors, names)
    comps = [nm for nm, _ in items]
    K = len(comps)

    # covariates
    if X is None:
        Xm = np.zeros((n_all, 0))
        cnames = []
    else:
        Xm = np.asarray(X, dtype=np.float64)
        Xm = Xm[:, None] if Xm.ndim == 1 else Xm
        if Xm.shape[0] != n_all:
            raise ValueError('X must have one row per individual (%d), got %s' % (n_all, Xm.shape))
        cnames = list(covariate_names) if covariate_names is not None else ['x%d' % (j + 1) for j in range(Xm.shape[1])]
        if len(cnames) != Xm.shape[1]:
            raise ValueError('covariate_names must name each column of X')
    if add_intercept:
        Xm = np.column_stack([np.ones(n_all), Xm])
        cnames = ['intercept'] + cnames
    ok = np.isfinite(y) & np.all(np.isfinite(Xm), axis=1)

    # the set of pairs
    focal = None
    listed = None
    if pairs is None:
        mode = 'all'
    elif isinstance(pairs, str):
        if pairs != 'listed':
            raise ValueError("pairs must be None, a focal mask, 'listed' or (i, x), got %r" % (pairs,))
        mode = 'listed'
    elif isinstance(pairs, (tuple, list)) and len(pairs) == 2:
        mode = 'explicit'
        pi_, px_ = np.asarray(pairs[0]).astype(np.int64), np.asarray(pairs[1]).astype(np.int64)
        if pi_.shape != px_.shape or pi_.ndim != 1:
            raise ValueError('pairs=(i, x) needs two 1-D arrays of the same length')
        if np.any(pi_ == px_):
            raise ValueError('pairs lists a pair of a person with herself')
        listed = (np.minimum(pi_, px_), np.maximum(pi_, px_))
    else:
        f = np.asarray(pairs)
        if f.shape != (n_all,):
            raise ValueError('a focal mask must have one entry per individual (%d), got shape %s' % (n_all, f.shape))
        if f.dtype.kind == 'f':
            ok &= np.isfinite(f)
            f = np.where(np.isfinite(f), f, 0) != 0
        focal = f.astype(bool)
        mode = 'focal'
    lab_code = None
    if exclude_within is not None:
        lab_code, lab_miss = _labels_codes(exclude_within, n_all, 'exclude_within')
    if groups is None and exclude_within is not None:
        groups = exclude_within
    if groups is not None:
        garr = np.asarray(groups)
        if garr.shape != (n_all,):
            raise ValueError('groups must have one label per individual (%d), got shape %s' % (n_all, garr.shape))
        if garr.dtype.kind == 'f':
            ok &= np.isfinite(garr)
    used = np.flatnonzero(ok)
    n = len(used)
    if n < n_all:
        say('%d of %d individuals have the phenotype and every covariate observed' % (n, n_all))
    if n < 10:
        raise ValueError('there are <10 individuals in analysis.')
    newidx = np.full(n_all, -1, dtype=np.int64)
    newidx[used] = np.arange(n)

    # stored pairs of every component, merged
    rows_l, cols_l, vals_l, comp_l = [], [], [], []
    dg = {}
    for k, (nm, spec) in enumerate(items):
        r_, c_, v_, d_ = _upper(spec, n_all, nm)
        dg[nm] = d_
        a, b = newidx[r_], newidx[c_]
        keep = (a >= 0) & (b >= 0)
        rows_l.append(a[keep])
        cols_l.append(b[keep])
        vals_l.append(v_[keep])
        comp_l.append(np.full(int(keep.sum()), k, dtype=np.int64))
    darg = _diag_arg(diag, comps, n_all)
    for nm in comps:
        if dg[nm] is None:
            dg[nm] = darg[nm]
        elif darg[nm] is not None:
            raise ValueError('diag given for %s, a matrix with its own diagonal' % nm)
    rr = np.concatenate(rows_l)
    cc = np.concatenate(cols_l)
    a_, b_ = np.minimum(rr, cc), np.maximum(rr, cc)
    keys = a_ * n + b_
    ukeys, inv = np.unique(keys, return_inverse=True)
    V = np.zeros((len(ukeys), K))
    np.add.at(V, (inv, np.concatenate(comp_l)), np.concatenate(vals_l))
    pr, pc = ukeys // n, ukeys % n
    n_stored_all = len(ukeys)

    # restrict to the set
    if mode == 'focal':
        fo = focal[used]
        in_set = fo[pr] | fo[pc]
    elif mode == 'explicit':
        a, b = newidx[listed[0]], newidx[listed[1]]
        keep = (a >= 0) & (b >= 0)
        skeys = np.unique(a[keep] * n + b[keep])
        pos = np.searchsorted(skeys, ukeys)
        pos = np.minimum(pos, max(len(skeys) - 1, 0))
        hit = (skeys[pos] == ukeys) if len(skeys) else np.zeros(len(ukeys), dtype=bool)
        Vs = np.zeros((len(skeys), K))
        Vs[pos[hit]] = V[hit]
        Vmodel, prm, pcm = V, pr, pc               # the model keeps every stored pair
        V, pr, pc, ukeys = Vs, skeys // n, skeys % n, skeys
        in_set = np.ones(len(skeys), dtype=bool)
    else:
        in_set = np.ones(len(ukeys), dtype=bool)
    if mode != 'explicit':
        Vmodel, prm, pcm = V, pr, pc
    if lab_code is not None:
        lc = lab_code[used]
        in_set &= lc[pr] != lc[pc]
    Vt, ti, tj = V[in_set], pr[in_set], pc[in_set]
    gfoc = None if mode != 'focal' else ~focal[used]
    if mode == 'all':
        gfoc = np.zeros(n, dtype=bool)

    # residuals
    inout = import_tool('fastgreml', 'inout')
    Xk, cnames = inout.independent_columns(Xm[used], cnames, say)
    if Xk.shape[1]:
        Qm, _ = qr(Xk, mode='economic')
        r = y[used] - Qm @ (Qm.T @ y[used])
    else:
        Qm = np.zeros((n, 0))
        r = y[used].copy()
    c_cols = Xk.shape[1]
    p = r[ti] * r[tj]                            # products of the stored pairs in the set

    # blocks
    gsub = None if groups is None else np.asarray(groups)[used]
    block, B, bmethod = _blocks_of(n, gsub, blocks, n_blocks, say)
    if lab_code is not None:
        lc = lab_code[used]
        nl = int(lc.max()) + 1
        lb = np.full(nl, -1, dtype=np.int64)
        lb[lc] = block
        if np.any(lb[lc] != block):
            raise ValueError('exclude_within: every label must lie in one jackknife block '
                             '(use the labels, or coarser units, as groups)')

    # normal equations: [1, x] over the set; per-block deletions
    m1 = K + 1
    G = np.zeros((m1, m1))
    h = np.zeros(m1)
    if mode in ('all', 'focal'):
        cnt, sp_ = _pairsum_parts(r, gfoc)
        cnt_b, sp_b = _block_complement(r, gfoc, block, B)       # pairs with no member in b
        if lab_code is not None:
            gc, gs = _group_parts(r, gfoc, lc, nl)
            cnt -= gc.sum()
            sp_ -= gs.sum()
            cb = np.bincount(lb, weights=gc, minlength=B)
            sb = np.bincount(lb, weights=gs, minlength=B)
            cnt_b = cnt_b - (gc.sum() - cb)
            sp_b = sp_b - (gs.sum() - sb)
        G[0, 0], h[0] = cnt, sp_
        D_cnt, D_sp = cnt - cnt_b, sp_ - sp_b
        n_pairs = int(round(cnt))
    else:
        G[0, 0], h[0] = float(len(Vt)), float(p.sum())
        n_pairs = len(Vt)
    G[0, 1:] = G[1:, 0] = Vt.sum(axis=0)
    G[1:, 1:] = Vt.T @ Vt
    h[1:] = Vt.T @ p
    if n_pairs < m1 + 1:
        raise ValueError('only %d pairs in the set for %d coefficients' % (n_pairs, m1))

    # per-pair contributions to the deletions: x, x x', x p (and 1, p for listed pairs)
    bi, bj = block[ti], block[tj]
    two = bi != bj
    DG = np.zeros((B, m1, m1))
    Dh = np.zeros((B, m1))

    def acc(w):
        return np.bincount(bi, weights=w, minlength=B) + np.bincount(bj[two], weights=w[two], minlength=B)
    for k in range(K):
        s_ = acc(Vt[:, k])
        DG[:, 0, 1 + k] = DG[:, 1 + k, 0] = s_
        Dh[:, 1 + k] = acc(Vt[:, k] * p)
        for l in range(k, K):
            s2 = acc(Vt[:, k] * Vt[:, l])
            DG[:, 1 + k, 1 + l] = DG[:, 1 + l, 1 + k] = s2
    if mode in ('all', 'focal'):
        DG[:, 0, 0] = D_cnt
        Dh[:, 0] = D_sp
    else:
        DG[:, 0, 0] = acc(np.ones(len(Vt)))
        Dh[:, 0] = acc(p)

    try:
        beta = np.linalg.solve(G, h)
    except np.linalg.LinAlgError:
        raise ValueError('the regressors are collinear over the set of pairs')
    Qr = float(r @ r)
    dof = n - c_cols
    var_y = Qr / dof
    dbar = np.array([np.nan if dg[nm] is None else float(np.mean(dg[nm][used])) for nm in comps])
    var_e = var_y - float(dbar @ beta[1:]) - beta[0] if np.all(np.isfinite(dbar)) else np.nan
    if not np.all(np.isfinite(dbar)):
        say('var_e not computed: no diagonal for %s (pass diag=)'
            % ', '.join(nm for nm, d in zip(comps, dbar) if not np.isfinite(d)))
    est = np.r_[beta, var_y, var_e]

    # jackknife
    Qb = np.bincount(block, weights=r * r, minlength=B)
    nb = np.bincount(block, minlength=B)
    loo = np.empty((B, K + 3))
    for b in range(B):
        try:
            bb = np.linalg.solve(G - DG[b], h - Dh[b])
        except np.linalg.LinAlgError:
            bb = np.full(m1, np.nan)
        vy = (Qr - Qb[b]) / max(dof - nb[b], 1)
        ve = vy - float(dbar @ bb[1:]) - bb[0] if np.all(np.isfinite(dbar)) else np.nan
        loo[b] = np.r_[bb, vy, ve]
    with np.errstate(invalid='ignore'):
        Dl = loo - loo.mean(axis=0)
        cov_jk = (B - 1) / B * Dl.T @ Dl

    # sandwich
    cov_sw = None
    probes, sseed = 0, None
    if se == 'sandwich':
        cov_sw = _sandwich(n, Qm, Vmodel, prm, pcm, Vt, ti, tj, beta, var_y, dbar, mode, gfoc,
                           lab_code[used] if lab_code is not None else None, G, dof, int(n_probes), int(seed))
        probes = int(n_probes)
        sseed = int(seed) if probes else None
    cov_all = cov_sw if se == 'sandwich' else cov_jk
    sd = np.sqrt(np.maximum(np.diag(cov_all), 0.0))
    sel = list(range(1, K + 1)) + [K + 2]
    res = HEPairsResult(
        components=comps, covariates=list(cnames), n=int(n), n_pairs=int(n_pairs), n_stored=int(len(Vt)),
        pair_set=mode, var=est[sel], var_se=sd[sel], cov=cov_all[np.ix_(sel, sel)],
        intercept=float(beta[0]), intercept_se=float(sd[0]), var_y=float(var_y), var_y_se=float(sd[K + 1]),
        se_method=se, estimates=est, estimates_cov=cov_all, cov_jackknife=cov_jk, cov_sandwich=cov_sw,
        n_blocks=int(B), block_method=bmethod, loo=loo, jackknife=loo[:, sel], se_probes=probes, se_seed=sseed,
        block=block, individuals=used, messages=msgs,
        diagnostics=dict(condition=float(np.linalg.cond(G)), n_covariates=int(c_cols),
                         n_stored_any=int(n_stored_all), mean_diag=[float(v) for v in dbar]))
    say('Haseman-Elston over pairs (%s): n = %d, %d pairs (%d with a stored regressor), standard errors: %s'
        % (mode, n, n_pairs, len(Vt), 'jackknife over %d blocks (%s)' % (B, bmethod) if se == 'jackknife'
           else ('exact sandwich' if not probes else 'sandwich from %d probes (seed %d)' % (probes, sseed))))
    for e in res.table():
        say('  %-24s %12.6g  (se %.4g)' % (e.name, e.estimate, e.se))
    res.timing = dict(total=time.time() - t_start)
    return res


def _sym(n, r, c, v):
    sp = _sparse()
    return sp.coo_matrix((np.r_[v, v], (np.r_[r, c], np.r_[c, r])), shape=(n, n)).tocsr()


def _sandwich(n, Qm, Vmodel, prm, pcm, Vt, ti, tj, beta, var_y, dbar, mode, gfoc, lab, G, dof, n_probes, seed):
    """Covariance of [intercept, slopes, var_y, var_e] under a Gaussian phenotype: the normal
    equation sums and r'r are quadratic forms r'C r, cov = 2 tr(C_a W C_b W), W = P V P."""
    K = Vt.shape[1]
    A_model = [_sym(n, prm, pcm, Vmodel[:, k]) for k in range(K)]
    A_test = [_sym(n, ti, tj, Vt[:, k]) for k in range(K)]
    if mode == 'listed' or mode == 'explicit':
        F = _sym(n, ti, tj, np.ones(len(ti)))

        def Fz(Z):
            return F @ Z
    else:
        g = gfoc.astype(float)

        def Fz(Z):
            out = np.ones((n, 1)) * Z.sum(axis=0, keepdims=True) - g[:, None] * (g @ Z)[None, :] \
                - Z + g[:, None] * Z
            if lab is not None:
                nl = int(lab.max()) + 1
                s = np.stack([np.bincount(lab, weights=Z[:, j], minlength=nl) for j in range(Z.shape[1])], axis=1)
                sg = np.stack([np.bincount(lab, weights=g * Z[:, j], minlength=nl) for j in range(Z.shape[1])], axis=1)
                within = s[lab] - g[:, None] * sg[lab] - Z + g[:, None] * Z
                out = out - within
            return out
    diag_v = var_y - beta[0]

    def proj(Z):
        return Z - Qm @ (Qm.T @ Z) if Qm.shape[1] else Z

    def Vz(Z):
        out = diag_v * Z
        for k in range(K):
            out = out + beta[1 + k] * (A_model[k] @ Z)
        return out

    def Wz(Z):
        return proj(Vz(proj(Z)))

    def Cz(a, Z):                         # C_a Z: halves of the set matrices, then I
        if a == 0:
            return 0.5 * Fz(Z)
        if a <= K:
            return 0.5 * (A_test[a - 1] @ Z)
        return Z
    A = K + 2
    if n_probes == 0:
        if n > _EXACT_SANDWICH_MAX_N:
            raise ValueError('the exact sandwich (n_probes=0) is for n <= %d' % _EXACT_SANDWICH_MAX_N)
        I_ = np.eye(n)
        W = Wz(I_)
        CW = [np.asarray(Cz(a, W)) for a in range(A)]
        Cq = np.zeros((A, A))
        for a in range(A):
            for b in range(a, A):
                Cq[a, b] = Cq[b, a] = 2.0 * float(np.sum(CW[a] * CW[b].T))
    else:
        rng = np.random.default_rng(seed)
        step = max(1, min(n_probes, (1 << 22) // max(n * (A + 2), 1)))
        S = np.zeros((A, A))
        for lo in range(0, n_probes, step):
            bsz = min(step, n_probes - lo)
            Z = np.where(rng.random((bsz, n)) < 0.5, -1.0, 1.0).T
            WZ = Wz(Z)
            U = [np.asarray(Cz(a, Z)) for a in range(A)]
            Y = [Wz(np.asarray(Cz(b, WZ))) for b in range(A)]
            for a in range(A):
                for b in range(A):
                    S[a, b] += float(np.sum(U[a] * Y[b]))
        Cq = (S + S.T) / n_probes
    # estimates from the quadratic forms g = [h_0 .. h_K, r'r]
    Ginv = np.linalg.inv(G)
    J = np.zeros((K + 3, A))
    J[:K + 1, :K + 1] = Ginv
    J[K + 1, K + 1] = 1.0 / dof
    if np.all(np.isfinite(dbar)):
        J[K + 2] = J[K + 1] - dbar @ J[1:K + 1] - J[0]
    else:
        J[K + 2] = np.nan
    return J @ Cq @ J.T
