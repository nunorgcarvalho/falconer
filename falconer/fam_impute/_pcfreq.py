"""The PC mean model of fam_impute (design 3.3 and 5.6; task FI-4): an ancestry-specific
expected dosage mu_{lj} = 2 f_{lj} from a per-variant regression on principal components.

    model = MeanModel.pc(geno, sites, fam)           # or  impute(..., 'uaf_pc')  /  mean='pc'
    model.freq_block(design, pos)                    # (q, b) frequencies of q individuals
    model.row_design(rows)                           # (q, K+1) design rows [1, PC scores]
    model.node_design()                              # (N, K+1) for every node of the graph,
                                                     # latent parents included
    model.parent_design(fam, probands)               # (D_mother, D_father) of probands' parents
    model.mate_design(fam, parent_rows)              # design of a latent mate (snipar_pc, FI-8)

What it does
------------
1. **PCs from unrelated people, projected onto everyone.**  The fit set is the *unrelated*
   subset (rows outside the graph, and a greedy set of genotyped members unrelated to each
   other beyond degree 3, which stays large in a closed population; or
   `unrelated=`).  PCs are computed on it with `falconer.pca` and projected onto every other
   row with the fit set's own frequencies and loadings (never re-fitted per row).  Given PCs
   (`pcs=`, one row per genotype row) are used as they are.
2. **Frequencies are fitted on the fit set only.**  y = g / 2 is regressed on [1, PCs] per
   variant.  Missing calls are never counted as 0: `missing='fill'` (the default) fills a
   missing response with the variant's own mean frequency (one matrix product for all variants;
   unbiased when calls are missing at random, with slightly attenuated slopes), and
   `missing='mask'` is the exact masked OLS (one small normal-equation system per variant with
   missing calls), for missingness that tracks ancestry or batch.
3. **Per-variant shrinkage and bounds.**  With R2 the variant's regression R^2 on the fit set,
   n its number of fitted individuals (called ones for 'mask') and K the number of PCs,

       lambda_j = max(0, 1 - (K / n) / R2_j),     ptilde_{lj} = pbar_j + lambda_j (phat_{lj} - pbar_j),

   and the frequency used is clip(ptilde, eps, 1 - eps) with eps = 1 / (4 n_fit), so no
   unobserved allele is ever certain.  Both steps are exact: ptilde is linear in the design
   row, d . C_j with C_j = lambda_j B_j + (1 - lambda_j) pbar_j e_0.
4. **K from held-out unrelated people.**  With n_pcs=None the fit set is split (`cv_fraction`):
   PCs come from the training part, the held-out part is *projected* (as everyone else will be),
   and K in 0 .. max_pcs minimizing the held-out squared error of the shrunk predictions,
   weighted by 1 / (pbar (1 - pbar)) (the R^2 of standardized genotypes, averaged over
   variants; `cv_sites` variants), is used.  K = 0 is the pooled mean.  Each group of evaluated
   variants is predicted from held-out scores projected without that group, so a held-out
   genotype never enters its own prediction through its score (`_cv_choose`).  Cross-validation
   uses the same missing-data handling as the fit.
5. **A missing parent's ancestry (shrunk latent-parent model, review S3).**  Per PC, scores
   a_m, a_f of a couple have mean mu, variance V and correlation r, and a child's score is
   a_o = (a_m + a_f) / 2 + e with Var(e) = s2 (segregation plus projection noise).  A latent
   parent with n genotyped children of mean score abar gets

       no parent genotyped:   mu + u (abar - mu) / (u + s2 / n),          u = (1 + r) V / 2
       one parent (score a_p): mu + [u, rV] [[u + s2/n, u], [u, V]]^-1 [abar - mu, a_p - mu]

   (-> abar, and -> 2 abar - a_p, as s2 -> 0).  mu and V come from the fit set; r from the
   genotyped couples (0 without enough of them); s2 from full-sib pairs (pooled within-sibship
   variance), else from trios (child minus mean parent), else the Mendelian segregation
   variance of a PC score under linkage equilibrium, s2 = 1 / (2 m_poly) (the scores are
   Z v / sqrt(m_poly) with unit-norm loadings v; a given `pcs` has no known scale, and s2 is
   then taken as ~0: the child's score is the parents' mean).  The sibs and trios used for
   s2 are only children neither in the fit set nor with a descendant in it (decision D-0105,
   `clean_segregation=True`): a fit-set member's in-sample score is inflated against its
   parents' along weak PCs, which inflated s2 there (falconer.rdr, "Fit the PCA without the
   probands"); all children only when the clean ones are too few.  The stationarity value
   (1 - r) V / 2 is not used as a default: with strong structure r is near 1, and an
   unidentified r would shrink the ancestry of every lone proband by half.  A latent
   node with children in several couples averages the couples' values weighted by their number
   of genotyped children; one without a genotyped child gets mu.  This is `latent_scores`.
6. **The covariance stays pooled** (review S7): only the mean is ancestry-specific.  W is built
   from the pooled kinship model and `fam_impute` applies it to g - mu_{lj}.

Applying it (the engine's `apply_centered` hook)
------------------------------------------------
The stored value is scale * (mu_T + W (g - mu)), with mu_T = (mu_m + mu_f) / 2 of the target's
parents and mu_{lj} = 2 clip(d_l . C_j).  Where no frequency reaches a bound at a variant for
any individual involved (an interval bound from the range of the scores: the *safe* variants)

    mu_T - W mu = Q C,    Q = D_m + D_f - 2 W X          (t x (K+1), once per run)

so the block is Q C + W g_0 plus a correction for the missing calls, W (mu on the missing
entries), a sparse product: no individual-by-variant array of the means is formed.  X is the
(r, K+1) design of the rows W reads, D_m and D_f the (t, K+1) designs of the targets' mothers
and fathers.  The remaining variants (a bound may bind) take an exact path on an (r, b) block of
means.  Memory is a block of rows by variants, never (n, m).  A plan carries the designs of its
targets' parents as `plan.mean_design = (D_m, D_f)`; without it they come from the probands'
parents in the graph (`plan_design`), so any linear method works under the PC mean.  A plan with `slots` (t, 2) parent nodes and
`rep_row` (t,) representative rows (the Gaussian engine's `GaussianPlan`, glaive) gets its designs
from them (`slot_design`), a -1 slot being a latent parent of the representative child alone.
"""
import numpy as np
import scipy.sparse as sp

from .. import grm as _grm
from .. import pca as _pca
from . import _fill
from ._freq import MeanModel

__all__ = ['PCMeanModel', 'ScoreModel', 'estimate_score_model', 'latent_scores',
           'cond_mean_no_parent', 'cond_mean_one_parent', 'unrelated_rows', 'descendant_nodes',
           'ancestor_nodes', 'excluded_rows', 'in_sample_nodes']

_FIT_BYTES = 1 << 26            # decoded fit block budget (float32 + float64 copies)
_MIN_FIT = 10
_MIN_COUPLES = 10               # couples (or trios, sib pairs) needed to estimate r, s2


def _as_geno(geno):
    return geno if isinstance(geno, _grm._Geno) else _grm._Geno(geno, _grm._lib())


def _raw_geno(src):
    """The input `falconer.pca` takes, from a `_Geno`."""
    return (src.packed, src.n) if src.packed is not None else src.dense


def _decode_nan(src, rows, cols, out, nt):
    """out (b, r) float32 dosages of `rows` at SNPs `cols`, NaN where missing."""
    src.decode(rows, cols, _fill.decode_luts(src, np.zeros(len(cols)), 'nan'), out, nt)


def _std_luts(src, mu, inv):
    """Tables decoding to (x - mu) * inv, a missing call to 0 (the standardized value)."""
    p = mu.size
    if src.packed is not None:
        lut = np.zeros((p, 4))
        for u, x in ((0, 2.0), (2, 1.0), (3, 0.0)):
            lut[:, u] = (x - mu) * inv
        return lut
    return np.column_stack([mu, inv, np.zeros(p)])


# ---- unrelated rows, PCs, projection --------------------------------------------------------

def descendant_nodes(fam, nodes):
    """(N,) bool: the given nodes of `fam` and every descendant of them (latent ones too)."""
    flag = np.zeros(fam.n_nodes, dtype=bool)
    nodes = np.asarray(nodes, dtype=np.int64).reshape(-1)
    flag[nodes[nodes >= 0]] = True
    if not flag.any():
        return flag
    depth = np.asarray(fam.depth)
    for d in range(1, int(depth.max()) + 1 if depth.size else 0):   # parents are shallower
        v = np.flatnonzero(depth == d)
        m, f = fam.mother[v], fam.father[v]
        hit = ((m >= 0) & flag[np.maximum(m, 0)]) | ((f >= 0) & flag[np.maximum(f, 0)])
        flag[v[hit]] = True
    return flag


def ancestor_nodes(fam, nodes):
    """(N,) bool: the given nodes of `fam` and every ancestor of them."""
    flag = np.zeros(fam.n_nodes, dtype=bool)
    cur = np.unique(np.asarray(nodes, dtype=np.int64).reshape(-1))
    cur = cur[cur >= 0]
    flag[cur] = True
    while cur.size:
        par = np.concatenate([fam.mother[cur], fam.father[cur]])
        par = np.unique(par[par >= 0])
        par = par[~flag[par]]
        flag[par] = True
        cur = par
    return flag


def excluded_rows(fam, rows, n_rows):
    """(n_rows,) bool: the genotype `rows` and every row of a descendant of them in `fam`
    (an MZ co-twin's rows too: one node).  These rows carry the rows' own transmissions from
    their parents, so PC weights fitted on them are not independent of those transmissions
    (falconer.rdr, "Fit the PCA without the probands")."""
    out = np.zeros(n_rows, dtype=bool)
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    if rows.size and (rows.min() < 0 or rows.max() >= n_rows):
        raise ValueError('rows out of range [0, %d)' % n_rows)
    out[rows] = True
    in_g = rows[rows < fam.n_rows]
    nodes = fam.row_node[in_g] if in_g.size else np.zeros(0, np.int64)
    nodes = nodes[nodes >= 0]
    if nodes.size:
        d = descendant_nodes(fam, nodes)
        r = fam.member_rows[np.repeat(d, np.diff(fam.member_indptr))]
        out[r[r < n_rows]] = True
    return out


def in_sample_nodes(fam, fit_rows):
    """(N,) bool: nodes with a row in the PC fit set `fit_rows`, or with a descendant there.
    Their PC scores are not independent of their own transmissions from their parents; the
    other nodes' scores are (Mendelian segregation holds for them given the parents)."""
    fit_rows = np.asarray(fit_rows, dtype=np.int64).reshape(-1)
    fit_rows = fit_rows[fit_rows < fam.n_rows]
    nodes = fam.row_node[fit_rows] if fit_rows.size else np.zeros(0, np.int64)
    return ancestor_nodes(fam, nodes[nodes >= 0])


def unrelated_rows(fam, n_rows, max_degree=3, exclude=None):
    """The default fit set: every genotype row outside the graph, plus a greedy maximal set
    of genotyped nodes that are unrelated to each other beyond degree `max_degree` (default 3;
    kinship below $2^{-(d+1.5)}$ counts as unrelated).  Nodes are taken in order of depth
    (founders first), then genotype row, so the set is deterministic; once a node is taken, its
    genotyped relatives of degree 0 (MZ twins) through `max_degree` are excluded.  Relatives
    come from `fam.relatives` (the graph's expected kinship, or the pair table when the graph
    comes from pedImpute), and only the kinship rows of the selected nodes are queried.

    In a closed population, where one pedigree component holds nearly everyone, this gives a
    large fit set, where one member per component would give a single person.
    `max_degree=None` restores one member per component (the first FI-4 default).

    `exclude`: genotype rows (e.g. the probands of a within-family PC analysis) left out of the
    fit set together with their descendants (`excluded_rows`); the greedy pass then takes
    other people in their place.  Returns sorted genotype rows."""
    outside = np.flatnonzero(fam.row_node[:n_rows] < 0) if fam.row_node.size else np.arange(n_rows)
    outside = np.union1d(outside, np.arange(fam.n_rows, n_rows))
    exn = None
    if exclude is not None:
        ex = excluded_rows(fam, exclude, n_rows)
        outside = outside[~ex[outside]]
        if fam.n_nodes:
            exn = np.zeros(fam.n_nodes, dtype=bool)
            gr = np.flatnonzero(ex[:fam.n_rows])
            nn = fam.row_node[gr]
            exn[nn[nn >= 0]] = True
    gen = np.flatnonzero(fam.genotyped)
    if exn is not None:
        gen = gen[~exn[gen]]
    if not gen.size:
        return np.unique(outside).astype(np.int64)
    if max_degree is None:
        comp = fam.components().label[gen]
        o = np.lexsort((fam.row[gen], fam.depth[gen], comp))
        first = np.ones(gen.size, dtype=bool)
        first[1:] = comp[o][1:] != comp[o][:-1]
        keep = fam.row[gen[o][first]]
        return np.unique(np.concatenate([outside, keep])).astype(np.int64)
    order = gen[np.lexsort((fam.row[gen], fam.depth[gen]))]
    free = np.zeros(fam.n_nodes, dtype=bool)
    free[gen] = True
    chosen = []
    batch = 4096
    for start in range(0, order.size, batch):
        cand = order[start:start + batch]
        cand = cand[free[cand]]
        if not cand.size:
            continue
        rel = fam.relatives(cand, int(max_degree), min_degree=0, genotyped_only=True)
        indptr, rnodes = rel.indptr, rel.nodes
        for i in range(cand.size):
            v = cand[i]
            if not free[v]:
                continue
            chosen.append(v)
            free[v] = False
            a, b = indptr[i], indptr[i + 1]
            if a < b:
                free[rnodes[a:b]] = False
    keep = fam.row[np.asarray(chosen, dtype=np.int64)]
    return np.unique(np.concatenate([outside, keep])).astype(np.int64)


class _Projector:
    """Projects rows onto the PCs of a `falconer.pca.PCAResult` with the fit set's own
    frequencies: scores = Z V / sqrt(m_poly), Z the standardized genotypes (missing -> 0)."""

    def __init__(self, res):
        p = res.freq
        poly = (res.n_obs > 0) & (p > 0) & (p < 1)
        self.mu = np.where(poly, 2.0 * p, 0.0)
        self.inv = np.where(poly, 1.0 / np.sqrt(2.0 * np.where(poly, p * (1 - p), 1.0)), 0.0)
        self.load = np.ascontiguousarray(res.loadings / np.sqrt(res.n_sites), dtype=np.float32)
        self.k = int(res.vectors.shape[1])
        self.m_poly = int(res.n_sites)

    def project(self, src, rows, nt, block_bytes=_FIT_BYTES):
        rows = np.ascontiguousarray(rows, dtype=np.int64)
        out = np.zeros((rows.size, self.k))
        if not rows.size:
            return out
        m = self.mu.size
        w = int(max(16, min(8192, block_bytes // (4 * rows.size))))
        buf = np.empty((w, rows.size), dtype=np.float32)
        for lo in range(0, m, w):
            hi = min(m, lo + w)
            D = buf[:hi - lo]
            cols = np.arange(lo, hi, dtype=np.int64)
            src.decode(rows, cols, _std_luts(src, self.mu[lo:hi], self.inv[lo:hi]), D, nt)
            out += (D.T @ self.load[lo:hi]).astype(np.float64)
        return out


def _pc_scores(src, fit_rows, k, other_rows, nt, seed, log=None):
    """(scores of fit_rows (in-sample), scores of other_rows (projected), projector)."""
    res = _pca.pca(_raw_geno(src), k=k, individuals=fit_rows, n_threads=nt, seed=seed,
                   log=log)
    proj = _Projector(res)
    return np.asarray(res.scores), proj.project(src, other_rows, nt), proj


# ---- the regression ---------------------------------------------------------------------------

def _fit_block(G, D, K, mode, shrink):
    """Fit one block of variants.  G (w, n) float32 dosages, NaN missing, of the fit rows; D
    (n, K+1) their design.  Returns C (w, K+1) (the shrunk linear coefficients), pbar (w,)
    (NaN where nobody is called), r2, lam, n_eff (w,)."""
    w, n = G.shape
    called = ~np.isnan(G)
    nc = called.sum(axis=1)
    y = np.where(called, G, 0.0).astype(np.float64) * 0.5
    with np.errstate(divide='ignore', invalid='ignore'):
        pbar = y.sum(axis=1) / nc
    pbar0 = np.where(nc > 0, pbar, 0.0)
    kk = K + 1
    if mode == 'fill':
        y += (~called) * pbar0[:, None]
        rhs = y @ D
        yy = np.einsum('ij,ij->i', y, y)
        A = D.T @ D
        B = rhs @ np.linalg.pinv(A)
        n_eff = np.full(w, float(n))
        tss = yy - n * pbar0 ** 2
    else:
        rhs = y @ D
        yy = np.einsum('ij,ij->i', y, y)
        A = D.T @ D
        B = rhs @ np.linalg.pinv(A)
        n_eff = nc.astype(np.float64)
        miss = np.flatnonzero(nc < n)
        if miss.size:
            Am = np.zeros((miss.size, kk, kk))
            Om = called[miss].astype(np.float64)
            for a in range(0, n, 4096):
                Dc = D[a:a + 4096]
                DD = (Dc[:, :, None] * Dc[:, None, :]).reshape(Dc.shape[0], kk * kk)
                Am += (Om[:, a:a + 4096] @ DD).reshape(miss.size, kk, kk)
            B[miss] = np.einsum('jab,jb->ja', np.linalg.pinv(Am), rhs[miss])
        tss = yy - nc * pbar0 ** 2
    rss = yy - np.einsum('ja,ja->j', B, rhs)
    with np.errstate(divide='ignore', invalid='ignore'):
        r2 = np.where(tss > 1e-12, np.clip(1.0 - rss / tss, 0.0, 1.0), 0.0)
        if shrink and K > 0:
            lam = np.where((r2 > 0) & (n_eff > kk), np.maximum(0.0, 1.0 - (K / n_eff) / r2), 0.0)
        else:
            lam = np.ones(w)
    C = lam[:, None] * B
    C[:, 0] += (1.0 - lam) * pbar0
    if K == 0:
        C[:, 0] = pbar0
    bad = nc == 0
    C[bad] = 0.0
    return C, np.where(bad, np.nan, pbar), r2, lam, n_eff


_CV_GROUPS = 20                 # variant groups of the cross-validation's leave-out projection


def _cv_choose(src, sites, fit_rows, max_k, mode, shrink, cv_fraction, cv_sites, seed,
               nt, scores_fn, log, groups=_CV_GROUPS):
    """K in 0..max_k minimizing the held-out weighted squared error.  `scores_fn(train, val,
    k)` -> (scores of train, scores of val, projector or None).

    A held-out person's projected score is a sum over every variant, the evaluated one
    included, so with the full projection the prediction of a held-out genotype would read that
    genotype back through its own score: a leak of about K / m of the variance that rewards every
    added PC whatever it captures (with few variants it dominates the curve).  With a projector
    (PCs computed here) the evaluated variants are split into `groups` contiguous groups, and
    each group is predicted from held-out scores projected without it: its share of each score
    removed, and the rest rescaled by 1 / (1 - the group's squared loading weight), so that the
    ancestry part of the score keeps its scale.  Given PCs carry whatever leak they have.

    Returns (K, criterion by K, diagnostics: the held-out count, the variant groups, and the
    standard error of each K's criterion minus the minimum's, paired over held-out people)."""
    rng = np.random.default_rng(seed)
    n_f = fit_rows.size
    perm = rng.permutation(n_f)
    n_val = int(min(max(2, round(cv_fraction * n_f)), n_f - _MIN_FIT))
    val = np.sort(fit_rows[perm[:n_val]])
    tr = np.sort(fit_rows[perm[n_val:]])
    S_tr, S_va, proj = scores_fn(tr, val, max_k)
    m_s = sites.size
    cs = sites if m_s <= cv_sites else sites[np.sort(rng.choice(m_s, int(cv_sites), replace=False))]
    ones_t, ones_v = np.ones((tr.size, 1)), np.ones((val.size, 1))
    Dt = np.hstack([ones_t, S_tr])
    w = int(max(16, min(4096, _FIT_BYTES // (8 * (tr.size + val.size)))))
    sse = np.zeros((max_k + 1, val.size))
    gtr = np.empty((w, tr.size), dtype=np.float32)
    gva = np.empty((w, val.size), dtype=np.float32)
    if proj is None:
        bounds = [(0, cs.size)]
    else:
        g = int(max(2, min(groups, cs.size)))
        e = np.linspace(0, cs.size, g + 1).round().astype(np.int64)
        bounds = [(a, b) for a, b in zip(e[:-1], e[1:]) if b > a]
        zva = np.empty((w, val.size), dtype=np.float32)
        Lw = proj.load.astype(np.float64) ** 2 * proj.m_poly     # squared unit-norm loadings
    for ga, gb in bounds:
        gcols = cs[ga:gb]
        if proj is None:
            Dv = np.hstack([ones_v, S_va])
        else:
            own = np.zeros_like(S_va)
            for lo in range(0, gcols.size, w):
                cols = gcols[lo:lo + w]
                b = cols.size
                src.decode(val, cols, _std_luts(src, proj.mu[cols], proj.inv[cols]), zva[:b], nt)
                own += (zva[:b].T @ proj.load[cols]).astype(np.float64)
            keep = 1.0 - Lw[gcols].sum(axis=0)
            Dv = np.hstack([ones_v, (S_va - own) / np.maximum(keep, 1e-3)])
        for lo in range(0, gcols.size, w):
            cols = gcols[lo:lo + w]
            b = cols.size
            _decode_nan(src, tr, cols, gtr[:b], nt)
            _decode_nan(src, val, cols, gva[:b], nt)
            yv = gva[:b].astype(np.float64) * 0.5
            cv_called = ~np.isnan(yv)
            yv = np.where(cv_called, yv, 0.0)
            for K in range(max_k + 1):
                C, pbar, _, _, _ = _fit_block(gtr[:b], Dt[:, :K + 1], K, mode, shrink)
                pred = C @ Dv[:, :K + 1].T
                wt = np.where(np.isfinite(pbar) & (pbar > 0) & (pbar < 1),
                              1.0 / (np.where(np.isfinite(pbar), pbar * (1 - pbar), 1.0) + 1e-12),
                              0.0)
                sse[K] += ((yv - pred) ** 2 * cv_called * wt[:, None]).sum(axis=0)
    tot = sse.sum(axis=1)
    if tot[0] > 0:
        crit = tot / tot[0]
        k_min = int(np.argmin(crit))
        d = (sse - sse[k_min]) / tot[0] * val.size        # per person, on the criterion's scale
        se = d.std(axis=1, ddof=1) / np.sqrt(val.size) if val.size > 1 else np.zeros(max_k + 1)
    else:
        crit, k_min, se = np.ones(max_k + 1), 0, np.zeros(max_k + 1)
    if log:
        log('PC mean: held-out error by K (relative to K=0%s): %s -> K=%d'
            % ('' if proj is None else ', leave-out projection in %d variant groups' % len(bounds),
               ' '.join('%d:%.4f' % (k, c) for k, c in enumerate(crit)), k_min))
    info = {'se': {int(k): float(v) for k, v in enumerate(se)},
            'n_val': int(val.size), 'groups': 0 if proj is None else len(bounds)}
    return k_min, crit, info


# ---- the shrunk latent-parent ancestry model ------------------------------------------------

def cond_mean_no_parent(abar, n, mu, V, r, s2):
    """E[a_mis | abar] for a latent parent, neither parent genotyped.  abar (q, K) mean score
    of n (q,) genotyped children; mu, V, r, s2 (K,) per PC."""
    abar = np.atleast_2d(np.asarray(abar, dtype=np.float64))
    n = np.broadcast_to(np.asarray(n, dtype=np.float64).reshape(-1, 1), (abar.shape[0], 1))
    u = 0.5 * (1.0 + r) * V
    return mu + u / (u + s2 / n) * (abar - mu)


def cond_mean_one_parent(abar, n, a_p, mu, V, r, s2):
    """E[a_mis | abar, a_p] for a latent parent whose mate has score a_p (q, K)."""
    abar = np.atleast_2d(np.asarray(abar, dtype=np.float64))
    a_p = np.atleast_2d(np.asarray(a_p, dtype=np.float64))
    n = np.broadcast_to(np.asarray(n, dtype=np.float64).reshape(-1, 1), (abar.shape[0], 1))
    u = 0.5 * (1.0 + r) * V
    A = u + s2 / n
    det = A * V - u ** 2
    w1 = u * V * (1.0 - r) / det
    w2 = (r * V * A - u ** 2) / det
    return mu + w1 * (abar - mu) + w2 * (a_p - mu)


class ScoreModel:
    """Per-PC parameters of the latent-parent ancestry model: mu, V, r, s2 (K,) arrays and
    `source` of s2 ('sibs', 'trios', 'mendelian' or 'none') and the counts behind them."""

    def __init__(self, mu, V, r, s2, source='given', counts=None):
        self.mu, self.V, self.r, self.s2 = (np.asarray(x, dtype=np.float64).reshape(-1)
                                            for x in (mu, V, r, s2))
        self.source = source
        self.counts = counts or {}

    def no_parent(self, abar, n):
        return cond_mean_no_parent(abar, n, self.mu, self.V, self.r, self.s2)

    def one_parent(self, abar, n, a_p):
        return cond_mean_one_parent(abar, n, a_p, self.mu, self.V, self.r, self.s2)

    def to_dict(self):
        return {'source': self.source, 'counts': dict(self.counts),
                'mu': self.mu.tolist(), 'V': self.V.tolist(), 'r': self.r.tolist(),
                's2': self.s2.tolist()}


def _node_scores(fam, S_rows):
    """(N, K) scores of the genotyped nodes (mean of an MZ group's rows), NaN for latent."""
    N, K = fam.n_nodes, S_rows.shape[1]
    out = np.full((N, K), np.nan)
    cnt = np.diff(fam.member_indptr)
    has = cnt > 0
    node = np.repeat(np.arange(N), cnt)
    for k in range(K):
        s = np.bincount(node, weights=S_rows[fam.member_rows, k], minlength=N)
        out[has, k] = s[has] / cnt[has]
    return out


def estimate_score_model(S_fit, fam, S_node, m_poly=None, usable=None):
    """The `ScoreModel` of PC scores: mu and V from the fit-set scores `S_fit` (n_fit, K), r
    from genotyped couples, s2 from full-sib pairs, else trios, else the Mendelian value
    1 / (2 m_poly) (`m_poly` the polymorphic SNPs behind scores Z v / sqrt(m_poly); None: ~0)
    (module docstring, item 5).  `S_node` is `_node_scores`.

    `usable` (N,) bool: the children whose scores may enter s2 (e.g. ~`in_sample_nodes`: an
    in-sample score is inflated against its parents' along weak PCs, which inflates the
    segregation variance).  s2 then comes from the usable sibs, else usable trios, and only
    if neither reaches the minimum from all of them (counts['s2_units'] says which: 'clean'
    or 'all').  None: every genotyped child (the behavior before decision D-0105)."""
    K = S_fit.shape[1]
    mu = S_fit.mean(axis=0) if S_fit.shape[0] else np.zeros(K)
    V = np.maximum(S_fit.var(axis=0, ddof=1) if S_fit.shape[0] > 1 else np.ones(K), 1e-12)
    cp = fam.couples()
    gen = fam.genotyped
    counts = {}
    r = np.zeros(K)
    if cp.n:
        both = gen[cp.mother] & gen[cp.father]
        counts['couples'] = int(both.sum())
        if both.sum() >= _MIN_COUPLES:
            am, af = S_node[cp.mother[both]], S_node[cp.father[both]]
            am, af = am - am.mean(0), af - af.mean(0)
            den = np.sqrt((am ** 2).sum(0) * (af ** 2).sum(0))
            with np.errstate(divide='ignore', invalid='ignore'):
                r = np.where(den > 0, (am * af).sum(0) / den, 0.0)
            r = np.clip(r, -0.5, 0.95)
    s2, source = None, ('mendelian' if m_poly else 'none')
    if cp.n:
        kids = cp.children
        cid = np.repeat(np.arange(cp.n), np.diff(cp.indptr))
        passes = [('clean', gen[kids] & np.asarray(usable, dtype=bool)[kids])] \
            if usable is not None else []
        passes.append(('all', gen[kids]))
        for units, g in passes:
            n_c = np.bincount(cid[g], minlength=cp.n)
            ssum = np.zeros((cp.n, K))
            np.add.at(ssum, cid[g], S_node[kids[g]])
            with np.errstate(divide='ignore', invalid='ignore'):
                cbar = ssum / np.maximum(n_c, 1)[:, None]
            ss = ((S_node[kids[g]] - cbar[cid[g]]) ** 2).sum(axis=0)
            df = int((n_c[n_c >= 2] - 1).sum())
            tri = g & gen[cp.mother[cid]] & gen[cp.father[cid]]
            if units == 'clean':
                counts['sib_df_clean'], counts['trios_clean'] = df, int(tri.sum())
            else:
                counts['sib_df'], counts['trios'] = df, int(tri.sum())
            if df >= _MIN_COUPLES:
                s2, source = ss / df, 'sibs'
            elif tri.sum() >= _MIN_COUPLES:
                e = S_node[kids[tri]] - 0.5 * (S_node[cp.mother[cid[tri]]]
                                               + S_node[cp.father[cid[tri]]])
                s2, source = ((e - e.mean(0)) ** 2).mean(axis=0), 'trios'
            if s2 is not None:
                counts['s2_units'] = units
                break
    if s2 is None:
        s2 = np.full(K, 0.5 / m_poly) if m_poly else np.zeros(K)
    s2 = np.maximum(s2, 1e-8 * V)
    return ScoreModel(mu, V, r, s2, source, counts)


def latent_scores(fam, S_node, sm):
    """(N, K) scores of every node: the genotyped nodes' own, the latent nodes' from the
    shrunk model `sm` (module docstring, item 5).  Returns (scores, kinds) with `kinds`
    counting latent nodes by case: 'no_parent', 'one_parent', 'no_information'."""
    N, K = S_node.shape
    out = S_node.copy()
    lat = np.flatnonzero(~fam.genotyped)
    acc = np.zeros((N, K))
    wsum = np.zeros(N)
    cp = fam.couples()
    kinds = {'no_parent': 0, 'one_parent': 0, 'no_information': 0}
    if cp.n:
        gen = fam.genotyped
        cid = np.repeat(np.arange(cp.n), np.diff(cp.indptr))
        g = gen[cp.children]
        n_c = np.bincount(cid[g], minlength=cp.n).astype(np.float64)
        ssum = np.zeros((cp.n, K))
        np.add.at(ssum, cid[g], S_node[cp.children[g]])
        cbar = ssum / np.maximum(n_c, 1)[:, None]
        mg, fg = gen[cp.mother], gen[cp.father]
        usable = n_c > 0
        for sel, par, mate in ((usable & ~mg & ~fg, None, None),
                               (usable & ~mg & fg, cp.mother, cp.father),
                               (usable & mg & ~fg, cp.father, cp.mother)):
            idx = np.flatnonzero(sel)
            if not idx.size:
                continue
            if par is None:
                est = sm.no_parent(cbar[idx], n_c[idx])
                for node in (cp.mother[idx], cp.father[idx]):
                    np.add.at(acc, node, est * n_c[idx, None])
                    np.add.at(wsum, node, n_c[idx])
            else:
                est = sm.one_parent(cbar[idx], n_c[idx], S_node[mate[idx]])
                np.add.at(acc, par[idx], est * n_c[idx, None])
                np.add.at(wsum, par[idx], n_c[idx])
    has = (wsum > 0) & ~fam.genotyped
    out[has] = acc[has] / wsum[has, None]
    out[lat[~has[lat]]] = sm.mu
    # case counts per latent node: by whether a genotyped mate was used is not tracked per
    # node; report the totals of couples instead
    kinds['no_information'] = int((~has[lat]).sum())
    kinds['informed'] = int(has[lat].sum())
    return out, kinds


# ---- the model --------------------------------------------------------------------------------

class _Stack:
    """Per-run state of a stacked plan group (see PCMeanModel.apply_centered)."""
    pass


class PCMeanModel(MeanModel):
    """An ancestry-specific expected dosage from a regression on PCs (module docstring).

    kind          'pc';  uniform False
    n_pcs         K
    freq, n_obs   (m_s,) pooled in-sample frequency pbar of the requested sites over the fit
                  rows and the called genotypes behind it (`mu_block` returns 2 pbar)
    coef          (K+1, m_s) shrunk linear coefficients C: the frequency of a design row d is
                  clip(d . C_j, eps, 1 - eps)
    lam, r2       (m_s,) shrinkage factor and fitted R^2 per variant
    eps           the frequency bound 1 / (4 n_fit)
    fit_rows      (n_fit,) the genotype rows of the fit set
    design        (n_rows, K+1) the design rows [1, PC scores] of every genotype row
    fam           the FamilyGraph the latent scores were built on
    score_model   `ScoreModel`;  node_scores (N, K) the scores of every node
    diagnostics   dict (K and its cross-validation curve, shrinkage, latent-node counts)
    """
    uniform = False

    def __init__(self, freq, n_obs, coef, lam, r2, eps, fit_rows, design, fam, score_model,
                 node_scores, missing='fill', shrink=True, diagnostics=None):
        super().__init__('pc', freq, n_obs)
        self.coef = np.ascontiguousarray(coef, dtype=np.float64)
        self.n_pcs = int(self.coef.shape[0] - 1)
        self.lam, self.r2, self.eps = lam, r2, float(eps)
        self.fit_rows = fit_rows
        self.design = np.ascontiguousarray(design, dtype=np.float64)
        self.fam = fam
        self.score_model = score_model
        self.node_scores = node_scores
        self.missing, self.shrink = missing, bool(shrink)
        self.diagnostics = diagnostics or {}
        self.force_exact = False            # tests: take the exact path at every variant
        self.n_exact_variants = 0           # variants that took the exact path, over all blocks
        self.n_fast_variants = 0
        self._stacks = {}
        self._plan_designs = {}

    # -- fitting ------------------------------------------------------------------------------

    @classmethod
    def fit(cls, geno, sites, fam, *, pcs=None, n_pcs=None, max_pcs=20, unrelated=None,
            fit_degree=3, exclude=None, clean_segregation=True, missing='fill', shrink=True,
            cv_fraction=0.2, cv_sites=20000, seed=0, n_threads=1, log=None):
        """Fit the model for the SNPs `sites` of `geno` (a `_Geno`, a falconer.geno.Bed, a
        (packed, n) tuple or an (n, m) array) and the graph `fam`.

        pcs        (n_rows, k) given PC scores (projected, one row per genotype row), else
                   computed with falconer.pca on the unrelated rows and projected
        n_pcs      K: fixed, or None to choose it by cross-validation in 0..max_pcs
        unrelated  genotype rows (or a boolean mask) of the fit set; default `unrelated_rows`:
                   a greedy set unrelated beyond degree `fit_degree`
        fit_degree degree of the default fit set (3; None: one person per pedigree component)
        exclude    genotype rows left out of the default fit set with their descendants
                   (`unrelated_rows`), e.g. the probands of a within-family PC analysis that
                   reuses these PCs (falconer.rdr.pc_fit_rows); None: nobody
        clean_segregation
                   True (default, decision D-0105): the segregation variance s2 of the
                   latent-parent model (item 5) comes from children neither in the fit set nor
                   with a descendant in it (`in_sample_nodes`), whose scores are projected and
                   so segregate as Mendel says; all children only if too few.  False: every
                   genotyped child, in-sample scores included (the earlier behavior).  Only
                   with PCs computed here (`pcs` given: every child).
        missing    'fill' or 'mask' (module docstring, item 2)
        shrink     per-variant shrinkage (item 3); False gives the plain OLS frequencies
        cv_fraction, cv_sites, seed   the held-out share and variants of the K search"""
        if missing not in ('fill', 'mask'):
            raise ValueError("missing must be 'fill' or 'mask'")
        src = _as_geno(geno)
        nt = int(n_threads) if n_threads else 1
        n_rows = src.n
        sites = np.ascontiguousarray(np.asarray(sites, dtype=np.int64).reshape(-1))
        if fam.n_rows > n_rows:
            raise ValueError('the family graph has more genotype rows than geno')
        if unrelated is None:
            fit_rows = unrelated_rows(fam, n_rows, fit_degree, exclude=exclude)
        else:
            u = np.asarray(unrelated)
            fit_rows = np.flatnonzero(u) if u.dtype == bool else np.unique(u.astype(np.int64))
            if fit_rows.size and (fit_rows[0] < 0 or fit_rows[-1] >= n_rows):
                raise ValueError('unrelated: rows out of range')
        n_f = int(fit_rows.size)
        if n_f < _MIN_FIT:
            raise ValueError('the PC mean needs at least %d unrelated individuals, got %d'
                             % (_MIN_FIT, n_f))
        all_rows = np.arange(n_rows, dtype=np.int64)
        diag = {'n_fit': n_f, 'missing': missing,
                'fit_set': 'given' if unrelated is not None else 'unrelated_deg%s' % fit_degree,
                'excluded': 0 if exclude is None or unrelated is not None
                else int(excluded_rows(fam, exclude, n_rows).sum()),
                'clean_segregation': bool(clean_segregation and pcs is None)}
        if pcs is not None:
            pcs = np.asarray(pcs, dtype=np.float64)
            if pcs.ndim == 1:
                pcs = pcs[:, None]
            if pcs.shape[0] != n_rows or not np.all(np.isfinite(pcs)):
                raise ValueError('pcs must be finite with one row per genotype row (%d)' % n_rows)
        k_cap = min(n_f - _MIN_FIT, src.m - 1)
        if pcs is not None:
            k_cap = min(k_cap, pcs.shape[1])

        # the number of PCs
        if n_pcs is not None:
            K = int(n_pcs)
            if not 0 <= K <= k_cap:
                raise ValueError('n_pcs must be between 0 and %d' % k_cap)
            diag['n_pcs_source'] = 'given'
        else:
            kmax = int(min(max_pcs, k_cap))
            if kmax <= 0:
                K, diag['cv'] = 0, {}
            else:
                if pcs is not None:
                    def scores_fn(tr, va, k):
                        return pcs[tr, :k], pcs[va, :k], None
                else:
                    def scores_fn(tr, va, k):
                        return _pc_scores(src, tr, k, va, nt, seed)
                K, crit, cvi = _cv_choose(src, sites, fit_rows, kmax, missing, shrink,
                                          cv_fraction, cv_sites, seed, nt, scores_fn, log)
                diag['cv'] = {int(k): float(c) for k, c in enumerate(crit)}
                diag['cv_info'] = cvi
            diag['n_pcs_source'] = 'cross-validation'
        diag['n_pcs'] = K

        # scores of every row
        if K == 0:
            S = np.zeros((n_rows, 0))
        elif pcs is not None:
            S = np.ascontiguousarray(pcs[:, :K])
        else:
            others = np.setdiff1d(all_rows, fit_rows, assume_unique=True)
            s_fit, s_oth, proj = _pc_scores(src, fit_rows, K, others, nt, seed, log)
            m_poly = proj.m_poly
            S = np.empty((n_rows, K))
            S[fit_rows] = s_fit
            S[others] = s_oth
        design = np.hstack([np.ones((n_rows, 1)), S])
        if pcs is not None or K == 0:
            m_poly = None

        # the regression over the sites
        m_s = sites.size
        D_fit = design[fit_rows]
        coef = np.zeros((K + 1, m_s))
        pbar = np.full(m_s, np.nan)
        nobs = np.zeros(m_s, dtype=np.int64)
        lam = np.ones(m_s)
        r2 = np.zeros(m_s)
        w = int(max(16, min(4096, _FIT_BYTES // (12 * n_f))))
        buf = np.empty((w, n_f), dtype=np.float32)
        for lo in range(0, m_s, w):
            cols = sites[lo:lo + w]
            b = cols.size
            _decode_nan(src, fit_rows, cols, buf[:b], nt)
            C, pb, rr, ll, _ = _fit_block(buf[:b], D_fit, K, missing, shrink)
            coef[:, lo:lo + b] = C.T
            pbar[lo:lo + b] = pb
            nobs[lo:lo + b] = (~np.isnan(buf[:b])).sum(axis=1)
            lam[lo:lo + b], r2[lo:lo + b] = ll, rr
        ok = np.isfinite(pbar)
        diag.update(mean_lambda=float(lam[ok].mean()) if ok.any() else float('nan'),
                    frac_lambda_zero=float((lam[ok] == 0).mean()) if ok.any() else float('nan'),
                    mean_r2=float(r2[ok].mean()) if ok.any() else float('nan'))

        # the latent-parent ancestry model
        S_node = _node_scores(fam, S)
        if K > 0:
            usable = (~in_sample_nodes(fam, fit_rows)
                      if clean_segregation and pcs is None else None)
            sm = estimate_score_model(S[fit_rows], fam, S_node, m_poly, usable=usable)
            node_sc, kinds = latent_scores(fam, S_node, sm)
        else:
            sm = ScoreModel(np.zeros(0), np.ones(0), np.zeros(0), np.ones(0), 'none')
            node_sc, kinds = np.zeros((fam.n_nodes, 0)), {}
        diag['m_poly'] = m_poly
        diag['score_model'] = sm.to_dict()
        diag['latent_nodes'] = kinds
        eps = 1.0 / (4.0 * n_f)
        if log:
            log('PC mean: %d unrelated individuals, K = %d, mean shrinkage %.3f, %d variants'
                % (n_f, K, diag['mean_lambda'], m_s))
        return cls(pbar, nobs, coef, lam, r2, eps, fit_rows, design, fam, sm, node_sc,
                   missing, shrink, diag)

    # -- frequencies and designs --------------------------------------------------------------

    def to_dict(self):
        return {'kind': 'pc', 'n_pcs': int(self.n_pcs), 'n_fit': int(self.fit_rows.size),
                'fit_set': self.diagnostics.get('fit_set'),
                'missing': self.missing, 'shrink': self.shrink, 'epsilon': self.eps}

    def pooled(self):
        """The population mean of the same model: a uniform `MeanModel` ('pop') with the pooled
        in-sample frequency of the fit set, 2 pbar per site.  A cascade run under this model
        gives it to the methods that do not ask for ancestry-specific means (engine)."""
        if getattr(self, '_pooled', None) is None:
            self._pooled = MeanModel('pop', self.freq, self.n_obs)
        return self._pooled

    def freq_block(self, design, pos):
        """(q, b) frequency of the alleles of q individuals with design rows `design` (q, K+1)
        at the sites `pos` (a slice or index array into the run's sites): clip(d . C, eps,
        1 - eps)."""
        f = np.asarray(design, dtype=np.float64) @ self.coef[:, pos]
        return np.clip(f, self.eps, 1.0 - self.eps)

    def row_design(self, rows):
        """(q, K+1) design rows of genotype rows."""
        return self.design[np.asarray(rows, dtype=np.int64)]

    def node_design(self):
        """(N, K+1) design of every node of the graph: genotyped nodes' own scores, latent
        nodes' from the shrunk model."""
        return np.hstack([np.ones((self.node_scores.shape[0], 1)), self.node_scores])

    def lone_design(self, probands):
        """(p, K+1) design of the parents' common ancestry for probands treated alone (no
        relative's genotype or score): the no-parent model with the proband as the one child.
        This is the mean of `uaf_pc` and `af_pc`."""
        d = self.row_design(probands)
        if self.n_pcs == 0:
            return d
        a = self.score_model.no_parent(d[:, 1:], np.ones(d.shape[0]))
        return np.hstack([np.ones((d.shape[0], 1)), a])

    def parent_design(self, fam, probands):
        """(D_mother, D_father), each (p, K+1): the designs of the probands' parents.  A
        genotyped or latent parent of the graph uses its node's score; a parent the graph does
        not know (-1) is a latent parent of the proband alone, given the other parent's score
        when that one is genotyped."""
        probands = np.asarray(probands, dtype=np.int64).reshape(-1)
        pp = fam.parents_of(probands)
        return self.slot_design(fam, pp.mother, pp.father, probands)

    def slot_design(self, fam, mother, father, child_rows):
        """(D_mother, D_father) of parent slots given as nodes of `fam` (-1: an unknown parent,
        a latent parent of the child alone) and the genotype rows of a representative child
        of each slot pair (whose score drives the unknown-parent case): glaive's `slots` and
        `rep_row`."""
        mother = np.asarray(mother, dtype=np.int64).reshape(-1)
        father = np.asarray(father, dtype=np.int64).reshape(-1)
        child_rows = np.asarray(child_rows, dtype=np.int64).reshape(-1)
        K = self.n_pcs
        nd = self.node_design()
        if mother.size and max(mother.max(), father.max()) >= nd.shape[0]:
            raise ValueError('parent slots are not nodes of the graph the PC mean was built on')
        out = []
        child = self.row_design(child_rows)
        for par, other in ((mother, father), (father, mother)):
            D = np.empty((child_rows.size, K + 1))
            known = par >= 0
            D[known] = nd[par[known]]
            unk = np.flatnonzero(~known)
            if unk.size and K > 0:
                a_i = child[unk, 1:]
                oth = other[unk]
                gen_o = (oth >= 0) & fam.genotyped[np.maximum(oth, 0)]
                est = np.empty((unk.size, K))
                one = np.ones(unk.size)
                if (~gen_o).any():
                    est[~gen_o] = self.score_model.no_parent(a_i[~gen_o], one[~gen_o])
                if gen_o.any():
                    est[gen_o] = self.score_model.one_parent(
                        a_i[gen_o], one[gen_o], self.node_scores[oth[gen_o]])
                D[unk] = np.hstack([np.ones((unk.size, 1)), est])
            elif unk.size:
                D[unk] = 1.0
            out.append(D)
        return out[0], out[1]

    def check_graph(self, fam):
        """Raise ValueError unless `fam` is the graph this model's latent scores were built on
        (the same object, or the same nodes, parents and genotype rows)."""
        f0 = self.fam
        if fam is f0:
            return
        same = (fam.n_nodes == f0.n_nodes and fam.n_rows == f0.n_rows
                and np.array_equal(fam.mother, f0.mother) and np.array_equal(fam.father, f0.father)
                and np.array_equal(fam.row, f0.row))
        if not same:
            raise ValueError('the PC mean was built on a different family graph than the run '
                             "uses: fit it on the run's graph (MeanModel.pc(geno, sites, fam))")

    def mate_design(self, fam, rows):
        """(q, K+1) design of the latent mate of each genotyped parent row in `rows`: the
        frequency of a single-parent family's missing parent (snipar's `mate_freqs`, indexed
        by the genotyped parent's row).  NaN where the row has no latent mate in the graph (not
        a parent, or the mate is genotyped); the first couple when a parent has several."""
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        node = fam.node_of(rows)
        cp = fam.couples()
        mate = np.full(fam.n_nodes, -1, dtype=np.int64)
        for a, b in ((cp.mother, cp.father), (cp.father, cp.mother)):
            first = np.unique(a, return_index=True)
            mate[first[0]] = np.where(mate[first[0]] >= 0, mate[first[0]], b[first[1]])
        out = np.full((rows.size, self.n_pcs + 1), np.nan)
        mt = np.where(node >= 0, mate[np.maximum(node, 0)], -1)
        ok = (mt >= 0) & ~fam.genotyped[np.maximum(mt, 0)]
        out[ok] = self.node_design()[mt[ok]]
        return out

    def plan_design(self, plan):
        """(D_mother, D_father) of a linear plan's targets, each (t, K+1): `plan.mean_design`
        when the plan carries it, else the designs of its probands' parents (probands of a
        target share them)."""
        md = getattr(plan, 'mean_design', None)
        if md is not None:
            Dm, Df = (np.asarray(x, dtype=np.float64) for x in md)
            if Dm.shape != (plan.n_targets, self.n_pcs + 1) or Df.shape != Dm.shape:
                raise ValueError('plan.mean_design must be two (%d, %d) arrays'
                                 % (plan.n_targets, self.n_pcs + 1))
            return Dm, Df
        key = id(plan)
        slots = getattr(plan, 'slots', None)
        rep_row = getattr(plan, 'rep_row', None)
        if len(self._plan_designs) >= 16:
            self._plan_designs.pop(next(iter(self._plan_designs)))
        hit = self._plan_designs.get(key)
        if hit is not None and hit[0] is plan:
            return hit[1]
        if slots is not None and rep_row is not None:
            # a Gaussian-engine plan (glaive): its targets' parent slots and representative rows
            Dm, Df = self.slot_design(self.fam, slots[:, 0], slots[:, 1], rep_row)
        else:
            pm, pf = self.parent_design(self.fam, plan.probands)
            Dm = np.zeros((plan.n_targets, self.n_pcs + 1))
            Df = np.zeros_like(Dm)
            Dm[plan.target], Df[plan.target] = pm, pf
        self._plan_designs[key] = (plan, (Dm, Df))
        return Dm, Df

    # -- the engine hook ----------------------------------------------------------------------

    def _stack_state(self, stk):
        hit = self._stacks.get(id(stk))
        if hit is not None and hit.stk is stk:
            return hit
        st = _Stack()
        st.stk = stk
        K1 = self.n_pcs + 1
        t = stk.W.shape[0]
        Dm = np.zeros((t, K1))
        Df = np.zeros((t, K1))
        for k, p in enumerate(stk.plans):
            a, b = stk.offset[k], stk.offset[k + 1]
            Dm[a:b], Df[a:b] = self.plan_design(p)
        st.Dm, st.Df = Dm, Df
        st.Xr = self.design[stk.rows]
        st.Xr32 = st.Xr.astype(np.float32)
        W64 = stk.W.astype(np.float64)
        WX = W64 @ st.Xr if stk.rows.size else np.zeros((t, K1))
        st.Q = Dm + Df - 2.0 * WX
        parts = [x[:, 1:] for x in (st.Xr, Dm, Df) if x.shape[0]]
        if parts and self.n_pcs:
            allx = np.vstack(parts)
            st.lo, st.hi = allx.min(axis=0), allx.max(axis=0)
        else:
            st.lo = st.hi = np.zeros(self.n_pcs)
        if len(self._stacks) >= 8:
            self._stacks.pop(next(iter(self._stacks)))
        self._stacks[id(stk)] = st
        return st

    def _risky(self, st, C):
        """(b,) bool: variants at which a frequency of the stack's individuals may reach a
        bound (interval bound of the linear predictor over the range of the scores)."""
        if self.force_exact:
            return np.ones(C.shape[1], dtype=bool)
        c0, ck = C[0], C[1:]
        a, b = st.lo[:, None] * ck, st.hi[:, None] * ck
        top = c0 + np.maximum(a, b).sum(axis=0)
        bot = c0 + np.minimum(a, b).sum(axis=0)
        return (top > 1.0 - self.eps) | (bot < self.eps)

    def apply_centered(self, src, stk, pos, cols, buf, nt):
        st = self._stack_state(stk)
        b = int(buf.shape[0])
        r = stk.rows.size
        t = stk.W.shape[0]
        C = self.coef[:, pos]
        risky = self._risky(st, C)
        self.n_exact_variants += int(risky.sum())
        self.n_fast_variants += int((~risky).sum())
        Z = np.empty((t, b))
        if r:
            D = buf[:b, :r] if buf.ndim == 2 else buf[:b * r].reshape(b, r)
            _decode_nan(src, stk.rows, cols, D, nt)
        # exact variants
        ri = np.flatnonzero(risky)
        if ri.size:
            Cr = C[:, ri]
            clip = lambda x: np.clip(x, self.eps, 1.0 - self.eps)  # noqa: E731
            muT = clip(st.Dm @ Cr) + clip(st.Df @ Cr)
            if r:
                Dr = D[ri]
                mu = 2.0 * clip(st.Xr32 @ Cr.astype(np.float32)).astype(np.float32)
                Gc = np.where(np.isnan(Dr.T), 0.0, Dr.T - mu).astype(np.float32)
                muT = muT + np.asarray(stk.W @ Gc, dtype=np.float64)
            Z[:, ri] = muT
        si = np.flatnonzero(~risky)
        if si.size:
            Cs = C[:, si]
            Zs = st.Q @ Cs
            if r:
                Ds = D if not ri.size else D[si]
                miss = np.isnan(Ds)
                jj, ll = np.nonzero(miss)
                if jj.size:
                    Ds[miss] = 0.0
                    f = np.einsum('ek,ke->e', st.Xr[ll], Cs[:, jj])
                    mu_e = 2.0 * np.clip(f, self.eps, 1.0 - self.eps)
                    S = sp.csr_matrix((mu_e.astype(np.float32), (ll, jj)), shape=(r, si.size))
                    Zs = Zs + np.asarray((stk.W @ S).todense(), dtype=np.float64)
                Zs = Zs + np.asarray(stk.W @ Ds.T, dtype=np.float64)
            Z[:, si] = Zs
        Z *= stk.scale.astype(np.float64)[:, None]
        return Z.T.astype(np.float32)
