#!/usr/bin/env python3
"""falconer.fam_impute `snipar` method (task FI-5): the wrapper of the snipar fork's in-memory
API (`snipar.imputation.arrays`, github.com/nunorgcarvalho/snipar, branch `arrays`).

The tests need that fork; without it they are skipped (the lazy-import error is tested
either way).  Simulated data only: Mendelian transmission and recombination on 100 cM
chromosomes, as in the fork's own tests (tests/test_imputation_arrays.py of the fork).

Order of the checks.  The single-parent missing-call semantics come first, on the fork
itself: in a family with one genotyped parent, at a SNP where that parent's call is missing,
snipar's core returns the expected MEAN parent (the no-parent value), not the missing parent;
the wrapper's per-SNP switch rests on it.  Then: the wrapper equals a direct `impute_arrays`
call; r with the true parent about 0.88 (unphased) and 0.90 (phased); orientation; absent
families; blocks, chromosomes, threads and the output paths.

    python3 tests/api/test_fam_impute_snipar.py        (or: pytest tests/api)
"""
import os
import sys
import functools

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

try:
    from snipar.config import nan_integer  # noqa: E402
    from snipar.imputation import arrays as sarr  # noqa: E402
    HAVE_FORK = True
except ImportError:                                           # pragma: no cover
    HAVE_FORK = False
    nan_integer = -11

from falconer import fam_impute as fi  # noqa: E402


def needs_fork(f):
    """Skip a test when the snipar fork is not installed (pytest and the script runner)."""
    @functools.wraps(f)
    def wrapper(*a, **k):
        if not HAVE_FORK:
            try:
                import pytest
                pytest.skip('the snipar fork (snipar.imputation.arrays) is not installed')
            except ImportError:
                print('skip', f.__name__)
                return None
        return f(*a, **k)
    return wrapper


# ---- simulation ----------------------------------------------------------------------------

KINDS = ('sib2', 'sib3', 'po1', 'po2', 'trio', 'single')


@functools.lru_cache(maxsize=8)
def simulate(seed=1, n_chr=1, m_chr=600, n_sib2=80, n_sib3=20, n_po1=60, n_po2=30, n_trio=10,
             n_single=10):
    """Families on `n_chr` chromosomes of `m_chr` SNPs (100 cM each, unlinked chromosomes).

    sib2, sib3  two or three genotyped full sibs, parents not genotyped
    po1, po2    a genotyped father and one or two children (the mother is not genotyped)
    trio        both parents genotyped, one child
    single      one child, nobody else
    Rows: for each family its genotyped parent(s) first, then the children.  Returns a dict:
    G (n, m) float64 dosages, PH (n, m, 2) haplotypes (0/1), mother_row / father_row (n,)
    genotype rows of genotyped parents (-1 none), family (n,) label of each child's sibship
    (-1 for a genotyped parent who is nobody's child here), kind (n,) str family kind,
    kids (list of the child rows), chrom, pos, cm (m,), freq (m,), segs (the true IBD
    segments as (row1, row2, chrom, start_bp, end_bp, state) lists), and for every family
    `fam_kids`, `fam_parent_row`, `truth_mother` (F, m) the realized mother (the missing
    parent for po families, the mean parent for sib families)."""
    rng = np.random.default_rng(seed)
    m = n_chr * m_chr
    pos = np.tile((np.arange(m_chr) + 1) * 1000, n_chr)
    cm = np.tile(np.linspace(0.0, 100.0, m_chr), n_chr)
    chrom = np.repeat(np.arange(1, n_chr + 1), m_chr).astype(str)
    freq = rng.uniform(0.05, 0.95, m)
    cmc = np.linspace(0.0, 100.0, m_chr)

    def gamete(h, lo, hi):
        cuts = np.sort(rng.uniform(0, 100, rng.poisson(1.0)))
        start = rng.integers(2)
        origin = ((start + np.searchsorted(cuts, cmc)) % 2).astype(np.int8)
        return h[origin, np.arange(hi - lo)], origin

    plan = ([('sib2', 2)] * n_sib2 + [('sib3', 3)] * n_sib3 + [('po1', 1)] * n_po1
            + [('po2', 2)] * n_po2 + [('trio', 1)] * n_trio + [('single', 1)] * n_single)
    order = rng.permutation(len(plan))
    plan = [plan[i] for i in order]
    ph_rows, kind, mother_row, father_row, family, kids = [], [], [], [], [], []
    fam_kids, fam_parent, truth_mother, fam_kind = [], [], [], []
    segs = []
    for f, (kd, nk) in enumerate(plan):
        pa = (rng.random((2, m)) < freq).astype(np.int8)
        ma = (rng.random((2, m)) < freq).astype(np.int8)
        child_h = [np.zeros((m, 2), dtype=np.int8) for _ in range(nk)]
        origins = [[None, None] for _ in range(nk)]
        for c in range(n_chr):
            lo, hi = c * m_chr, (c + 1) * m_chr
            for k in range(nk):
                hp, op = gamete(pa[:, lo:hi], lo, hi)
                hm, om = gamete(ma[:, lo:hi], lo, hi)
                child_h[k][lo:hi, 0], child_h[k][lo:hi, 1] = hp, hm
                origins[k] = [np.r_[origins[k][0], op] if origins[k][0] is not None else op,
                              np.r_[origins[k][1], om] if origins[k][1] is not None else om]
        r0 = len(ph_rows)
        has_pa = kd in ('po1', 'po2', 'trio')
        has_ma = kd == 'trio'
        parent_rows = []
        if has_pa:
            ph_rows.append(pa.T.copy()); kind.append(kd + ':father')
            mother_row.append(-1); father_row.append(-1); family.append(-1)
            parent_rows.append(len(ph_rows) - 1)
        if has_ma:
            ph_rows.append(ma.T.copy()); kind.append(kd + ':mother')
            mother_row.append(-1); father_row.append(-1); family.append(-1)
            parent_rows.append(len(ph_rows) - 1)
        krows = []
        for k in range(nk):
            ph_rows.append(child_h[k]); kind.append(kd)
            father_row.append(parent_rows[0] if has_pa else -1)
            mother_row.append(parent_rows[1] if has_ma else -1)
            family.append(f)
            krows.append(len(ph_rows) - 1)
        kids += krows
        if nk > 1:
            for i in range(nk):
                for j in range(i):
                    st = ((origins[i][0] == origins[j][0]).astype(int)
                          + (origins[i][1] == origins[j][1]).astype(int))
                    for c in range(n_chr):
                        s = st[c * m_chr:(c + 1) * m_chr]
                        brk = np.flatnonzero(np.diff(s)) + 1
                        for a, b in zip(np.r_[0, brk], np.r_[brk - 1, m_chr - 1]):
                            segs.append((krows[j], krows[i], str(c + 1),
                                         int(pos[c * m_chr + a]), int(pos[c * m_chr + b]),
                                         int(s[a])))
        fam_kids.append(krows)
        fam_kind.append(kd)
        fam_parent.append(parent_rows[0] if kd in ('po1', 'po2') else -1)
        truth_mother.append((ma.sum(0) if kd in ('po1', 'po2') else (pa.sum(0) + ma.sum(0)) / 2.0))
    PH = np.stack(ph_rows).astype(np.int8)
    return {'G': PH.sum(2).astype(np.float64), 'PH': PH, 'mother_row': np.array(mother_row),
            'father_row': np.array(father_row), 'family': np.array(family),
            'kind': np.array(kind), 'kids': np.array(kids), 'chrom': chrom, 'pos': pos, 'cm': cm,
            'freq': freq, 'segs': segs, 'fam_kids': fam_kids, 'fam_parent_row': fam_parent,
            'fam_kind': np.array(fam_kind), 'truth_mother': np.stack(truth_mother),
            'n_chr': n_chr, 'm_chr': m_chr}


def seg_arrays(segs, rows=None):
    """The true segments as the arrays `impute(ibd=...)` takes: (row1, row2, chrom, start_bp,
    end_bp, state)."""
    if not segs:
        return (np.zeros(0, int), np.zeros(0, int), np.zeros(0, str), np.zeros(0, int),
                np.zeros(0, int), np.zeros(0, int))
    c = list(zip(*segs))
    return (np.array(c[0]), np.array(c[1]), np.array(c[2]), np.array(c[3]), np.array(c[4]),
            np.array(c[5]))


# ---- 1. the single-parent missing-call semantics, on the fork, written first ----------------

def _fork_arrays(sim, drop_parent_rows=(), mask=None):
    """The fork's inputs for the rows of `sim` with a single chromosome: labels g<row>,
    placeholders for latent parents, family c<family> for children.  `drop_parent_rows`
    removes those rows (genotyped parents) and makes their parents placeholders; `mask`
    is a boolean (n, m) of calls set missing."""
    assert sim['n_chr'] == 1
    n = sim['G'].shape[0]
    keep = np.setdiff1d(np.arange(n), np.asarray(drop_parent_rows, dtype=int))
    iid = ['g%d' % r for r in keep]
    father, mother, fid = [], [], []
    for r in keep:
        f = sim['family'][r]
        if f < 0:
            father.append('0'); mother.append('0'); fid.append('p%d' % r)
            continue
        fr, mr = sim['father_row'][r], sim['mother_row'][r]
        father.append('g%d' % fr if fr >= 0 and fr in keep else '~c%d.F' % f)
        mother.append('g%d' % mr if mr >= 0 and mr in keep else '~c%d.M' % f)
        fid.append('c%d' % f)
    U = sim['PH'][keep].sum(2).astype(np.int8)
    P = sim['PH'][keep].copy()
    if mask is not None:
        mk = mask[keep]
        U[mk] = nan_integer
        P[mk] = nan_integer
    return keep, np.array(iid), np.array(father), np.array(mother), np.array(fid), U, P


def _fork_call(sim, keep_arrays, phased, **kw):
    keep, iid, father, mother, fid, U, P = keep_arrays
    seg = sim['segs']
    keepset = set(keep.tolist())
    seg = [s for s in seg if s[0] in keepset and s[1] in keepset]
    c = list(zip(*seg)) if seg else [[], [], [], [], [], []]
    ibd = sarr.ibd_dict_from_segments(['g%d' % a for a in c[0]], ['g%d' % b for b in c[1]],
                                      np.array(c[3], dtype=np.int64), np.array(c[4], dtype=np.int64),
                                      np.array(c[5], dtype=np.int64))
    kw.setdefault('threads', 1)
    return sarr.impute_arrays(U, iid, father, mother, ibd, sim['pos'],
                              phased=P if phased else None, freqs=sim['freq'], fid=fid, **kw)


def _by_family(res):
    return {f: k for k, f in enumerate(res['families'])}


@needs_fork
def test_single_parent_missing_call_returns_the_mean_parent():
    """One genotyped parent whose call is missing at a SNP: the core returns the expected MEAN
    parent E[T] there (the value it gives with no genotyped parent), not the missing parent.
    po1 (one child): analytic, E[T] = 2 p + (g_child - 2 p)/2.  po2 (two sibs, IBD): equal to
    the same family run with the father removed (a sibship)."""
    sim = simulate(1)
    m = sim['G'].shape[1]
    rng = np.random.default_rng(5)
    n = sim['G'].shape[0]
    fathers = np.array([r for r in range(n) if sim['kind'][r] in ('po1:father', 'po2:father')])
    mask = np.zeros((n, m), dtype=bool)
    mask[np.ix_(fathers, np.arange(0, m, 3))] = True               # every third SNP, fathers
    po2_fathers = np.array([r for r in fathers if sim['kind'][r] == 'po2:father'])
    po2_fams = [f for f in range(len(sim['fam_kind'])) if sim['fam_kind'][f] == 'po2']
    po2_fids = ['c%d' % sim['family'][sim['fam_kids'][f][0]] for f in po2_fams]

    # po1: analytic
    arr = _fork_arrays(sim, mask=mask)
    res = _fork_call(sim, arr, phased=False)
    idx = _by_family(res)
    h = res['imputed_par_gts']
    f = sim['freq']
    n_checked = 0
    for fam in range(len(sim['fam_kind'])):
        if sim['fam_kind'][fam] != 'po1':
            continue
        child = sim['fam_kids'][fam][0]
        k = idx['c%d' % sim['family'][child]]
        masked = np.arange(0, m, 3)
        analytic = 2 * f[masked] + (sim['G'][child, masked] - 2 * f[masked]) / 2.0
        assert np.allclose(h[k, masked], analytic, atol=1e-9), 'masked po1 cells are the mean parent'
        # unmasked cells are NOT the mean parent
        un = np.setdiff1d(np.arange(m), masked)
        assert not np.allclose(h[k, un], 2 * f[un] + (sim['G'][child, un] - 2 * f[un]) / 2.0)
        n_checked += 1
    assert n_checked == 60

    # po2: masked cells equal the sibship run with the father removed
    for phased in (False, True):
        a_mask = _fork_arrays(sim, mask=mask)
        r_mask = _fork_call(sim, a_mask, phased=phased)
        a_drop = _fork_arrays(sim, drop_parent_rows=po2_fathers)
        r_drop = _fork_call(sim, a_drop, phased=phased)
        im, id_ = _by_family(r_mask), _by_family(r_drop)
        masked = np.arange(0, m, 3)
        for fid in po2_fids:
            assert np.allclose(r_mask['imputed_par_gts'][im[fid], masked],
                               r_drop['imputed_par_gts'][id_[fid], masked], atol=1e-9, equal_nan=True)


# ---- helpers for the wrapper tests ----------------------------------------------------------

def make_graph(sim):
    return fi.FamilyGraph.from_parents(sim['mother_row'], sim['father_row'], family=sim['family'])


def run_wrapper(sim, method='snipar', *, phased=False, ibd='true', mask=None, targets=None,
                per_parent=True, **kw):
    """The wrapper on the simulated data (true IBD segments unless `ibd` says otherwise);
    `mask` is a boolean (n, m) of calls set missing."""
    G = sim['G'].copy()
    PH = sim['PH'].copy()
    if mask is not None:
        G[mask] = np.nan
        PH[mask] = nan_integer
    args = dict(targets=sim['kids'] if targets is None else targets, freq=sim['freq'],
                pos=sim['pos'], chrom=sim['chrom'], cm=sim['cm'], per_parent=per_parent)
    if ibd == 'true':
        args['ibd'] = seg_arrays(sim['segs'])
    elif ibd is not None:
        args['ibd'] = ibd
    if phased:
        args['phased'] = PH
    args.update(kw)
    return fi.impute(G, make_graph(sim), method, **args)


def direct_by_family(sim, phased, mask=None, chrom=None, **kw):
    """The fork's impute_arrays called directly on (one chromosome of) the data, and the
    parental sum S and the per-parent values per family computed from its output by the
    per-SNP rule, as {'c<family>': (S, mother, father)} over the chromosome's SNPs."""
    cols = np.arange(sim['G'].shape[1]) if chrom is None else np.flatnonzero(sim['chrom'] == chrom)
    sub = dict(sim)
    keep, iid, father, mother, fid, U, P = _fork_arrays(
        dict(sim, PH=sim['PH'][:, cols], pos=sim['pos'][cols], n_chr=1), mask=None if mask is None
        else mask[:, cols])
    seg = [s for s in sim['segs'] if chrom is None or s[2] == chrom]
    c = list(zip(*seg))
    ibd = sarr.ibd_dict_from_segments(['g%d' % a for a in c[0]], ['g%d' % b for b in c[1]],
                                      np.array(c[3], dtype=np.int64), np.array(c[4], dtype=np.int64),
                                      np.array(c[5], dtype=np.int64))
    res = sarr.impute_arrays(U, iid, father, mother, ibd, sim['pos'][cols],
                             phased=P if phased else None, freqs=sim['freq'][cols], fid=fid,
                             threads=1, **kw)
    out = {}
    for k, f in enumerate(res['families']):
        h = res['imputed_par_gts'][k].astype(np.float64)
        p = res['parent'][k]
        if p >= 0:
            gp = U[p].astype(np.float64)
            gp[U[p] == nan_integer] = np.nan
            S = np.where(np.isnan(gp), 2 * h, gp + h)
            own = np.where(np.isnan(gp), h, gp)
            is_mother = bool(res['parental_status'][k][1])      # has_mother: the genotyped parent
            mo, fa = (own, h) if is_mother else (h, own)
        else:
            S, mo, fa = 2 * h, h, h
        out[str(f)] = (S, mo, fa)
    return out, res


def family_of(sim, res):
    """{'c<family>': target index} of the wrapper's result, through the family's first child."""
    out = {}
    for f, krows in enumerate(sim['fam_kids']):
        k = np.searchsorted(res.individuals, krows[0])
        if k < res.n and res.individuals[k] == krows[0] and res.source[k] != '':
            out['c%d' % sim['family'][krows[0]]] = int(res.target[k])
    return out


# ---- 2. the wrapper equals a direct impute_arrays call ---------------------------------------

@needs_fork
def test_wrapper_equals_a_direct_impute_arrays_call():
    """Both modes, with missing calls in parents and children, one chromosome: the wrapper's
    parental sum, mother and father equal the per-SNP rule applied to the fork's own output,
    for every covered family."""
    sim = simulate(2)
    n, m = sim['G'].shape
    rng = np.random.default_rng(11)
    mask = rng.random((n, m)) < 0.03
    for phased in (False, True):
        res = run_wrapper(sim, phased=phased, mask=mask, block_snps=170)
        direct, raw = direct_by_family(sim, phased, mask=mask)
        fam_t = family_of(sim, res)
        assert set(fam_t) == set(direct) and len(direct) == 190
        for fid, (S, mo, fa) in direct.items():
            t = fam_t[fid]
            assert np.allclose(res.target_par_sum[t], S, atol=1e-5, equal_nan=True), fid
            assert np.allclose(res.target_mother[t], mo, atol=1e-5, equal_nan=True), fid
            assert np.allclose(res.target_father[t], fa, atol=1e-5, equal_nan=True), fid


@needs_fork
def test_wrapper_equals_direct_on_two_chromosomes_and_other_options():
    """Two chromosomes (positions repeat, IBD segments per chromosome), blocks that cut them
    at odd places, backup on, threshold and window set: still equals per-chromosome direct calls."""
    sim = simulate(3, n_chr=2, m_chr=400, n_sib2=40, n_sib3=10, n_po1=30, n_po2=15, n_trio=5,
                   n_single=5)
    for phased in (False, True):
        key = 'snipar:backup=true,half_window=30,ibd_threshold=0.99'
        res = run_wrapper(sim, key, phased=phased, block_snps=130)
        fam_t = family_of(sim, res)
        for ch in ('1', '2'):
            cols = np.flatnonzero(sim['chrom'] == ch)
            direct, _ = direct_by_family(sim, phased, chrom=ch, use_backup=True, half_window=30,
                                         ibd_threshold=0.99)
            assert set(fam_t) == set(direct)
            for fid, (S, mo, fa) in direct.items():
                assert np.allclose(res.target_par_sum[fam_t[fid]][cols], S, atol=1e-5,
                                   equal_nan=True), (ch, fid)
                assert np.allclose(res.target_mother[fam_t[fid]][cols], mo, atol=1e-5,
                                   equal_nan=True)


# ---- 3. accuracy ---------------------------------------------------------------------------

def _truth_corr(sim, res):
    """Correlation of the imputed missing parent (mother for one-parent families, the mean
    parent for sibships; per-parent scale) with the realized value, pooled over families."""
    est, tru = [], []
    for f, krows in enumerate(sim['fam_kids']):
        if sim['fam_kind'][f] not in ('sib2', 'sib3', 'po1', 'po2'):
            continue
        k = np.searchsorted(res.individuals, krows[0])
        t = res.target[k]
        est.append(res.target_mother[t])
        tru.append(sim['truth_mother'][f])
    est, tru = np.concatenate(est), np.concatenate(tru)
    ok = ~np.isnan(est)
    return np.corrcoef(est[ok], tru[ok])[0, 1], float(ok.mean())


@needs_fork
def test_accuracy_matches_the_fork_probe():
    """The in-memory probe of the fork (150 sib pairs, 100 one-parent families, 2000 SNPs, true
    IBD): r with the true parent about 0.88 unphased and 0.90 phased."""
    sim = simulate(1, n_chr=1, m_chr=2000, n_sib2=150, n_sib3=0, n_po1=100, n_po2=0, n_trio=0,
                   n_single=0)
    r_un, cov = _truth_corr(sim, run_wrapper(sim, phased=False))
    r_ph, _ = _truth_corr(sim, run_wrapper(sim, phased=True))
    print('r unphased %.4f phased %.4f' % (r_un, r_ph))
    assert cov == 1.0
    assert abs(r_un - 0.88) < 0.015 and abs(r_ph - 0.90) < 0.015 and r_ph > r_un
