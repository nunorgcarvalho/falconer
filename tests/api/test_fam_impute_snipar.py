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
    if isinstance(ibd, str) and ibd == 'true':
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


# ---- 4. orientation ---------------------------------------------------------------------------

@needs_fork
def test_orientation_counts_a1():
    """Falconer's A1 dosages go in and A1 counts come out: the parental sum tracks the true
    G_m + G_f (positive correlation), and relabeling the alleles (G -> 2 - G, p -> 1 - p,
    haplotypes flipped) gives 4 - S, with no flip anywhere in the wrapper."""
    sim = simulate(4)
    flipped = dict(sim, G=2.0 - sim['G'], PH=(1 - sim['PH']).astype(np.int8), freq=1.0 - sim['freq'])
    for phased in (False, True):
        a = run_wrapper(sim, phased=phased)
        b = run_wrapper(flipped, phased=phased)
        ok = a.source != ''
        assert np.allclose(a.par_sum[ok], 4.0 - b.par_sum[ok], atol=2e-5)
        # truth: the sum of the parents' A1 counts, for the families whose parents were simulated
        # as sibships (both latent): mean-parent estimate on the 0..4 scale
        est, tru = [], []
        for f, krows in enumerate(sim['fam_kids']):
            if sim['fam_kind'][f] in ('sib2', 'sib3'):
                k = np.searchsorted(a.individuals, krows[0])
                est.append(a.par_sum[k])
                tru.append(2.0 * sim['truth_mother'][f])
        est, tru = np.concatenate(est), np.concatenate(tru)
        assert np.corrcoef(est, tru)[0, 1] > 0.8
        # and the mean of the estimate follows the allele frequencies (4 p), not 4 (1 - p)
        sibk = [np.searchsorted(a.individuals, kr[0]) for f, kr in enumerate(sim['fam_kids'])
                if sim['fam_kind'][f] in ('sib2', 'sib3')]
        assert np.corrcoef(a.par_sum[sibk].mean(0), 4 * sim['freq'])[0, 1] > 0.95


# ---- 5. coverage, absent families, cascades ---------------------------------------------------

@needs_fork
def test_covers_and_absent_families():
    """Probands in trios (both parents genotyped) and singletons with no genotyped parent are
    not covered: NaN, source empty (and absent from the fork's output); the cascade
    observed -> snipar -> uaf_pop covers all, each by the right method."""
    sim = simulate(5)
    graph = make_graph(sim)
    kids = sim['kids']
    kind = sim['kind'][kids]
    m = fi.methods
    cov = fi.resolve('snipar').covers(graph, kids)
    assert np.array_equal(cov, np.isin(kind, ('sib2', 'sib3', 'po1', 'po2')))
    res = run_wrapper(sim)
    assert (res.source[np.isin(kind, ('trio', 'single'))] == '').all()
    assert np.isnan(res.par_sum[np.isin(kind, ('trio', 'single'))]).all()
    assert (res.source[cov] == 'snipar').all() and not np.isnan(res.par_sum[cov]).all(axis=1).any()
    casc = run_wrapper(sim, ['observed', 'snipar', 'uaf_pop'], per_parent=False)
    assert (casc.source[kind == 'trio'] == 'observed').all()
    assert (casc.source[cov] == 'snipar').all()
    assert (casc.source[kind == 'single'] == 'uaf_pop').all()
    assert not np.isnan(casc.par_sum[kind == 'single']).any()
    # observed: exactly G_m + G_f
    tr = np.flatnonzero(kind == 'trio')
    want = sim['G'][sim['mother_row'][kids[tr]]] + sim['G'][sim['father_row'][kids[tr]]]
    assert np.allclose(casc.par_sum[tr], want)
    # the same snipar values inside the cascade as alone
    a = res.par_sum[cov]
    b = casc.par_sum[cov]
    assert np.array_equal(a, b)
    assert m is not None


@needs_fork
def test_sibships_need_ibd_one_parent_families_do_not():
    """Without IBD the families with several genotyped children (sibships, and one-parent
    families with sibs) are left uncovered and one-child one-parent families are still imputed; ibd given as a DataFrame works like the tuple."""
    sim = simulate(6)
    kids = sim['kids']
    kind = sim['kind'][kids]
    logs = []
    res = run_wrapper(sim, ibd=None, per_parent=False, log=logs.append)
    sib = np.isin(kind, ('sib2', 'sib3', 'po2'))            # several genotyped children
    one = kind == 'po1'
    assert (res.source[sib] == '').all() and (res.source[one] == 'snipar').all()
    assert any('skipped' in x and 'IBD' in x for x in logs)
    import pandas as pd
    c = seg_arrays(sim['segs'])
    df = pd.DataFrame(dict(zip(('row1', 'row2', 'chrom', 'start_bp', 'end_bp', 'state'), c)))
    a = run_wrapper(sim, per_parent=False)
    b = run_wrapper(sim, ibd=df, per_parent=False)
    assert np.array_equal(a.par_sum, b.par_sum, equal_nan=True)


# ---- 6. the per-SNP semantics through the wrapper ---------------------------------------------

@needs_fork
def test_wrapper_switches_to_the_mean_parent_where_the_parent_call_is_missing():
    """A genotyped parent's missing calls: S = 2 h there (analytic for a lone child), g_p + h
    elsewhere; per-parent: both parents h at missing calls, the parent's own call elsewhere."""
    sim = simulate(7)
    n, m = sim['G'].shape
    f = sim['freq']
    fathers = np.flatnonzero(sim['kind'] == 'po1:father')
    mask = np.zeros((n, m), dtype=bool)
    masked = np.arange(0, m, 4)
    mask[np.ix_(fathers, masked)] = True
    res = run_wrapper(sim, mask=mask)
    un = np.setdiff1d(np.arange(m), masked)
    for fam in range(len(sim['fam_kind'])):
        if sim['fam_kind'][fam] != 'po1':
            continue
        child = sim['fam_kids'][fam][0]
        i = np.searchsorted(res.individuals, child)
        g = sim['G'][child]
        mean_parent = 2 * f + (g - 2 * f) / 2.0
        assert np.allclose(res.par_sum[i, masked], 2 * mean_parent[masked], atol=1e-5)
        assert np.allclose(res.mother[i, masked], mean_parent[masked], atol=1e-5)
        assert np.allclose(res.father[i, masked], mean_parent[masked], atol=1e-5)
        father = sim['father_row'][child]
        assert np.allclose(res.father[i, un], sim['G'][father, un])             # observed, exactly
        assert np.allclose(res.par_sum[i, un], sim['G'][father, un] + res.mother[i, un], atol=1e-5)
        assert tuple(res.parent_status[i]) == (1, 0)


@needs_fork
def test_per_parent_values_and_status_by_configuration():
    sim = simulate(8)
    res = run_wrapper(sim)
    kids = sim['kids']
    for i, r in enumerate(res.individuals):
        kd = sim['kind'][r]
        if kd in ('sib2', 'sib3'):
            assert tuple(res.parent_status[i]) == (1, 1)
            assert np.allclose(res.mother[i], res.father[i], equal_nan=True)
            assert np.allclose(res.par_sum[i], 2 * res.mother[i], atol=1e-5, equal_nan=True)
        elif kd in ('po1', 'po2'):
            assert tuple(res.parent_status[i]) == (1, 0)                       # father genotyped
            assert res.father_row[i] == sim['father_row'][r] and res.mother_row[i] == -1
    # full sibs share one target (one row of storage per family)
    s2 = [kr for f, kr in enumerate(sim['fam_kids']) if sim['fam_kind'][f] == 'sib2'][0]
    i0, i1 = np.searchsorted(res.individuals, s2)
    assert res.target[i0] == res.target[i1] and np.array_equal(res.par_sum[i0], res.par_sum[i1],
                                                               equal_nan=True)
    # accuracies from the posterior variance after the pass (the uncovered target stays NaN)
    cov = np.unique(res.target[res.source != ''])
    assert res.n_targets == 190 + 1 and np.isfinite(res.theta[cov]).all()
    assert np.allclose(res.tau2[cov], res.pcov.diagonal()[cov])
    assert np.isnan(res.theta[res.n_targets - 1])
    assert res.target_ids[res.target[i0]].startswith('c')


# ---- 7. blocks, threads, chromosomes --------------------------------------------------------------

@needs_fork
def test_results_do_not_depend_on_blocks_or_threads():
    sim = simulate(9, n_chr=2, m_chr=300, n_sib2=30, n_sib3=6, n_po1=20, n_po2=10, n_trio=4,
                   n_single=4)
    for phased in (False, True):
        ref = run_wrapper(sim, phased=phased, block_snps=600)               # whole run, 2 blocks
        for w, nt in ((47, 1), (300, 1), (101, 2), (None, 1)):
            r = run_wrapper(sim, phased=phased, block_snps=w, n_threads=nt)
            assert np.array_equal(r.par_sum, ref.par_sum, equal_nan=True), (phased, w, nt)
            assert np.array_equal(r.mother, ref.mother, equal_nan=True)
    # a subset of sites in a different order of chromosomes still keeps chromosomes apart
    sites = np.r_[np.arange(300, 330), np.arange(0, 40)]
    r = run_wrapper(sim, sites=sites)
    full = run_wrapper(sim)
    assert np.array_equal(r.par_sum, full.par_sum[:, sites], equal_nan=True)


@needs_fork
def test_diagnostics_and_manifest_entries():
    sim = simulate(10)
    res = run_wrapper(sim)
    d = res.diagnostics['snipar']
    assert d['ibd'] == 'segments' and d['phased'] is False and d['backup'] is False
    assert d['n_families'] == {'sibship': 100, 'one_parent': 90}
    assert set(d['per_snp']) >= {'ratio_ibd0', 'mendelian_error_ratio'}
    assert d['per_snp']['ratio_ibd0'].shape == (600,) and np.isfinite(d['per_snp']['ratio_ibd0']).all()
    import json
    json.dumps(res.to_dict())
    assert res.get('coverage').estimate == (res.source != '').mean()


@needs_fork
def test_invalid_and_monomorphic_frequencies():
    sim = simulate(11)
    f = sim['freq'].copy()
    G = sim['G'].copy()
    G[:, :3], f[:3] = 0, 0.0                       # monomorphic: both parents carry no A1
    G[:, 3:6], f[3:6] = 2, 1.0
    f[6] = np.nan                                  # no usable frequency
    res = fi.impute(G, make_graph(sim), 'snipar', targets=sim['kids'], freq=f,
                    ibd=seg_arrays(sim['segs']), pos=sim['pos'], chrom=sim['chrom'])
    c = res.source != ''
    assert (res.par_sum[c][:, :3] == 0).all() and (res.par_sum[c][:, 3:6] == 4).all()
    assert np.isnan(res.par_sum[:, 6]).all() and not np.isnan(res.par_sum[c][:, 7:]).any()


# ---- 8. IBD: inferred, and mate_freqs -------------------------------------------------------------

@needs_fork
def test_inferred_ibd_equals_the_fork_pipeline_and_is_accurate():
    """ibd='infer' per chromosome equals infer_ibd_arrays + impute_arrays called directly."""
    # (the first call compiles snipar's numba HMM: about 2 minutes on a loaded node, 0.5 s after)
    sim = simulate(12, n_chr=1, m_chr=600, n_sib2=25, n_sib3=0, n_po1=10, n_po2=0, n_trio=0,
                   n_single=0)
    res = run_wrapper(sim, ibd='infer', block_snps=200)
    keep, iid, father, mother, fid, U, P = _fork_arrays(sim)
    sibs = sarr.sibships_from_arrays(iid, father, mother, fid=fid)
    pairs = sarr.sibpairs_from_sibships(sibs, iid)
    used = np.unique(pairs)
    seg = sarr.infer_ibd_arrays(U[used], np.searchsorted(used, pairs), sim['cm'], sim['pos'],
                                freqs=sim['freq'], threads=1, seed=0, iid=iid[used])
    ibd = sarr.ibd_dict_from_segments(seg['id1'], seg['id2'], seg['start_bp'], seg['end_bp'],
                                      seg['state'])
    raw = sarr.impute_arrays(U, iid, father, mother, ibd, sim['pos'], freqs=sim['freq'], fid=fid,
                             threads=1)
    fam_t = family_of(sim, res)
    for k, f in enumerate(raw['families']):
        h = raw['imputed_par_gts'][k]
        if raw['parent'][k] < 0:
            assert np.allclose(res.target_par_sum[fam_t[str(f)]], 2 * h, atol=1e-5, equal_nan=True)
    r_inf, _ = _truth_corr(sim, res)
    r_true, _ = _truth_corr(sim, run_wrapper(sim))
    assert r_inf > 0.85 and abs(r_true - r_inf) < 0.03
    assert raises(ValueError, run_wrapper, sim, ibd='infer', cm=None)


@needs_fork
def test_mate_freqs_reach_one_parent_families_only():
    """mate_freqs equal to the pooled frequency changes nothing (2 f - f = f); another value
    changes one-parent families only and equals the direct call."""
    sim = simulate(13)
    f = sim['freq']
    base = run_wrapper(sim)
    same = run_wrapper(sim, fi.resolve('snipar').__class__('snipar', mate_freqs=f.copy()))
    assert np.array_equal(base.par_sum, same.par_sum, equal_nan=True)
    mf = np.full(f.size, 0.3)
    other = run_wrapper(sim, fi.resolve('snipar').__class__('snipar', mate_freqs=mf))
    kind = sim['kind'][other.individuals]
    sib = np.isin(kind, ('sib2', 'sib3'))
    one = np.isin(kind, ('po1', 'po2'))
    assert np.array_equal(other.par_sum[sib], base.par_sum[sib], equal_nan=True)
    assert not np.allclose(other.par_sum[one], base.par_sum[one])
    direct, raw = direct_by_family(sim, False, mate_freqs=mf)
    fam_t = family_of(sim, other)
    for fid_, (S, mo, fa) in direct.items():
        assert np.allclose(other.target_par_sum[fam_t[fid_]], S, atol=1e-5, equal_nan=True)
    assert raises(ValueError, fi.resolve, 'snipar:mate_freqs=0.3')


# ---- 9. the lazy import, the plan, the fileset ----------------------------------------------------

def test_lazy_import_names_the_fork():
    """Without snipar.imputation.arrays the error names the fork and its install command; a
    run of other methods never imports it."""
    from unittest import mock
    from falconer.fam_impute.methods import snipar as S
    with mock.patch.dict(sys.modules, {'snipar.imputation.arrays': None}):
        try:
            S._import_fork()
        except ImportError as e:
            msg = str(e)
        else:
            raise AssertionError('no ImportError')
        assert 'snipar.imputation.arrays' in msg and 'github.com/nunorgcarvalho/snipar' in msg
        assert "branch 'arrays'" in msg and '@460b8847030f7bdf01f1f68b9260f33fe2556250' in msg
        # through a run, before any work: the fork is needed as soon as a plan is made for it
        sim = simulate(1, n_chr=1, m_chr=20, n_sib2=3, n_sib3=0, n_po1=3, n_po2=0, n_trio=0,
                       n_single=0)
        assert raises(ImportError, run_wrapper, sim, per_parent=False)
        res = run_wrapper(sim, 'uaf_pop', ibd=None, per_parent=False)              # unaffected
        assert (res.source == 'uaf_pop').all()


@needs_fork
def test_plan_without_genotypes_and_the_fileset():
    import tempfile
    sim = simulate(14, n_chr=1, m_chr=100, n_sib2=10, n_sib3=0, n_po1=8, n_po2=0, n_trio=2,
                   n_single=2)
    graph = make_graph(sim)
    p = fi.plan(graph, 'snipar', sim['kids'], ibd=seg_arrays(sim['segs']))
    assert p.kind == 'block' and p.n_targets == 18 and p.state is not None
    assert len(p.rows) == len(set(p.rows.tolist()))
    # without IBD the sibships are not covered in the plan either
    p2 = fi.plan(graph, 'snipar', sim['kids'])
    assert p2.n_targets == 8
    with tempfile.TemporaryDirectory() as d:
        res = run_wrapper(sim, per_parent=False, out=os.path.join(d, 'x'), dtype='uint16')
        back = fi.read_v1(os.path.join(d, 'x'))
        assert back.n == res.n and np.allclose(back.par_sum, res.par_sum, atol=6e-5, equal_nan=True)
        assert np.array_equal(back.source, res.source)


# ---- the posterior covariance (task F5) -----------------------------------------------------

def test_pair_tables_give_the_closed_forms():
    """The pair likelihood tables under HWE priors reproduce the closed forms of the explainer:
    no parent, IBD0 S = g1 + g2 exactly; IBD2 g + 2f with variance 2f(1-f); IBD1 (1, 1): 1 + 2f
    with variance 2f(1-f); one parent and one child at IBD2: E[M] = f + P(other allele is 1)."""
    from falconer.fam_impute._snipar_lik import lik_tables, hwe
    L = lik_tables()
    f = np.linspace(0.05, 0.95, 7)
    hw = hwe(f)                                     # (7, 3)

    def sib_post(s, code):
        W = np.einsum('a,c,ac->ac', np.ones(3), np.ones(3), L[('sib', s)][code])
        p = np.einsum('fa,fc,ac->fac', hw, hw, W)
        Z = p.sum(axis=(1, 2))
        ok = Z > 0
        S_grid = np.add.outer(np.arange(3), np.arange(3))
        Zs = np.where(ok, Z, 1.0)
        mu = (p * S_grid[None]).sum(axis=(1, 2)) / Zs
        v = np.maximum((p * (S_grid ** 2)[None]).sum(axis=(1, 2)) / Zs - mu * mu, 0.0)
        return mu, v, ok

    def par_post(s, code):
        p = hw * L[('par', s)][code][None, :]
        Z = p.sum(axis=1)
        ok = Z > 0
        Zs = np.where(ok, Z, 1.0)
        c = np.arange(3)
        mu = (p * c[None]).sum(axis=1) / Zs
        v = np.maximum((p * (c ** 2)[None]).sum(axis=1) / Zs - mu * mu, 0.0)
        return mu, v, ok

    for g1 in range(3):
        for g2 in range(3):
            mu, v, ok = sib_post(0, g1 * 3 + g2)
            assert ok.all() and np.allclose(mu, g1 + g2) and np.allclose(v, 0)
        mu, v, ok = sib_post(2, g1 * 4)
        assert np.allclose(mu, g1 + 2 * f) and np.allclose(v, 2 * f * (1 - f))
    mu, v, ok = sib_post(2, 1)                       # (0, 1) at IBD2
    assert not ok.any()
    mu, v, ok = sib_post(1, 4)                       # (1, 1) at IBD1
    assert np.allclose(mu, 1 + 2 * f) and np.allclose(v, 2 * f * (1 - f))
    mu, v, ok = sib_post(1, 2)                       # (0, 2) impossible
    assert not ok.any()
    # gp = 1, child 1 (IBD2 with itself): the missing parent transmitted 1 with probability f
    mu, v, ok = par_post(2, 9 + 4)
    assert np.allclose(mu, 2 * f)
    # gp = 0, two children 0, 0 at IBD1: f / (2 - f), the core's formula
    mu, v, ok = par_post(1, 0)
    assert np.allclose(mu, f / (2 - f))


@needs_fork
def test_posterior_reproduces_the_core():
    """The recomputation of `_snipar_lik.block_posterior(prior=None)` equals the core's imputed
    values in every cell: unphased and phased, with missing calls, with backup, with mate
    frequencies, and with per-row frequencies on a slice of the SNPs."""
    from falconer.fam_impute._snipar_lik import SniparFamilies, block_posterior
    for seed, phased, miss, backup, mate in ((2, False, 0.03, False, False),
                                             (2, True, 0.03, False, True),
                                             (3, False, 0.0, True, False),
                                             (3, True, 0.02, True, True),
                                             (4, False, 0.02, True, 'rows'),
                                             (4, True, 0.02, False, 'rows')):
        sim = simulate(seed)
        n, m = sim['G'].shape
        rng = np.random.default_rng(seed + 40)
        mask = rng.random((n, m)) < miss if miss else None
        keep, iid, father, mother, fid, U, P = _fork_arrays(sim, mask=mask)
        segs = [x for x in sim['segs'] if not backup or rng.random() > 0.3]
        c = list(zip(*segs))
        ibd = sarr.ibd_dict_from_segments(['g%d' % a for a in c[0]], ['g%d' % b for b in c[1]],
                                          np.array(c[3]), np.array(c[4]), np.array(c[5]))
        fr, core = sim['freq'], slice(None)
        mf = np.clip(sim['freq'] + rng.normal(0, 0.05, m), 0.01, 0.99) if mate else None
        if mate == 'rows':
            fr = np.clip(fr[None, :] + rng.normal(0, 0.05, (U.shape[0], m)), 0.02, 0.98)
            mf = np.where(rng.random(fr.shape) < 0.1, np.nan, np.clip(fr + 0.03, 0, 1))
            core = slice(100, 400)
        res = sarr.impute_arrays(U, iid, father, mother, ibd, sim['pos'],
                                 phased=P if phased else None, freqs=fr, fid=fid,
                                 threads=1, use_backup=backup, mate_freqs=mf)
        fams = SniparFamilies(res['offspring'], res['parent'], iid)
        lp = block_posterior(fams, U, fr, ibd, sim['pos'], core=core,
                             PH=P if phased else None, mate=mf, use_backup=backup)
        h, V, D = lp.h, lp.V, lp.D
        hc = res['imputed_par_gts'][:, core]
        assert np.array_equal(np.isnan(h), np.isnan(hc))
        assert np.allclose(h, hc, atol=1e-5, equal_nan=True), (seed, phased, backup)
        fin = np.isfinite(h)
        assert (V[fin] >= 0).all() and np.isfinite(V[fin]).all()
        if not backup:
            assert np.allclose(D, 0)            # true IBD: the pairs of a list agree


def _realized_and_reported(sim, res):
    """(realized, reported) per covered family: the mean over SNPs of the squared error of the
    mean parent in sigma^2 units (a NaN SNP counted at the mean, as RDR does) and pcov's
    diagonal."""
    p = sim['freq']
    s2 = 2 * p * (1 - p)
    P = res.pcov.diagonal()
    err, rep = [], []
    for f, krows in enumerate(sim['fam_kids']):
        k = np.searchsorted(res.individuals, krows[0])
        if res.source[k] == '':
            continue
        t = res.target[k]
        if sim['fam_kind'][f] in ('po1', 'po2'):
            S = sim['G'][sim['fam_parent_row'][f]] + sim['truth_mother'][f]
        else:
            S = 2 * sim['truth_mother'][f]
        Sh = np.asarray(res.target_par_sum[t], dtype=np.float64)
        Sh = np.where(np.isfinite(Sh), Sh, 4 * p)
        err.append(np.mean(((Sh - S) / 2) ** 2 / s2))
        rep.append(P[t])
    return np.array(err), np.array(rep)


@needs_fork
def test_pcov_matches_realized_errors():
    """pcov's diagonal for snipar targets against the realized error variance of the mean
    parent (sigma^2 units), per family: the means agree within 3%, family by family the two
    correlate above 0.9, and no cell is left unreproduced."""
    for seed, phased, miss in ((1, False, 0.0), (2, True, 0.03), (5, False, 0.03)):
        sim = simulate(seed)
        n, m = sim['G'].shape
        mask = (np.random.default_rng(seed + 9).random((n, m)) < miss) if miss else None
        res = run_wrapper(sim, phased=phased, mask=mask, block_snps=170)
        d = res.diagnostics['snipar']['pcov']
        assert d['mismatch_cells'] == 0 and d['spread_mean'] <= 1e-24
        err, rep = _realized_and_reported(sim, res)
        assert err.size == 190
        assert abs(err.mean() / rep.mean() - 1) < 0.03, (err.mean(), rep.mean())
        assert np.corrcoef(err, rep)[0, 1] > 0.9
        # the one-parent families are imputed better than the two-sib families
        kinds = np.array([k for k in sim['fam_kind'] if k in ('sib2', 'sib3', 'po1', 'po2')])
        assert rep[kinds == 'po2'].mean() < rep[kinds == 'sib2'].mean()
        # independent of the block size
        res2 = run_wrapper(sim, phased=phased, mask=mask, block_snps=97)
        assert np.allclose(res2.pcov.diagonal(), res.pcov.diagonal())


@needs_fork
def test_pcov_off_and_nan_cells():
    """`snipar:pcov=false` skips the variance (no pcov); a SNP snipar leaves NaN (IBD removed)
    counts at the prior variance 1/2 of the mean parent."""
    sim = simulate(1)
    res = run_wrapper(sim, 'snipar:pcov=false')
    assert res.pcov is None and 'pcov' not in res.diagnostics['snipar']
    segs = [x for x in sim['segs'] if x[5] != 1]                 # no IBD1 segments
    full = run_wrapper(sim)
    # without pcov every covered proband still gets theta_perp: its expected value, which
    # matches the posterior's average per family kind (information profile)
    cv = res.source != ''
    fr, ff = res.frame()[cv], full.frame()[cv]
    assert np.isfinite(fr['theta_perp']).all() and (fr['theta_perp_from'] == 'expected').all()
    assert (ff['theta_perp_from'] == 'posterior').all()
    assert np.allclose(fr['tp_nuclear'], fr['theta_perp']) and (fr['tp_relatives'] == 0).all()
    # (expected against posterior: test_fam_impute_profile.py)
    # snipar's mean weight is 1 - theta (an allele is read or filled at the frequency)
    assert np.allclose(ff['mean_weight'], 1 - ff['theta'])
    holey = run_wrapper(sim, ibd=seg_arrays(segs))
    cov = np.unique(holey.target[holey.source != ''])           # the snipar targets
    S = np.asarray(holey.target_par_sum, dtype=np.float64)[cov]
    hole = np.isnan(S).any(axis=1)
    assert hole.sum() > 50
    assert np.array_equal(cov, np.unique(full.target[full.source != '']))
    P0, P1 = full.pcov.diagonal()[cov], holey.pcov.diagonal()[cov]
    assert (P1[hole] > P0[hole]).all()
    assert (P1 >= P0 - 1e-12).all()
    # each changed cell costs at most the prior 1/2 (per SNP of the average)
    S0 = np.asarray(full.target_par_sum, dtype=np.float64)[cov]
    changed = ~np.isclose(S, S0, atol=1e-6)               # NaN in S counts as changed
    assert np.all(P1 - P0 <= 0.5 * changed.sum(axis=1) / S.shape[1] + 1e-12)


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


if __name__ == '__main__':
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)
