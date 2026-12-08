#!/usr/bin/env python3
"""The N_eff of fam_impute at the plan and at stage 5 (task NEFF-2): `plan.neff()` /
`fam_impute.plan_neff`, the result's `neff_snp`, `theta_perp_emp`, `neff()` and
`calibration()`, the log lines, the fileset columns and the snipar per-cell hook.

Checks:
  * a mixed cohort (trios, mother-only duos, sib pairs, lone probands) under glaive with a
    uaf_pop fallback: the a-priori and after-imputation tables agree exactly for linear
    methods; per SNP, Theta and n_covered are the covered probands' sums (0 at an invalid
    SNP), sum Omega~ has 1' Omega~ 1 = Theta and the closed forms by configuration; the
    calibration ratio of every method is within 5%;
  * the realized variance of the direct effect over null phenotypes (pooled Model 1 OLS per
    SNP) equals the per-SNP prediction 2 / (V N_eff) within Monte Carlo error;
  * af_* probands (theta_perp < 0) are left out and counted, neff=False skips everything, the
    sums do not depend on block_snps or n_threads, the fileset carries the fields;
  * a tiny popstatgensim cohort (when popstatgensim is on the path): tier A equals tier B
    for linear methods, the calibration and the truth-based error variance agree;
  * snipar (when the fork is installed): the per-cell hook's per-SNP Theta averages to the
    targets' theta_perp, the calibration holds, and plan.neff() with the frequencies gives the
    expected (tier A) value close to the posterior one.
Simulated data only.

    python3 tests/api/test_fam_impute_neff_stage.py        (or: pytest tests/api)
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

from falconer import fam_impute as fi  # noqa: E402
from falconer.fam_impute import neff as N  # noqa: E402

METHODS = ['glaive', 'uaf_pop']


def mixed_cohort(n_trio=150, n_duo=150, n_sib=150, n_lone=150, m=1500, seed=3):
    """Genotypes (rows: genotyped parents, then children) and the parent columns of a cohort of
    trios, mother-only duos (father latent), sib pairs without parents and lone probands;
    Mendelian transmission at Hardy-Weinberg frequencies."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.1, 0.9, m)

    def hap(k):
        return (rng.random((k, m)) < p).astype(np.int8)

    rows, mo, fa, fam, kinds = [], [], [], [], []

    def add(g, m_=-1, f_=-1, family=-1, kind=''):
        rows.append(g)
        mo.append(m_)
        fa.append(f_)
        fam.append(family)
        kinds.append(kind)
        return len(rows) - 1

    def child(hm, hf):
        pick_m = rng.random(m) < 0.5
        pick_f = rng.random(m) < 0.5
        return np.where(pick_m, hm[0], hm[1]) + np.where(pick_f, hf[0], hf[1])

    fid = 0
    for kind, n_f in (('trio', n_trio), ('duo', n_duo), ('sib', n_sib), ('lone', n_lone)):
        for _ in range(n_f):
            hm, hf = hap(2), hap(2)
            mrow = add(hm.sum(0), kind='parent') if kind in ('trio', 'duo') else -1
            frow = add(hf.sum(0), kind='parent') if kind == 'trio' else -1
            for _ in range(2 if kind == 'sib' else 1):
                add(child(hm, hf), mrow, frow, fid if kind == 'sib' else -1, kind)
            fid += 1
    G = np.array(rows, dtype=np.float64)
    kinds = np.array(kinds)
    kids = np.flatnonzero(kinds != 'parent')
    probands = np.zeros(G.shape[0], dtype=bool)
    probands[kids] = True
    g = fi.FamilyGraph.from_parents(np.array(mo), np.array(fa), family=np.array(fam),
                                    probands=probands)
    return G, g, kids, kinds, p


def _get(df, est, tg, col='neff'):
    sel = df[(df['estimator'] == est) & (df['target'] == tg)]
    assert len(sel) == 1, (est, tg)
    return float(sel[col].iloc[0])


def test_tables_sums_and_calibration():
    G, g, kids, kinds, p = mixed_cohort()
    f = p.copy()
    f[7] = np.nan                                   # one SNP without a usable frequency
    logged = []
    res = fi.impute(G, g, METHODS, targets=kids, freq=f, log=logged.append)
    assert res.neff_snp is not None and res.theta_perp_emp is not None
    tp = res.theta_perp[res.target]
    # a priori = after imputation (linear methods: the plan's theta_perp is the result's)
    pl = fi.plan(g, METHODS, kids)
    plog = []
    A = fi.plan_neff(pl, log=plog.append)
    B = res.neff()
    for est, tg in (('pooled_m1', 'delta'), ('pooled_m1', 'alpha'), ('pooled_m1', 'beta'),
                    ('pooled_m2', 'delta'), ('stratified', 'delta'), ('sibdiff', 'delta'),
                    ('rdr_3comp', 'rdr_vp'), ('rdr_2comp', 'rdr_vo')):
        assert np.isclose(_get(A, est, tg), _get(B, est, tg), rtol=1e-12), (est, tg)
    # the cohort values are neff's on the probands' theta_perp
    Theta, Nn = tp.sum(), float(kids.size)
    assert np.isclose(_get(B, 'pooled_m1', 'alpha'), Theta, rtol=1e-12)
    assert np.isclose(_get(B, 'pooled_m1', 'delta'), 2 * Nn * Theta / (Nn + Theta), rtol=1e-12)
    assert np.isclose(_get(B, 'stratified', 'delta'), N.neff_stratified_sum(tp), rtol=1e-9)
    assert np.isclose(_get(B, 'sibdiff', 'delta'), 150.0)
    assert np.isclose(_get(B, 'pooled_m1', 'delta', 'neff_tan'),
                      _get(B, 'pooled_m1', 'delta') / 2, rtol=1e-12)
    # theta_perp by configuration: trio 1, sib pair 1/3 (linear), lone 0
    for kind, want in (('trio', 1.0), ('sib', 1 / 3), ('lone', 0.0)):
        sel = kinds[res.individuals] == kind
        assert np.allclose(tp[sel], want, atol=1e-6), kind
    # per SNP: the covered probands' sums, nothing at the invalid SNP
    snp = res.neff_snp
    ok = np.arange(res.m) != 7
    assert np.allclose(snp['Theta'][ok], Theta, rtol=1e-9) and snp['Theta'][7] == 0
    assert np.all(snp['n_covered'][ok] == kids.size) and snp['n_covered'][7] == 0
    om = np.stack([snp['Omega_pp'], snp['Omega_pm'], snp['Omega_mm']], 1)
    one = np.array([1.0, 2.0, 1.0])
    assert np.allclose(om[ok] @ one, snp['Theta'][ok], rtol=1e-9)          # 1' Omega 1 = Theta
    # closed forms: trio I - J/4; duo, father latent: P_ff = 4 tau2; sibs and lone (theta/4) J
    st = res.parent_status
    t2 = res.tau2[res.target]
    want = np.zeros(3)
    for i in range(res.n):
        if st[i, 0] == 0 and st[i, 1] == 0:
            want += [0.75, -0.25, 0.75]
        elif st[i, 0] == 0:
            want += [0.75 - 4 * t2[i], -0.25, 0.75]
        else:
            want += [tp[i] / 4, tp[i] / 4, tp[i] / 4]
    assert np.allclose(om[0], want, rtol=1e-9)
    # per-SNP summaries: constant here, so median = harmonic = the cohort value
    for col in ('neff_median', 'neff_harmonic'):
        assert np.isclose(_get(B, 'pooled_m1', 'delta', col), _get(B, 'pooled_m1', 'delta'),
                          rtol=1e-9)
    assert _get(B, 'pooled_m1', 'delta', 'n_snps') == res.m - 1
    # calibration: every method within 5%, the lone probands' empirical value about 0
    cal = res.calibration()
    assert not cal['flag'].any()
    row = cal[cal['group'] == 'glaive'].iloc[0]
    assert abs(row['ratio'] - 1) < 0.03
    assert res.diagnostics['neff']['calibration_snps'] == res.m - 1
    # the frame and the log
    fr = res.frame()
    assert np.allclose(fr['nu_direct'], N.nu(tp), equal_nan=True)
    assert np.array_equal(fr['theta_perp_emp'], res.theta_perp_emp, equal_nan=True)
    head = [x for x in logged if x.startswith('after imputation: N_eff (trio units) direct')]
    assert len(head) == 1 and 'Tan et al. units' in head[0]
    assert any(x.startswith('calibration (empirical / reported theta_perp') for x in logged)
    assert any(x.startswith('N_eff after imputation, per SNP') for x in logged)
    assert any(x.startswith('a priori: N_eff (trio units) direct') for x in plog)
    assert res.diagnostics['neff']['table'][0]['estimator'] == 'pooled_m1'
    # r: the trait version raises the sibs' information (GLS), and the RDR rows ignore r
    B3 = res.neff(r=0.3)
    assert _get(B3, 'pooled_m1', 'delta') > _get(B, 'pooled_m1', 'delta')
    assert np.isclose(_get(B3, 'rdr_3comp', 'rdr_vp'), _get(B, 'rdr_3comp', 'rdr_vp'))


def test_realized_direct_effect_variance_matches_prediction():
    """Null phenotypes, OLS y ~ 1 + g + S_hat per SNP: the mean of delta_hat^2 V N_eff / 2 over
    SNPs and replicates is 1 (sigma^2 = 1), N_eff the per-SNP pooled Model 1 value of stage 5."""
    G, g, kids, kinds, p = mixed_cohort(seed=11)
    res = fi.impute(G, g, METHODS, targets=kids, freq=p)
    d = N.pooled_m1(res.neff_snp['n_covered'], res.neff_snp['Theta'])['delta']
    rng = np.random.default_rng(12)
    gk = G[res.individuals]
    S = np.asarray(res.par_sum, dtype=np.float64)
    gc = gk - gk.mean(0)
    Sc = S - S.mean(0)
    a11, a12, a22 = (gc * gc).sum(0), (gc * Sc).sum(0), (Sc * Sc).sum(0)
    det = a11 * a22 - a12 ** 2
    V = 2 * p * (1 - p)
    z = []
    for _ in range(6):
        y = rng.standard_normal(res.n)
        y = y - y.mean()
        b1, b2 = y @ gc, y @ Sc
        delta = (a22 * b1 - a12 * b2) / det
        z.append(delta ** 2 * V * d / 2)
    ratio = float(np.mean(z))
    assert abs(ratio - 1) < 0.06, ratio


def test_af_left_out_neff_off_and_invariance():
    G, g, kids, kinds, p = mixed_cohort(n_trio=40, n_duo=40, n_sib=40, n_lone=40, m=300)
    logged = []
    r = fi.impute(G, g, 'af_pop', targets=kids, freq=p, log=logged.append)
    assert any('theta_perp < 0 left out' in x for x in logged)
    assert len(r.neff()) == 0 and np.all(r.neff_snp['Theta'] == 0)
    cal = r.calibration()
    assert cal is not None and len(cal) == 0
    off = fi.impute(G, g, METHODS, targets=kids, freq=p, neff=False)
    assert off.neff_snp is None and off.theta_perp_emp is None and 'neff' not in off.diagnostics
    assert 'theta_perp_emp' not in off.frame() and 'nu_direct' in off.frame()
    ref = fi.impute(G, g, METHODS, targets=kids, freq=p, block_snps=300)
    for w, nt in ((7, 1), (64, 2)):
        o = fi.impute(G, g, METHODS, targets=kids, freq=p, block_snps=w, n_threads=nt)
        assert np.array_equal(o.theta_perp_emp, ref.theta_perp_emp, equal_nan=True)
        for k in ref.neff_snp:
            assert np.array_equal(o.neff_snp[k], ref.neff_snp[k], equal_nan=True), k
    # a calibration subset: every k-th SNP
    sub = fi.impute(G, g, METHODS, targets=kids, freq=p, neff_snps=100)
    assert sub.diagnostics['neff']['calibration_snps'] == 100
    none = fi.impute(G, g, METHODS, targets=kids, freq=p, neff_snps=0)
    assert np.all(np.isnan(none.theta_perp_emp)) and none.neff_snp is not None


def test_fileset_round_trip():
    G, g, kids, kinds, p = mixed_cohort(n_trio=20, n_duo=20, n_sib=20, n_lone=20, m=120)
    with tempfile.TemporaryDirectory() as tmp:
        prefix = os.path.join(tmp, 'run')
        res = fi.impute(G, g, METHODS, targets=kids, freq=p, out=prefix)
        assert os.path.exists(prefix + '.neff_snp.npy')
        rd = fi.read_v1(prefix)
        assert np.allclose(rd.theta_perp_emp, res.theta_perp_emp, rtol=1e-12, equal_nan=True)
        for k in res.neff_snp:
            assert np.array_equal(rd.neff_snp[k], res.neff_snp[k], equal_nan=True)
        a, b = rd.neff(), res.neff()
        assert np.allclose(a['neff'], b['neff'], rtol=1e-9)


# ---- a popstatgensim cohort -----------------------------------------------------------------------

def test_psgs_cohort_apriori_after_and_calibration():
    """On a tiny popstatgensim cohort (skipped without popstatgensim, PYTHONPATH=<psgs>/src):
    for linear methods the a-priori table equals the after-imputation one, the calibration
    ratio is within 5%, and the realized error of the imputed mean parent (the simulator's
    truth) matches the reported tau2 within 10%."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'fam_impute_bench_neff', os.path.join(ROOT, 'fam_impute', 'bench', 'neff_stage.py'))
    nb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nb)
    try:
        nb.bench._psgs()
    except ImportError:
        print('     (popstatgensim not on the path: skipped)')
        return
    sim = nb.bench.simulate('rm', 'tiny', 2)
    inp = sim['inp']
    packed, n = inp.geno
    freq = np.asarray(inp.freq, dtype=np.float64)
    S_true = inp.true_parent_sum()
    mm = fi.MeanModel.given(freq, np.arange(freq.size), freq.size)
    for key in ('lin_FS', 'glaive'):
        A = fi.plan_neff(fi.plan(inp.fam, key, mean=mm))
        res = fi.impute((packed, n), inp.fam, key, chrom=inp.chrom, pos=inp.pos, cm=inp.cm)
        B = res.neff()
        for est, tg in (('pooled_m1', 'delta'), ('pooled_m1', 'alpha'), ('stratified', 'delta')):
            assert np.isclose(_get(A, est, tg), _get(B, est, tg), rtol=1e-9), (key, est, tg)
        cal = res.calibration()
        assert abs(cal[cal['group'] == 'all']['ratio'].iloc[0] - 1) < 0.05, key
        ratio, k = nb.truth_tau2(res, S_true, freq)
        assert k > 0 and abs(ratio - 1) < 0.1, (key, ratio)


# ---- snipar ---------------------------------------------------------------------------------------

def _snipar():
    try:
        import importlib
        importlib.import_module('snipar.imputation.arrays')
        import test_fam_impute_snipar as T
    except ImportError:
        print('     (the snipar fork is not installed: skipped)')
        return None
    return T


def test_snipar_hook_calibration_and_expected():
    T = _snipar()
    if T is None:
        return
    sim = T.simulate(seed=4, m_chr=1200)
    res = T.run_wrapper(sim, 'snipar:backup=true')
    covered = res.source != ''
    tp = res.theta_perp[res.target][covered]
    snp = res.neff_snp
    # no NaN cell with backup on: the per-cell sums average to the targets' theta_perp
    assert np.all(snp['n_covered'] == covered.sum())
    assert np.isclose(snp['Theta'].mean(), tp.sum(), rtol=1e-9)
    assert snp['Theta'].std() > 0                        # it varies with IBD and frequency
    cal = res.calibration()
    assert not cal['flag'].any()
    assert abs(cal[cal['group'] == 'all']['ratio'].iloc[0] - 1) < 0.05
    # Model 2 is not tabulated: no-parent sibships have no per-parent covariance
    assert 'pooled_m2' not in set(res.neff()['estimator'])
    assert np.isnan(snp['Omega_pp']).all()
    # tier A: the expected theta_perp from the frequencies, near the posterior one
    mm = fi.MeanModel.given(sim['freq'], np.arange(sim['freq'].size), sim['freq'].size)
    pl = fi.plan(T.make_graph(sim), 'snipar:backup=true', sim['kids'],
                 ibd=T.seg_arrays(sim['segs']), mean=mm)
    A = pl.neff()
    a = _get(A, 'pooled_m1', 'alpha')
    b = _get(res.neff(), 'pooled_m1', 'alpha')
    assert abs(a / b - 1) < 0.08, (a, b)
    # without the frequencies, an unphased block plan has no theta_perp before genotypes
    logged = []
    pl0 = fi.plan(T.make_graph(sim), 'snipar', sim['kids'], ibd=T.seg_arrays(sim['segs']))
    assert len(pl0.neff(log=logged.append)) == 0
    assert any('no theta_perp left out' in x for x in logged)


if __name__ == '__main__':
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)
