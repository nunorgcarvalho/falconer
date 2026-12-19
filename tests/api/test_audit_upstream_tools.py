"""Regression tests for the D-0211 audit fixes in the upstream falconer tools (batch 2).

Each test reproduces one verified claim of notes/math_audit_20261218/verification_falconer_batch2.md
(thesisMgr) on a small toy, and fails on the code before the fix.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from falconer._tools import import_tool  # noqa: E402


# --- #2 SLDP spectrum truncation --------------------------------------------------------------
def test_sldp_truncated_keeps_crossing_value():
    S = import_tool('fastldsc', 'sldp')
    assert S.truncated(np.array([.96, .04]), 95) == 1          # was 0: an empty SVD
    assert S.truncated(np.array([.5, .3, .16, .04]), 95) == 3  # was 2: only 80% kept
    assert S.truncated(np.array([.5, .5]), 100) == 2
    # cumulative share short of pct by rounding: keep everything
    assert S.truncated(np.array([1.0, 1e-17]), 100.0 + 1e-12) == 2


# --- #3 SLDP sign-flip p-value over T draws ---------------------------------------------------
@pytest.mark.parametrize('fallback', [False, True])
def test_sldp_signflip_p_over_populated_draws(fallback, monkeypatch):
    S = import_tool('fastldsc', 'sldp')
    if fallback:
        monkeypatch.setenv('FASTLDSC_NO_FASTFLIP', '1')
    rng = np.random.default_rng(3)
    q = rng.normal(size=12)
    signs = 1 - 2 * ((np.arange(2 ** 12)[:, None] >> np.arange(12)) & 1)
    exact = np.mean(np.abs(signs @ q) >= abs(q.sum()))
    np.random.seed(11)
    p, z = S.signflip(q, 1000)
    assert abs(p - exact) < 0.06, (p, exact)       # was deflated ~100-fold (1000 / 1e5)
    assert np.isfinite(z)
    # score exactly 0: p = 1 and z = 0 (was p = T / 1e5 and z = NaN)
    q0 = np.array([1.0, -1.0, 2.0, -2.0])
    np.random.seed(1)
    p0, z0 = S.signflip(q0, 1000)
    assert p0 == 1.0 and z0 == 0.0


# --- TWAS toy: a reference panel, one gene's weight file and one GWAS -------------------------
def _twas_toy(d, W, models, cv_rsq, ze_gwas, G=None, n=300, seed=5, nmiss=0):
    """Write a one-gene FUSION-style TWAS input under d; returns the CLI arguments of assoc.
    W: p x M weights (columns `models`); ze_gwas: GWAS Z of the p SNPs (NaN = absent)."""
    from collections import OrderedDict
    import pandas as pd
    twas = os.path.join(ROOT, 'twas')
    if twas not in sys.path:
        sys.path.insert(0, twas)
    from fasttwas import rdata
    from fasttwas.bedwrite import write_bed
    p = W.shape[0]
    rng = np.random.default_rng(seed)
    if G is None:
        G = rng.binomial(2, rng.uniform(0.1, 0.5, size=p)[:, None], size=(p, n)).astype(float)
    snp = ['rs%d' % (k + 1) for k in range(p)]
    bim = pd.DataFrame(dict(CHR=1, SNP=snp, CM=0.0, BP=1000 + 10 * np.arange(p), A1='A', A2='G'))
    fam = pd.DataFrame(dict(FID=['f%d' % i for i in range(G.shape[1])],
                            IID=['i%d' % i for i in range(G.shape[1])], P=0, M=0, S=0, Y=-9))
    write_bed(os.path.join(d, 'ref.1'), G, bim, fam)
    obj = OrderedDict()
    obj['wgt.matrix'] = rdata.matrix(np.asarray(W, float), snp, list(models))
    obj['snps'] = rdata.RFrame(OrderedDict(
        V1=np.ones(p, dtype=np.int32), V2=np.array(snp, dtype=object), V3=np.zeros(p),
        V4=np.asarray(bim.BP, dtype=np.int32), V5=np.array(['A'] * p, dtype=object),
        V6=np.array(['G'] * p, dtype=object)))
    obj['cv.performance'] = rdata.matrix(np.array([cv_rsq, [1e-10 if r == max(cv_rsq) else 0.5 for r in cv_rsq]], float),
                                         ['rsq', 'pval'], list(models))
    obj['hsq'] = np.array([0.2, 0.01])
    obj['hsq.pv'] = np.array([1e-10])
    obj['N.tot'] = np.array([500], dtype=np.int32)
    rdata.save(os.path.join(d, 'G1.wgt.RDat'), obj)
    with open(os.path.join(d, 'w.pos'), 'w') as f:
        f.write('WGT\tID\tCHR\tP0\tP1\tN\nG1.wgt.RDat\tG1\t1\t1000\t%d\t500\n' % (1000 + 10 * p))
    ok = ~np.isnan(ze_gwas)
    pd.DataFrame(dict(SNP=np.array(snp)[ok], A1='A', A2='G', Z=np.asarray(ze_gwas)[ok])).to_csv(
        os.path.join(d, 'gwas.txt'), sep='\t', index=False)
    return ['assoc', '--sumstats', os.path.join(d, 'gwas.txt'), '--weights', os.path.join(d, 'w.pos'),
            '--weights_dir', d, '--ref_ld_chr', os.path.join(d, 'ref.'), '--chr', '1',
            '--out', os.path.join(d, 'out.dat')]


def _twas_run(args):
    import subprocess
    import pandas as pd
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'twas', 'fasttwas.py')] + args,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    out = args[args.index('--out') + 1]
    return pd.read_csv(out, sep='\t')


# --- #13 TWAS COLOC uses the eQTL Z-scores, not the zeroed top1 weights ----------------------
def test_twas_coloc_uses_full_eqtl_z_when_top1_wins(tmp_path):
    from falconer import coloc as gcoloc
    p = 30
    rng = np.random.default_rng(13)
    ze = rng.normal(size=p)
    ze[[4, 5, 6]] = [6.0, 5.8, 5.5]           # an eQTL signal over three SNPs
    zg = rng.normal(size=p)
    zg[[5, 6]] = [7.0, 6.5]                   # GWAS lead at another SNP of the same signal
    W = np.column_stack([ze, 0.01 * ze])
    args = _twas_toy(str(tmp_path), W, ['top1', 'lasso'], [0.3, 0.01], zg)
    tb = _twas_run(args + ['--coloc_P', '1', '--GWASN', '50000'])
    assert tb.MODEL[0] == 'top1'
    n_e, N = 500.0, 50000.0
    want = gcoloc.abf(ze / np.sqrt(n_e), np.full(p, 1 / n_e), zg / np.sqrt(N), np.full(p, 1 / N))[1]
    ez0 = np.zeros(p)
    ez0[4] = ze[4]
    zeroed = gcoloc.abf(ez0 / np.sqrt(n_e), np.full(p, 1 / n_e), zg / np.sqrt(N), np.full(p, 1 / N))[1]
    assert abs(want[4] - zeroed[4]) > 0.05     # the toy separates the two
    assert abs(tb['COLOC.PP4'][0] - round(float(want[4]), 3)) < 1e-9


# --- #16 TWAS with a SNP monomorphic in the LD reference --------------------------------------
def test_twas_monomorphic_reference_snp_gives_finite_z(tmp_path):
    p, n = 20, 300
    rng = np.random.default_rng(16)
    G = rng.binomial(2, 0.3, size=(p, n)).astype(float)
    G[7] = 0.0                                  # monomorphic in the reference panel
    w = rng.normal(size=p)
    W = np.column_stack([w, w])
    zg = rng.normal(size=p)
    tb = _twas_run(_twas_toy(str(tmp_path), W, ['top1', 'lasso'], [0.01, 0.3], zg, G=G))
    assert tb.MODEL[0] == 'lasso'
    assert np.isfinite(tb['TWAS.Z'][0])         # was NaN: 0 x NaN in the predictor


# --- #24 SMR/HEIDI pchisqsum: NaN saddle point falls back on Satterthwaite --------------------
def test_smr_pchisqsum_finite_at_extremes():
    from falconer import smr
    lam = np.array([3.0, 1.5, 0.7, 0.2, 0.1])
    for f in (smr.pchisqsum, smr._py_pchisqsum):
        for x in (0.0, 1e6):
            p = f(x, lam)
            assert np.isfinite(p) and 0.0 <= p <= 1.0, (f.__name__, x, p)   # was NaN
        assert f(0.0, lam) == pytest.approx(1.0)
        assert f(1e6, lam) < 1e-100
        assert abs(f(10.0, lam) - smr._py_pchisqsum(10.0, lam)) < 1e-12


# --- #25 PRS-CS parser: one allele test order for BETA and for the LD sign (FLP) --------------
def test_prscs_parse_ambiguous_snp_consistent_sign(tmp_path):
    P = import_tool('fastprscs', 'parse')
    # SNP, reference alleles (= summary statistics), .bim alleles
    rows = [('s1', 'A', 'T', 'T', 'A'), ('s2', 'C', 'G', 'G', 'C'), ('s3', 'A', 'G', 'G', 'A'),
            ('s4', 'A', 'G', 'A', 'G'), ('s5', 'A', 'T', 'A', 'T'), ('s6', 'A', 'G', 'C', 'T')]

    class _Ref:
        def get(self, chrom):
            return dict(SNP=[r[0] for r in rows], A1=[r[1] for r in rows], A2=[r[2] for r in rows],
                        MAF=[0.3] * len(rows), BP=list(range(len(rows))), CHR=[1] * len(rows))

    class _Bim:
        def get(self, chrom):
            return [(r[0], r[3], r[4]) for r in rows]

    f = tmp_path / 'sst.txt'
    f.write_text('SNP A1 A2 BETA SE\n' + ''.join('%s %s %s 0.1 0.01\n' % r[:3] for r in rows))
    out = P.parse_sumstats(_Ref(), _Bim(), P.Sumstats(str(f)), 10000, 1)
    assert out['n_comm'] == len(rows)
    # the summary statistics carry the reference alleles, so BETA and the LD must flip together:
    # the relative sign FLP * sign(BETA) is +1 for every SNP (was -1 for s1 and s2)
    rel = np.array(out['FLP']) * np.sign(out['BETA'])
    assert (rel == 1).all(), dict(zip(out['SNP'], rel))


# --- SuSiE toy ---------------------------------------------------------------------------------
def _susie_toy(n=500, p=50, seed=29):
    rng = np.random.default_rng(seed)
    X = rng.binomial(2, 0.3, size=(n, p)).astype(float)
    y = 0.6 * X[:, 7] + rng.normal(size=n)
    return X, y


# --- #29a SuSiE: median_abs_corr alone still reports credible sets ----------------------------
def test_susie_median_abs_corr_alone_gives_sets():
    from falconer import susie as S
    X, y = _susie_toy()
    f = S.susie(X, y, L=3, min_abs_corr=None, median_abs_corr=0.5)
    assert f.sets is not None and len(f.sets.cs) >= 1      # was None (median filter ignored)
    assert any(7 in cs for cs in f.sets.cs)


# --- #20 SuSiE: unnormalized prior weights with a null weight ---------------------------------
def test_susie_priors_null_weight_with_unnormalized_weights():
    from falconer import susie as S
    pw, add_null, p = S._priors([10.0, 10.0], 0.5, 2)
    assert add_null and p == 3
    assert pw[-1] == pytest.approx(0.5)                  # was 0.0476
    assert np.allclose(pw[:2], [0.25, 0.25])
    pw2, _, _ = S._priors([0.5, 0.5], 0.5, 2)            # already normalized: unchanged
    assert np.allclose(pw2, [0.25, 0.25, 0.5])


# --- #8 SuSiE get_cs: a dead component does not hide a live one with the same set -------------
def test_susie_get_cs_dead_component_does_not_shadow_live():
    from falconer import susie as S

    class _F:
        pass
    f = _F()
    a = np.zeros((2, 5))
    a[:, 1], a[:, 2] = 0.9, 0.1
    f.alpha = a
    for V in ([0.0, 1.0], [1.0, 0.0]):
        f.V = np.array(V)
        r = S.get_cs(f, coverage=0.9, min_abs_corr=None)
        assert len(r.cs) == 1, V                         # V = [0, 1] gave 0 sets


# --- #29b SuSiE susie_ss: X_colmeans follows the maf filter -----------------------------------
def test_susie_ss_maf_filter_subsets_colmeans():
    from falconer import susie as S
    X, y = _susie_toy(p=30)
    Xc, yc = X - X.mean(0), y - y.mean()
    maf = np.r_[np.zeros(3), np.full(27, 0.3)]
    f = S.susie_ss(Xc.T @ Xc, Xc.T @ yc, yc @ yc, len(y), L=2, X_colmeans=X.mean(0), y_mean=y.mean(),
                   maf=maf, maf_thresh=0.01)                 # was ValueError (length mismatch)
    g = S.susie_ss(Xc[:, 3:].T @ Xc[:, 3:], Xc[:, 3:].T @ yc, yc @ yc, len(y), L=2,
                   X_colmeans=X.mean(0)[3:], y_mean=y.mean())
    assert np.allclose(f.pip, g.pip) and np.allclose(f.intercept, g.intercept)


# --- #7 SuSiE RSS: var_y does not change a z-score fit ----------------------------------------
def test_susie_rss_z_ignores_var_y():
    from falconer import susie as S
    rng = np.random.default_rng(0)
    n, p = 500, 20
    X = rng.normal(size=(n, p))
    R = np.corrcoef(X.T)
    y = X[:, 3] * 0.5 + rng.normal(size=n)
    r = np.array([np.corrcoef(X[:, j], y)[0, 1] for j in range(p)])
    z = r * np.sqrt(n - 2) / np.sqrt(1 - r ** 2)
    pips = [S.susie_rss(z=z, R=R, n=n, var_y=vy, L=1).pip for vy in (None, 1.0, 100.0)]
    assert pips[0][3] > 0.99
    assert np.allclose(pips[2], pips[0]) and np.allclose(pips[1], pips[0])   # var_y 100 gave PIP 0


# --- #21 SuSiE: the s_j floor in the Bayes factors ---------------------------------------------
def test_susie_small_scale_phenotype_not_floored():
    """The SER Bayes factors floored s_j = sigma2 / d_j at DBL_EPSILON (the posterior did not),
    so a phenotype of tiny scale lost its signal.  prior_tol is an absolute threshold on V (as in
    susieR) and is set to 0 here to isolate the floor."""
    from falconer import susie as S
    rng = np.random.default_rng(0)
    n, p = 400, 30
    X = rng.normal(size=(n, p))
    X[:, 5] = X[:, 4] * 0.95 + 0.3 * rng.normal(size=n)
    y = X[:, 4] * 0.6 + rng.normal(size=n)
    pip = S.susie(X, y * 1e-9, L=2, prior_tol=0).pip
    assert pip[4] + pip[5] > 0.99                        # was 0 (nothing found)


# --- #9 coloc bf_bf with prior weights ---------------------------------------------------------
def test_coloc_bf_bf_prior_weights_per_variant_posterior():
    from falconer import coloc as C
    lb = np.array([[5.0, 5.0]])
    r = C.bf_bf(lb, lb, prior_weights1=[1e4, 1.0], prior_weights2=[1e4, 1.0])
    w = np.array([1e4, 1.0]) ** 2
    assert np.allclose(r['results'][0], w / w.sum(), rtol=1e-6)    # was [0.5, 0.5]


def test_coloc_bf_bf_prior_weights_follow_null_column():
    from falconer import coloc as C
    bf = np.array([[0.0, 8.0, 0.5, 0.2]])                           # column 0 is the null
    snps = ['null', 'a', 'b', 'c']
    r1 = C.bf_bf(bf, bf, snps1=snps, snps2=snps, prior_weights1=[1, 5, 1, 1], prior_weights2=[1, 5, 1, 1])
    o = [1, 2, 3, 0]
    s2 = [snps[k] for k in o]
    r2 = C.bf_bf(bf[:, o], bf[:, o], snps1=s2, snps2=s2, prior_weights1=[5, 1, 1, 1],
                 prior_weights2=[5, 1, 1, 1])
    assert np.allclose(r1['summary'][C.PP_COLS].values, r2['summary'][C.PP_COLS].values, rtol=1e-10)


# --- #28 coloc combine: rounding in log(exp(x) - exp(y)) --------------------------------------
def test_coloc_logdiff_clamped():
    from falconer import coloc as C
    v = C._logdiff(0.0, 1e-12)                       # x < y by rounding: was NaN
    assert v == -np.inf
    assert C._logdiff(1.0, 0.0) == pytest.approx(np.log(np.e - 1.0))


# --- #34 coloc bf_bf: PP.H0 when no pair passes overlap_min and there is no null column -------
def test_coloc_bf_bf_no_pair_ph0_is_zero():
    from falconer import coloc as C
    rng = np.random.default_rng(34)
    for _ in range(50):
        bf1 = np.r_[8.0, rng.normal(0, 1, 3)][None, :]       # signal at a, shares c, d only
        bf2 = np.r_[rng.normal(0, 1, 3), 8.0][None, :]       # signal at f
        r = C.bf_bf(bf1, bf2, snps1=list('abcd'), snps2=list('cdef'), overlap_min=0.99)
        assert r['results'] is None                          # the no-pair fallback
        ph0 = r['summary']['PP.H0.abf'].values
        assert (ph0 == 0.0).all(), ph0                       # was 1 - sum(pp): +-4e-16


# --- #27 gwas.assoc: a SNP that explains the phenotype exactly ---------------------------------
def test_gwas_assoc_perfect_fit_se_not_nan():
    from falconer import gwas as G
    rng = np.random.default_rng(0)
    for _ in range(40):
        g = rng.binomial(2, 0.3, size=(300, 10)).astype(float)
        r = G.assoc(g, 1.7 * g[:, 0] + 0.2)
        se = np.asarray(r.se).ravel()[0]
        assert np.isfinite(se) and se < 1e-6, se             # was NaN in about half the panels


# --- #4 MESC expression scores from eQTL summary statistics -----------------------------------
def test_mesc_expscore_sumstat_pvalue_and_bin_mean(tmp_path):
    import types
    import pandas as pd
    from scipy.stats import norm
    E = import_tool('fastldsc', 'mesc_exp')
    rng = np.random.default_rng(4)
    nsnp, ngene, per = 400, 12, 60
    snp = np.array(['rs%d' % k for k in range(nsnp)])
    bp = 1000 * (np.arange(nsnp) + 1)
    l2 = rng.uniform(1, 20, nsnp)
    pd.DataFrame(dict(CHR=1, SNP=snp, BP=bp, L2=l2)).to_csv(tmp_path / 'ref.1.l2.ldscore', sep='\t', index=False)
    pd.DataFrame(dict(CHR=1, SNP=snp, A1='A', A2='G', MAF=0.3, NCHROBS=1000)).to_csv(
        tmp_path / 'frq.1.frq', sep='\t', index=False)
    pd.Series(snp).to_csv(tmp_path / 'keep.txt', index=False, header=False)
    rows = []
    for g in range(ngene):
        st = rng.integers(0, nsnp - per)
        h = rng.uniform(0, 0.2)
        for k in range(st, st + per):
            z = rng.normal() * np.sqrt(1 + 500 * h * l2[k] / per)
            rows.append(('G%02d' % g, bp[st], snp[k], 1, bp[k], 500, z))
    pd.DataFrame(rows, columns=['GENE', 'GENE_LOC', 'SNP', 'CHROM', 'BP', 'N', 'Z']).to_csv(
        tmp_path / 'eqtl.txt', sep='\t', index=False)
    args = types.SimpleNamespace(columns=None, eqtl_sumstat=str(tmp_path / 'eqtl.txt'), gene_sets=None,
                                 keep=str(tmp_path / 'keep.txt'), ref_ld_chr=str(tmp_path / 'ref.'),
                                 frqfile_chr=str(tmp_path / 'frq.'), num_bins=3, num_gene_bins=3,
                                 out=str(tmp_path / 'out'), n_threads=1)
    E.expscore_sumstat(args, print)
    hsq = pd.read_csv(tmp_path / 'out.1.hsq', sep='\t')
    z = hsq.h2cis / hsq.h2cis_se
    assert np.allclose(hsq.h2cis_p, 2 * norm.sf(np.abs(z)), rtol=0.03, atol=1e-4)   # was norm.sf(|z|)
    ave = np.loadtxt(tmp_path / 'out.1.ave_h2cis')
    bins = E.qbins(hsq.h2cis.values, 3)
    want = [np.mean(hsq.h2cis.values[bins == j]) for j in range(3)]       # was the median
    assert np.allclose(ave, want, atol=1e-4)


# --- #1 LDSC partitioned IRWLS weights: total from every annotation, intercept from its column --
def test_ldsc_partitioned_irwls_update_uses_all_annotations(monkeypatch):
    R = import_tool('fastldsc', 'regressions')
    rng = np.random.default_rng(1)
    n = 4000
    N = np.full(n, 50000.0)
    l0 = rng.gamma(2, 20, n)
    X = np.column_stack([l0 * 0.7, l0 * 0.3 + rng.gamma(2, 5, n)])
    M = np.array([[n * 0.7, n * 0.3]])
    z = rng.normal(size=n) * np.sqrt(1 + N * (X @ np.array([2e-5, 6e-5])))
    h = R.Hsq(z ** 2, X, None, np.ones(n), N, M, n_blocks=50)
    seen = []
    monkeypatch.setattr(R, 'hsq_weights', lambda ld, w, N_, M_, hsq, icpt: seen.append((hsq, icpt)) or ld)
    Nbar = 50000.0
    coef = np.array([[3.0], [5.0], [1.2]])               # two annotations, then the intercept
    h._update_func((coef,), X.sum(1), np.ones(n), N, float(M.sum()), Nbar)
    hsq, icpt = seen[-1]
    assert float(np.ravel(hsq)[0]) == pytest.approx((M.ravel() @ [3.0, 5.0]) / Nbar)
    assert float(np.ravel(icpt)[0]) == pytest.approx(1.2)          # was coef_1 = 5.0
    # one annotation: unchanged
    h1 = R.Hsq(z ** 2, X[:, :1], None, np.ones(n), N, M[:, :1] + M[:, 1:], n_blocks=50)
    h1._update_func((np.array([[3.0], [1.1]]),), X[:, 0], np.ones(n), N, float(M.sum()), Nbar)
    hsq, icpt = seen[-1]
    assert float(np.ravel(hsq)[0]) == pytest.approx(M.sum() * 3.0 / Nbar)
    assert float(np.ravel(icpt)[0]) == pytest.approx(1.1)


# --- PRS-CS toy --------------------------------------------------------------------------------
def _prscs_toy(sizes=(30, 30), n=2000, seed=0):
    rng = np.random.default_rng(seed)
    blocks = []
    for m in sizes:
        f = rng.normal(size=(n, 5))
        X = f @ rng.normal(size=(5, m)) + rng.normal(size=(n, m)) * 1.5
        X = (X - X.mean(0)) / X.std(0)
        blocks.append(X.T @ X / n)
    p = sum(sizes)
    beta = np.zeros(p)
    beta[[3, p - 20]] = [0.3, -0.2]
    return blocks, beta + rng.normal(size=p) / np.sqrt(n), n


# --- #5 PRS-CS exact linear algebra with Rao-Blackwellization ---------------------------------
def test_prscs_exact_rao_blackwell_not_zero():
    from falconer import prscs as P
    blocks, bm, n = _prscs_toy()
    rb = np.ravel(P.fit(blocks, bm, n, n_iter=400, n_burnin=200, seed=1, linalg='exact',
                        rao_blackwell=True).beta_std)
    ref = np.ravel(P.fit(blocks, bm, n, n_iter=400, n_burnin=200, seed=1, linalg='exact').beta_std)
    assert np.linalg.norm(rb) > 0                         # was all zeros
    assert np.corrcoef(rb, ref)[0, 1] > 0.9
    assert abs(np.linalg.norm(rb) / np.linalg.norm(ref) - 1) < 0.3


# --- #6 PRS-CS NumPy stream with low-rank LD ---------------------------------------------------
def test_prscs_numpy_stream_low_rank_ld_raises_not_crashes():
    import subprocess
    code = ('import sys; sys.path.insert(0, %r)\n' % ROOT +
            'import numpy as np\n'
            'sys.path.insert(0, %r)\n' % HERE +
            'from test_audit_upstream_tools import _prscs_toy\n'
            'from falconer import prscs as P\n'
            'blocks, bm, n = _prscs_toy(sizes=(150, 150))\n'
            'ld = P.ld_from_blocks(blocks, ld_var_keep=0.9)\n'
            'assert not ld.has_dense\n'
            'try:\n'
            '    P.fit(ld, bm, n, n_iter=50, n_burnin=20, seed=1, stream="numpy")\n'
            'except ValueError as e:\n'
            '    print("VALUEERROR", e)\n')
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, (r.returncode, r.stderr[-1500:])      # was SIGSEGV (-11)
    assert 'VALUEERROR' in r.stdout


# --- #26 PRS-CS GIG sampler at b -> 0 ---------------------------------------------------------
def test_prscs_gig_degenerate_b_matches_gamma_limit():
    import ctypes
    from scipy import stats
    kernel = import_tool('fastprscs', 'kernel')
    L = kernel.lib()
    n = 20000
    for p in (0.5, 1.5):
        for bv in (0.0, 1e-316):
            a, b, out = np.full(n, 2.0), np.full(n, bv), np.empty(n)
            s = kernel.rng_state(np.random.RandomState(1))
            L.fp_gig_fill(ctypes.byref(s), p, kernel.dptr(a), kernel.dptr(b), n, kernel.dptr(out))
            assert np.isfinite(out).all(), (p, bv)                  # was NaN
            # the b -> 0 limit: Gamma(shape p, rate a / 2)
            g = np.random.default_rng(2).gamma(p, 1.0, n)
            assert stats.ks_2samp(out, g).pvalue > 0.001, (p, bv)


# --- #10 PRSCS allele policy: only two different A/C/G/T letters ------------------------------
def test_sumstats_prscs_policy_rejects_non_acgt():
    from falconer import sumstats as S
    P = S.PRSCS

    def al(a1, a2, r1, r2):
        e = lambda x: P.encode(np.array(x, dtype=object))     # noqa: E731
        return P.align(e(a1), e(a2), e(r1), e(r2))
    for case in ((['I'], ['D'], ['DEL'], ['INS']), (['AT'], ['GC'], ['DEL'], ['INS']),
                 (['g'], ['a'], ['a'], ['g']), ([np.nan], [np.nan], [np.nan], [np.nan]),
                 (['A'], ['A'], ['A'], ['A'])):
        keep, _ = al(*case)
        assert not keep[0], case                               # all were kept
    keep, flip = al(['A', 'A', 'A'], ['G', 'T', 'G'], ['G', 'A', 'A'], ['A', 'T', 'G'])
    assert keep.all() and list(flip) == [True, False, False]


# --- #31 FUSION policy and Coder ids of missing values ----------------------------------------
def test_sumstats_fusion_equal_alleles_and_missing_ids():
    from falconer import sumstats as S
    e = lambda x: S.FUSION.encode(np.array(x, dtype=object))     # noqa: E731
    keep, _ = S.FUSION.align(e(['A']), e(['A']), e(['A']), e(['A']))
    assert not keep[0]                                           # A/A was kept (and flipped)
    c = S.Coder(upper=True, distinct=True)
    x = c.encode(np.array([np.nan, 'A'], dtype=object))
    y = c.encode(np.array(['ACG', np.nan], dtype=object))
    assert x[0] == y[1]                                          # ids differed by position
    assert x[0] != y[0] and x[0] >= 4


# --- #11 PCA randomized block orthogonalization with a rank-deficient block -------------------
def test_pca_orth_rank_deficient_block():
    from falconer import pca as P
    rng = np.random.default_rng(0)
    n = 200
    Qb = np.linalg.qr(rng.normal(size=(n, 10)))[0]
    W = rng.normal(size=(n, 5))
    W[:, 1] = W[:, 0] * 2.0                                  # collinear columns
    Q = P._orth(W.copy(), Qb, np.random.default_rng(1))
    assert Q.shape == (n, 5)
    assert np.abs(Qb.T @ Q).max() < 1e-12                   # was 1.5e-2
    assert np.abs(Q.T @ Q - np.eye(5)).max() < 1e-12
    Wp = W - Qb @ (Qb.T @ W)
    # span(W) (rank 4) lies inside span(Q)
    res = Wp - Q @ (Q.T @ Wp)
    assert np.linalg.norm(res) < 1e-10 * np.linalg.norm(Wp)


# --- #22 PCA randomized on a small matrix -----------------------------------------------------
def test_pca_randomized_small_matrix_converges():
    from falconer import pca as P
    rng = np.random.default_rng(0)
    m = 400
    f = rng.uniform(0.1, 0.9, m)
    G = rng.binomial(2, f, size=(30, m)).astype(float)
    r = P.pca(G, k=10, method='randomized', seed=1, max_iter=50)
    e = P.pca(G, k=10, method='exact')
    rel = np.abs(np.asarray(r.values) - np.asarray(e.values)) / np.asarray(e.values)
    assert rel.max() < 1e-6, rel.max()                           # was up to 14% off, unconverged
    G3 = rng.binomial(2, f, size=(120, m)).astype(float)
    r3 = P.pca(G3, k=10, method='randomized', block=6, seed=1)
    e3 = P.pca(G3, k=10, method='exact')
    assert np.allclose(r3.values, e3.values, rtol=1e-6)


# --- #32 PCA: a SNP heterozygous in everyone is not polymorphic --------------------------------
def test_pca_all_heterozygous_snp_not_counted():
    from falconer import pca as P
    rng = np.random.default_rng(32)
    G = rng.binomial(2, rng.uniform(0.1, 0.9, 60), size=(80, 60)).astype(float)
    Gh = np.column_stack([G, np.ones(80)])                  # one all-heterozygous SNP
    a = P.pca(G, k=4, method='exact')
    b = P.pca(Gh, k=4, method='exact')
    assert np.allclose(b.values, a.values, rtol=1e-10)      # was scaled by 60/61


# --- #12 TWAS post-processing: the top1 model predicts from its lead SNP only ------------------
def test_twas_post_predicted_top1_lead_snp_only():
    import pandas as pd
    twas = os.path.join(ROOT, 'twas')
    if twas not in sys.path:
        sys.path.insert(0, twas)
    from fasttwas import post
    from falconer.sumstats import CODER
    rng = np.random.default_rng(12)
    p, n = 8, 50
    Xs = rng.normal(size=(p, n))

    class _Bed:
        def standardized(self, idx, zero_mono=False):
            return Xs[idx]

    class _Ref:
        pass
    ref = _Ref()
    ref.n, ref.snp, ref.bed = n, np.array(['s%d' % k for k in range(p)], dtype=object), _Bed()
    ref.a1 = CODER.encode(np.array(['A'] * p, dtype=object))
    ref.a2 = CODER.encode(np.array(['G'] * p, dtype=object))
    z = rng.normal(size=p)
    z[3] = 5.0

    class _G:
        pass
    g = _G()
    g.snp, g.models = ref.snp.copy(), ['top1', 'lasso']
    g.W = np.column_stack([z, 0.1 * z])
    g.a1c, g.a2c = ref.a1.copy(), ref.a2.copy()

    class _W:
        def get(self, f):
            return g
    wl = pd.DataFrame(dict(FILE=['g.wgt.RDat'], MODEL=['top1']))
    ge, _ = post._predicted(ref, _W(), wl, 'MODEL', lambda i: wl['MODEL'].iloc[i])
    assert np.allclose(ge[:, 0], 5.0 * Xs[3])                   # was the full z @ X
    ge2, _ = post._predicted(ref, _W(), wl.assign(MODEL='lasso'), 'MODEL', lambda i: 'lasso')
    assert np.allclose(ge2[:, 0], (0.1 * z) @ Xs)


# --- #30 FOCUS import: fallback to top1 ---------------------------------------------------------
def test_focus_select_model_top1_fallback():
    twas = os.path.join(ROOT, 'twas')
    if twas not in sys.path:
        sys.path.insert(0, twas)
    from fasttwas import focus as F

    class _G:
        pass
    g = _G()
    z = np.array([0.5, -3.0, 1.0, 0.2])
    # top1 usable; lasso has no weights (NaN std -> dropped); enet listed last with NaN R2
    g.W = np.column_stack([z, np.full(4, np.nan), np.array([0.1, 0.2, 0.3, 0.0])])
    g.models = ['top1', 'lasso', 'enet']
    g.cv = np.array([[0.2, 0.3, np.nan], [1e-6, 1e-8, 0.5]])
    g.cv_rows = ['rsq', 'pval']
    method, w, r2, pval, keep = F.select_focus_model(g)
    assert method == 'top1' and r2 == pytest.approx(0.2)
    assert pval == pytest.approx(1e-6)                           # was the last column's p
    assert list(keep) == [False, True, False, False]             # lead SNP only
    assert w[1] == -3.0


# --- #36 TWAS BLUP weights with monomorphic SNPs in the window --------------------------------
def test_twas_blup_weights_ignore_monomorphic_rows():
    twas = os.path.join(ROOT, 'twas')
    if twas not in sys.path:
        sys.path.insert(0, twas)
    from fasttwas import unified as U
    rng = np.random.default_rng(36)
    X = rng.normal(size=(40, 100))
    y = X[3] * 0.5 + rng.normal(size=100)
    Xm = np.vstack([X, np.zeros((20, 100))])                    # 20 monomorphic SNPs
    rm = (0.3, 0.0)
    b = U.blup(X, U.TrainSet(U._LazyK(X, 40), None), y, rm)
    bm = U.blup(Xm, U.TrainSet(U._LazyK(Xm, 40), None), y, rm)
    assert np.allclose(bm[:40], b) and np.allclose(bm[40:], 0)   # was scaled by 40 / 60


# --- #23 TWAS --perm with GWAS-missing SNPs: permute among observed SNPs ----------------------
def test_twas_perm_null_restricted_to_observed_snps():
    from scipy.stats import norm
    twas = os.path.join(ROOT, 'twas')
    if twas not in sys.path:
        sys.path.insert(0, twas)
    from fasttwas import assoc
    rng = np.random.default_rng(0)
    n, p = 500, 60
    X = rng.normal(size=(p, n))
    X = (X - X.mean(1, keepdims=True)) / X.std(1, ddof=1, keepdims=True)
    w = rng.normal(size=p) * (rng.random(p) < 0.5)
    miss = rng.random(p) < 0.5
    z = rng.normal(size=p)
    z[miss] = 0
    wuse = np.where(miss, 0.0, w)
    # reference null SD of the statistic with the weights permuted among observed SNPs
    o = np.flatnonzero(~miss)
    Po = np.zeros((p, 5000))
    for j in range(5000):
        Po[o, j] = rng.permutation(wuse[o])
    XP = X.T @ Po
    ref_sd = ((z @ Po) / np.sqrt(np.einsum('ij,ij->j', XP, XP) / (n - 1))).std()
    pv, pn, anl = assoc._perm_test(wuse, z, X, n, 4.0, 4000, np.random.default_rng(1), obs=~miss)
    assert pn == 4000 and anl is not None
    sd = 4.0 / norm.isf(anl / 2)
    assert abs(sd / ref_sd - 1) < 0.08, (sd, ref_sd)            # was about 0.71 of it


# --- #14 multi-ancestry FOCUS: pairing of models, --tissue join, strict tissue ----------------
def _focus_stub_data(order, z_gene, tissue_names, rng, n=200):
    import pandas as pd
    p = 6
    X = rng.normal(size=(p, n))
    genes = ['GA', 'GB']
    W = np.zeros((p, 2))
    W[0, 0], W[4, 1] = 1.0, 1.0                                  # GA on SNP 0, GB on SNP 4
    z = np.zeros(p)
    z[0] = z_gene['GA']
    z[4] = z_gene['GB']
    meta = pd.DataFrame(dict(ens_gene_id=genes, ens_tx_id=genes, mol_name=genes, tissue=tissue_names,
                             ref_name='r', type='protein_coding', chrom='1', tx_start=[100, 100],
                             tx_stop=[200, 200], inference='lasso', model_id=[1, 2]))
    o = list(order)                                              # tied tx_start, input order differs
    return dict(z=z, wmat=W[:, o], meta=meta.iloc[o].reset_index(drop=True), X=X, n=n, ridge=0.1,
                region='1:1-1:2')


def test_focus_multi_pop_pairs_models_by_identity(monkeypatch):
    import types
    import pandas as pd
    twas = os.path.join(ROOT, 'twas')
    if twas not in sys.path:
        sys.path.insert(0, twas)
    from fasttwas import focus as F
    rng = np.random.default_rng(14)
    d1 = _focus_stub_data([0, 1], dict(GA=8.0, GB=0.0), ['Liver', 'Liver'], rng)
    d2 = _focus_stub_data([1, 0], dict(GA=8.0, GB=0.0), ['Liver', 'Liver'], rng)
    data = [d1, d2]
    monkeypatch.setattr(F, 'align_data', lambda gw, ref, wt, *a, **k: data[gw])

    class _Wt:
        attrs = pd.DataFrame({'cv.R2': [0.1, 0.1], 'cv.R2.pval': [1e-3, 1e-3]}, index=[1, 2])
    opt = types.SimpleNamespace(ridge_term=0.1, max_impute=0.5, min_r2pred=0.7, tissue=None, intercept=False,
                                finemap='focus', max_genes=3, credible_level=0.9, trait='t')
    df = F.fine_map([0, 1], [None, None], [_Wt(), _Wt()], '1', 0, 10 ** 6, [None, None], 'b', opt, 1e-3)
    ga = df[df.ens_gene_id == 'GA'].iloc[0]
    assert ga['twas_z_pop1'] == pytest.approx(ga['twas_z_pop2'], rel=0.2)   # pop 2 was GB's z
    assert ga['pips_pop2'] > 0.9 and ga['pips_me'] > 0.9
    gb = df[df.ens_gene_id == 'GB'].iloc[0]
    assert gb['pips_me'] < 0.5                    # mispaired, both genes looked causal jointly


def test_focus_strict_tissue_is_exact():
    import pandas as pd
    twas = os.path.join(ROOT, 'twas')
    if twas not in sys.path:
        sys.path.insert(0, twas)
    from fasttwas import focus as F

    class _Wt:
        models = pd.DataFrame(dict(ens_gene_id=['G', 'G'], tissue=['Liver', 'Liver_fetal'],
                                   inference='lasso', ref_name='r', model_id=[1, 2]))
        attrs = pd.DataFrame({'cv.R2': [0.1, 0.5]}, index=[1, 2])
    assert F.tissue_prioritized(_Wt(), 'Liver', strict=True) == {0}           # was {1}
    assert F.tissue_prioritized(_Wt(), 'Liver', strict=False) == {1}


def test_focus_multi_pop_tissue_option_joins_without_tissue(monkeypatch):
    import types
    import pandas as pd
    twas = os.path.join(ROOT, 'twas')
    if twas not in sys.path:
        sys.path.insert(0, twas)
    from fasttwas import focus as F
    rng = np.random.default_rng(15)
    data = [_focus_stub_data([0, 1], dict(GA=8.0, GB=0.0), ['Liver', 'Liver'], rng),
            _focus_stub_data([0, 1], dict(GA=8.0, GB=0.0), ['Liver_EUR', 'Liver_EUR'], rng)]
    monkeypatch.setattr(F, 'align_data', lambda gw, ref, wt, *a, **k: data[gw])

    class _Wt:
        attrs = pd.DataFrame({'cv.R2': [0.1, 0.1], 'cv.R2.pval': [1e-3, 1e-3]}, index=[1, 2])
    opt = types.SimpleNamespace(ridge_term=0.1, max_impute=0.5, min_r2pred=0.7, tissue='Liver', intercept=False,
                                finemap='focus', max_genes=3, credible_level=0.9, trait='t')
    df = F.fine_map([0, 1], [None, None], [_Wt(), _Wt()], '1', 0, 10 ** 6, [None, None], 'b', opt, 1e-3)
    ga = df[df.ens_gene_id == 'GA'].iloc[0]
    assert np.isfinite(float(ga['twas_z_pop2'])) and ga['pips_pop2'] > 0.9   # pop 2 columns were NaN


# --- #17 multi-trait MAGMA: neighbours a later gene of another trait group still needs --------
def test_magma_multi_trait_keeps_neighbours_of_other_groups():
    from falconer import magma
    from falconer.geno import Bed
    rng = np.random.default_rng(17)
    n, per = 300, 6
    G = rng.binomial(2, 0.3, size=(n, 4 * per)).astype(np.int8)
    G[:, per:2 * per] = G[:, :per]                    # correlated neighbouring genes
    G[:, 3 * per:] = G[:, :per]
    bed = Bed.from_dosage(G)
    snp = list(bed.bim['SNP'].values)
    genes = [('g%d' % k, 1, 1000 + 10000 * k, 2000 + 10000 * k, snp[k * per:(k + 1) * per]) for k in range(4)]
    # trait A reports the SNPs of genes 1 and 2; trait B those of genes 0 and 3
    def trait(name, ks):
        ids = [s for k in ks for s in snp[k * per:(k + 1) * per]]
        return dict(name=name, snp=ids, chi2=rng.chisquare(1, len(ids)), n=np.full(len(ids), 1000.0))
    A, B = trait('A', [1, 2]), trait('B', [0, 3])
    rb_alone = magma.gene_analysis([bed], genes, [dict(B, snp=list(B['snp']))])[0][0]
    res, _ = magma.gene_analysis([bed], genes, [A, B])
    rb = res[1]
    assert list(rb.gene) == list(rb_alone.gene)
    for c1, c2 in zip(rb.corr, rb_alone.corr):
        assert np.allclose(c1, c2)                    # gene 3 lost its correlation with gene 0


# --- #18 MAGMA: gene statistic of exactly 0 or tiny ------------------------------------------
def test_magma_wchisq_sf_tiny_q():
    from falconer import magma
    for lam in (np.array([3.0, 1.0, 0.5]), np.linspace(0.1, 2.0, 30)):
        for q in (0.0, 2.2250738585072014e-308, 1e-200, 1e-111):
            assert magma.wchisq_sf(lam, q) == 1.0, (len(lam), q)         # was NaN
            assert magma._wchisq_sf_py(lam, q, magma.TOL) == 1.0
        assert 0 < magma.wchisq_sf(lam, 1.0) < 1


def test_magma_gene_with_zero_statistic_has_p_one():
    from falconer import magma
    from falconer.geno import Bed
    rng = np.random.default_rng(18)
    G = rng.binomial(2, 0.3, size=(300, 8)).astype(np.int8)
    G[:, 4:] = np.clip(G[:, :4] + rng.binomial(1, 0.2, size=(300, 4)), 0, 2)   # correlated SNPs
    bed = Bed.from_dosage(G)
    snp = list(bed.bim['SNP'].values)
    genes = [('g0', 1, 1000, 2000, snp)]
    tr = dict(name='t', snp=snp, chi2=np.zeros(8), n=np.full(8, 1000.0))
    r = magma.gene_analysis([bed], genes, [tr])[0][0]
    assert r.p[0] == 1.0                                                  # was NaN


# --- #19 summary-statistic imputation: unit scale and r2 with ridge / shrinkage ---------------
def test_impute_unit_scale_calibrated_with_ridge_and_shrinkage():
    from falconer import impute as I
    rng = np.random.default_rng(0)
    p = 60
    L = rng.normal(size=(p, 6))
    C = L @ L.T + np.eye(p) * 1.5
    d = np.sqrt(np.diag(C))
    C = C / np.outer(d, d)
    typed, un = np.arange(0, p, 2), np.arange(1, p, 2)
    Z = rng.multivariate_normal(np.zeros(p), C, size=40000)
    Coo, Cmo = C[np.ix_(typed, typed)], C[np.ix_(un, typed)]
    for ridge, shrink in ((0.1, 0.0), (0.1, 0.1), (0.5, 0.05)):
        op = I.from_blocks(Coo.copy(), Cmo.copy(), ridge, 0.0, shrink)
        mu = op.apply(Z[:, typed].T)
        v = (mu / np.sqrt(op.var)[:, None]).var(1)
        assert abs(v.mean() - 1) < 0.01, (ridge, shrink, v.mean())       # was 0.966 / 1.037
        emp = np.array([np.corrcoef(mu[j], Z[:, un[j]])[0, 1] ** 2 for j in range(len(un))])
        assert np.abs(op.r2 - emp).max() < 0.02, (ridge, shrink)         # was 0.69 vs 0.71
        _, r2d, _ = I.dense(C, typed, un, Z[0, typed], ridge=ridge, eigen_threshold=0.0, shrink=shrink)
        assert np.allclose(r2d, op.r2, atol=1e-8)


# --- #33 sumstats impute: a typed SNP without N ------------------------------------------------
def test_sumstats_impute_missing_n_does_not_poison_window(tmp_path):
    import importlib.util
    import pandas as pd
    twas = os.path.join(ROOT, 'twas')
    if twas not in sys.path:
        sys.path.insert(0, twas)
    from fasttwas.bedwrite import write_bed
    rng = np.random.default_rng(33)
    p, n = 40, 300
    base = rng.normal(size=(4, n))
    G = np.clip(np.round(1 + 0.8 * base[np.arange(p) % 4] + 0.5 * rng.normal(size=(p, n))), 0, 2)
    snp = ['rs%d' % k for k in range(p)]
    bim = pd.DataFrame(dict(CHR=1, SNP=snp, CM=0.0, BP=1000 + 100 * np.arange(p), A1='A', A2='G'))
    fam = pd.DataFrame(dict(FID=['f%d' % i for i in range(n)], IID=['i%d' % i for i in range(n)], P=0, M=0, S=0, Y=-9))
    write_bed(str(tmp_path / 'ref'), G, bim, fam)
    typed = np.arange(0, p, 2)
    N = np.full(len(typed), 10000.0)
    N[3] = np.nan
    pd.DataFrame(dict(SNP=np.array(snp)[typed], A1='A', A2='G', Z=rng.normal(size=len(typed)), N=N)).to_csv(
        tmp_path / 'ss.txt', sep='\t', index=False, na_rep='NA')
    spec = importlib.util.spec_from_file_location('ss_impute', os.path.join(ROOT, 'sumstats', 'impute.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(['--sumstats', str(tmp_path / 'ss.txt'), '--bfile', str(tmp_path / 'ref'), '--out', str(tmp_path / 'o'),
              '--min-r2', '0'])
    out = pd.read_csv(tmp_path / 'o.ss.sumstats.gz', sep='\t')
    imp = out[out.IMPUTED == 1]
    assert len(imp) > 0 and np.isfinite(imp.N).all()                 # was NaN for the window


# --- #37 SMR max_abs_id: the Python fallback follows the kernel's near-tie chain --------------
def test_smr_py_max_abs_id_matches_kernel_chain():
    from falconer import smr
    for n in (10, 100):
        z = np.full(n, 0.1)
        z[3], z[5], z[7] = 1.0, 1.0 - 0.9e-6, 1.0 - 1.8e-6
        assert smr._py_max_abs_id(z) == 7 == smr.max_abs_id(z)     # Python gave 5 for n > 64


# --- #38 gwas.assoc sib_difference with per-trait samples: reported covariates ----------------
def test_gwas_sib_per_trait_reports_kept_covariates():
    from falconer import gwas as G
    rng = np.random.default_rng(38)
    nf, sz = 150, 2
    n = nf * sz
    fam = np.repeat(np.arange(nf), sz)
    g = rng.binomial(2, 0.3, size=(n, 8)).astype(float)
    famconst = rng.normal(size=nf)[fam]                  # constant within families: no information
    varying = rng.normal(size=n)
    X = np.column_stack([famconst, varying])
    Y = rng.normal(size=(n, 2))
    Y[rng.random(n) < 0.2, 1] = np.nan                   # second trait: its own sample
    r = G.assoc(g, Y, X, design='sib_difference', family=fam, covariate_names=['fc', 'v'])
    assert list(r.covariates) == ['v'], r.covariates      # 'fc' was reported although dropped
