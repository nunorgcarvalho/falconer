"""Sign of theta_perp from block methods (snipar, snipar_rel) and how RDR's information rule and
N_eff treat a negative value.

* An MZ-only sibship carries nothing beyond the proband: snipar's posterior is the one-child
  posterior at every SNP, so tau2 = tau2_self = 1/4 and theta_perp = 0 exactly, also at
  near-monomorphic SNPs, where the float32 frequency of snipar's core once put tau2 ~1e-6 above
  1/4.
* A duo whose latent parent has a genotyped relative carrying an ultra-rare allele: under
  snipar_rel's relatives' prior that parent's genotype is more uncertain than Hardy-Weinberg
  there, and in sigma^2 units the one cell dominates the SNP average, so the realized
  theta_perp is negative.  Nothing raises: the engine, `rdr_information` and `neff_rdr` warn
  with a count, and `min_maf` removes the cell (fam_impute/methods/rdr.md, "SNP set").

Run with pytest or as a script.
"""
import os
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from falconer import fam_impute as fi  # noqa: E402
from falconer.fam_impute import neff as NE  # noqa: E402
from falconer.fam_impute._result import rdr_information  # noqa: E402
from test_fam_impute_snipar import needs_fork, simulate, seg_arrays  # noqa: E402


def _theta_warnings(w):
    return [x for x in w if issubclass(x.category, RuntimeWarning) and 'theta_perp' in str(x.message)]


def _twins_sim(seed=3, m=400, n_twin=6):
    """The sib families of `simulate` plus `n_twin` MZ-twin pairs (identical genotypes, IBD2
    over the chromosome, no genotyped parent), on frequencies that include near-monomorphic
    SNPs (1 - p and p down to 2e-5)."""
    sim = simulate(seed=seed, n_chr=1, m_chr=m, n_sib2=20, n_sib3=0, n_po1=10, n_po2=0,
                   n_trio=0, n_single=0)
    rng = np.random.default_rng(seed)
    freq = sim['freq'].copy()
    rare = rng.choice(m, 40, replace=False)
    freq[rare[:20]] = rng.uniform(1 - 1e-4, 1 - 2e-5, 20)
    freq[rare[20:]] = rng.uniform(2e-5, 1e-4, 20)
    n0 = sim['G'].shape[0]
    G = [sim['G']]
    mo, fa, family = list(sim['mother_row']), list(sim['father_row']), list(sim['family'])
    segs = list(sim['segs'])
    twins = []
    f0 = int(np.max(sim['family'])) + 1
    for k in range(n_twin):
        g = (rng.random((2, m)) < freq).sum(0).astype(np.float64)
        r = n0 + 2 * k
        G += [g[None, :], g[None, :]]
        mo += [-1, -1]
        fa += [-1, -1]
        family += [f0 + k, f0 + k]
        segs.append((r, r + 1, '1', int(sim['pos'][0]), int(sim['pos'][-1]), 2))
        twins += [r, r + 1]
    return dict(G=np.vstack(G), mother_row=np.array(mo), father_row=np.array(fa),
                family=np.array(family), segs=segs, freq=freq, pos=sim['pos'],
                chrom=sim['chrom'], cm=sim['cm'], kids=np.r_[sim['kids'], twins],
                twins=np.array(twins))


@needs_fork
def test_mz_only_sibship_has_theta_perp_zero():
    sim = _twins_sim()
    graph = fi.FamilyGraph.from_parents(sim['mother_row'], sim['father_row'], family=sim['family'])
    for method in ('snipar', 'snipar_rel'):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            res = fi.impute(sim['G'], graph, method, targets=sim['kids'], freq=sim['freq'],
                            pos=sim['pos'], chrom=sim['chrom'], cm=sim['cm'],
                            ibd=seg_arrays(sim['segs']))
        fr = res.frame()
        tw = np.isin(np.asarray(fr['row']), sim['twins'])
        assert tw.sum() == sim['twins'].size
        tau2 = np.asarray(fr['tau2'], dtype=np.float64)[tw]
        tp = np.asarray(fr['theta_perp'], dtype=np.float64)[tw]
        # the one-child posterior at every SNP: tau2 = 1/4 to rounding (float32 frequencies
        # in the scale too), theta_perp 0 to rounding and never negative (the rounding clip)
        assert np.all(np.abs(tau2 - 0.25) < 1e-12), (method, tau2 - 0.25)
        assert np.all((tp >= 0.0) & (tp < 1e-12)), (method, tp)
        others = np.asarray(fr['theta_perp'], dtype=np.float64)[~tw]
        assert np.all(others[np.isfinite(others)] > 0.05), method
        assert res.diagnostics['theta_perp']['n_negative'] == 0
        assert not _theta_warnings(w), method


def _duo_sim(seed=5, m=300, n_fam=12):
    """Duos (child and genotyped mother) whose latent father has a genotyped full brother; at
    SNP 0 (frequency 2e-5) the brothers carry the rare allele (heterozygous) and everyone else
    genotyped does not.  Nodes per family: paternal grandparents (latent), father (latent),
    his brother, mother, child."""
    rng = np.random.default_rng(seed)
    freq = rng.uniform(0.1, 0.9, m)
    freq[0] = 2e-5
    mo, fa, row, sex = [], [], [], []
    G, kids = [], []

    def gam(g):        # one transmitted allele of each SNP from genotype g (0/1/2)
        return (rng.random(g.shape) < g / 2.0).astype(np.int64)

    for f in range(n_fam):
        b = len(mo)
        gf, gm = ((rng.random((2, m)) < freq).sum(0) for _ in range(2))
        father = gam(gf) + gam(gm)
        brother = gam(gf) + gam(gm)
        mother = (rng.random((2, m)) < freq).sum(0)
        child = gam(father) + gam(mother)
        brother[0], mother[0], child[0] = 1, 0, 0
        r = len(G)
        G += [brother, mother, child]
        mo += [-1, -1, b + 1, b + 1, -1, b + 4]
        fa += [-1, -1, b, b, -1, b + 2]
        row += [-1, -1, -1, r, r + 1, r + 2]
        sex += [1, 0, 1, 1, 0, 0]
        kids.append(r + 2)
    graph = fi.FamilyGraph.from_pedigree(np.array(mo), np.array(fa), np.array(row),
                                         np.array(sex, dtype=np.int8), n_rows=len(G))
    pos = (np.arange(m) + 1) * 1000
    return dict(G=np.array(G, dtype=np.float64), graph=graph, kids=np.array(kids), freq=freq,
                pos=pos, chrom=np.full(m, '1'), cm=np.linspace(0.0, 100.0, m))


@needs_fork
def test_duo_with_an_ultra_rare_relative_allele_warns_and_min_maf_removes_it():
    sim = _duo_sim()
    kw = dict(targets=sim['kids'], freq=sim['freq'], pos=sim['pos'], chrom=sim['chrom'],
              cm=sim['cm'])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        res = fi.impute(sim['G'], sim['graph'], 'snipar_rel', **kw)
    tp = np.asarray(res.frame()['theta_perp'], dtype=np.float64)
    assert np.all(np.asarray(res.frame()['source']).astype(str) == 'snipar_rel')
    assert np.all(tp < -NE.THETA_PERP_TOL), tp            # the one cell dominates
    d = res.diagnostics['theta_perp']
    assert d['n_negative'] == sim['kids'].size and d['min_negative'] < 0
    assert len(_theta_warnings(w)) == 1
    # RDR: kept without a threshold (warned), left out with one; N_eff counts them as 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        args = res.rdr_args(min_theta_perp=None)
        nr = NE.neff_rdr(tp)
    assert args['rows'].size == sim['kids'].size
    assert res.diagnostics['rdr_filter']['n_negative'] == sim['kids'].size
    assert len(_theta_warnings(w)) == 2
    assert nr['n_negative'] == tp.size and nr['Theta'] == 0.0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        flt = rdr_information(tp, np.full(tp.size, 'snipar_rel'), 0.01)
    assert flt['n_kept'] == 0 and flt['n_negative'] == tp.size and not _theta_warnings(w)
    # the GRM's MAF floor drops SNP 0: an ordinary duo (theta_perp ~ 1/2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        res2 = fi.impute(sim['G'], sim['graph'], 'snipar_rel', min_maf=1e-3, **kw)
    assert res2.m == sim['freq'].size - 1 and 0 not in set(res2.sites.tolist())
    tp2 = np.asarray(res2.frame()['theta_perp'], dtype=np.float64)
    assert np.all((tp2 > 0.3) & (tp2 < 0.8)), tp2
    assert not _theta_warnings(w)


def test_rounding_is_clipped_and_negatives_warn_without_raising():
    tp = np.array([0.5, -1e-9, 0.2, -0.012, np.nan])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        nr = NE.neff_rdr(tp)
    assert len(_theta_warnings(w)) == 1 and '1 entries' in str(_theta_warnings(w)[0].message)
    ref = NE.neff_rdr(np.array([0.5, 0.0, 0.2, 0.0]))
    assert nr['n_negative'] == 1 and abs(nr['v_p']['neff'] - ref['v_p']['neff']) < 1e-12
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        NE.neff_rdr(np.array([0.5, -1e-9, 0.2]))
    assert not _theta_warnings(w)
    src = np.array(['snipar_rel'] * 4 + [''])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        flt = rdr_information(tp, src, None)
    assert flt['n_negative'] == 1 and flt['keep'][:4].all() and len(_theta_warnings(w)) == 1
    flt = rdr_information(tp, src, 0.01)
    assert flt['n_negative'] == 1 and not flt['keep'][3] and not flt['keep'][1]
    # the direct-effect formulas still refuse C2 failures (af_*: theta_perp -1)
    try:
        NE.neff_direct(np.array([0.5, -1.0]))
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_min_maf_validates_and_filters():
    sim = _duo_sim(m=60, n_fam=4)
    try:
        fi.impute(sim['G'], sim['graph'], 'uaf_pop', targets=sim['kids'], min_maf=0.6)
        raised = False
    except ValueError:
        raised = True
    assert raised
    res = fi.impute(sim['G'], sim['graph'], 'uaf_pop', targets=sim['kids'], freq=sim['freq'],
                    min_maf=1e-3)
    assert res.m == 59 and any('min_maf' in s for s in res.messages)


if __name__ == '__main__':
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)
