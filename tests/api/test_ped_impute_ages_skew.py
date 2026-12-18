"""Skewed generation interval of pedImpute's birth-year model (`AgeParams.late_weight`,
`late_shift`): the pair form against the joint form, C against Python, the Gaussian limit, and
the exact/approximate split of the interval-part bits."""
import contextlib
import math

import numpy as np

from scipy import special

from falconer.ped_impute import ages as A
from falconer.ped_impute import search as Se
from falconer.ped_impute import slots as Sl
from falconer.ped_impute import types as T

SKEW = dict(sd_interval=1.2, sd_spacing=4.4, late_weight=0.25, late_shift=9.6)


@contextlib.contextmanager
def _no_kernel():
    lib, tried = A._AGES_LIB, A._AGES_TRIED
    A._AGES_LIB, A._AGES_TRIED = None, True
    try:
        yield
    finally:
        A._AGES_LIB, A._AGES_TRIED = lib, tried


def _random_partition(rng, n, depth=3, n_merges=5):
    sex = rng.choice([-1, 0, 1], size=n, p=(0.8, 0.1, 0.1)).astype(np.int8)
    P = Sl.Partition(n, sex=sex, depth=depth)
    codes = ['u1v0a1', 'u0v1a1', 'u1v1a2', 'u1v1a1', 'u2v0a1', 'u2v1a2', 'u2v2a2', 'u2v1a1',
             'u3v1a2', 'u2v2a4']
    for _ in range(n_merges):
        i, j = rng.choice(n, 2, replace=False)
        code = codes[int(rng.integers(len(codes)))]
        variants = P.generators(int(i), int(j), code)
        Q = P.with_identified(variants[int(rng.integers(len(variants)))])
        if Q is not None:
            P = Q
    return P


def test_params_and_gaussian_limit():
    ap = A.AgeParams(late_weight=0.25, late_shift=8.0)
    (w0, o0), (w1, o1) = ap.interval_parts()
    assert abs(w0 * o0 + w1 * o1) < 1e-12 and abs(w0 + w1 - 1) < 1e-12
    assert abs(ap.sd_interval_total ** 2 - ap.sd_interval ** 2 - 0.25 * 0.75 * 64) < 1e-9
    for bad in (dict(late_weight=1.0), dict(late_weight=-0.1), dict(late_shift=-1.0)):
        try:
            A.AgeParams(**bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    # late_weight 0 (or shift 0) is exactly the Gaussian model, in both forms
    g = A.AgeParams()
    for z in (A.AgeParams(late_weight=0.0, late_shift=7.0), A.AgeParams(late_weight=0.3)):
        for code in ('u0v1a1', 'u1v1a1', 'u2v1a2', 'u2v0a1'):
            assert A.gap_components(code, z) == A.gap_components(code, g)
        rng = np.random.default_rng(3)
        for _ in range(10):
            P = _random_partition(rng, 6)
            q = P.quotient()
            _, grp = Se._mirror_info(P)
            yrs = rng.integers(1930, 2000, size=6).astype(float)
            assert A.joint_log_density(q.mother, q.father, q.sex, q.node_of_row, yrs, z,
                                       group=grp) == \
                A.joint_log_density(q.mother, q.father, q.sex, q.node_of_row, yrs, g, group=grp)


def test_pair_form_equals_joint_form_on_two_people():
    """With equal parental means (no sex dependence) and no truncation, the joint density of
    two related people's years is the pair form's mixture, per explicit type."""
    ap = A.AgeParams(mean_mother=28.0, mean_father=28.0, min_parent_age=0.0, **SKEW)

    def pair(code, d):
        return special.logsumexp([math.log(w) - 0.5 * (d - m) ** 2 / (v + ap.rounding_var)
                                  - 0.5 * math.log(2 * math.pi * (v + ap.rounding_var))
                                  for w, m, v in A.gap_components(code, ap)])

    for code in ('u0v1a1', 'u1v0a1', 'u1v1a2', 'u1v1a1', 'u0v2a1', 'u2v1a2', 'u1v2a2',
                 'u2v2a2', 'u2v1a1', 'u0v3a1'):
        P = Sl.Partition(2, sex=np.array([0, 1], np.int8), depth=3)
        Qs = [P.with_identified(x) for x in P.generators(0, 1, code)]
        q = [x for x in Qs if x is not None][0].quotient()
        for yrs in ([1950.0, 1975.0], [1960.0, 1958.0], [1940.0, 1993.0]):
            ref = pair(code, yrs[1] - yrs[0])
            for kern in (True, False):
                ctx = contextlib.nullcontext() if kern else _no_kernel()
                with ctx:
                    v, _ = A.joint_log_density(q.mother, q.father, q.sex, q.node_of_row, yrs,
                                               ap, max_exact_parts=None)
                assert abs(v - ref) < 1e-9, (code, kern, v, ref)


def test_c_python_parity_skewed():
    rng = np.random.default_rng(11)
    ap = A.AgeParams(**SKEW)
    n_approx = 0
    for trial in range(60):
        n = int(rng.integers(2, 10))
        P = _random_partition(rng, n, n_merges=int(rng.integers(1, 10)))
        q = P.quotient()
        _, grp = Se._mirror_info(P)
        if trial % 7 == 0:
            grp = None
        yrs = rng.integers(1930, 2005, size=n).astype(float)
        if trial % 4 == 0:
            yrs[rng.integers(0, n)] = np.nan
        for me, mp in ((None, None), (A.MAX_EXACT_IMAGES, A.MAX_EXACT_PARTS), (4, 2), (0, 0)):
            kw = dict(h_mean=1965.0, h_var=400.0, group=grp, max_exact=me, max_exact_parts=mp)
            vc, kc = A.joint_log_density(q.mother, q.father, q.sex, q.node_of_row, yrs, ap, **kw)
            with _no_kernel():
                vp, kp = A.joint_log_density(q.mother, q.father, q.sex, q.node_of_row, yrs, ap,
                                             **kw)
            assert kc == kp
            assert math.isclose(vc, vp, abs_tol=1e-10, rel_tol=1e-12), (trial, me, mp, vc, vp)
        # the capped default against the uncapped exact sum: equal within the caps, close beyond
        kw = dict(h_mean=1965.0, h_var=400.0, group=grp)
        v_def, _ = A.joint_log_density(q.mother, q.father, q.sex, q.node_of_row, yrs, ap, **kw)
        v_ex, _ = A.joint_log_density(q.mother, q.father, q.sex, q.node_of_row, yrs, ap,
                                      max_exact=None, max_exact_parts=None, **kw)
        if v_def != v_ex:
            n_approx += 1
            assert abs(v_def - v_ex) < 0.05, (trial, v_def, v_ex)


def test_pair_density_integrates_to_one():
    ap = A.AgeParams(**SKEW)
    ag = A.Ages(ap)
    x = np.arange(-120.0, 120.0, 0.05)
    for code in ('u0v1a1', 'u1v1a1', 'u2v1a2', 'u0v2a1', 'deg2'):
        tot = float(np.exp(ag.log_density(code, x, 0, 1)).sum() * 0.05)
        assert abs(tot - 1.0) < 1e-3, (code, tot)   # grid step at the truncation
    # right skew of a parent's age at a birth
    w, m, v, _ = ag.components('u0v1a1', 0, -1)
    mu = float(w @ m)
    k3 = float(w @ ((m - mu) ** 3 + 3 * (m - mu) * v))
    assert k3 > 0
    assert T.get_type('u0v1a1') is not None


def _selected_po_skew(rng, ap, part, n=120000):
    """Parent-offspring pairs from the skewed model, both sampled with probability
    proportional to the participation at their age at a visit in 2006-2010."""
    bp = rng.uniform(1936, 1952, n)
    sexp = rng.integers(0, 2, n)
    mu = np.where(sexp == 1, ap.mean_father, ap.mean_mother)
    late = rng.random(n) < ap.late_weight
    off = np.where(late, (1 - ap.late_weight) * ap.late_shift, -ap.late_weight * ap.late_shift)
    bc = bp + mu + off + rng.normal(0, ap.sd_interval, n) + rng.normal(0, ap.sd_spacing, n)
    vp, vc = rng.uniform(2006, 2010.5, n), rng.uniform(2006, 2010.5, n)
    wmax = max(part.weights)
    keep = ((rng.random(n) < part.weight_at(vp - bp) / wmax)
            & (rng.random(n) < part.weight_at(vc - bc) / wmax) & (bc - bp >= ap.min_parent_age))
    return bp[keep], bc[keep], sexp[keep].astype(np.int8), vp[keep], vc[keep]


def test_skewed_truth_recovered_and_gaussian_misreads_insample_gaps():
    """Truth: a UK Biobank-like skewed interval under the participation gradient.  With the
    shape (late_weight, late_shift, SDs) held at the truth, the participation-weighted
    likelihood recovers both means; a Gaussian with the truth's means and total SD predicts
    in-sample parent-offspring gaps that are too short and too wide (the real-data pattern),
    while the skewed model predicts them."""
    from types import SimpleNamespace
    from falconer.ped_impute import learn as Le
    from falconer.ped_impute import priors as P
    rng = np.random.default_rng(17)
    truth = A.AgeParams(28.4, 31.3, 1.0, 4.6, late_weight=0.22, late_shift=9.5)
    gauss = A.AgeParams(28.4, 31.3, math.sqrt(truth.sd_interval_total ** 2), 4.6)
    part = A.Participation((40, 45, 50, 55, 60, 70), (0.03, 0.045, 0.06, 0.075, 0.09))
    bp, bc, sexp, vp, vc = _selected_po_skew(rng, truth, part)
    n = bp.size
    assert n > 500
    pd = SimpleNamespace(b1=bp, b2=bc, sex1=sexp, sex2=np.full(n, -1, np.int8),
                         extra_var=np.zeros(n), v1=vp, v2=vc,
                         window=(math.floor(min(bp.min(), bc.min())) - 0.5,
                                 math.floor(max(bp.max(), bc.max())) + 0.5))
    fixed = {'ages.sd_interval', 'ages.sd_spacing'}
    sp = Le.SampleParams(rates={}, enrich={}, ages=truth.replace(mean_mother=25.0,
                                                                 mean_father=28.0),
                         family=P.FamilyModel.default(), nuisance={}, recruitment=part)
    sp, n_po, _ = Le._update_ages(sp, pd, ['u0v1a1'], np.ones((n, 1)), fixed, age_pseudo=0.0)
    assert n_po == n
    for k in ('mean_mother', 'mean_father'):
        assert abs(getattr(sp.ages, k) - getattr(truth, k)) < 4 * sp.ages_se[k] + 0.1, k
    # predicted vs observed in-sample gaps
    grid = np.arange(truth.min_parent_age, 70.0, 0.1)
    obs = bc - bp
    for s in (0, 1):
        k = sexp == s
        res = {}
        for lab, ap in (('skew', truth), ('gauss', gauss)):
            lg = A.Ages(ap).log_density('u0v1a1', grid, sex_i=s)
            dens = np.exp(lg)[None, :] * part.weight_at(vc[k][:, None] - (bp[k][:, None] + grid))
            dens /= dens.sum(1, keepdims=True)
            mu = dens @ grid
            res[lab] = (mu.mean(), math.sqrt((dens @ grid ** 2).mean() - mu.mean() ** 2))
        om, osd = obs[k].mean(), obs[k].std()
        assert abs(res['skew'][0] - om) < 0.15 and abs(res['skew'][1] - osd) < 0.15, (res, om, osd)
        assert res['gauss'][0] < om - 0.2 and res['gauss'][1] > osd + 0.2, (res, om, osd)
