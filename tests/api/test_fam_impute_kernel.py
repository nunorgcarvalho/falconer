#!/usr/bin/env python3
r"""The fused C kernel of falconer.fam_impute (task FI-10): `_famimpute.c` applies a stacked
LinearPlan's W straight from packed genotypes.

Check: the kernel's output equals the NumPy path bit for bit (float32), across block sizes,
thread counts, missingness, genotype forms and both modes (centered: observed, uaf, BLUP lin,
glaive; renormalized: equal-weight lin), including a cascade that mixes both and the
`filled_cells` diagnostic.  Plans with a non-uniform mean, and dense input, take the NumPy path.
Simulated data only (Mendelian gene dropping over a three-generation pedigree).

    python3 tests/api/test_fam_impute_kernel.py        (or: pytest tests/api)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p_ in (ROOT, HERE):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

import numpy as np  # noqa: E402

import test_fam_impute_gaussian as tg  # noqa: E402  (the pedigree and gene-dropping fixtures)
from falconer import fam_impute as fi  # noqa: E402
from falconer.fam_impute import _kernel  # noqa: E402
from falconer.geno import Bed  # noqa: E402

M = 53
CENTERED = ['observed', 'glaive', 'uaf_pop']
LIN_BLUP = 'lin_leq2'
LIN_EQUAL = 'lin_leq2:weights=equal'
MIXED = ['lin_FS', 'lin_leq2:weights=equal', 'glaive', 'uaf_pop']       # both modes in one run


class Counter:
    """Counts the calls of the fused kernel (a run that silently fell back would pass the
    equality tests trivially)."""

    def __enter__(self):
        self.n, self.orig = 0, _kernel.Fused.apply
        me = self

        def counted(this, *a, **k):
            me.n += 1
            return me.orig(this, *a, **k)
        _kernel.Fused.apply = counted
        return self

    def __exit__(self, *e):
        _kernel.Fused.apply = self.orig


def fixture(miss, seed=0, n_fam=40):
    fam = tg.three_generation(seed + 2, n_fam=n_fam)
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, M)
    X, _ = tg.mendel(fam, p, rng)
    G = tg.rows_matrix(fam, X)
    if miss:
        G[rng.random(G.shape) < miss] = np.nan
    G[:, 5] = np.nan                    # a SNP nobody is called at
    G[:, 6] = 0.0                       # a monomorphic SNP
    p = p.copy()
    p[6] = 0.0
    return fam, G, p


def same(a, b):
    return np.array_equal(np.asarray(a.target_par_sum), np.asarray(b.target_par_sum),
                          equal_nan=True)


def test_kernel_available_and_used():
    assert _kernel._lib() is not None, 'the fused kernel did not compile'
    fam, G, p = fixture(0.05)
    bed = Bed.from_dosage(G)
    with Counter() as c:
        fi.impute(bed, fam, CENTERED, freq=p, block_snps=20)
    assert c.n == 3, c.n                # a centered group, 3 blocks
    with Counter() as c, _kernel.use_fused(False):
        fi.impute(bed, fam, CENTERED, freq=p, block_snps=20)
    assert c.n == 0
    with Counter() as c:                # dense input: NumPy
        fi.impute(G, fam, CENTERED, freq=p, block_snps=20)
    assert c.n == 0


def test_bit_for_bit_with_numpy():
    for miss in (0.0, 0.1, 0.4):
        fam, G, p = fixture(miss, seed=int(miss * 10))
        for form, geno in (('bed', Bed.from_dosage(G)),
                           ('packed', (Bed.from_dosage(G).packed, G.shape[0]))):
            for method in (CENTERED, LIN_BLUP, LIN_EQUAL, MIXED):
                with _kernel.use_fused(False):
                    ref = fi.impute(geno, fam, method, freq=p, block_snps=M, n_threads=1)
                assert np.isfinite(np.asarray(ref.target_par_sum)).any()
                for w in (1, 7, 16, M):
                    for nt in (1, 2, 3):
                        with Counter() as c:
                            r = fi.impute(geno, fam, method, freq=p, block_snps=w, n_threads=nt)
                        assert c.n > 0
                        assert same(r, ref), (miss, form, method, w, nt)
                        assert r.diagnostics['filled_cells'] == ref.diagnostics['filled_cells']
                        for k in ('target', 'theta', 'tau2'):
                            assert np.array_equal(getattr(r, k), getattr(ref, k), equal_nan=True)
                        assert (r.source == ref.source).all()


def test_mz_groups_kernel_equals_numpy():
    """MZ groups average their called members only (design 5.4); the kernel's group terms equal
    the NumPy path bit for bit, in both modes, with the `filled_cells` count (a group is filled
    only when no member is called)."""
    from falconer.fam_impute import _plan
    fam, G, p = fixture(0.3, seed=7)
    assert (np.diff(fam.member_indptr) > 1).any(), 'the fixture has no MZ group'
    # the plans of the run hold whole MZ groups
    pl = fi.plan(fam, 'glaive')
    stk = _plan.attach_mz(_plan.stack_plans([pl]), fam)
    assert stk.mz is not None and stk.mz.target.size > 0
    bed = Bed.from_dosage(G)
    for method in (CENTERED, LIN_BLUP, LIN_EQUAL, MIXED, 'observed'):
        with _kernel.use_fused(False):
            ref = fi.impute(bed, fam, method, freq=p, block_snps=M, n_threads=1)
        for w, nt in ((1, 1), (9, 2), (M, 3)):
            with Counter() as c:
                r = fi.impute(bed, fam, method, freq=p, block_snps=w, n_threads=nt)
            assert c.n > 0 and same(r, ref), (method, w, nt)
            assert r.diagnostics['filled_cells'] == ref.diagnostics['filled_cells']


def test_in_sample_frequencies_and_sites():
    """mean='pop' (in-sample frequencies), a sites subset and an invalid frequency."""
    fam, G, p = fixture(0.15, seed=3)
    bed = Bed.from_dosage(G)
    sites = np.array([40, 3, 17, 18, 52, 6, 5])
    pbad = p.copy()
    pbad[17] = np.nan
    for kw in (dict(), dict(sites=sites), dict(freq=pbad), dict(freq=pbad, sites=sites)):
        for method in (CENTERED, LIN_EQUAL, MIXED):
            with _kernel.use_fused(False):
                ref = fi.impute(bed, fam, method, block_snps=9, **kw)
            with Counter() as c:
                r = fi.impute(bed, fam, method, block_snps=4, n_threads=2, **kw)
            assert c.n > 0 and same(r, ref), (sorted(kw), method)


def test_non_uniform_mean_uses_numpy():
    fam, G, p = fixture(0.1, seed=4)
    shift = np.linspace(-0.2, 0.2, fam.n_rows)

    class Shifted(fi.MeanModel):
        uniform = False

        def apply_centered(self, src, stk, pos, cols, buf, nt):
            mu = 2 * self.freq[pos][None, :] + shift[stk.rows][:, None]
            Z = np.where(np.isnan(G[np.ix_(stk.rows, cols)]), 0.0,
                         G[np.ix_(stk.rows, cols)] - mu)
            return ((stk.W @ Z).T + 2 * self.freq[pos][:, None]) * stk.scale[None, :]

    with Counter() as c:
        r = fi.impute(Bed.from_dosage(G), fam, 'uaf_pop', mean=Shifted('given', p), block_snps=11)
    assert c.n == 0 and np.isfinite(np.asarray(r.target_par_sum)).any()


def test_empty_and_degenerate():
    fam, G, p = fixture(0.1, seed=5, n_fam=3)
    bed = Bed.from_dosage(G)
    with _kernel.use_fused(False):
        ref = fi.impute(bed, fam, MIXED, freq=p, block_snps=5)
    r = fi.impute(bed, fam, MIXED, freq=p, block_snps=5, n_threads=2)
    assert same(r, ref)
    r = fi.impute(bed, fam, 'uaf_pop', freq=p, sites=np.array([], dtype=np.int64))
    assert np.asarray(r.target_par_sum).shape[1] == 0


if __name__ == '__main__':
    n = 0
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            n += 1
            print('ok  ', name)
    print('%d tests passed' % n)
