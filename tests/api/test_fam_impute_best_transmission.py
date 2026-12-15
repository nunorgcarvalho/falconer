#!/usr/bin/env python3
"""falconer.fam_impute `best` runs `transmission` first whenever the run gives a pedigree and
haplotype IBD segments in cM (decision D-0167), with kappa 1 (D-0165) and the tilt off by default
until the rare-SNP fix lands (then on, D-0168; `TILT_DEFAULT`); both settings are checked.

Checks:
  * with segments, `best` returns transmission's result on every proband transmission covers
    (equal to `transmission` alone), and records the provenance (`source`,
    `transmission['path']`, `transmission['targets']`, `diagnostics['cascade_skipped']`);
  * each fallback path: no segments (no ibd=, snipar's IBD states, no cm=, segments without
    haplotype indices, a FamilyEnsemble) skips transmission and the earlier cascade serves
    everyone; a lone child with no genotyped relative goes to uaf_pop; stage-B cap fallbacks
    read from transmission's single-locus readout (path 'fallback'), and cells no fallback reads
    are filled by glaive ('transmission+glaive');
  * the pass-through options `best:tilt=...` and `best:tilt_kappa=...`.
Simulated data only (the transmission tests' simulator).

    python3 tests/api/test_fam_impute_best_transmission.py        (or: pytest tests/api)
"""
import os
import sys
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import test_fam_impute_transmission as tt  # noqa: E402
from falconer import fam_impute as fi  # noqa: E402
from falconer.fam_impute._registry import Context  # noqa: E402
from falconer.fam_impute.methods import transmission as tmod  # noqa: E402
from falconer.fam_impute.methods.transmission import Transmission  # noqa: E402
from falconer.fam_impute.transmission import ChainOptions  # noqa: E402

LONE = [('M', None, None, 0, False), ('F', None, None, 1, False), ('k1', 'M', 'F', 0, True)]
SIBS = [('M', None, None, 0, False), ('F', None, None, 1, False),
        ('k1', 'M', 'F', 0, True), ('k2', 'M', 'F', 1, True)]
TRIO = [('M', None, None, 0, True), ('F', None, None, 1, True), ('k1', 'M', 'F', 0, True)]

_S = {}


def mixed():
    """Relatives' families (sibs with an aunt, a lone child with a grandmother), a sibship,
    a trio, and two lone children with no genotyped relative."""
    if 'm' not in _S:
        _S['m'] = tt.Sim(tt.relative_families(2) + [SIBS, TRIO, LONE, LONE], m=120, seed=7)
    return _S['m']


def lone_rows(s):
    """Genotype rows of the lone children with no genotyped relative (the last two families)."""
    nf = s.fam_of.max() + 1
    return np.sort(s.row[(s.fam_of >= nf - 2) & s.gen])


def trio_rows(s):
    nf = s.fam_of.max() + 1
    kid = (s.fam_of == nf - 3) & s.gen & (s.mother >= 0)
    return np.sort(s.row[kid])


def raises(exc, f, *a, **k):
    try:
        f(*a, **k)
    except exc:
        return True
    return False


# ---- transmission first --------------------------------------------------------------------

def _check_transmission_first(tilt):
    s = mixed()
    seg = s.segments()
    r = s.run('best:tilt=%s' % tilt, ibd=seg, phased=s.phased, per_parent=True)
    src = r.source.astype(str)
    ind = r.individuals
    lone = np.isin(ind, lone_rows(s))
    trio = np.isin(ind, trio_rows(s))
    assert (src[lone] == 'uaf_pop').all()
    assert (src[trio] == 'observed').all()
    tm = ~lone & ~trio
    assert tm.any() and (src[tm] == 'transmission').all()
    # equal to transmission alone (kappa 1, the same tilt setting) on the probands it serves
    one = s.run('transmission:tilt=%s' % tilt, ibd=seg, phased=s.phased, per_parent=True,
                targets=ind[tm])
    a = np.asarray(r.par_sum, np.float64)[tm]
    b = np.asarray(one.par_sum, np.float64)
    assert np.isfinite(a).all()
    assert np.allclose(a, b, atol=1e-6, rtol=0), np.abs(a - b).max()
    assert np.allclose(np.asarray(r.target_mother)[r.target[tm]],
                       np.asarray(one.target_mother)[one.target], atol=1e-6, equal_nan=True)
    d = r.diagnostics['transmission']
    assert d['tilt']['on'] is tilt
    if tilt:
        assert d['tilt']['kappa'] == 1.0
    # provenance
    path = r.transmission['path']
    assert path.shape == (ind.size,)
    assert (path[tm] == 'chain').all() and (path[~tm] == '').all()
    tab = r.transmission['targets']
    T = d['n_couples']
    assert all(np.asarray(v).shape == (T,) for v in tab.values())
    assert (tab['cells_chain'] + tab['cells_fallback_window'] + tab['cells_fallback_nuclear']
            + tab['cells_nan'] == tab['cells']).all()
    assert r.diagnostics['n_probands']['transmission'] == int(tm.sum())
    sk = r.diagnostics['cascade_skipped']
    assert 'transmission' not in sk and 'segments in cM' in sk['snipar_rel']


def test_best_is_transmission_first_with_segments_tilt_off():
    _check_transmission_first(False)


def test_best_is_transmission_first_with_segments_tilt_on():
    _check_transmission_first(True)


def test_tilt_default_is_one_constant():
    """The tilt default lives in one constant (off until the rare-SNP fix lands, D-0168), and
    `best` without the option takes it."""
    assert Transmission('transmission').options['tilt'] is tmod.TILT_DEFAULT
    assert fi.resolve('best').methods[1].options['tilt'] is tmod.TILT_DEFAULT
    with mock.patch.dict(Transmission.params, {'tilt': (tmod._bool, True)}):
        assert fi.resolve('best').methods[1].options['tilt'] is True


def test_pass_through_tilt_and_kappa():
    c = fi.resolve('best:tilt=false,tilt_kappa=0.5')
    t = c.methods[1]
    assert t.key == 'transmission' and t.options['tilt'] is False
    assert t.options['tilt_kappa'] == 0.5 and t.options['require_relative'] is True
    assert fi.resolve('best:tilt=true').methods[1].options['tilt'] is True
    pc = fi.resolve('best:mean=pc,tilt=false')
    assert pc.methods[1].key == 'transmission' and pc.methods[1].options['tilt'] is False
    auto = fi.resolve('best:tilt_kappa=0.25')
    assert auto.pc_methods[1].options['tilt_kappa'] == 0.25
    for bad in ('best:degree=2', 'best:tilt=maybe', 'best_proband:tilt=false'):
        assert raises(ValueError, fi.resolve, bad)
    rows = {m['key']: m for m in fi.methods()}
    assert rows['best']['passthrough'] == {'tilt': 'transmission', 'tilt_kappa': 'transmission'}
    # through a run: the diagnostics show the options
    s = mixed()
    r = s.run('best:tilt=true,tilt_kappa=0.5', ibd=s.segments(), phased=s.phased)
    assert r.diagnostics['transmission']['tilt']['on'] is True
    assert r.diagnostics['transmission']['tilt']['kappa'] == 0.5
    r = s.run('best:tilt=false', ibd=s.segments(), phased=s.phased)
    assert r.diagnostics['transmission']['tilt']['on'] is False


# ---- the fallback paths -----------------------------------------------------------------------

def _all_fallback(r, why):
    src = r.source.astype(str)
    assert (src != '').all() and not any(x.startswith('transmission') for x in src)
    assert why in r.diagnostics['cascade_skipped']['transmission'], \
        r.diagnostics['cascade_skipped']


def test_fallback_without_segments():
    s = mixed()
    seg = s.segments()
    _all_fallback(s.run('best'), 'ibd')                                   # no ibd=
    r = s.run('best', ibd=s.snipar_ibd(s.sib_pairs()))                    # snipar's states
    _all_fallback(r, 'IBD states')
    assert 'snipar_rel' in set(r.source.astype(str))
    _all_fallback(s.run('best', ibd=seg, cm=None), 'genetic map')         # no cm=
    unph = {k: v for k, v in seg.items() if k not in ('hap1', 'hap2')}
    _all_fallback(s.run('best', ibd=unph), 'haplotype indices')
    assert any('transmission is skipped' in x for x in s.run('best', ibd=unph).messages)
    # a FamilyEnsemble: the mixture over pedigrees is not built, transmission is skipped
    ens = fi.FamilyGraph.from_ensemble([(s.fam, 1.0)])
    why = Transmission('transmission').unavailable(
        Context(ens, np.arange(3), ibd=seg, cm=s.cm))
    assert why and 'FamilyEnsemble' in why
    assert Transmission('transmission').unavailable(
        Context(s.fam, np.arange(3), ibd=seg, cm=s.cm)) is None


def test_lone_child_without_relatives_goes_to_uaf():
    s = mixed()
    rows = lone_rows(s)
    t = Transmission('transmission')
    tr = Transmission('transmission', require_relative=True)
    assert t.covers(s.fam, rows).all() and not tr.covers(s.fam, rows).any()
    # a lone child with a genotyped grandmother is covered either way
    allk = np.flatnonzero(t.covers(s.fam, np.arange(s.fam.n_rows)))
    keep = np.setdiff1d(allk, rows)
    assert tr.covers(s.fam, keep).all()


def test_stage_b_cap_fallback_reads_the_single_locus_readout():
    """A chain over its limits leaves chromosomes without a map: their cells come from the
    single-locus readout (path 'fallback', counts in the targets table)."""
    s = mixed()
    seg = s.segments()
    c = fi.resolve('best')
    c.methods[1] = Transmission('transmission', require_relative=True,
                                opts=ChainOptions(max_live=1))
    r = s.run(c, ibd=seg, phased=s.phased)
    tab = r.transmission['targets']
    assert (tab['n_chroms_failed'] > 0).any()
    path = r.transmission['path']
    assert 'fallback' in set(path) or 'chain+fallback' in set(path)
    hit = tab['cells_fallback_window'] + tab['cells_fallback_nuclear'] > 0
    assert hit.any()
    assert np.isfinite(np.asarray(r.par_sum, np.float64)).all()


def test_cells_no_fallback_reads_are_filled_by_the_cascade():
    """With the single-locus readouts over their limits too, the failed chromosomes' cells stay
    NaN in transmission and the next covering member (glaive) fills them: `source` reads
    'transmission+glaive', and the targets table counts the NaN cells."""
    s = mixed()
    seg = s.segments()
    c = fi.resolve('best')
    c.methods[1] = Transmission('transmission', require_relative=True,
                                opts=ChainOptions(max_live=1))
    with mock.patch.object(tmod, '_FALLBACK_MAX_STATES', 0):
        r = s.run(c, ibd=seg, phased=s.phased)
    src = r.source.astype(str)
    assert 'transmission+glaive' in set(src)
    assert (r.transmission['targets']['cells_nan'] > 0).any()
    assert r.diagnostics['cascade_fill']['transmission+glaive']['cells'] > 0
    assert np.isfinite(np.asarray(r.par_sum, np.float64)).all()


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(name, 'ok')
