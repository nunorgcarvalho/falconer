#!/usr/bin/env python3
"""falconer.fam_impute.transmission, J-3c: masked regions (design
notes/fam_impute/J3_soft_evidence_design.md section 11; `_track` and `_chain` module notes).

Checks:
  * `build_track` applies the mask rule (D-0164): by default 'piece', which clips calls at
    the regions and drops the pieces a region cuts off shorter than the call threshold (which
    must be given, or come from the soft model in `trace_pedigree`); 'midpoint' drops calls
    whose midpoint lies in a region; 'clip' clips only.  Calls are clipped at masked regions: no breakpoint inside one, a MASKED
    transition across each inner region, the track shortened by terminal ones, and the codes
    outside the regions those of the path; `Track.masked` does the same on a given track;
  * the strict chain across masked regions equals forward-backward over every state with each
    region a merged window (at an unbounded number of events), whatever the root;
  * with a bound on the events the likelihood rises with the bound; a region that needs more
    events than `mask_kmax` allows is crossed by a restart, counted as a mask restart and not
    as a contradiction;
  * calls with an artifact-heavy region injected: unmasked, the strict chain contradicts;
    masked, the chain gives the same result as on clean calls with the same mask;
  * soft evidence: with no edits it is the strict chain across the regions; no edit is open
    at either side of a region; on noisy calls, junk codes inside the regions change nothing
    once masked; the lumped runner crosses regions as the exact one;
  * the readout gives SNPs inside a region the interpolated weights of its two sides and
    flags them; `read_region_mask` reads a BED-like file with or without a header (the
    pipeline's format included), and `mask_calls` applies each rule to a table in bp, where a
    region with no genetic length cuts a call like any other region.
Simulated data only.

    python3 tests/api/test_transmission_masked.py        (or: pytest tests/api)
"""
import importlib.util
import math
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from falconer.fam_impute.transmission import (ChainOptions, run_chain, build_track,  # noqa: E402
                                              SoftModel, RegionMask, read_region_mask, MASKED,
                                              mask_calls,
                                              masked_snps, chrom_weights)
from falconer.fam_impute.transmission._trace import ChromTrace  # noqa: E402
from falconer.ped_impute.segments import SegmentIndex  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tc = _load('tm2_chain_tests_masked', 'test_transmission_chain.py')
ts = _load('tm2_soft_tests_masked', 'test_transmission_soft.py')

L = 150.0
REGIONS = [(0.0, 3.0), (60.0, 63.0), (100.0, 100.8), (149.0, 150.0)]
EXACT = dict(mask_kmax=60, mask_tail=1e-15)        # in effect no bound on the events


def _family(kw):
    P, tg = tc.proto(**kw)
    return tc.compiled(P, tg, bool(kw.get('lab')))


def _setup(seed=7, kw=None):
    cp = _family(kw or dict(nkids=2, mat='aunt', pat='aunt'))
    spec = tc.make_spec(cp, L=L)
    pts = tc.simulate_path(spec, L, np.random.default_rng(seed))
    ids = ['p%d' % j for j in range(cp.observed.size)]
    return spec, pts, ids


def _same_sites(ra, rb, sp):
    """Largest posterior difference at the sites the two results share."""
    at = {(round(x, 9), int(j)): k for k, (x, j) in enumerate(zip(ra.pos, ra.interval))}
    e, n = 0.0, 0
    for kb, (x, j) in enumerate(zip(rb.pos, rb.interval)):
        ka = at.get((round(x, 9), int(j)))
        if ka is None:
            continue
        A = dict(zip(sp.to_ints(ra.live[ka]), ra.post[ka]))
        B = dict(zip(sp.to_ints(rb.live[kb]), rb.post[kb]))
        e = max(e, max(abs(A.get(s, 0) - B.get(s, 0)) for s in set(A) | set(B)))
        n += 1
    return e, n


def _artifacts(tab, ids, rng, regions, per_pair=4, spill=0.0):
    """`tab` plus artifact calls inside `regions` on every pair (unphased, IBD1): each region
    gets `per_pair` calls per pair, inside it; with `spill` > 0 they may reach that far past an
    edge."""
    rows = {k: list(v) for k, v in tab.items()}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            for lo, hi in regions:
                for _ in range(per_pair):
                    s = rng.uniform(lo - spill, hi)
                    e = min(s + rng.uniform(0.2, hi - lo + spill), hi + spill)
                    for k_, v in zip(('id1', 'hap1', 'id2', 'hap2', 'chrom', 'start_cm',
                                      'end_cm', 'ibd_type'), (a, -1, b, -1, '1', s, e, 1)):
                        rows[k_].append(v)
    return {k: np.array(v) for k, v in rows.items()}


# ---- the track ------------------------------------------------------------------------------

def test_track_clipped_at_regions():
    spec, pts, ids = _setup()
    sp = spec.sp
    tab = tc.segments_from_path(sp, ids, pts, L, phased=False)
    tr = build_track(sp, ids, SegmentIndex(tab), '1', L, masked_regions=REGIONS,
                     mask_rule='midpoint')
    assert tr.start[0] == 3.0 and tr.end[-1] == 149.0
    assert tr.masked_regions == REGIONS
    m = tr.kind == MASKED
    assert sorted(zip(tr.lo[m].tolist(), tr.hi[m].tolist())) == [(60.0, 63.0), (100.0, 100.8)]
    for a, b in REGIONS:                               # no interval inside a region
        assert not ((tr.start < b) & (tr.end > a)).any()
    # the codes outside the regions are the path's
    xs = np.array([p for p, _ in pts])
    mids = 0.5 * (tr.start + tr.end)
    st = [pts[int(np.searchsorted(xs, x, side='right') - 1)][1] for x in mids]
    assert (sp.pair_codes(sp.pack_ints(st)) == tr.codes).all()
    # no mask: the track as before; Track.masked on it gives the same track as build_track
    tr0 = build_track(sp, ids, SegmentIndex(tab), '1', L)
    assert not (tr0.kind == MASKED).any() and tr0.start[0] == 0.0
    tm = tr0.masked(REGIONS)
    assert np.allclose(tm.start, tr.start) and np.allclose(tm.end, tr.end)
    assert (tm.codes == tr.codes).all() and (tm.kind == tr.kind).all()
    # a RegionMask with 'chr' names reads the same; a fully masked chromosome is an error
    rm = RegionMask({'chr1': REGIONS})
    tr2 = build_track(sp, ids, SegmentIndex(tab), '1', L, masked_regions=rm,
                      mask_rule='midpoint')
    assert (tr2.codes == tr.codes).all()
    assert tc.raises(ValueError, build_track, sp, ids, SegmentIndex(tab), '1', L,
                     masked_regions=[(0.0, L)], mask_rule='midpoint')


def test_midpoint_rule():
    """Under mask_rule='midpoint' a call whose midpoint lies in a region is dropped; the
    others are clipped.  Under 'clip' every call is clipped; under 'piece' the pieces a region
    cut off shorter than the minimum are dropped."""
    spec, pts, ids = _setup()
    sp = spec.sp
    tab = tc.segments_from_path(sp, ids, pts, L, phased=False)
    reg = [(60.0, 63.0)]
    # a long call between the first two people across the region (midpoint inside), and an
    # artifact reaching past the region's right edge (midpoint inside)
    extra = {k: list(v) for k, v in tab.items()}
    for s0, e0 in ((50.0, 73.0), (61.0, 64.0)):
        for k_, v in zip(('id1', 'hap1', 'id2', 'hap2', 'chrom', 'start_cm', 'end_cm',
                          'ibd_type'), (ids[0], -1, ids[1], -1, '1', s0, e0, 1)):
            extra[k_].append(v)
    extra = {k: np.array(v) for k, v in extra.items()}
    a = build_track(sp, ids, SegmentIndex(extra), '1', L, masked_regions=reg,
                    mask_rule='midpoint')
    b = build_track(sp, ids, SegmentIndex(tab), '1', L, masked_regions=reg,
                    mask_rule='midpoint')
    assert a.J == b.J and (a.codes == b.codes).all()
    c = build_track(sp, ids, SegmentIndex(extra), '1', L, masked_regions=reg,
                    mask_rule='clip')
    assert c.J > b.J or (c.codes != b.codes).any()
    assert not ((c.lo > 60.0) & (c.lo < 63.0)).any()
    # clip, then drop the pieces a region cut off shorter than 3 cM: the long call keeps its
    # outside parts, the artifact's 1 cM piece goes
    d = build_track(sp, ids, SegmentIndex(extra), '1', L, masked_regions=reg,
                    mask_rule='piece', mask_min_piece_cm=3.0)
    long_only = {k: v[:-1] for k, v in extra.items()}
    e = build_track(sp, ids, SegmentIndex(long_only), '1', L, masked_regions=reg,
                    mask_rule='clip')
    assert d.J == e.J and (d.codes == e.codes).all() and np.allclose(d.start, e.start)


def test_piece_rule_default():
    """The piece rule is the default (D-0164): with a mask and no minimum, `build_track` raises
    (no silent threshold); with one it is the explicit piece rule; a minimum under another rule
    is refused.  `trace_pedigree` takes the minimum from the soft model (`SoftModel.min_cm`),
    and the strict chain needs it given."""
    from falconer.fam_impute.transmission import trace_pedigree, SexMaps
    spec, pts, ids = _setup()
    sp = spec.sp
    tab = tc.segments_from_path(sp, ids, pts, L, phased=False)
    reg = [(60.0, 63.0)]
    extra = {k: list(v) for k, v in tab.items()}
    for s0, e0 in ((50.0, 73.0), (61.0, 64.0)):
        for k_, v in zip(('id1', 'hap1', 'id2', 'hap2', 'chrom', 'start_cm', 'end_cm',
                          'ibd_type'), (ids[0], -1, ids[1], -1, '1', s0, e0, 1)):
            extra[k_].append(v)
    extra = {k: np.array(v) for k, v in extra.items()}
    seg = SegmentIndex(extra)
    try:
        build_track(sp, ids, seg, '1', L, masked_regions=reg)
        raise AssertionError('piece rule without a minimum must raise')
    except ValueError as e:
        assert 'mask_min_piece_cm' in str(e)
    d = build_track(sp, ids, seg, '1', L, masked_regions=reg, mask_min_piece_cm=3.0)
    p = build_track(sp, ids, seg, '1', L, masked_regions=reg, mask_rule='piece',
                    mask_min_piece_cm=3.0)
    assert d.J == p.J and (d.codes == p.codes).all() and np.allclose(d.start, p.start)
    # no mask: no minimum needed
    build_track(sp, ids, seg, '1', L)
    assert tc.raises(ValueError, build_track, sp, ids, seg, '1', L, masked_regions=reg,
                     mask_rule='midpoint', mask_min_piece_cm=3.0)
    assert tc.raises(ValueError, build_track, sp, ids, seg, '1', L, masked_regions=reg,
                     mask_rule='middle')
    # trace_pedigree: ids of the compile's input nodes
    cp = spec.sp.cp
    gid = ['x%d' % v for v in range(int(np.max(cp.nodes)) + 1)]
    for j, v in enumerate(cp.observed.tolist()):
        gid[int(cp.nodes[v])] = ids[j]
    maps = SexMaps.uniform({'1': L}, 1.0)
    try:
        trace_pedigree(cp, gid, seg, maps, 'unphased', opts=ChainOptions(prune=0.0),
                       masked_regions=reg)
        raise AssertionError('strict chain under the piece rule needs a minimum')
    except ValueError as e:
        assert 'mask_min_piece_cm' in str(e)
    ct = trace_pedigree(cp, gid, seg, maps, 'unphased', opts=ChainOptions(prune=0.0),
                        masked_regions=reg, mask_min_piece_cm=3.0)['1']
    assert ct.status == 'ok' and ct.diagnostics['mask_rule'] == 'piece'
    assert ct.diagnostics['mask_min_piece_cm'] == 3.0
    so = ChainOptions(prune=0.0, knot_cm=20.0, soft=SoftModel(min_cm=2.5))
    ct = trace_pedigree(cp, gid, seg, maps, 'unphased', opts=so, masked_regions=reg)['1']
    assert ct.status == 'ok', ct.reason
    assert ct.diagnostics['mask_min_piece_cm'] == 2.5


def test_strict_against_brute_force():
    for kw, seed in ((None, 7), (dict(nkids=3, mat='gp'), 3),
                     (dict(nkids=2, mat='aunt', pat='aunt', lab=True), 5)):
        spec, pts, ids = _setup(seed, kw)
        tr = tc.track_from_path(spec.sp, pts, L).masked(REGIONS)
        o = ChainOptions(prune=0.0, **EXACT)
        lz, post, allst = tc.brute(spec, tr, o)
        for root in (None, 0, tr.J - 1):
            o.root = root
            res = run_chain(spec, tr, o)
            assert tc.max_post_err(spec.sp, res, post, allst) < 1e-9, (kw, root)
            assert abs(res.log_z - lz) < 1e-8 * max(1, abs(lz)), (kw, root, res.log_z, lz)
            d = res.diagnostics
            assert d['restarts'] == 0 and d['mask_restarts'] == 0
            assert abs(d['masked_cm'] - sum(b - a for a, b in REGIONS)) < 1e-12
            assert abs(d['observed_cm'] + d['masked_cm'] - L) < 1e-9


def test_event_bound_and_mask_restarts():
    spec, pts, ids = _setup()
    tr = tc.track_from_path(spec.sp, pts, L).masked([(40.0, 52.0), (100.0, 100.8)])
    exact = run_chain(spec, tr, ChainOptions(prune=0.0, **EXACT)).log_z
    # a fixed bound k on the events of every region
    from falconer.fam_impute.transmission._chain import _Runner
    lzk = []
    for k in (0, 1, 2, 4, 6):
        orig = _Runner.mask_k
        _Runner.mask_k = lambda self, j, k=k: k
        try:
            lzk.append(run_chain(spec, tr, ChainOptions(prune=0.0)).log_z)
        finally:
            _Runner.mask_k = orig
    assert np.all(np.diff(lzk) >= -1e-12) and lzk[-1] <= exact + 1e-12
    assert exact - lzk[-1] < 1e-4
    # the default tail picks the fewest events whose tail is at most mask_tail
    r = run_chain(spec, tr, ChainOptions(prune=0.0, mask_kmax=10))
    ks = r.diagnostics['mask_k']
    assert ks[0] > ks[1] >= 0 and r.diagnostics['mask_restarts'] == 0
    # a 12 cM region with at most two events: a mask restart, not a contradiction
    r = run_chain(spec, tr, ChainOptions(prune=0.0, mask_kmax=2))
    d = r.diagnostics
    assert d['mask_restarts'] == 1 and d['restarts'] == 0 and d['mask_k'][0] == -1
    assert d['mask_restart_pos'] == [(40.0, 52.0)] and d.get('log_z_pieces')
    r2 = run_chain(spec, tr, ChainOptions(prune=0.0, mask_kmax=2, on_contradiction='fail'))
    assert r2.diagnostics['mask_restarts'] == 1 and abs(r2.log_z - r.log_z) < 1e-12
    # an expansion over closure_cap: a restart, not a limit
    from falconer.fam_impute.transmission._states import LimitExceeded
    orig = _Runner._window

    def capped(self, *a, **k):
        raise LimitExceeded('live', 'window expansion')
    _Runner._window = capped
    try:
        r = run_chain(spec, tr, ChainOptions(prune=0.0, **EXACT))
    finally:
        _Runner._window = orig
    assert r.diagnostics['mask_restarts'] == 2 and r.diagnostics['restarts'] == 0


def test_artifact_region():
    """Artifact calls in the regions: unmasked they contradict the pedigree; masked, the chain
    is the one on clean calls with the same mask."""
    spec, pts, ids = _setup(11)
    sp = spec.sp
    tab = tc.segments_from_path(sp, ids, pts, L, phased=False)
    art = [(30.0, 34.0), (90.0, 92.0)]
    bad = _artifacts(tab, ids, np.random.default_rng(1), art)
    o = ChainOptions(prune=1e-9)
    r_bad = run_chain(spec, build_track(sp, ids, SegmentIndex(bad), '1', L), o)
    d = r_bad.diagnostics
    assert d['restarts'] + len(d['skipped']) > 0
    r_mask = run_chain(spec, build_track(sp, ids, SegmentIndex(bad), '1', L,
                                         masked_regions=art, mask_rule='midpoint'), o)
    r_clean = run_chain(spec, build_track(sp, ids, SegmentIndex(tab), '1', L,
                                          masked_regions=art, mask_rule='midpoint'), o)
    dm = r_mask.diagnostics
    assert dm['restarts'] == 0 and not dm['skipped']
    # artifacts reaching past the edges: only the pieces outside are dropped, not the region
    spill = _artifacts(tab, ids, np.random.default_rng(2), art, per_pair=6, spill=0.4)
    r_sp = run_chain(spec, build_track(sp, ids, SegmentIndex(spill), '1', L,
                                       masked_regions=art, mask_rule='clip'), o)
    for a, b in r_sp.diagnostics['skipped']:
        assert not any(a < hi and b > lo for lo, hi in art), (a, b)
        assert b - a <= 0.4 + 1e-9
    assert r_sp.diagnostics['skipped']
    # the midpoint rule drops the artifacts centered in a region whole (the clean result);
    # those whose midpoint lies outside stay, clipped
    n0 = tab['id1'].size
    mid = 0.5 * (spill['start_cm'] + spill['end_cm'])
    centered = np.r_[np.ones(n0, bool), RegionMask({'1': art}).contains('1', mid[n0:])]
    cen = {k: v[centered] for k, v in spill.items()}
    r_mid = run_chain(spec, build_track(sp, ids, SegmentIndex(cen), '1', L,
                                        masked_regions=art, mask_rule='midpoint'), o)
    assert not r_mid.diagnostics['skipped'] and abs(r_mid.log_z - r_clean.log_z) < 1e-9
    r_all = run_chain(spec, build_track(sp, ids, SegmentIndex(spill), '1', L,
                                        masked_regions=art, mask_rule='midpoint'), o)
    assert r_all.diagnostics['skipped_cm'] <= r_sp.diagnostics['skipped_cm'] + 1e-12
    assert abs(r_mask.log_z - r_clean.log_z) < 1e-9
    e, n = _same_sites(r_mask, r_clean, sp)
    assert n == r_clean.pos.size and e < 1e-12


# ---- soft evidence ----------------------------------------------------------------------------

def test_soft_no_edits_is_strict():
    for seed in (7, 8):
        spec, pts, ids = _setup(seed)
        tr = tc.track_from_path(spec.sp, pts, L).masked(REGIONS)
        r1 = run_chain(spec, tr, ChainOptions(prune=0.0, knot_cm=20.0))
        for M in (SoftModel(edits=''), SoftModel(edits='S', rho=1e9)):
            r2 = run_chain(spec, tr, ChainOptions(prune=0.0, knot_cm=20.0, soft=M))
            e, n = _same_sites(r1, r2, spec.sp)
            assert n > 0 and e < 1e-9, (seed, M.edits, e)
            assert r2.diagnostics['mask_k'] == r1.diagnostics['mask_k']


def _edit_mass_at_regions(res):
    """Largest posterior mass on patterns with an open edit at the sites next to a masked
    transition (the last site before it, the first after it)."""
    tr = res.track
    out = 0.0
    for t in np.flatnonzero(tr.kind == MASKED).tolist():
        ks = np.flatnonzero(res.interval == t)
        kn = np.flatnonzero(res.interval == t + 1)
        for k in (int(ks[-1]), int(kn[0])):
            out = max(out, sum(res.edits[k].values()))
    return out


def test_soft_no_edit_across_regions():
    """On noisy calls with every edit kind, no edit is open next to a region (none stays open
    across it, none opens against its edge), and artifacts inside the regions cost nothing."""
    M = ts._m('SFGTU', ts.MEASURED, q2=0.04)
    n_checked = 0
    for name, seed, spec, pts, rng in ts._cases():
        clean = ts.noisy_track(spec.sp, pts, rng, shift_sd=0.03, n_trunc=2, n_false=1,
                               n_gap=1, n_miss=1)
        regions = [(40.0, 44.0), (110.0, 111.5)]
        tr = clean.masked(regions)
        r = run_chain(spec, tr, ChainOptions(prune=1e-9, knot_cm=20.0, soft=M))
        assert _edit_mass_at_regions(r) < 1e-12, (name, seed)
        # artifacts in the regions: replace the codes there by junk; masked, nothing changes
        codes = tr.codes.copy()
        junk = clean.codes.copy()
        inside = np.zeros(clean.J, bool)
        for a, b in regions:
            inside |= (clean.start >= a) & (clean.end <= b)
        junk[inside] = np.where(junk[inside] < 1, junk[inside] + 1, junk[inside])
        noisy = type(clean)(clean.chrom, clean.length, clean.start, clean.end, junk,
                            clean.kind, clean.lo, clean.hi, clean.kmax, clean.n_active)
        r2 = run_chain(spec, noisy.masked(regions), ChainOptions(prune=1e-9, knot_cm=20.0,
                                                                  soft=M))
        assert (noisy.masked(regions).codes == codes).all()
        assert abs(r2.log_z - r.log_z) < 1e-9
        n_checked += 1
    assert n_checked


def test_soft_lumped_across_regions():
    spec, pts, ids = _setup(7)
    tr = tc.track_from_path(spec.sp, pts, L).masked(REGIONS)
    o = ChainOptions(prune=0.0, knot_cm=20.0, soft=SoftModel(edits=''))
    a = run_chain(spec, tr, o)
    b = run_chain(spec, tr, o, chain='lumped-state')
    e, n = _same_sites(a, b, spec.sp)
    assert n > 0 and e < 1e-9
    assert abs(a.log_z - b.log_z) < 1e-8 * max(1, abs(a.log_z))
    s = run_chain(spec, tr, ChainOptions(prune=0.0, knot_cm=20.0), chain='lumped-state')
    s0 = run_chain(spec, tr, ChainOptions(prune=0.0, knot_cm=20.0))
    assert abs(s.log_z - s0.log_z) < 1e-8 * max(1, abs(s0.log_z))


# ---- readout and input ------------------------------------------------------------------------

def test_readout_inside_regions():
    """A SNP in a region between two intervals takes the two sides' weights, linear across
    the region; in a terminal region the nearest site's; both are flagged."""
    pos = np.array([3.0, 30.0, 60.0, 63.0, 100.0, 100.8, 149.0])
    itv = np.array([0, 0, 0, 1, 1, 2, 2])
    st = np.array([3.0, 63.0, 100.8])
    en = np.array([60.0, 100.0, 149.0])
    configs = [(np.array([k % 3]), np.array([1.0])) for k in range(pos.size)]
    ct = ChromTrace(chrom='1', degree=3, status='ok', pos=pos, interval=itv,
                    interval_start=st[itv], interval_end=en[itv], configs=configs,
                    keys=['a', 'b', 'c'],
                    diagnostics=dict(masked_regions=REGIONS))
    x = np.array([1.0, 30.0, 61.5, 100.4, 149.5, 120.0])
    W, _, j = chrom_weights(ct, x, mix=False)
    W = W.toarray()
    flags = masked_snps(ct, x)
    assert flags.tolist() == [True, False, True, True, True, False]
    assert np.allclose(W.sum(axis=1), 1.0)
    # 61.5: halfway between the site at 60 (config 2) and the one at 63 (config 0)
    assert np.allclose(W[2], [0.5, 0.0, 0.5])
    # 100.4: halfway between 100 (config 1) and 100.8 (config 2)
    assert np.allclose(W[3], [0.0, 0.5, 0.5])
    # terminal regions: the nearest site
    assert np.allclose(W[0], np.eye(3)[0]) and np.allclose(W[4], np.eye(3)[0])
    assert j.tolist()[2] == -1


def test_read_region_mask():
    with tempfile.TemporaryDirectory() as d:
        p1 = os.path.join(d, 'm1.bed')
        with open(p1, 'w') as f:
            f.write('# derived from call density\n#chrom\tstart_bp\tend_bp\tstart_cm\tend_cm\n'
                    'chr1\t100\t200\t1.5\t2.5\nchr1\t150\t300\t2.0\t3.0\nchr2\t5\t9\t0.0\t0.4\n')
        m = read_region_mask(p1)
        assert m.spans('1') == [(1.5, 3.0)] and m.spans('chr2') == [(0.0, 0.4)]
        assert abs(m.length_cm() - 1.9) < 1e-12
        assert m.contains('1', [1.0, 2.0, 3.0]).tolist() == [False, True, True]
        p2 = os.path.join(d, 'm2.bed')
        with open(p2, 'w') as f:
            f.write('1 100 200 1.5 2.5\n2 5 9 0.0 0.4\n')
        m2 = read_region_mask(p2)
        assert m2.spans('1') == [(1.5, 2.5)] and m2.bp['1'] == [(100, 200)]
        # the pipeline's format: comments, a '# Columns:' line, extra columns, a region with
        # no genetic length (a map gap) that only the bp midpoint rule can use
        p4 = os.path.join(d, 'm4.bed')
        with open(p4, 'w') as f:
            f.write('# regions dominated by artifacts\n# Rule: block = floor(midpoint / 2 Mb) (cM)\n'
                    '# Columns: chr start_bp end_bp start_cM end_cM n_blocks reason\n'
                    '1\t100\t200\t1.5\t2.5\t1\tdensity\n9\t400\t680\t64.3\t64.3\t14\tgap\n')
        m4 = read_region_mask(p4)
        assert m4.spans('1') == [(1.5, 2.5)] and m4.spans('9') == [] and m4.bp['9'] == [(400, 680)]
        t = dict(chrom=np.array(['9', '9', '1', '1']), start_bp=np.array([300, 600, 0, 120]),
                 end_bp=np.array([600, 900, 50, 150]), start_cm=np.array([60., 64., 0., 1.6]),
                 end_cm=np.array([65., 70., 0.5, 1.9]), id1=np.array(['a'] * 4))
        kept, n = mask_calls(t, m4, rule='midpoint')
        assert n == 2 and kept['start_bp'].tolist() == [600, 0] and kept['id1'].size == 2
        kept, n = mask_calls({k: v for k, v in t.items() if 'bp' not in k}, m4,
                             rule='midpoint')
        assert n == 1                                   # cM midpoints: only the chr1 call
        # the piece rule (default) needs the call threshold
        assert tc.raises(ValueError, mask_calls, t, m4)
        assert m4.regions('9') == [(400, 680, 64.3, 64.3)]
        # clip: the chr9 calls cut at the map gap (no genetic length: the cM ends are the
        # gap's), the chr1 call inside its region gone, the other one untouched
        kept, n = mask_calls(t, m4, rule='clip')
        assert n == 1 and kept['id1'].size == 3
        assert kept['start_bp'].tolist() == [300, 680, 0]
        assert kept['end_bp'].tolist() == [400, 900, 50]
        assert np.allclose(kept['start_cm'], [60.0, 64.3, 0.0])
        assert np.allclose(kept['end_cm'], [64.3, 70.0, 0.5])
        # piece at 4 cM: the 4.3 cM and 5.7 cM pieces stay (an uncut call is kept whatever its
        # length); at 5 cM the 4.3 cM piece goes
        kept, n = mask_calls(t, m4, rule='piece', min_piece_cm=4.0)
        assert n == 1 and kept['start_bp'].tolist() == [300, 680, 0]
        kept, n = mask_calls(t, m4, min_piece_cm=5.0)
        assert n == 2 and kept['start_bp'].tolist() == [680, 0]
        # a call spanning the gap: two pieces, both kept, or none when both are short
        t2 = dict(chrom=np.array(['9']), start_bp=np.array([100]), end_bp=np.array([1000]),
                  start_cm=np.array([58.0]), end_cm=np.array([71.0]), id1=np.array(['a']))
        kept, n = mask_calls(t2, m4, min_piece_cm=4.0)
        assert n == 0 and kept['start_bp'].tolist() == [100, 680]
        assert kept['end_cm'].tolist() == [64.3, 71.0]
        kept, n = mask_calls(t2, m4, min_piece_cm=7.0)
        assert n == 1 and kept['id1'].size == 0
        # without bp: the cM spans (the gap is invisible)
        kept, n = mask_calls({k: v for k, v in t.items() if 'bp' not in k}, m4,
                             min_piece_cm=4.0)
        assert n == 1 and kept['id1'].size == 3
        p3 = os.path.join(d, 'm3.tsv')
        with open(p3, 'w') as f:
            f.write('cm_start\tcm_end\tchrom\tbp_start\tbp_end\n1.5\t2.5\t1\t100\t200\n')
        assert read_region_mask(p3).spans('1') == [(1.5, 2.5)]


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(name, 'ok')
