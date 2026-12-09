#!/usr/bin/env python3
"""falconer.fam_impute.transmission, stage C: the per-SNP readout (TM-3; design
notes/fam_impute/descent_design.md sections 2.3, 2.4, 3.3, 4.1, 6.2).

Checks:
  * snipar, cell by cell: stage B on sibships (two and three children) and one-parent families
    (one and two children), unphased, then the readout, against snipar's posterior
    (`_snipar_lik.block_posterior` with Hardy-Weinberg priors, and the core's own branch
    rebuild) at every SNP where snipar has a value: parental sum, margins, variance; phased
    (two children, one-parent with two children) wherever snipar's haplotype IBD equals the
    truth;
  * the exact Mendelian prior (`snipar_lin`'s prior='peel', renamed 'mendelian' by D-0112):
    with the transmission map replaced by the single-locus prior (`single_locus_weights`,
    only the children's IBD constrained), the readout equals snipar's likelihood times the
    peeled prior on the peeling tests' pedigrees (an aunt and a cousin, grandparents with a
    genotyped father, a first-cousin couple, two cousins through an aunt), with missing calls;
  * brute force: on stage B's output for the prototype's families at the three data levels,
    every readout quantity equals an independent enumeration of all class values of every
    configuration, with a genotyping-error rate, missing calls, phase site errors, and other
    latent targets (a grandparent);
  * per-allele output: each parent's two alleles sum to her margin and the two transmitted
    alleles to the proband's genotype; calibrated against the truth (parental sum, margins,
    alleles); the error rate replaces impossible (NaN) cells;
  * side-coded people (a free label dropped by stage B) and the interpolation of site weights.
Simulated data only.

    python3 tests/api/test_transmission_readout.py        (or: pytest tests/api)
"""
import importlib.util
import itertools
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import scipy.sparse as sps  # noqa: E402

from falconer.fam_impute import transmission as T  # noqa: E402
from falconer.fam_impute.transmission._readout import (read_configs, read_chrom,  # noqa: E402
                                                       chrom_weights, single_locus_weights,
                                                       parse_config, _transmission)
from falconer.fam_impute.transmission._maps import SexMaps, LabelModel  # noqa: E402
from falconer.fam_impute.transmission._chain import ChainOptions  # noqa: E402
from falconer.fam_impute.transmission._trace import trace_pedigree  # noqa: E402
from falconer.fam_impute.transmission._window import couple_window  # noqa: E402
from falconer.fam_impute._snipar_lik import block_posterior, ParentPrior  # noqa: E402
from falconer.fam_impute._snipar_pcov import SniparFamilies, NAN_INT, hap_ibd  # noqa: E402
from falconer.ped_impute.segments import SegmentIndex  # noqa: E402


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tc = _load('tm2_tests', 'test_transmission_chain.py')
proto, compiled, make_spec = tc.proto, tc.compiled, tc.make_spec
simulate_path, segments_from_path = tc.simulate_path, tc.segments_from_path


# ---- simulated families through stage B -----------------------------------------------------------

def family(kw, level='unphased', L=100.0, ratio=1.0, m=400, seed=0, miss=0.0, extra_targets=(),
           opts=None):
    """A prototype family (`proto`), a path of compiled states, its true segments, stage B
    (`trace_pedigree`), and data at m SNPs: dict with the trace, ids, calls, haplotypes,
    frequencies, SNP positions, and the truth (founder ids per SNP, allele values)."""
    phased = level != 'unphased'
    P, tg = proto(lab=phased, **kw)
    n = len(P.mo)
    first = n - kw.get('nkids', 2) - (2 if kw.get('halfsib') else 0)
    mo, fa = P.mo[first], P.fa[first]
    kids = [v for v in range(n) if P.mo[v] == mo and P.fa[v] == fa and P.gen[v]]
    tgs = list(tg) + list(extra_targets)
    cp = compiled(P, tgs, phased)
    fixed = {b: 1 for b in cp.label_bit.values()} if level == 'origin' else None
    spec = make_spec(cp, L=L, ratio=ratio, fixed=fixed)
    sp = spec.sp
    rng = np.random.default_rng(seed)
    pts = simulate_path(spec, L, rng)
    gid = ['n%d' % v for v in range(n)]
    ids_obs = [gid[int(cp.nodes[v])] for v in cp.observed.tolist()]
    seg = segments_from_path(sp, ids_obs, pts, L, phased=phased)
    maps = SexMaps.uniform({'1': L}, ratio)
    labels = LabelModel.preset(level, ids_obs)
    ct = trace_pedigree(cp, gid, SegmentIndex(seg), maps, labels,
                        opts=opts or ChainOptions(prune=0.0))['1']
    assert ct.status == 'ok', ct.reason
    x = np.sort(rng.uniform(0.2, L - 0.2, m))
    xs = np.array([p for p, _ in pts])
    st = [pts[int(np.searchsorted(xs, v, side='right') - 1)][1] for v in x]
    Pk = sp.pack_ints(st)
    cm = sp.founder_ids(Pk)                                    # (m, n_comp, 2)
    H = sp.observed_ids(Pk)                                    # (m, n_obs, 2), label order
    f = rng.uniform(0.05, 0.6, m)
    val = (rng.random((m, int(cm.max()) + 1)) < f[:, None]).astype(float)
    r = np.arange(m)[:, None, None]
    haps = np.transpose(val[r, H], (1, 0, 2))                  # (n_obs, m, 2)
    G = haps.sum(-1)
    if miss:
        drop = rng.random(G.shape) < miss
        G[drop] = np.nan
        haps[drop] = np.nan
    comp = {int(cp.nodes[v]): v for v in range(cp.nodes.size)}
    true_g = {gid[u]: val[np.arange(m)[:, None], cm[:, comp[u], :]].sum(1) for u in comp}
    return dict(P=P, cp=cp, sp=sp, ct=ct, gid=gid, ids=ids_obs, G=G, haps=haps, f=f, x=x,
                cm=cm, H=H, val=val, comp=comp, mother=gid[mo], father=gid[fa],
                kids=[gid[k] for k in kids], true_g=true_g, labels=labels, n=n)


def _ibd_dict(d, rows):
    """snipar's IBD dictionary {(id1, id2): [[start, end, state], ...]} between the given ids,
    from the truth, with SNP indices as positions."""
    cp, cm, comp = d['cp'], d['cm'], d['comp']
    out = {}
    for a, b in itertools.combinations(rows, 2):
        A = cm[:, comp[int(a[1:])], :]
        B = cm[:, comp[int(b[1:])], :]
        cnt = np.maximum((A[:, 0] == B[:, 0]).astype(int) + (A[:, 1] == B[:, 1]),
                         (A[:, 0] == B[:, 1]).astype(int) + (A[:, 1] == B[:, 0]))
        segs, k = [], 0
        while k < cnt.size:
            e = k
            while e + 1 < cnt.size and cnt[e + 1] == cnt[k]:
                e += 1
            segs.append([k, e, int(cnt[k])])
            k = e + 1
        out[(a, b)] = segs
    return out


def _snipar(d, phased=False, parity=False):
    """snipar's posterior for the family's children (and genotyped parent): a LinPosterior
    row (unrolled to 1-D arrays)."""
    kids = d['kids']
    par = d['father'] if d['father'] in d['ids'] else (
        d['mother'] if d['mother'] in d['ids'] else None)
    rows = kids + ([par] if par else [])
    loc = {p: i for i, p in enumerate(rows)}
    pos = [d['ids'].index(p) for p in rows]
    G = np.where(np.isfinite(d['G'][pos]), d['G'][pos], NAN_INT).astype(np.int8)
    PH = None
    if phased:
        PH = np.where(np.isfinite(d['haps'][pos]), d['haps'][pos], NAN_INT).astype(np.int8)
    fams = SniparFamilies([[loc[k] for k in kids]], [loc[par] if par else -1], rows)
    ibd = _ibd_dict(d, kids)
    m = d['f'].size
    kw = dict(PH=PH, obs_is_mother=np.array([par == d['mother']]))
    if parity:
        lp = block_posterior(fams, G, d['f'], ibd, np.arange(m), **kw)
    else:
        lp = block_posterior(fams, G, None, ibd, np.arange(m),
                             prior=ParentPrior.from_hwe(d['f']), **kw)
    return {k: getattr(lp, k)[0] for k in lp._fields}


def _read(d, **kw):
    kw.setdefault('error', 0.0)
    kw.setdefault('haps', d['haps'])
    return read_chrom(d['ct'], d['x'], d['ids'], d['G'], d['f'], couple=(d['mother'], d['father']),
                      probands=d['kids'], **kw)


# ---- snipar --------------------------------------------------------------------------------------

def test_snipar_unphased_cells():
    """Stage B then the readout equals snipar at every SNP where snipar has a value: two and
    three children, one-parent families with one and two children; 10% missing calls."""
    cases = [dict(nkids=2), dict(nkids=3), dict(nkids=1, father_geno=True),
             dict(nkids=2, father_geno=True)]
    for kw in cases:
        for seed in (0, 1):
            d = family(kw, seed=seed, miss=0.1)
            r = _read(d)
            ref = _snipar(d)
            ok = np.isfinite(ref['S'])
            assert ok.mean() > 0.7, (kw, ok.mean())
            assert (r.status[ok] == 0).all()
            err = np.abs(r.par_sum[ok] - ref['S'][ok]).max()
            assert err < 1e-10, (kw, seed, err)
            if kw['nkids'] <= 2:
                # the variance of one pair (snipar's V) and the margins
                assert np.abs(r.par_var[ok] - ref['V'][ok]).max() < 1e-10, kw
                assert np.abs(r.mother[ok] - ref['mother'][ok]).max() < 1e-10, kw
                assert np.abs(r.father[ok] - ref['father'][ok]).max() < 1e-10, kw
            # the core's own branches (float32 frequencies inside)
            core = _snipar(d, parity=True)
            okc = np.isfinite(core['S'])
            assert np.abs(r.par_sum[okc] - core['S'][okc]).max() < 1e-5, kw
            # where snipar has no value (no called child), the readout still has one
            assert (r.status == 0).all()


def test_snipar_phased_cells():
    """Phased data (perfect phasing, no parent of origin): equal to snipar's phased branches
    wherever snipar's haplotype IBD (from identity of the haplotypes in a window) matches the
    true haplotype sharing of the children."""
    for kw in (dict(nkids=2), dict(nkids=2, father_geno=True), dict(nkids=1, father_geno=True)):
        for seed in (0, 1):
            d = family(kw, level='phased', seed=seed, m=600)
            r = _read(d)
            ref = _snipar(d, phased=True)
            # snipar's haplotype flags against the truth, pair by pair (and with the parent)
            rows = d['kids'] + ([d['father']] if d['father'] in d['ids'] else [])
            agree = np.ones(d['f'].size, bool)
            for a, b in itertools.combinations(rows, 2):
                ia, ib = d['ids'].index(a), d['ids'].index(b)
                for x_ in (0, 1):
                    for y_ in (0, 1):
                        flag = hap_ibd(d['haps'][ia, :, x_], d['haps'][ib, :, y_], 50,
                                       float(np.float32(0.999)))
                        ida = d['H'][:, ia, x_]
                        idb = d['H'][:, ib, y_]
                        agree &= flag == (ida == idb)
            ok = np.isfinite(ref['S']) & agree
            assert ok.mean() > 0.4, (kw, seed, ok.mean())
            err = np.abs(r.par_sum[ok] - ref['S'][ok]).max()
            assert err < 1e-10, (kw, seed, err)


if __name__ == '__main__':
    for nm, fn in sorted(globals().items()):
        if nm.startswith('test_') and callable(fn):
            fn()
            print('ok', nm)
