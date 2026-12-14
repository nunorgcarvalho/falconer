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
    labels = LabelModel.preset(level, ids_obs, switch_per_cm=0.0)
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



# ---- the exact Mendelian prior (snipar_lin, prior='peel' / 'mendelian') ---------------------------

def _peel_shapes():
    tp = _load('peel_tests', 'test_fam_impute_peel.py')
    shapes = {k: v for k, v in tp.SHAPES.items() if k != 'inbred_grandchild'}
    return tp, shapes


def test_single_locus_prior_equals_mendelian_prior():
    """With the transmission map replaced by the single-locus prior (every state of the window
    compatible with the children's IBD, uniformly), the readout equals snipar's likelihood times
    the exact Mendelian prior of the relatives (`_peel`, what `snipar_lin` uses with
    prior='peel'): parental sum, margins and variance at every SNP, with 10% missing calls.
    (The genotyped grandchild of the peeling tests is left out: the readout's window uses her,
    snipar_lin does not.)"""
    from falconer.fam_impute import _peel as PL
    from falconer.fam_impute.transmission._states import StateSpace
    tp, shapes = _peel_shapes()
    b = 300
    for name, (mo, fa, typed, cpl) in shapes.items():
        for seed in (0, 1):
            fam, _, _ = tp.pedigree(mo, fa, typed, b=2, seed=seed)
            cpls = fam.couples()
            c = int(np.flatnonzero((cpls.mother == cpl[0]) & (cpls.father == cpl[1]))[0])
            win = couple_window(fam, c, 3)
            nodes = np.asarray(win['nodes'])
            gid = [str(v) for v in nodes.tolist()]
            cp = T.compile_pedigree(win['mother'], win['father'], genotyped=win['genotyped'],
                                    targets=win['targets'], sex=win['sex'])
            sp = StateSpace(cp)
            rng = np.random.default_rng(seed)
            # independent loci: uniform compiled states, founder alleles at frequency p
            st = rng.integers(0, 2 ** cp.B, b).tolist() if cp.B else [0] * b
            cm = sp.founder_ids(sp.pack_ints(st))
            p = rng.uniform(0.05, 0.6, b)
            val = (rng.random((b, int(cm.max()) + 1)) < p[:, None]).astype(float)
            ids_obs = [gid[int(cp.nodes[v])] for v in cp.observed.tolist()]
            obs_cm = cm[:, cp.observed, :]
            G = val[np.arange(b)[:, None], obs_cm[..., 0]].T + \
                val[np.arange(b)[:, None], obs_cm[..., 1]].T
            G[rng.random(G.shape) < 0.1] = np.nan
            # the children's IBD from the states; every other pair unconstrained
            kids = [int(k) for k in cpls.children_of(c) if fam.genotyped[k]]
            kj = [ids_obs.index(str(k)) for k in kids]
            codes = np.full((b, sp.n_pairs), -1, np.int64)
            allc = sp.pair_codes(sp.pack_ints(st))
            for q in range(sp.n_pairs):
                if int(sp.pair_a[q]) in kj and int(sp.pair_b[q]) in kj:
                    codes[:, q] = allc[:, q]
            rowsu, inv = np.unique(codes, axis=0, return_inverse=True)
            keys, Wr = single_locus_weights(cp, gid, rowsu)
            W = Wr[inv.ravel()]
            M, F = str(cpl[0]), str(cpl[1])
            r = read_configs(keys, W, ids_obs, G, p, error=0.0, couple=(M, F))
            # snipar_lin with the peeled prior, on the same calls
            pp = PL.peel_plan(fam, [c], degree=3, max_relatives=None)
            gfull = np.full((fam.n_nodes, b), np.nan)
            for j, pid in enumerate(ids_obs):
                gfull[int(pid)] = G[j]
            typed_nodes = np.flatnonzero(np.asarray(typed, bool))
            Grow = gfull[typed_nodes]
            J, _ = pp.priors(Grow[pp.rows], 2 * p)
            par = [v for v in (cpl[0], cpl[1]) if fam.genotyped[v]]
            rows = [str(k) for k in kids] + [str(v) for v in par]
            loc = {x: i for i, x in enumerate(rows)}
            Gs = np.stack([gfull[int(x)] for x in rows])
            Gs = np.where(np.isfinite(Gs), Gs, NAN_INT).astype(np.int8)
            fams = SniparFamilies([[loc[str(k)] for k in kids]],
                                  [loc[str(par[0])] if par else -1], rows)
            dd = dict(cp=cp, cm=cm, comp={int(cp.nodes[v]): v for v in range(cp.nodes.size)})
            ibd = _ibd_dict_nodes(dd, [str(k) for k in kids], gid)
            lp = block_posterior(fams, Gs, None, ibd, np.arange(b),
                                 prior=ParentPrior(joint=J[:1]),
                                 obs_is_mother=np.array([bool(par) and par[0] == cpl[0]]))
            # brute force at a few SNPs: every compiled state and founder allele value
            allP = sp.pack_ints(list(range(2 ** cp.B)))
            allcm, allc = sp.founder_ids(allP), sp.pair_codes(allP)
            nf = int(allcm.max()) + 1
            vals = (np.arange(2 ** nf)[:, None] >> np.arange(nf)[None, :]) & 1
            cmap = {int(cp.nodes[v]): v for v in range(cp.nodes.size)}
            loc_w = {int(x): i for i, x in enumerate(nodes.tolist())}
            tg = [int(v) for v in cp.targets.tolist()] + [cmap[loc_w[int(v)]] for v in par]
            for k in range(0, b, 15):
                num = den = 0.0
                pr = np.prod(np.where(vals == 1, p[k], 1 - p[k]), axis=1)
                for s_ in range(2 ** cp.B):
                    if not np.array_equal(np.where(codes[k] >= 0, allc[s_], -1), codes[k]):
                        continue
                    A = allcm[s_]
                    ok = np.ones(vals.shape[0], bool)
                    for j, v in enumerate(cp.observed.tolist()):
                        if np.isfinite(G[j, k]):
                            ok &= (vals[:, A[v, 0]] + vals[:, A[v, 1]]) == G[j, k]
                    w = pr * ok
                    tv = sum(vals[:, A[q, 0]] + vals[:, A[q, 1]] for q in tg)
                    num += (w * tv).sum()
                    den += w.sum()
                ref = num / den
                assert abs(r.par_sum[k] - ref) < 1e-10, (name, k)
            if name == 'cousin_couple':
                # a related couple: snipar's likelihood reads the children's IBD as their
                # inheritance pattern, which the couple's own sharing breaks; brute force only
                continue
            ok = np.isfinite(lp.S[0])
            for v in par:
                ok &= np.isfinite(gfull[int(v)])     # snipar_lin's prior ignores the genotyped
            assert ok.mean() > 0.6, (name, ok.mean())  # parent's own relatives
            for mine, ref in ((r.par_sum, lp.S[0]), (r.mother, lp.mother[0]),
                              (r.father, lp.father[0]), (r.par_var, lp.V[0])):
                err = np.abs(mine[ok] - ref[ok]).max()
                assert err < 1e-10, (name, seed, err)


def _ibd_dict_nodes(d, kid_ids, gid):
    """`_ibd_dict` for window node ids (person id = graph node as str)."""
    cm, comp = d['cm'], d['comp']
    loc = {pid: i for i, pid in enumerate(gid)}
    out = {}
    for a, b in itertools.combinations(kid_ids, 2):
        A = cm[:, comp[loc[a]], :]
        B = cm[:, comp[loc[b]], :]
        cnt = np.maximum((A[:, 0] == B[:, 0]).astype(int) + (A[:, 1] == B[:, 1]),
                         (A[:, 0] == B[:, 1]).astype(int) + (A[:, 1] == B[:, 0]))
        out[(a, b)] = [[k, k, int(cnt[k])] for k in range(cnt.size)]
    return out


# ---- brute force over class values ---------------------------------------------------------------

def _brute_read(keys, W, ids, G, f, haps, eps, eta, side_post, couple, probands, targets):
    """The readout by enumerating every assignment of class values of every configuration,
    with each call's probability written generatively (a swap with its probability, then the
    call: the truth with 1 - eps, another genotype with eps / 2 and a uniform orientation)."""
    W = np.asarray(W.todense()) if sps.issparse(W) else np.asarray(W)
    m = G.shape[1]
    row = {p: i for i, p in enumerate(ids)}
    out = {k: np.full(m, np.nan) for k in ('S', 'VS', 'M', 'F', 'cov')}
    al = {c: {q: np.full(m, np.nan) for q in ('tm', 'um', 'tf', 'uf')} for c in probands}
    tgv = {t: np.full(m, np.nan) for t in targets}
    structs = [parse_config(k) for k in keys]

    def call_prob(pid, kind, xa, xb, k):
        g = G[row[pid], k]
        if not np.isfinite(g):
            return np.ones_like(xa, dtype=float)
        h = None if haps is None or kind == 'u' else haps[row[pid], k]
        if kind == 'u' or h is None or not np.isfinite(h).all():
            return np.where(xa + xb == g, 1 - eps, eps / 2)
        e = eta.get(pid, 0.0)
        if kind == 'l':
            r = e
        else:
            q = side_post[pid][k]
            r = 1 - (q * (1 - e) + (1 - q) * e)
        tot = 0.0
        for swap, ps in ((0, 1 - r), (1, r)):
            y1, y2 = (xb, xa) if swap else (xa, xb)
            same_g = (y1 + y2) == g
            if h[0] != h[1]:
                pr = np.where(same_g, np.where((y1 == h[0]) & (y2 == h[1]), 1 - eps, 0.0),
                              eps / 4)
            else:
                pr = np.where(same_g, 1 - eps, eps / 2)
            tot = tot + ps * pr
        return tot
    for k in range(m):
        acc = {}
        Ztot = 0.0
        for c, cs in enumerate(structs):
            if W[k, c] <= 0:
                continue
            V = (np.arange(2 ** cs.n)[:, None] >> np.arange(cs.n)[None, :]) & 1
            w = np.prod(np.where(V == 1, f[k], 1 - f[k]), axis=1)
            for pid, (kind, a, b) in cs.obs.items():
                w = w * call_prob(pid, kind, V[:, a], V[:, b], k)
            z = w.sum()
            Ztot += W[k, c] * z
            if z == 0:
                continue
            pw = W[k, c] * w

            def gv(p):
                cl = cs.targets[p] if p in cs.targets else cs.obs[p][1:]
                return V[:, cl[0]] + V[:, cl[1]]
            gm, gf = gv(couple[0]), gv(couple[1])
            for nm, v in (('S', gm + gf), ('S2', (gm + gf) ** 2), ('M', gm), ('F', gf),
                          ('MF', gm * gf), ('M2', gm * gm), ('F2', gf * gf)):
                acc[nm] = acc.get(nm, 0.0) + (pw * v).sum()
            for t in targets:
                acc['t:' + t] = acc.get('t:' + t, 0.0) + (pw * gv(t)).sum()
            for ch in probands:
                quads = _transmission(cs, ch, couple[0], couple[1])
                for j, q in enumerate(('tm', 'um', 'tf', 'uf')):
                    v = sum(V[:, qd[j]] for qd in quads) / len(quads)
                    acc[q + ch] = acc.get(q + ch, 0.0) + (pw * v).sum()
        if Ztot <= 0:
            continue
        E = {kk: v / Ztot for kk, v in acc.items()}
        out['S'][k], out['M'][k], out['F'][k] = E['S'], E['M'], E['F']
        out['VS'][k] = E['S2'] - E['S'] ** 2
        out['cov'][k] = E['MF'] - E['M'] * E['F']
        for t in targets:
            tgv[t][k] = E['t:' + t]
        for ch in probands:
            for q in ('tm', 'um', 'tf', 'uf'):
                al[ch][q][k] = E[q + ch]
    return out, al, tgv


def test_brute_force_readout():
    """Every readout quantity equals enumeration of all class values, on stage B's output for
    the prototype's families at the three data levels, with a 1% error rate, 10% missing calls,
    a phase site error, a latent grandparent as an extra target, and a side-coded person."""
    cases = [(dict(nkids=2, mat='aunt', pat='aunt'), 'unphased', ()),
             (dict(nkids=2, mat='aunt', pat='aunt'), 'phased', ()),
             (dict(nkids=2, mat='gp'), 'origin', ()),
             (dict(nkids=2, mat='gp1'), 'phased', ('gf',)),
             (dict(nkids=3, mat='aunt'), 'unphased', ()),
             (dict(nkids=1, mat='aunt', father_geno=True), 'phased', ())]
    for kw, level, extra in cases:
        P0, _ = proto(**kw)
        ext = [1] if extra else ()                      # the maternal grandfather (latent)
        d = family(kw, level=level, m=40, seed=3, miss=0.1, extra_targets=ext)
        eta = {p: 0.05 for p in d['ids']} if level != 'unphased' else {}
        tg = sorted({m[1] for key in d['ct'].keys for cls in key for m in cls
                     if m[0] == 'target'})
        r = _read(d, error=0.01, site_error=eta or 0.0, targets=tg, keep_calls=False)
        W, spost, _ = chrom_weights(d['ct'], d['x'])
        out, al, tgv = _brute_read(d['ct'].keys, W, d['ids'], d['G'], d['f'], d['haps'], 0.01,
                                   eta, spost, (d['mother'], d['father']), d['kids'], tg)
        assert (r.status == 0).all()
        for mine, ref in ((r.par_sum, out['S']), (r.par_var, out['VS']), (r.mother, out['M']),
                          (r.father, out['F']), (r.cov, out['cov'])):
            assert np.abs(mine - ref).max() < 1e-10, (kw, level)
        for t in tg:
            assert np.abs(r.genotype[t][0] - tgv[t]).max() < 1e-10, (kw, level, t)
        for ch in d['kids']:
            for q, nm in (('tm', 'mother_transmitted'), ('um', 'mother_untransmitted'),
                          ('tf', 'father_transmitted'), ('uf', 'father_untransmitted')):
                assert np.abs(r.alleles[ch][nm] - al[ch][q]).max() < 1e-10, (kw, level, q)
        if extra:
            assert len(tg) == 3
    # a side-coded person: a phased niece who shares nothing with her aunt
    P, tg = proto(nkids=1, mat='aunt', lab=True)
    n = len(P.mo)
    cp = compiled(P, tg, True)
    gid = ['n%d' % v for v in range(n)]
    ids_obs = [gid[int(cp.nodes[v])] for v in cp.observed.tolist()]
    lm = LabelModel.preset('phased', ids_obs, switch_per_cm=0.0)
    child = [gid[v] for v in range(n) if P.gen[v] and P.mo[v] in tg][0]
    lm.origin_evidence.append((child, '1', 10.0, 30.0, 0.8))
    ct = trace_pedigree(cp, gid, tc._EmptySegs(), SexMaps.uniform({'1': 100.0}, 1.6), lm)['1']
    assert child in ct.side_coded
    rng = np.random.default_rng(5)
    m = 60
    x = np.sort(rng.uniform(0, 100, m))
    haps = (rng.random((len(ids_obs), m, 2)) < 0.4).astype(float)
    G = haps.sum(-1)
    f = rng.uniform(0.1, 0.5, m)
    M = gid[P.mo[[v for v in range(n) if gid[v] == child][0]]]
    Fa = gid[P.fa[[v for v in range(n) if gid[v] == child][0]]]
    r = read_chrom(ct, x, ids_obs, G, f, haps=haps, error=0.02, site_error={child: 0.1},
                   couple=(M, Fa), probands=[child])
    W, spost, _ = chrom_weights(ct, x)
    assert np.abs(spost[child] - 0.5).max() > 0.2       # the evidence moves it
    out, al, _ = _brute_read(ct.keys, W, ids_obs, G, f, haps, 0.02, {child: 0.1}, spost,
                             (M, Fa), [child], [])
    assert np.abs(r.par_sum - out['S']).max() < 1e-10
    assert np.abs(r.alleles[child]['mother_transmitted'] - al[child]['tm']).max() < 1e-10
    # side known: the niece's maternal allele is the transmitted one, read with her label
    assert all(parse_config(k).obs[child][0] == 's' for k in ct.keys)


# ---- per-allele output, calibration, error rate ---------------------------------------------------

def test_alleles_and_calibration():
    """Each parent's two alleles sum to her margin, the two transmitted ones to the proband's
    genotype; the parental sum, the margins and the alleles are calibrated against the truth
    (realized squared error over the posterior variance near 1) at the three data levels.  With
    parents' alleles mostly pinned, a margin's variance sits in a few spans per family, so the
    ratio is pooled over 150 families."""
    for kw, level in ((dict(nkids=2, mat='aunt', pat='aunt'), 'unphased'),
                      (dict(nkids=2, mat='aunt', pat='aunt'), 'phased'),
                      (dict(nkids=1, mat='aunt', father_geno=True), 'origin')):
        num = {}
        den = {}
        for seed in range(150):
            d = family(kw, level=level, m=300, seed=10 + seed, L=150.0, ratio=1.6)
            kid = d['kids'][0]
            r = _read(d, error=0.0, persons=[kid])
            a = r.alleles[kid]
            assert np.abs(a['mother_transmitted'] + a['mother_untransmitted'] - r.mother).max() < 1e-9
            if d['father'] not in d['ids']:
                assert np.abs(a['father_transmitted'] + a['father_untransmitted']
                              - r.father).max() < 1e-9
            gk = d['G'][d['ids'].index(kid)]
            assert np.abs(a['mother_transmitted'] + a['father_transmitted'] - gk).max() < 1e-9
            # truth
            comp, cm, val = d['comp'], d['cm'], d['val']
            ix = np.arange(cm.shape[0])
            ck = comp[int(kid[1:])]
            cmo = comp[int(d['mother'][1:])]
            mat = cm[:, ck, 0]
            mo_ids = cm[:, cmo, :]
            unt = np.where(mo_ids[:, 0] == mat, mo_ids[:, 1], mo_ids[:, 0])
            truth = dict(S=d['true_g'][d['mother']] + d['true_g'][d['father']],
                         M=d['true_g'][d['mother']], tm=val[ix, mat], um=val[ix, unt])
            est = dict(S=(r.par_sum, r.par_var), M=(r.mother, r.mother_var),
                       tm=(a['mother_transmitted'],
                           a['mother_transmitted'] * (1 - a['mother_transmitted'])),
                       um=(a['mother_untransmitted'],
                           a['mother_untransmitted'] * (1 - a['mother_untransmitted'])))
            for q in truth:
                e, v = est[q]
                num[q] = num.get(q, 0.0) + ((truth[q] - e) ** 2).sum()
                den[q] = den.get(q, 0.0) + v.sum()
        for q in num:
            if den[q] < 1.0:                     # known exactly (a phased proband's alleles)
                assert num[q] < 1e-6, (kw, level, q)
                continue
            assert 0.85 < num[q] / den[q] < 1.15, (kw, level, q, num[q] / den[q])


def test_error_rate_replaces_impossible_cells():
    """A Mendelian-inconsistent call: impossible with error rate 0 (status 2, NaN), a value
    with a positive rate; the error rate changes consistent cells only slightly."""
    d = family(dict(nkids=2), m=200, seed=2)
    G = d['G'].copy()
    j = d['ids'].index(d['kids'][0])
    k2 = d['ids'].index(d['kids'][1])
    # two IBD2 sibs with different genotypes are impossible; find IBD2 SNPs from the truth
    A = d['cm'][:, d['comp'][int(d['kids'][0][1:])], :]
    B = d['cm'][:, d['comp'][int(d['kids'][1][1:])], :]
    ibd2 = (A == B).all(1) | (A == B[:, ::-1]).all(1)
    assert ibd2.any()
    G[k2, ibd2] = (G[j, ibd2] + 1) % 3
    r0 = read_chrom(d['ct'], d['x'], d['ids'], G, d['f'], error=0.0,
                    couple=(d['mother'], d['father']))
    r1 = read_chrom(d['ct'], d['x'], d['ids'], G, d['f'], error=1e-3,
                    couple=(d['mother'], d['father']))
    assert (r0.status[ibd2] == 2).all() and np.isnan(r0.par_sum[ibd2]).all()
    assert (r1.status == 0).all() and np.isfinite(r1.par_sum).all()
    assert r0.diagnostics['impossible_cells'] == int(ibd2.sum())
    rc0 = _read(d, error=0.0)
    rc1 = _read(d, error=1e-3)
    assert np.abs(rc0.par_sum - rc1.par_sum).max() < 0.02


def test_interpolation_and_gaps():
    """Site weights are linear between the sites of an interval; a SNP in no interval has no
    configuration (status 1)."""
    d = family(dict(nkids=2, mat='aunt'), m=50, seed=4)
    ct = d['ct']
    W, _, itv = chrom_weights(ct, ct.pos)
    for k in range(ct.pos.size):
        ix, w = ct.configs[k]
        row = np.asarray(W[k].todense()).ravel()
        if itv[k] == ct.interval[k]:
            assert np.allclose(row[ix], w) and np.isclose(row.sum(), w.sum())
    mid = 0.5 * (ct.pos[:-1] + ct.pos[1:])
    same = ct.interval[:-1] == ct.interval[1:]
    W2, _, _ = chrom_weights(ct, mid[same])
    for q, k in enumerate(np.flatnonzero(same)):
        ref = np.zeros(len(ct.keys))
        for kk in (k, k + 1):
            ix, w = ct.configs[kk]
            ref[ix] += 0.5 * w
        assert np.allclose(np.asarray(W2[q].todense()).ravel(), ref)
    r = read_chrom(ct, np.array([-5.0, 50.0, 1e4]), d['ids'], d['G'][:, :3], d['f'][:3],
                   couple=(d['mother'], d['father']))
    assert list(r.status) == [1, 0, 1] and np.isnan(r.par_sum[[0, 2]]).all()

if __name__ == '__main__':
    for nm, fn in sorted(globals().items()):
        if nm.startswith('test_') and callable(fn):
            fn()
            print('ok', nm)
