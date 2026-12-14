#!/usr/bin/env python3
r"""Stage B then stage C of `transmission` on popstatgensim populations (TM-3; design 4.1, 3.3,
6.2): the imputed parents against the truth, next to `snipar_lin` with the exact Mendelian
prior (prior='peel', D-0112 renames it 'mendelian') on the same couples, SNPs and calls.

Per population (`vs_popstatgensim.simulate`, the true pedigree, true IBD segments among the
genotyped people, as `tm2_fallback.py`), a random sample of couples with a latent member and a
genotyped child, and a data level (design 3.3; 'phased' uses the true haplotype indices with
origin prior 1/2, the same problem as random indices since the prior is symmetric; 'origin'
fixes them).  Each couple is traced with `trace_couple` (degree 3, fallback to 2 per
chromosome, the mask of 3.4.1, optionally links) and read out at every site with
`read_chrom` (error rate `--error`).  Sites without a map (a dropped span or a failed
chromosome) take snipar_lin's value and are counted.  The comparator is `_peel.peel_plan`
(degree 3) with `_snipar_lik.block_posterior` on the couple's genotyped children with their
true IBD states (unphased branches at every level).

Per couple class (both parents latent, one genotyped) and method: theta = 1 - mean err / (1/2)
with err = ((S_hat - S) / 2)^2 / (2 f (1 - f)) (the design's share of the mean parent's
variance explained), the calibration sum err / sum (Var(S_hat) / 4 / (2 f (1 - f))), and the
same per parent (margins); per couple-chromosome the readout's time and configurations.
At sites without a map the margins are snipar_lin's, which has no margin variance, so there the
per-parent calibration counts the error with variance 0: the '_mapped' figures (calib_mapped,
calib_mother_mapped, calib_father_mapped, over the n_mapped sites the chain's readout covers)
are the ones to read for the chain's own calibration.
The same restricted to the chromosomes where the exact chain reached a limit at cap 3 (group
'<class>/over_limit': read from the lumped chain of TM-2b, or with --no-lumped from the cap-2
fallback as before TM-2b; --lump-max-steps sets the lumped chain's budget).
Simulated data only; aggregates only.

    python3 fam_impute/bench/tm3_readout.py --pop rm --preset unphased --couples 60 --out rm_u.json
    python3 fam_impute/bench/tm3_readout.py --report rm_u.json,rm_p.json,rm_o.json
"""
import argparse
import importlib.util
import itertools
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, *rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tm2 = _load('tm2_fallback', ('fam_impute', 'bench', 'tm2_fallback.py'))

from falconer.fam_impute import transmission as T  # noqa: E402
from falconer.fam_impute.transmission import (trace_couple, LabelModel, ChainOptions,  # noqa: E402
                                              read_chrom)
from falconer.fam_impute import _peel as PL  # noqa: E402
from falconer.fam_impute._snipar_lik import block_posterior, ParentPrior  # noqa: E402
from falconer.fam_impute._snipar_pcov import SniparFamilies, NAN_INT  # noqa: E402
from falconer.ped_impute.segments import SegmentIndex  # noqa: E402


def _ibd_counts(origin_a, origin_b):
    """(m,) IBD count of two people from their founder haplotype ids (2, m) each."""
    A, B = origin_a, origin_b
    return np.maximum((A[0] == B[0]).astype(int) + (A[1] == B[1]),
                      (A[0] == B[1]).astype(int) + (A[1] == B[0]))


def run(pop_key, size, seed, preset, n_couples, error, links, budget, lumped=True,
        lump_max_steps=None):
    pop, gm, fam, ids, gen, tab, maps, names, nodes = tm2.setup(pop_key, size, seed)
    segs = SegmentIndex(tab)
    store = pop.genome
    site_ch = np.asarray(gm.chrom)
    site_cm = np.asarray(gm.pos_cm)
    founders = np.flatnonzero(np.asarray(pop.individuals.generation) == 0)
    f_all = np.clip(store.allele_freq(founders), 1e-3, 1 - 1e-3)
    lab_ids = ids[gen]
    # exact segments, no switch errors: the label switch rate is 0
    labels = LabelModel.preset('unphased' if preset == 'unphased' else 'origin', lab_ids,
                               origin=None if preset == 'origin' else 0.5, switch_per_cm=0.0)
    if preset == 'phased':
        labels = LabelModel.preset('phased', lab_ids, switch_per_cm=0.0)
    cps = fam.couples()
    ok = [c for c in range(cps.n) if gen[cps.children_of(c)].any()
          and not (gen[cps.mother[c]] and gen[cps.father[c]])]
    rng = np.random.default_rng(seed)
    pick = rng.choice(ok, min(n_couples, len(ok)), replace=False).tolist()
    opts = ChainOptions() if lump_max_steps is None else ChainOptions(lump_max_steps=lump_max_steps)
    gnodes = np.flatnonzero(gen)
    node_of_row = np.full(int(fam.row.max()) + 1, -1, np.int64)
    node_of_row[fam.row[gnodes]] = gnodes
    Gch = []
    for ch_i in range(len(names)):
        sel = np.flatnonzero(site_ch == ch_i)
        g = np.full((fam.n_nodes, sel.size), np.nan)
        g[gnodes] = store.genotypes(nodes[gnodes], sel)
        Gch.append(g)
    acc = {}
    rows = []
    t_start = time.time()
    for c in pick:
        if time.time() - t_start > budget:
            break
        M, F = int(cps.mother[c]), int(cps.father[c])
        kids = [int(k) for k in cps.children_of(c) if gen[k]]
        cls = 'both' if not (gen[M] or gen[F]) else 'one'
        t0 = time.time()
        kw = dict(links=dict(threshold=2.0 ** -9)) if links else {}
        ct = trace_couple(fam, c, segs, maps, labels, ids=ids, opts=opts, lumped=lumped, **kw)
        t_b = time.time() - t0
        if ct is None:
            continue
        # snipar_lin with the exact Mendelian prior, all chromosomes at once
        pp = PL.peel_plan(fam, [c], degree=3, max_relatives=None)
        for ch_i, ch in enumerate(names):
            sel = np.flatnonzero(site_ch == ch_i)
            f = f_all[sel]
            x = site_cm[sel]
            r = ct.chroms[ch]
            # the exact chain reached a limit at cap 3 (TM-2b: lumped chain or fallback)
            over = r.degree != 3 or getattr(r, 'chain', 'exact') == 'lumped'
            w = T.couple_window(fam, c, r.degree if r.degree > 0 else 3)
            wn = np.asarray(w['nodes'])
            obs = [int(v) for v in wn[np.asarray(w['genotyped'], bool)].tolist()]
            glob = nodes[obs]
            G = Gch[ch_i][obs]
            H = np.transpose(store.haplotypes(glob, sel), (0, 2, 1)).astype(np.float64)
            oid = [str(ids[v]) for v in obs]
            t1 = time.time()
            if r.status == 'ok':
                rd = read_chrom(r, x, oid, G, f, haps=None if preset == 'unphased' else H,
                                error=error, couple=(str(ids[M]), str(ids[F])))
                S, V = rd.par_sum, rd.par_var
                Mh, Mv, Fh, Fv = rd.mother, rd.mother_var, rd.father, rd.father_var
                ncfg = float(np.mean(rd.n_configs))
                nmap = int((rd.status == 1).sum())
            else:
                S = V = Mh = Mv = Fh = Fv = np.full(sel.size, np.nan)
                ncfg, nmap = 0.0, sel.size
            t_c = time.time() - t1
            # comparator on this chromosome: genotype rows of the plan
            gall = Gch[ch_i]
            J, _ = pp.priors(gall[node_of_row[pp.rows]], 2 * f, targets=[0])
            par = [v for v in (M, F) if gen[v]]
            rws = [str(k) for k in kids] + [str(v) for v in par]
            loc = {s: i for i, s in enumerate(rws)}
            Gs = np.stack([gall[int(s)] for s in rws])
            Gs = np.where(np.isfinite(Gs), Gs, NAN_INT).astype(np.int8)
            fams = SniparFamilies([[loc[str(k)] for k in kids]],
                                  [loc[str(par[0])] if par else -1], rws)
            org = {k: store.origin(nodes[[k]], sel)[0] for k in kids}
            ibd = {}
            for a, b in itertools.combinations(kids, 2):
                cnt = _ibd_counts(org[a], org[b])
                ibd[(str(a), str(b))] = [[q, q, int(cnt[q])] for q in range(cnt.size)]
            lp = block_posterior(fams, Gs, None, ibd, np.arange(sel.size),
                                 prior=ParentPrior(joint=J[:1]),
                                 obs_is_mother=np.array([bool(par) and par[0] == M]))
            # truth
            gt = store.genotypes(nodes[[M, F]], sel).astype(np.float64)
            St = gt.sum(0)
            sig = 2 * f * (1 - f)
            fill = ~np.isfinite(S)
            S2, V2 = np.where(fill, lp.S[0], S), np.where(fill, lp.V[0], V)
            for meth, (s_hat, v_hat, mh, mv, fh, fv) in (
                    ('transmission', (S2, V2, np.where(fill, lp.mother[0], Mh), Mv,
                                      np.where(fill, lp.father[0], Fh), Fv)),
                    ('snipar_lin_mendelian', (lp.S[0], lp.V[0], lp.mother[0], None,
                                              lp.father[0], None))):
                good = np.isfinite(s_hat) & np.isfinite(lp.S[0])
                for grp in ((cls, 'over_limit'), (cls,)) if over else ((cls,),):
                    _accumulate(acc, grp, meth, s_hat, v_hat, mh, mv, fh, fv, St, gt, sig,
                                good, gen[M], gen[F], mapped=~fill)
            rows.append(dict(couple=int(c), chrom=ch, cls=cls, degree=int(r.degree),
                             status=r.status, no_map=nmap, configs=ncfg, sec_b=t_b / len(names),
                             sec_c=t_c, m=int(sel.size), chain=getattr(r, 'chain', 'exact'),
                             over_limit=bool(over)))
    out = {}
    for (grp, meth), a in acc.items():
        n = max(a['n'], 1)
        out['%s|%s' % ('/'.join(grp), meth)] = dict(
            n=a['n'], theta=1 - (a['err'] / n) / 0.5,
            calib=a['err'] / a['var'] if a['var'] > 0 else None,
            mse_mother=a['errM'] / n, calib_mother=a['errM'] / a['varM'] if a['varM'] > 0 else None,
            mse_father=a['errF'] / n, calib_father=a['errF'] / a['varF'] if a['varF'] > 0 else None,
            n_mapped=a['n_m'], calib_mapped=a['err_m'] / a['var_m'] if a['var_m'] > 0 else None,
            calib_mother_mapped=a['errM_m'] / a['varM_m'] if a['varM_m'] > 0 else None,
            calib_father_mapped=a['errF_m'] / a['varF_m'] if a['varF_m'] > 0 else None)
    return dict(pop=pop_key, size=size, seed=seed, preset=preset, error=error, links=links,
                lumped=lumped, lump_max_steps=lump_max_steps,
                couples=len({r['couple'] for r in rows}), summary=out, rows=rows)


def _accumulate(acc, grp, meth, s_hat, v_hat, mh, mv, fh, fv, St, gt, sig, good, gen_m, gen_f,
                mapped=None):
    """Sums over the good sites, and ('_m' keys) over the good sites the chain's readout
    covers (`mapped`, passed for both methods so they are scored on the same sites)."""
    a = acc.setdefault((grp, meth), dict(n=0, err=0.0, var=0.0, errM=0.0, varM=0.0, errF=0.0,
                                         varF=0.0, n_m=0, err_m=0.0, var_m=0.0, errM_m=0.0,
                                         varM_m=0.0, errF_m=0.0, varF_m=0.0))
    gm = good & mapped if mapped is not None else np.zeros_like(good)
    e = ((s_hat - St) / 2) ** 2 / sig
    vs = np.where(np.isfinite(v_hat), v_hat, 0) / 4 / sig
    a['n'] += int(good.sum())
    a['err'] += float(e[good].sum())
    a['var'] += float(vs[good].sum())
    a['n_m'] += int(gm.sum())
    a['err_m'] += float(e[gm].sum())
    a['var_m'] += float(vs[gm].sum())
    for side, h, v, tr, g in (('M', mh, mv, gt[0], gen_m), ('F', fh, fv, gt[1], gen_f)):
        if g:
            continue
        em = (h - tr) ** 2 / sig
        a['err' + side] += float(em[good].sum())
        a['err' + side + '_m'] += float(em[gm].sum())
        if v is not None:
            vv = np.where(np.isfinite(v), v, 0) / sig
            a['var' + side] += float(vv[good].sum())
            a['var' + side + '_m'] += float(vv[gm].sum())


def report(files):
    for fn in files:
        d = json.load(open(fn))
        rows = d['rows']
        print('%s %s preset=%s links=%s lumped=%s couples=%d  readout s/chrom mean %.2f max %.2f, '
              'configs/SNP %.2f, no-map share %.4f, cap-2 share %.2f' % (
                  d['pop'], d['size'], d['preset'], d['links'], d.get('lumped', 'na'),
                  d['couples'],
                  np.mean([r['sec_c'] for r in rows]), np.max([r['sec_c'] for r in rows]),
                  np.mean([r['configs'] for r in rows]),
                  sum(r['no_map'] for r in rows) / max(1, sum(r['m'] for r in rows)),
                  np.mean([r['degree'] == 2 for r in rows])))
        for k in sorted(d['summary']):
            s = d['summary'][k]
            f3 = lambda v: 'na' if v is None else '%.3f' % v
            print('   %-36s n=%7d theta=%.4f calib=%s  mother mse=%.4f calib=%s  mapped n=%d '
                  'calib=%s mother=%s father=%s' % (
                      k, s['n'], s['theta'], f3(s['calib']), s['mse_mother'],
                      f3(s['calib_mother']), s.get('n_mapped', 0), f3(s.get('calib_mapped')),
                      f3(s.get('calib_mother_mapped')), f3(s.get('calib_father_mapped'))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pop', default='rm')
    ap.add_argument('--size', default='small')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--preset', default='unphased', choices=('unphased', 'phased', 'origin'))
    ap.add_argument('--couples', type=int, default=60)
    ap.add_argument('--error', type=float, default=1e-3)
    ap.add_argument('--links', action='store_true')
    ap.add_argument('--budget', type=float, default=3 * 3600)
    ap.add_argument('--no-lumped', action='store_true',
                    help='TM-2 as before TM-2b: no lumped chain before the cap-2 fallback')
    ap.add_argument('--lump-max-steps', type=int, default=None)
    ap.add_argument('--out')
    ap.add_argument('--report')
    a = ap.parse_args()
    if a.report:
        report(a.report.split(','))
        return
    res = run(a.pop, a.size, a.seed, a.preset, a.couples, a.error, a.links, a.budget,
              lumped=not a.no_lumped, lump_max_steps=a.lump_max_steps)
    res['profiles'] = tm2.bench.LAST_PROFILES
    js = json.dumps(res, default=str)
    if a.out:
        open(a.out, 'w').write(js)
    report_tmp = a.out or '/dev/stdout'
    if a.out:
        report([a.out])
    else:
        print(js[:2000], file=open(report_tmp, 'w'))


if __name__ == '__main__':
    main()
