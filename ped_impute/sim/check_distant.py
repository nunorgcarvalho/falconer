"""Before and after the distant class 'DS' (decision D-0063) on the runs of `check_pedigrees.py`.

For each design and input, the earlier run (`--before`, layer 1 and 3 without 'DS': every
listed pair beyond d_max is 'UN') and the refitted run (`--after`, `check_pedigrees.py refit`
and `search` with the current code) are compared on the same listed pairs:

* pairs whose true class gets probability below 1e-6 (ruled out), by true class;
* the mean log probability of the true class (clipped at 1e-6, as checkpoint 2), overall, on
  pairs of true degree 1 to 4, and per true group; and on the pairs beyond d_max the pooled
  probability of "beyond d_max" (before 'UN'; after 'DS' + 'UN'), which is the like-for-like
  comparison;
* top-1 accuracy and the expected calibration error of the top-1 probability on degrees 1 to 4;
* calibration of 'DS': its reliability (predicted probability against the observed frequency
  of a true distant pair, in bins), the expected against the observed number, and the learned
  degree weights of the class against the true degrees of the listed distant pairs.

Layer 1 is compared on every listed pair; layer 3 (temperature 1, where both runs searched) on
the listed pairs inside searched blocks.  Writes `distant.json`, `distant.md` and reliability
figures under --out.  Simulated data only.

    python ped_impute/sim/check_distant.py --runs NAME=BEFORE:AFTER ... --out DIR
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from falconer.ped_impute import types as T             # noqa: E402
from falconer.ped_impute import validate as V          # noqa: E402

DESIGNS = ('sparse_window', 'sparse_all_ages', 'dense')
INPUTS = ('segments', 'king_seg', 'king_kin', 'segments_noages')
FLOOR = 1e-6
ZERO = 1e-6
BINS = np.array([0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99,
                 1.0 + 1e-12])


def _load(d, design, inp):
    p = os.path.join(d, 'cache_%s_%s.pkl' % (design, inp))
    if not os.path.exists(p):
        return None
    with open(p, 'rb') as f:
        return pickle.load(f)


def _rows(d, design, inp):
    p = os.path.join(d, 'rows_%s_%s.npz' % (design, inp))
    return dict(np.load(p, allow_pickle=False)) if os.path.exists(p) else None


def _group(c):
    g = {c2: g for g, cs in V.TYPE_GROUPS.items() for c2 in cs}
    return g.get(c, 'UN' if c not in ('DS',) else 'DS')


def _beyond(codes):
    """Columns of the classes beyond d_max ('DS', 'UN')."""
    return [k for k, c in enumerate(codes) if c in (T.DISTANT, T.UNRELATED)]


def score(P, codes, tc):
    """Per-pair probability of the true class (NaN where the class is not scored), the true
    degree label, and the pooled probability of beyond d_max."""
    col = {c: k for k, c in enumerate(codes)}
    ok = np.array([c in col for c in tc])
    pt = np.full(tc.size, np.nan)
    idx = np.flatnonzero(ok)
    pt[idx] = P[idx, [col[c] for c in tc[ok]]]
    pb = P[:, _beyond(codes)].sum(axis=1)
    return pt, ok, pb


def ece_top(P, codes, tc):
    col = {c: k for k, c in enumerate(codes)}
    ok = np.array([c in col for c in tc])
    Y = np.array([col[c] for c in tc[ok]])
    return V.metrics(P[ok], Y, codes)


def reliability(p, y):
    b = np.digitize(p, BINS) - 1
    out, ece = [], 0.0
    for q in range(BINS.size - 1):
        m = b == q
        if m.any():
            out.append({'bin': [float(BINS[q]), float(min(BINS[q + 1], 1.0))], 'n': int(m.sum()),
                        'mean_p': float(p[m].mean()), 'freq': float(y[m].mean())})
            ece += m.sum() * abs(p[m].mean() - y[m].mean())
    return out, float(ece / max(p.size, 1))


def compare(P0, codes0, tc0, P1, codes1, tc1, deg_true):
    """Before (0) and after (1) on the same pairs."""
    pt0, ok0, pb0 = score(P0, codes0, tc0)
    pt1, ok1, pb1 = score(P1, codes1, tc1)
    lg = lambda p: np.log(np.clip(p, FLOOR, 1.0))     # noqa: E731
    out = {'n': int(tc1.size)}
    close = (deg_true >= 1) & (deg_true <= 4) & ok0 & ok1
    far = np.isin(tc1, [T.DISTANT, T.UNRELATED])
    for name, pt, ok, pb, P, codes, tc in (('before', pt0, ok0, pb0, P0, codes0, tc0),
                                           ('after', pt1, ok1, pb1, P1, codes1, tc1)):
        top = P.argmax(axis=1)
        col = {c: k for k, c in enumerate(codes)}
        right = np.array([ok[q] and top[q] == col[tc[q]] for q in range(tc.size)])
        conf = P.max(axis=1)
        o = {'n_scored': int(ok.sum()), 'n_zero': int((pt[ok] < ZERO).sum()),
             'log_score': float(lg(pt[ok]).mean()),
             'min_p_true': float(np.nanmin(pt)) if ok.any() else None,
             'close_n': int(close.sum()),
             'close_log_score': float(lg(pt[close]).mean()) if close.any() else None,
             'close_top1': float(right[close].mean()) if close.any() else None,
             'close_ece_top1': _ece(conf[close], right[close]) if close.any() else None,
             'beyond_n': int(far.sum()),
             'beyond_log_pooled': float(lg(pb[far]).mean()) if far.any() else None,
             'beyond_log_class': float(lg(pt[far & ok]).mean()) if (far & ok).any() else None,
             'zero_by_class': {}, 'log_by_group': {}}
        for c in np.unique(tc[ok]):
            m = ok & (tc == c)
            z = int((pt[m] < ZERO).sum())
            if z:
                o['zero_by_class'][str(c)] = z
        grp = np.array([_group(c) for c in tc1])
        for g in list(V.TYPE_GROUPS):
            m = ok & (grp == g)
            if m.sum() >= 10:
                o['log_by_group'][g] = [int(m.sum()), float(lg(pt[m]).mean())]
        out[name] = o
    if T.DISTANT in codes1:
        q = codes1.index(T.DISTANT)
        y = (tc1 == T.DISTANT).astype(float)
        rel, ece = reliability(P1[:, q], y)
        out['ds_calibration'] = {'expected': float(P1[:, q].sum()), 'observed': int(y.sum()),
                                 'ece': ece, 'reliability': rel}
        pb = P1[:, _beyond(codes1)].sum(axis=1)
        yb = far.astype(float)
        rel, ece = reliability(pb, yb)
        out['beyond_calibration'] = {'expected': float(pb.sum()), 'observed': int(yb.sum()),
                                     'ece': ece, 'reliability': rel}
    return out


def _ece(conf, right):
    bt = np.digitize(conf, np.linspace(0, 1, 11)[1:-1])
    return float(sum((bt == q).sum() * abs(conf[bt == q].mean() - right[bt == q].mean())
                     for q in range(10) if (bt == q).any()) / max(conf.size, 1))


def degree_weights(c1):
    """The learned degree weights of 'DS' against the true degrees of listed distant pairs
    (and, for king_kin, the mean per-pair degree posterior within the class)."""
    res, tc = c1['res'], np.asarray(c1['truth_class'])
    raw = c1.get('truth_raw')
    if raw is None or T.DISTANT not in res.codes:
        return None
    deg = np.asarray(raw['degree']).astype(float)
    ds = tc == T.DISTANT
    sp = res.params
    if sp.distant is not None:
        degrees, w = list(sp.distant.degrees), list(sp.distant.weights)
        nu = res.library._nuis(sp.nuisance)
        q = res.codes.index(T.DISTANT)
        post = sp.distant.degree_posterior(res.data.stats, nu, res.library)
        wpost = (post * res.post[:, [q]]).sum(axis=0) / max(res.post[:, q].sum(), 1e-300)
        prior = list(sp.distant.prior)
    elif sp.background is not None and sp.background.split and sp.background.distant:
        # the theory components' share within the class, renormalized; the free component's
        # share apart
        degrees = [d for d, _ in sp.background.distant]
        ww = np.asarray(sp.background.weights, float)
        w, prior, wpost = list(ww[:-1] / ww[:-1].sum()), list(sp.background.prior), None
        free = float(ww[-1])
    else:
        return None
    true = [float(((deg == d) & ds).sum()) for d in degrees]
    tot = max(sum(true), 1.0)
    out = {'degrees': degrees, 'learned': [float(x) for x in w],
           'prior': [float(x) for x in prior], 'true_share': [t / tot for t in true],
           'n_true': int(sum(true))}
    if wpost is not None:
        out['posterior_share'] = [float(x) for x in wpost]
    if sp.distant is None:
        out['free_share'] = free
    return out


def run_cell(before, after, design, inp):
    c0, c1 = _load(before, design, inp), _load(after, design, inp)
    if c1 is None:
        return None
    r1 = c1['res']
    deg = np.asarray(c1['truth_raw']['degree']).astype(float)
    tc1 = np.asarray(c1['truth_class']).astype(object)
    out = {'d_max': int(max(T.degree_array(r1.codes))), 'd_distant': r1.d_distant,
           'rates': {k: float(v) for k, v in r1.params.rates.items()
                     if k in ('d4', 'd5', 'd6', 'DS', 'UN')}}
    if c0 is not None:
        r0 = c0['res']
        assert (np.asarray(r0.data.id1) == np.asarray(r1.data.id1)).all()
        tc0 = np.asarray(c0['truth_class']).astype(object)
        out['layer1'] = compare(r0.post, list(r0.codes), tc0, r1.post, list(r1.codes), tc1,
                                deg)
    out['distant_weights'] = degree_weights(c1)
    z0, z1 = _rows(before, design, inp), _rows(after, design, inp)
    if z0 is not None and z1 is not None:
        # pairs searched in both runs (the blocks follow layer 1, so they can differ a little)
        rows, i0, i1 = np.intersect1d(z0['rows'], z1['rows'], return_indices=True)
        ok = ~np.isnan(z0['post3'][0, i0, 0]) & ~np.isnan(z1['post3'][0, i1, 0])
        rr, i0, i1 = rows[ok], i0[ok], i1[ok]
        out['layer3_pairs'] = {'before': int(z0['rows'].size), 'after': int(z1['rows'].size),
                               'compared': int(rr.size)}
        out['layer3'] = compare(z0['post3'][0][i0], [str(c) for c in z0['codes']],
                                np.asarray(c0['truth_class']).astype(object)[rr],
                                z1['post3'][0][i1], [str(c) for c in z1['codes']], tc1[rr],
                                deg[rr])
        out['layer1_in_blocks'] = compare(z0['post1'][i0], [str(c) for c in z0['codes']],
                                          np.asarray(c0['truth_class']).astype(object)[rr],
                                          z1['post1'][i1], [str(c) for c in z1['codes']],
                                          tc1[rr], deg[rr])
    return out


def figure(rep, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cells = [(k, v) for k, v in rep.items() if v and v.get('layer1', {}).get('ds_calibration')]
    if not cells:
        return
    n = len(cells)
    ncol = min(n, 4)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.2 * nrow), squeeze=False)
    for ax, (k, v) in zip(axs.ravel(), cells):
        for lay, mk in (('layer1', 'o'), ('layer3', 's')):
            c = v.get(lay, {}).get('ds_calibration')
            if not c:
                continue
            r = [b for b in c['reliability'] if b['n'] >= 5]
            ax.plot([b['mean_p'] for b in r], [b['freq'] for b in r], marker=mk, ls='-',
                    label='%s (ECE %.3f)' % (lay, c['ece']))
        ax.plot([0, 1], [0, 1], color='#888888', lw=0.8)
        ax.set_title(k, fontsize=8)
        ax.set_xlabel('P(distant)')
        ax.set_ylabel('fraction truly distant')
        ax.legend(fontsize=6, frameon=False)
    for ax in axs.ravel()[n:]:
        ax.axis('off')
    fig.suptitle('Reliability of the distant class (bins with at least 5 pairs)')
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def md(rep):
    L = ['# Distant class: before and after', '',
         'Mean log probability of the true class, clipped at 1e-6. "Ruled out": pairs whose '
         'true class has probability below 1e-6. "Degrees 1-4": pairs of true degree 1 to 4 '
         '(same truth before and after). "Beyond d_max, pooled": log P(DS or UN) after, '
         'log P(UN) before, on pairs of true degree above d_max.', '']
    for lay in ('layer1', 'layer3'):
        L += ['## %s' % ('Layer 1 (every listed pair)' if lay == 'layer1'
                         else 'Layer 3 (T = 1, listed pairs inside searched blocks)'), '',
              '| cell | pairs | ruled out before | after | log score before | after | '
              'degrees 1-4 log before | after | top-1 before | after | ECE before | after | '
              'beyond d_max pooled before | after | DS expected / observed | DS ECE |',
              '|' + '---|' * 16]
        for k, v in rep.items():
            c = (v or {}).get(lay)
            if not c:
                continue
            b, a = c['before'], c['after']
            ds = c.get('ds_calibration') or {}
            f = lambda x: '' if x is None else '%.3f' % x         # noqa: E731
            L.append('| %s | %d | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | '
                     '%s | %s |' % (
                         k, c['n'], b['n_zero'], a['n_zero'], f(b['log_score']),
                         f(a['log_score']), f(b['close_log_score']), f(a['close_log_score']),
                         f(b['close_top1']), f(a['close_top1']), f(b['close_ece_top1']),
                         f(a['close_ece_top1']), f(b['beyond_log_pooled']),
                         f(a['beyond_log_pooled']),
                         ('%.0f / %d' % (ds['expected'], ds['observed'])) if ds else '',
                         f(ds.get('ece'))))
        L.append('')
    L += ['## Ruled-out pairs by true class (layer 1)', '']
    for k, v in rep.items():
        c = (v or {}).get('layer1')
        if c:
            L.append('- %s: before %s; after %s' % (k, c['before']['zero_by_class'] or 'none',
                                                    c['after']['zero_by_class'] or 'none'))
    L += ['', '## Degree weights of the distant class', '',
          'Learned share of each degree among listed distant pairs, its prior '
          '(N_d times P(listed | d)), the mean per-pair posterior within the class (KING '
          'kinship), and the true share among listed pairs of true degree d_max + 1 to D.', '']
    for k, v in rep.items():
        w = (v or {}).get('distant_weights')
        if not w:
            continue
        L.append('- %s (%d true distant pairs): degrees %s' % (k, w['n_true'], w['degrees']))
        for name in ('learned', 'prior', 'posterior_share', 'true_share'):
            if name in w:
                L.append('  - %s: %s' % (name, ', '.join('%.3f' % x for x in w[name])))
        if 'free_share' in w:
            L.append('  - share of the free component in the class (segments; the rest is the '
                     'theory components above): %.3f' % w['free_share'])
    L += ['', '## Log score by true group (layer 1, before -> after)', '']
    for k, v in rep.items():
        c = (v or {}).get('layer1')
        if not c:
            continue
        g0, g1 = c['before']['log_by_group'], c['after']['log_by_group']
        parts = ['%s %s -> %s' % (g, '%.3f' % g0[g][1] if g in g0 else '-', '%.3f' % g1[g][1])
                 for g in g1]
        L.append('- %s: %s' % (k, '; '.join(parts)))
    return '\n'.join(L) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', nargs='+', required=True, help='NAME=BEFORE_DIR:AFTER_DIR')
    ap.add_argument('--out', required=True)
    ap.add_argument('--designs', nargs='+', default=list(DESIGNS))
    ap.add_argument('--inputs', nargs='+', default=list(INPUTS))
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    rep = {}
    for spec in args.runs:
        name, dirs = spec.split('=', 1)
        before, after = dirs.split(':', 1)
        for d in args.designs:
            for i in args.inputs:
                r = run_cell(before, after, d, i)
                if r is not None:
                    rep['%s/%s/%s' % (name, d, i)] = r
                    print(name, d, i, flush=True)
    with open(os.path.join(args.out, 'distant.json'), 'w') as f:
        json.dump(rep, f, indent=1, default=float)
    with open(os.path.join(args.out, 'distant.md'), 'w') as f:
        f.write(md(rep))
    figure(rep, os.path.join(args.out, 'distant_reliability.png'))


if __name__ == '__main__':
    main()
