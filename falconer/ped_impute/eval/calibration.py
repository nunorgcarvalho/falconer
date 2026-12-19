"""Offline library fitting, probability integral transform (PIT) checks, and caller
calibration helpers for `falconer.ped_impute`.

Public names: fit_profile, library_pit, pit, CallerFit, fit_caller, CALLER_FIT_DEFAULT.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy import special, stats

from .. import library as L
from .. import types as T

__all__ = ['fit_profile', 'library_pit', 'pit', 'CallerFit', 'fit_caller', 'CALLER_FIT_DEFAULT']


# ---- library fitting and PIT checks ---------------------------------------------------------

def _weighted_cov(x, mean, w):
    d = x - mean
    return (d * w[:, None]).T @ d / w.sum()


def fit_profile(name, data, codes, *, members, provenance, profile, nuisance, sd_floor,
                min_cm=0.0, realized=None, listed=None, unrelated=None):
    """Fit a library from simulated pairs (the generator's step; no popstatgensim needed).

    Parameters
    ----------
    name : 'segments', 'king_seg' or 'king_kin'
    data : dict {stat: (n,) array} of training pairs (zeros where a pair has no segments)
    codes : (n,) canonical code of each pair's true type (members of degree classes too)
    members : dict {library code: [member codes]}; explicit types map to themselves, a
        degree class to its equally weighted members
    provenance, profile, nuisance, sd_floor : stored as given (nuisance values that are
        fitted here are filled in)
    min_cm : segment threshold (segments)
    realized : dict {stat: (n,) array} of realized relatedness (king_kin: 'kinship' and
        'ibd0' from exact segments)
    listed : (n,) bool, whether the tool listed each pair (default all)
    unrelated : dict {stat: array} of unrelated pairs (king_kin: fits the bias and the
        IBS0 scale, and the 'UN' type)

    Returns the library as a dict (the JSON content), without checks.
    """
    codes = np.asarray(codes)
    stats_all = L.PROFILE_STATS[name]
    n = codes.size
    listed = np.ones(n, dtype=bool) if listed is None else np.asarray(listed, dtype=bool)
    X = {s: np.asarray(data[s], dtype=float) for s in stats_all}
    nuisance = dict(nuisance)
    if name == 'king_kin':
        un = {s: np.asarray(unrelated[s], dtype=float) for s in ('kinship', 'ibs0')}
        nuisance['kinship_bias'] = float(np.mean(un['kinship']))
        nuisance['ibs0_scale'] = float(np.mean(un['ibs0']))
    out_types = {}
    genome_cm = float(provenance['genome_cm'])
    for lib_code, mem in members.items():
        mem = list(mem)
        sel = np.isin(codes, mem)
        if not sel.any():
            continue
        # equal weight per member type
        w = np.zeros(n)
        for m in mem:
            k = (codes == m)
            if k.any():
                w[k] = 1.0 / k.sum()
        w = w[sel]
        lis = listed[sel]
        t = T.get_type(lib_code)
        k = L.theory_k(lib_code)
        e = {'code': lib_code, 'label': t.label, 'degree': t.degree, 'k': list(k),
             'members': mem if mem != [lib_code] else None,
             'n_fit': int(sel.sum()), 'n_listed': int(lis.sum()),
             'p_listed': float((np.sum(w * lis) + 0.5 / sel.sum()) / (w.sum() + 1.0 / sel.sum()))}
        ws = w[lis]
        xs = {s: X[s][sel][lis] for s in stats_all}
        zero = []
        if name in ('segments', 'king_seg') and k[2] == 0:
            zero.append('ibd2')
        if name == 'king_kin' and k[0] == 0:
            zero.append('ibs0')
        e['sim'] = {'mean': {s: float(np.average(xs[s], weights=ws)) for s in stats_all},
                    'sd': {s: float(math.sqrt(np.average((xs[s] - np.average(xs[s], weights=ws)) ** 2,
                                                         weights=ws))) for s in stats_all}}
        theory = {}
        for s in stats_all:
            theory[s] = L.theory_mean(lib_code, s, kinship_bias=nuisance.get('kinship_bias', 0.0),
                                      ibs0_scale=nuisance.get('ibs0_scale'))
        if 'n_seg_merged' in stats_all:
            if t.explicit:
                theory['n_seg_merged'] = L.ersa_count(lib_code, genome_cm, provenance['n_chrom'], min_cm)
            else:
                v = [L.ersa_count(m, genome_cm, provenance['n_chrom'], min_cm) for m in mem]
                theory['n_seg_merged'] = float(np.mean(v))
        e['theory'] = theory
        gstats = [s for s in stats_all if s not in zero]
        if name == 'segments' and not t.explicit:
            # degree class: an equal mixture over member types of a Poisson / negative
            # binomial count and a gamma excess length
            comps = []
            for m in mem:
                km = codes[sel] == m
                if not km.any():
                    continue
                nall = X['n_seg_merged'][sel][km]
                lam, var = float(nall.mean()), float(nall.var())
                lk = km[lis]
                nn, ll = xs['n_seg_merged'][lk], xs['ibd1'][lk] * genome_cm
                pos = nn >= 1
                ex = ll[pos] - nn[pos] * min_cm
                kt = float(ex.sum() / nn[pos].sum())                     # kappa * theta
                kt2 = float(np.mean((ex - kt * nn[pos]) ** 2 / nn[pos]))   # kappa * theta^2
                theta = kt2 / kt
                comps.append({'member': m, 'weight': None, 'mean': lam,
                              'family': 'poisson' if var <= lam else 'negbin',
                              'size': None if var <= lam else lam ** 2 / (var - lam),
                              'shape_mult': kt / theta, 'scale_cm': theta, 'n_fit': int(km.sum())})
            for c in comps:
                c['weight'] = 1.0 / len(comps)
            cm = {'stat': 'n_seg_merged', 'length': 'ibd1', 'min_cm': float(min_cm),
                  'components': comps}
            e['count_model'] = cm
            e['gauss'] = None
            e['zero'] = zero
            e['degenerate'] = []
            out_types[lib_code] = e
            continue
        mean = []
        source = []
        for s in gstats:
            if name == 'segments' and s in ('ibd1', 'ibd2'):
                mean.append(theory[s])
                source.append('theory')
            elif name == 'king_kin':
                mean.append(theory[s])
                source.append('theory')
            else:
                mean.append(e['sim']['mean'][s])
                source.append('fit')
        mean = np.array(mean)
        xm = np.column_stack([xs[s] for s in gstats])
        g = {'stats': gstats, 'mean': mean.tolist(), 'mean_source': source}
        if name == 'king_kin':
            rk = np.asarray(realized['kinship'], dtype=float)[sel][lis]
            r0 = np.asarray(realized['ibd0'], dtype=float)[sel][lis]
            rz = {'kinship': rk, 'ibs0': nuisance['ibs0_scale'] * r0}
            rm = np.column_stack([rz[s] for s in gstats])
            c_real = _weighted_cov(rm, np.average(rm, axis=0, weights=ws), ws)
            # the total spread around the theory mean, split into the realized part and the
            # estimation noise (everything else, kept positive semidefinite)
            c_tot = _weighted_cov(xm, mean, ws)
            c_noise = c_tot - c_real
            ev, evec = np.linalg.eigh(c_noise)
            c_noise = (evec * np.maximum(ev, 0.0)) @ evec.T
            g['cov_realized'] = c_real.tolist()
            g['cov_noise'] = c_noise.tolist()
        else:
            g['cov'] = _weighted_cov(xm, mean, ws).tolist()
        e['gauss'] = g
        e['zero'] = zero
        # spread below the real-data floor: the floor governs, no PIT is taken
        e['degenerate'] = [s for s in gstats if e['sim']['sd'][s] < sd_floor.get(s, 1e-6)]
        e['count_model'] = None
        out_types[lib_code] = e
    if name == 'king_kin' and unrelated is not None:
        xm = np.column_stack([un['kinship'], un['ibs0']])
        mean = np.array([nuisance['kinship_bias'], nuisance['ibs0_scale']])
        c_noise = np.cov(xm.T)
        out_types['UN'] = {
            'code': 'UN', 'label': 'UN', 'degree': None, 'k': [1.0, 0.0, 0.0], 'members': None,
            'n_fit': int(xm.shape[0]), 'n_listed': int(xm.shape[0]), 'p_listed': 1.0,
            'sim': {'mean': {'kinship': float(xm[:, 0].mean()), 'ibs0': float(xm[:, 1].mean())},
                    'sd': {'kinship': float(xm[:, 0].std()), 'ibs0': float(xm[:, 1].std())}},
            'theory': {'kinship': nuisance['kinship_bias'], 'ibs0': nuisance['ibs0_scale']},
            'gauss': {'stats': ['kinship', 'ibs0'], 'mean': mean.tolist(),
                      'mean_source': ['theory', 'theory'],
                      'cov_realized': [[0.0, 0.0], [0.0, 0.0]], 'cov_noise': c_noise.tolist()},
            'zero': [], 'degenerate': [], 'count_model': None}
    # twins and duplicates cannot be simulated by meiosis: theory means, spread from the floors
    tw = {'segments': {'ibd1': 0.0, 'ibd2': 1.0, 'n_seg_merged': float(provenance['n_chrom'])},
          'king_seg': {'ibd1': 0.0, 'ibd2': 1.0},
          'king_kin': {'kinship': 0.5}}[name]
    out_types['u0v0a1'] = {
        'code': 'u0v0a1', 'label': 'TW', 'degree': 0, 'k': [0.0, 0.0, 1.0], 'members': None,
        'n_fit': 0, 'n_listed': 0, 'p_listed': 1.0, 'sim': None, 'source': 'theory only',
        'theory': dict(tw, **({'ibs0': 0.0} if name == 'king_kin' else {})),
        'gauss': ({'stats': list(tw), 'mean': list(tw.values()),
                   'mean_source': ['theory'] * len(tw)} |
                  ({'cov_realized': [[0.0]], 'cov_noise': [[0.0]]} if name == 'king_kin'
                   else {'cov': np.zeros((len(tw), len(tw))).tolist()})),
        'zero': ['ibs0'] if name == 'king_kin' else [], 'degenerate': list(tw),
        'count_model': None}
    return {'format': L.FORMAT, 'name': name, 'profile': dict(profile), 'stats': list(stats_all),
            'nuisance': nuisance, 'sd_floor': dict(sd_floor), 'provenance': dict(provenance),
            'types': out_types}


def library_pit(lib, data, code, *, rng=None, nuisance=None, floor=False):
    """Probability integral transforms of pairs of one true type (all statistics present),
    by the Rosenblatt transform: each statistic's CDF given the ones before it in the
    normal block (randomized for counts), the count model's count (conditional on being
    listed) and length given the count (the mixture over components weighted by
    $P(m \\mid n)$).  Under the model each column is uniform.  Statistics the type
    predicts to be zero and statistics whose simulated spread is below the SD floor are
    skipped.  The SD floors (a real-data safeguard) are left out unless `floor`.
    Returns {stat: (n,) array}."""
    rng = np.random.default_rng(0) if rng is None else rng
    e, nu = lib._entry(code), lib._nuis(nuisance)
    out = {}
    cm = e.get('count_model')
    if cm:
        nn = np.rint(np.asarray(data[cm['stat']], dtype=float))
        ll = np.asarray(data[cm['length']], dtype=float)
        f0 = lib._count_cdf(cm, 0.0, nu)
        lo = (lib._count_cdf(cm, nn - 1, nu) - f0) / (1 - f0)
        hi = (lib._count_cdf(cm, nn, nu) - f0) / (1 - f0)
        out[cm['stat']] = lo + rng.random(nn.size) * (hi - lo)
        comps = lib._components(cm, nu)
        lw = np.array([math.log(c['weight']) + lib._comp_dist(c, nu).logpmf(nn)
                       for c in comps])
        post = np.exp(lw - special.logsumexp(lw, axis=0))
        ex = lib.genome_cm * ll - nn * cm['min_cm']
        cdf = np.array([stats.gamma.cdf(ex, c['shape_mult'] * np.maximum(nn, 1),
                                        scale=c['scale_cm']) for c in comps])
        out[cm['length']] = (post * cdf).sum(axis=0)
    st, mu, cov = lib._gauss(e, nu, floor=floor)
    skip = set(e.get('degenerate', ()))
    keep = [q for q, s in enumerate(st) if s not in skip]   # condition on spread stats only
    st, mu, cov = tuple(st[q] for q in keep), mu[keep], cov[np.ix_(keep, keep)]
    for q, s in enumerate(st):
        x = np.asarray(data[s], dtype=float)
        prev = list(range(q))
        if prev:
            s12 = cov[q, prev]
            s22 = cov[np.ix_(prev, prev)]
            w = np.linalg.solve(s22, s12)
            xp = np.column_stack([np.asarray(data[st[p]], dtype=float) for p in prev])
            m = mu[q] + (xp - mu[prev]) @ w
            sd = math.sqrt(max(cov[q, q] - s12 @ w, 1e-300))
        else:
            m, sd = np.full(x.size, mu[q]), math.sqrt(cov[q, q])
        if s in skip:
            continue
        if s in L.COUNT_STATS:
            lo = stats.norm.cdf(x - 0.5, m, sd)
            hi = stats.norm.cdf(x + 0.5, m, sd)
            out[s] = lo + rng.random(x.size) * (hi - lo)
        else:
            out[s] = stats.norm.cdf(x, m, sd)
    return out


def pit(lib, data, codes, *, rng=None, nuisance=None, balance=True):
    """PITs of held-out pairs: {library code: {stat: array}} for each type in the library
    that has listed pairs, using `library_pit` (pairs of degree-class members are scored under
    their class).  `codes` are the pairs' canonical codes; pairs whose type the library lacks
    are ignored.  `data` must hold only listed pairs; `nuisance` overrides nuisance values
    (sample-level ones such as KING's bias and IBS0 scale, estimated in the held-out sample).
    A degree class is an equal mixture of its members, so with `balance` its held-out pairs
    are subsampled to equal numbers per member before the transform."""
    rng = np.random.default_rng(1) if rng is None else rng
    codes = np.asarray(codes)
    out = {}
    for c in lib.codes:
        e = lib.entry(c)
        mem = e.get('members') or [c]
        sel = np.isin(codes, mem)
        if not sel.any():
            continue
        if balance and len(mem) > 1:
            groups = [np.flatnonzero(codes == m) for m in mem]
            groups = [g for g in groups if g.size]
            k = min(g.size for g in groups)
            sel = np.zeros(codes.size, dtype=bool)
            for g in groups:
                sel[rng.choice(g, size=k, replace=False)] = True
        out[c] = library_pit(lib, {s: np.asarray(v)[sel] for s, v in data.items()}, c, rng=rng,
                             nuisance=nuisance)
    return out


# ---- the caller model, fitted on certain pairs ----------------------------------------------

# fitted parameter -> (transform, start, bounds on the natural scale)
_CALLER_SPEC = {'caller_gap_rate': ('log', 0.5, (1e-4, 20.0)),
                'caller_gap_cm': ('log', 3.0, (0.01, 50.0)),
                'caller_trunc_cm': ('log', 1.0, (1e-3, 30.0)),
                'caller_ibd2_loss': ('logit', 0.05, (1e-5, 0.9)),
                'caller_count_od': ('log', 0.5, (1e-4, 50.0)),
                'caller_shape': ('log', 1.0, (0.05, 200.0)),
                'ibd2_zero_sd': ('log', 0.002, (5e-4, 0.05))}
#: What `fit_caller` fits by default: the six caller parameters and IBD2's scale at zero.
CALLER_FIT_DEFAULT = ('caller_gap_rate', 'caller_gap_cm', 'caller_trunc_cm', 'caller_ibd2_loss',
                      'caller_count_od', 'caller_shape', 'ibd2_zero_sd')


@dataclass
class CallerFit:
    """The caller model fitted on certain pairs (`fit_caller`).

    values      {name: estimate} of every fitted parameter
    se          {name: standard error} from the inverse observed information (NaN where the
                estimate sits on a bound or the information is singular)
    cov         (p, p) covariance of the estimates, in the order of `names`
    names       the fitted parameters, in order
    fixed       {name: value} of the nuisance values held at their given values
    loglik      the maximized log likelihood (over the kept pairs)
    n           {code: pairs kept}; n_trimmed {code: pairs left out as outliers}
    converged   the optimizer's flag; message its message
    """
    values: dict
    se: dict
    cov: np.ndarray
    names: tuple
    fixed: dict
    loglik: float
    n: dict
    n_trimmed: dict
    converged: bool
    message: str = ''

    def caller(self):
        """{name: value} of the caller parameters only, for `pairs.infer_pairs(params=
        {'nuisance': ...})` (IBD2's scale at zero is left to the EM)."""
        out = {k: float(self.values[k]) for k in L.CALLER_PARAMS if k in self.values}
        out.update({k: float(v) for k, v in self.fixed.items() if k in L.CALLER_PARAMS})
        return out

    def nuisance(self):
        """{name: value} of every fitted or fixed library nuisance value of the fit: the caller
        parameters and IBD2's scale at zero, to hold fixed in `pairs.infer_pairs(params=
        {'nuisance': ...})` (D-0109; it also spares the EM the 1-D searches over the mixture
        density, the costly part of layer 1 under the caller model)."""
        out = {k: float(v) for k, v in self.fixed.items()}
        out.update({k: float(v) for k, v in self.values.items()})
        return out

    def to_dict(self):
        return {'values': {k: float(v) for k, v in self.values.items()},
                'se': {k: float(v) for k, v in self.se.items()},
                'cov': np.asarray(self.cov, float).tolist(), 'names': list(self.names),
                'fixed': {k: float(v) for k, v in self.fixed.items()},
                'loglik': float(self.loglik), 'n': dict(self.n),
                'n_trimmed': dict(self.n_trimmed), 'converged': bool(self.converged),
                'message': str(self.message)}


def _to_z(name, x):
    kind, _, (lo, hi) = _CALLER_SPEC[name]
    x = min(max(float(x), lo), hi)
    return math.log(x) if kind == 'log' else math.log(x / (1.0 - x))


def _from_z(name, z):
    kind = _CALLER_SPEC[name][0]
    return math.exp(z) if kind == 'log' else 1.0 / (1.0 + math.exp(-z))


def fit_caller(lib, data, codes, *, fit=CALLER_FIT_DEFAULT, start=None, nuisance=None,
               trim=0.01, maxiter=500):
    """Fit the caller model of a `segments` library on pairs of known type (D-0109).

    lib       library.Library ('segments' profile)
    data      {stat: (n,) array} of the pairs' statistics (ibd1, ibd2, n_seg_merged)
    codes     (n,) the type of each pair (a code or label: 'PO'/'u1v0a1', 'FS'/'u1v1a2',
              'MZ', any type the library has)
    fit       the parameters to fit (default `CALLER_FIT_DEFAULT`); the others keep their
              values in `nuisance` (or the library's defaults)
    start     {name: start value} (default a generic start)
    trim      within each type, leave out this fraction of pairs with the lowest log
              likelihood under a first fit and fit again (pairs whose label is wrong, or whose
              genome is unusual, would otherwise pull the estimates); 0 for none
    Returns `CallerFit`.  Maximum likelihood over the library's densities of the pairs' types,
    with the parameters on log (logit for `caller_ibd2_loss`) scales and bounds; standard
    errors from the numerical Hessian of the log likelihood on the natural scale.
    """
    from scipy import optimize as opt
    names = tuple(fit)
    for k in names:
        if k not in _CALLER_SPEC:
            raise KeyError('cannot fit %r (fittable: %s)' % (k, sorted(_CALLER_SPEC)))
        if k not in lib.nuisance:
            raise KeyError('library %s has no nuisance parameter %r' % (lib.name, k))
    codes = np.asarray([str(c) for c in codes])
    base = lib._nuis(nuisance)
    fixed = {k: base[k] for k in lib.nuisance if k not in names}
    st0 = {k: _CALLER_SPEC[k][1] for k in names}
    st0.update({k: base[k] for k in names if base.get(k)})
    if start:
        st0.update({k: v for k, v in start.items() if k in names})
    data = {k: np.asarray(v, float) for k, v in data.items()}
    groups = {}
    for c in np.unique(codes):
        groups[c] = np.flatnonzero(codes == c)

    def nu_of(vals):
        nu = dict(fixed)
        nu.update(vals)
        return nu

    def ll_rows(vals, keep):
        out = {}
        nu = nu_of(vals)
        for c, rows in groups.items():
            r = rows[keep[rows]]
            if r.size:
                sub = {k: v[r] for k, v in data.items()}
                out[c] = (r, lib.loglik(sub, [c], nu)[:, 0])
        return out

    def negll(z, keep):
        vals = {k: _from_z(k, zz) for k, zz in zip(names, z)}
        tot = 0.0
        for _, v in ll_rows(vals, keep).values():
            tot += float(np.sum(np.where(np.isfinite(v), v, -1e6)))
        return -tot

    bounds = [(_to_z(k, _CALLER_SPEC[k][2][0]), _to_z(k, _CALLER_SPEC[k][2][1])) for k in names]
    z0 = np.array([_to_z(k, st0[k]) for k in names])
    keep = np.ones(codes.size, dtype=bool)
    r = opt.minimize(negll, z0, args=(keep,), method='L-BFGS-B', bounds=bounds,
                     options={'maxiter': maxiter})
    n_trim = {c: 0 for c in groups}
    if trim and trim > 0:
        vals = {k: _from_z(k, zz) for k, zz in zip(names, r.x)}
        for c, (rows, v) in ll_rows(vals, keep).items():
            k_out = int(math.floor(trim * rows.size))
            if k_out:
                worst = rows[np.argsort(v, kind='stable')[:k_out]]
                keep[worst] = False
                n_trim[c] = k_out
        r = opt.minimize(negll, r.x, args=(keep,), method='L-BFGS-B', bounds=bounds,
                         options={'maxiter': maxiter})
    est = {k: _from_z(k, zz) for k, zz in zip(names, r.x)}
    # observed information on the natural scale
    x0 = np.array([est[k] for k in names])

    def f_nat(x):
        return negll(np.array([_to_z(k, xx) for k, xx in zip(names, x)]), keep)

    p = x0.size
    h = np.maximum(np.abs(x0) * 1e-3, 1e-7)
    H = np.zeros((p, p))
    f0 = f_nat(x0)
    for i in range(p):
        for j in range(i, p):
            if i == j:
                e = np.zeros(p)
                e[i] = h[i]
                H[i, i] = (f_nat(x0 + e) - 2 * f0 + f_nat(x0 - e)) / h[i] ** 2
            else:
                ei, ej = np.zeros(p), np.zeros(p)
                ei[i], ej[j] = h[i], h[j]
                H[i, j] = H[j, i] = (f_nat(x0 + ei + ej) - f_nat(x0 + ei - ej)
                                     - f_nat(x0 - ei + ej) + f_nat(x0 - ei - ej)) / (4 * h[i] * h[j])
    try:
        cov = np.linalg.inv(H)
        if not np.all(np.isfinite(cov)) or np.any(np.diag(cov) <= 0):
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        cov = np.full((p, p), np.nan)
    se = {}
    for q, k in enumerate(names):
        lo, hi = _CALLER_SPEC[k][2]
        on_bound = est[k] <= lo * (1 + 1e-6) or est[k] >= hi * (1 - 1e-6)
        se[k] = float('nan') if on_bound else float(math.sqrt(cov[q, q])) \
            if np.isfinite(cov[q, q]) and cov[q, q] > 0 else float('nan')
    return CallerFit(values=est, se=se, cov=cov, names=names, fixed=fixed, loglik=-float(r.fun),
                     n={c: int(keep[rows].sum()) for c, rows in groups.items()},
                     n_trimmed=n_trim, converged=bool(r.success), message=str(r.message))
