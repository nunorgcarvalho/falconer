"""Paper-specific UKB zip-code, co-residence, and pair-property companion diagnostics for
`falconer.relreg` (re-exported on `falconer.relreg` and `falconer.sibreg` for backwards
compatibility)."""
import math

import numpy as np

from ._he_core import jackknife_se as _jk_se_arr
from .relreg import (
    REGRESSIONS, ByStratumResult, _NAN, _block_xtx, _block_xtz, _factorize, _jk_finite, _stats,
    _trait_views, assign_blocks, center, jackknife_se, jackknife_statistic, mean_with_jackknife,
    slope_loo,
)

__all__ = [
    'slope_within_and_between', 'halves_summary', 'halves_loo', 'halves_by_class',
    'class_summary', 'placebo', 'cluster_variance_of_sharing', 'cluster_fixed_effects',
    'sharing_gap', 'sharing_gap_given', 'sharing_slope', 'flag_bias', 'held_fixed_regression',
    'sharing_predictors', 'split_correlation', 'rank_link', 'flag_gap',
]


def slope_within_and_between(pi, outcome, stratum, family, *, n_blocks=100):
    """Within- and between-stratum parts of the regression of a pair-level outcome on
    sharing.

    With S_xx and S_xy the centered sums of squares and products of sharing and the outcome over
    all pairs, and W_xx, W_xy the same after centering within each stratum,

        slope = S_xy / S_xx = W_xy / S_xx + (S_xy - W_xy) / S_xx,

    the two terms being the within and between contributions.  The within slope is W_xy / W_xx
    and its weight w = W_xx / S_xx; the between slope is (S_xy - W_xy) / (S_xx - W_xx), the slope
    of the strata means.  SEs are delete-one-block jackknife SEs, with blocks hashed from `family`.

    Returns Statistics: slope[all pairs | within strata | between strata], weight[within
    strata], contribution[within strata | between strata]; extra['loo'] (B, 4) holds the
    leave-one-block-out total slope, within slope, between slope and w."""
    x = np.asarray(pi, dtype=float)
    y = np.asarray(outcome, dtype=float)
    code, _ = _factorize(stratum)
    keep = np.isfinite(x) & np.isfinite(y) & (code >= 0)
    x, y, code = x[keep], y[keep], code[keep]
    blk = assign_blocks(np.asarray(family, dtype=object)[keep], n_blocks=n_blocks)
    x, y = x - x.mean(), y - y.mean()
    n_codes = int(code.max()) + 1 if len(code) else 0
    cell = blk * n_codes + code
    size = n_blocks * n_codes
    sums = np.stack([np.bincount(cell, weights=w, minlength=size).reshape(n_blocks, n_codes)
                     for w in (np.ones_like(x), x, y, x * x, x * y)])
    full = sums.sum(axis=1)
    drop = full[:, None, :] - sums

    def decompose(s):
        n_c, sx_c, sy_c, sxx_c, sxy_c = s
        n_t, sx_t, sy_t = n_c.sum(-1), sx_c.sum(-1), sy_c.sum(-1)
        with np.errstate(all='ignore'):
            sxx = sxx_c.sum(-1) - sx_t ** 2 / n_t
            sxy = sxy_c.sum(-1) - sx_t * sy_t / n_t
            safe = np.where(n_c > 0, n_c, 1.0)
            wxx = (sxx_c - sx_c ** 2 / safe).sum(-1)
            wxy = (sxy_c - sx_c * sy_c / safe).sum(-1)
            return np.stack([sxy / sxx, wxy / wxx, (sxy - wxy) / (sxx - wxx), wxx / sxx], axis=-1)

    est = decompose(full)
    loo = decompose(drop)
    within_c, between_c = est[1] * est[3], est[0] - est[1] * est[3]
    loo_within_c = loo[:, 1] * loo[:, 3]
    loo_between_c = loo[:, 0] - loo_within_c
    se = _jk_se_arr(loo, axis=0)
    rows = [('slope', 'all pairs', est[0], se[0]), ('slope', 'within strata', est[1], se[1]),
            ('slope', 'between strata', est[2], se[2]), ('weight', 'within strata', est[3], se[3]),
            ('contribution', 'within strata', within_c, jackknife_se(loo_within_c)),
            ('contribution', 'between strata', between_c, jackknife_se(loo_between_c))]
    return _stats('slope_within_and_between', rows, int(keep.sum()), dict(loo=loo))


def _halves(v, weights):
    """Traits with both halves estimated (and a positive weight)."""
    return [t for t, f in v.items() if np.isfinite(f['est'][1]) and np.isfinite(f['est'][0])
            and (weights is None or weights.get(t, 0) > 0)]


def halves_summary(fits, weights=None, *, param='var_a'):
    """Squared-sum and squared-difference estimates averaged over traits, and their gap
    (sq_sum - sq_diff), each with a between-trait-aware jackknife SE (`mean_with_jackknife`)."""
    v = _trait_views(fits, param)
    out = dict(n_traits=0, mean_sq_sum=_NAN, se_sq_sum=_NAN, mean_sq_diff=_NAN, se_sq_diff=_NAN, gap=_NAN,
               se_gap=_NAN, z_gap=_NAN)
    traits = _halves(v, weights)
    if not traits:
        return out
    w = None if weights is None else {t: weights[t] for t in traits}

    def filled(loo, value):
        return np.where(np.isfinite(loo), loo, value)
    ms, ss, k = mean_with_jackknife({t: v[t]['loo'][1] for t in traits}, {t: float(v[t]['est'][1]) for t in traits}, w)
    md, sd, _ = mean_with_jackknife({t: v[t]['loo'][0] for t in traits}, {t: float(v[t]['est'][0]) for t in traits}, w)
    g, sg, _ = mean_with_jackknife(
        {t: filled(v[t]['loo'][1], v[t]['est'][1]) - filled(v[t]['loo'][0], v[t]['est'][0]) for t in traits},
        {t: float(v[t]['est'][1] - v[t]['est'][0]) for t in traits}, w)
    out.update(n_traits=k, mean_sq_sum=ms, se_sq_sum=ss, mean_sq_diff=md, se_sq_diff=sd, gap=g, se_gap=sg,
               z_gap=g / sg if sg > 0 else _NAN)
    return out


def halves_loo(fits, weights=None, *, param='var_a'):
    """The weighted means of `halves_summary` with their leave-one-block-out arrays, for
    comparing two sets of fits on the same blocks with `jackknife_change`."""
    v = _trait_views(fits, param)
    traits = _halves(v, weights)
    if not traits:
        return None
    w = np.array([1.0 if weights is None else float(weights[t]) for t in traits])
    w = w / w.sum()
    out = {'traits': traits}
    for half, r in (('sq_sum', 1), ('sq_diff', 0)):
        est = np.array([v[t]['est'][r] for t in traits])
        out[half] = (float(w @ est), w @ np.array([
            np.where(np.isfinite(v[t]['loo'][r]), v[t]['loo'][r], v[t]['est'][r]) for t in traits]))
    out['gap'] = (out['sq_sum'][0] - out['sq_diff'][0], out['sq_sum'][1] - out['sq_diff'][1])
    return out


def halves_by_class(fits, classes, *, param='var_a'):
    """Per class of traits: mean squared-sum and squared-difference estimates, their gap and
    their average (= the cross-product estimate), with SEs from the block-wise mean of the traits'
    leave-one-block-out arrays."""
    import pandas as pd
    v = _trait_views(fits, param)
    rows = []
    for c in list(dict.fromkeys(classes.values())):
        have = [t for t in v if classes.get(t) == c and v[t]['est'][3] == v[t]['est'][3]]
        if not have:
            continue
        s = np.mean([v[t]['loo'][1] for t in have], axis=0)
        d = np.mean([v[t]['loo'][0] for t in have], axis=0)
        ms, md = float(np.mean([v[t]['est'][1] for t in have])), float(np.mean([v[t]['est'][0] for t in have]))
        se_gap = jackknife_se(s - d)
        rows.append(dict(**{'class': c}, n_traits=len(have), sq_sum=ms, se_sq_sum=jackknife_se(s), sq_diff=md,
                         se_sq_diff=jackknife_se(d), gap=ms - md, se_gap=se_gap,
                         z_gap=(ms - md) / se_gap if se_gap > 0 else _NAN, cross_product=(ms + md) / 2,
                         se_cross_product=jackknife_se((s + d) / 2)))
    return pd.DataFrame(rows, columns=['class', 'n_traits', 'sq_sum', 'se_sq_sum', 'sq_diff', 'se_sq_diff', 'gap',
                                       'se_gap', 'z_gap', 'cross_product', 'se_cross_product'])


def class_summary(fits, classes, *, regression='combined', param='var_a'):
    """Per class of traits: one regression's estimate averaged over the class's traits in the
    flag = 1 fit and in the flag = 0 fit (for any two-level `by_stratum`: the non-reference and
    the reference level), and their difference."""
    import pandas as pd
    r = REGRESSIONS.index(regression)
    if isinstance(fits, ByStratumResult):
        items = {name: (fits, t) for t, name in enumerate(fits.traits)}
    else:
        items = {name: (f, 0) for name, f in fits.items()}

    def view(f, t):
        lab1, lab0 = f._pair()
        out = {}
        for key, lab in (('1', lab1), ('0', lab0)):
            g = f.fits[lab]
            out[key] = (float((g.var_a if param == 'var_a' else g.h2)[t, r]),
                        (g.loo_var_a if param == 'var_a' else g.loo_h2)[t, r])
        out['d'] = (out['1'][0] - out['0'][0], out['1'][1] - out['0'][1])
        return out
    views = {name: view(f, t) for name, (f, t) in items.items()}
    rows = []
    for c in dict.fromkeys(classes.values()):
        have = [t for t in views if classes.get(t) == c and all(
            np.isfinite(views[t][k][1]).all() and views[t][k][0] == views[t][k][0] for k in ('1', '0'))]
        if not have:
            continue
        mean = {k: float(np.mean([views[t][k][0] for t in have])) for k in ('1', '0', 'd')}
        se = {k: jackknife_se(np.mean([views[t][k][1] for t in have], axis=0)) for k in mean}
        rows.append(dict(**{'class': c}, n_traits=len(have), estimate_1=mean['1'], se_1=se['1'], estimate_0=mean['0'],
                         se_0=se['0'], difference=mean['d'], se=se['d'], z=mean['d'] / se['d'] if se['d'] > 0 else _NAN))
    return pd.DataFrame(rows, columns=['class', 'n_traits', 'estimate_1', 'se_1', 'estimate_0', 'se_0',
                                       'difference', 'se', 'z'])


# ---------------------------------------------------------------------------------------------
# companion analyses: what goes with sharing besides the genome (UKB zip-code / co-residence)
# ---------------------------------------------------------------------------------------------

def _grp(strata, ok):
    """Stratum labels of the rows `ok` (one stratum if None), as the package's `group`."""
    if strata is None:
        return np.zeros(int(np.sum(ok)), dtype=object)
    return np.asarray(strata, dtype=object)[ok]


def _mean_products(y1, y2, n):
    """The members' cross-product averaged over the traits observed for that pair (pairs x traits input)."""
    y1, y2 = np.asarray(y1, dtype=float).reshape(n, -1), np.asarray(y2, dtype=float).reshape(n, -1)
    both = np.isfinite(y1) & np.isfinite(y2)
    count = both.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(both, y1 * y2, 0.0).sum(axis=1) / np.where(count > 0, count, np.nan)


def placebo(pi, label_1, label_2, *, strata=None, n_scores=5, n_draws=300, seed=1, min_pairs=200):
    """Placebo trait: independent normal scores per cluster, redrawn n_draws times.

    Each draw assigns every cluster label n_scores N(0, 1) scores, standardizes each score over
    the 2 n members, and regresses the members' cross-product (averaged over scores) on sharing
    (centered within stratum).  Reference: zipmech_lib.placebo_by_simulation."""
    pi = np.asarray(pi, dtype=float)
    has = np.array([a is not None and a == a and b is not None and b == b for a, b in zip(label_1, label_2)], dtype=bool)
    ok = np.isfinite(pi) & has
    if ok.sum() < min_pairs:
        return _stats('placebo', [], int(ok.sum()), dict(slopes=np.zeros((0, 2))))
    grp = _grp(strata, ok)
    z1, z2 = np.asarray(label_1, dtype=object)[ok].astype(str), np.asarray(label_2, dtype=object)[ok].astype(str)
    codes = np.unique(np.concatenate([z1, z2]), return_inverse=True)[1]
    c1, c2 = codes[:len(z1)], codes[len(z1):]
    same = c1 == c2
    x_all = center(pi[ok], grp)
    inside = np.array(['%s|%s' % (g, k) for g, k in zip(grp, same)], dtype=object)
    x_in = center(pi[ok], inside)
    rng = np.random.default_rng(seed)
    slopes = np.full((n_draws, 2), np.nan)
    for r in range(n_draws):
        score = rng.normal(size=(codes.max() + 1, n_scores))
        a, b = score[c1], score[c2]
        people = np.concatenate([a, b])
        a, b = (a - people.mean(0)) / people.std(0), (b - people.mean(0)) / people.std(0)
        cp = (a * b).mean(axis=1)
        z_all, z_in = center(cp, grp), center(cp, inside)
        slopes[r, 0] = (x_all * z_all).sum() / (x_all ** 2).sum()
        if same.sum() >= min_pairs:
            slopes[r, 1] = (x_in[same] * z_in[same]).sum() / (x_in[same] ** 2).sum()
    rows = [('mean_over_draws', 'all pairs', slopes[:, 0].mean(), slopes[:, 0].std(ddof=1) / math.sqrt(n_draws)),
            ('sd_over_draws', 'all pairs', slopes[:, 0].std(ddof=1), _NAN)]
    if np.isfinite(slopes[:, 1]).all():
        rows += [('mean_over_draws', 'pairs in one cluster', slopes[:, 1].mean(), slopes[:, 1].std(ddof=1) / math.sqrt(n_draws)),
                 ('sd_over_draws', 'pairs in one cluster', slopes[:, 1].std(ddof=1), _NAN)]
    return _stats('placebo', rows, int(ok.sum()), dict(slopes=slopes, n_same=int(same.sum()), n_scores=n_scores,
                                                       n_draws=n_draws, seed=seed))


def _between_share(x, cluster):
    """Intraclass correlation of x within clusters from a one-way ANOVA (unbalanced n0);
    can be negative."""
    codes = np.unique(cluster, return_inverse=True)[1]
    counts = np.bincount(codes).astype(float)
    k, n = len(counts), float(len(x))
    if k < 2 or n <= k:
        return _NAN
    means = np.bincount(codes, weights=x) / counts
    ssb = float((counts * (means - x.mean()) ** 2).sum())
    ssw = float(((x - means[codes]) ** 2).sum())
    msb, msw = ssb / (k - 1), ssw / (n - k)
    n0 = (n - (counts ** 2).sum() / n) / (k - 1)
    between = (msb - msw) / n0
    return float(between / (between + msw)) if between + msw > 0 else _NAN


def cluster_variance_of_sharing(pi, cluster, family, *, strata=None, n_perm=1000, seed=1, min_pairs=200):
    """Share of the variance of sharing (stratum-centered) between clusters, with a permutation
    null.  Reference: zipmech_lib.zip_variance_of_sharing."""
    import pandas as pd
    pi = np.asarray(pi, dtype=float)
    ok = np.isfinite(pi) & np.array([z is not None and z == z for z in cluster], dtype=bool)
    if ok.sum() < min_pairs:
        return None
    grp = _grp(strata, ok)
    x = center(pi[ok], grp)
    zc = np.unique(np.asarray(cluster, dtype=object)[ok].astype(str), return_inverse=True)[1]
    unit = np.array(['%s|%s' % (f, z) for f, z in zip(np.asarray(family, dtype=object)[ok], zc)], dtype=object)
    unit_code = np.unique(unit, return_inverse=True)[1]
    first = np.unique(unit_code, return_index=True)[1]
    unit_zip, unit_grp = zc[first], grp[first]
    observed = _between_share(x, zc)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for r in range(n_perm):
        dealt = unit_zip.copy()
        for g in pd.unique(unit_grp):
            here = np.flatnonzero(unit_grp == g)
            dealt[here] = unit_zip[rng.permutation(here)]
        null[r] = _between_share(x, dealt[unit_code])
    per = np.bincount(unit_zip)
    several = np.isin(zc, np.flatnonzero(per >= 2))
    rows = [('share_between_clusters', None, observed, _NAN),
            ('sd_between_clusters', None, float(np.sqrt(max(observed, 0.0)) * x.std()), _NAN),
            ('by_chance_mean', None, float(np.nanmean(null)), _NAN),
            ('by_chance_95th', None, float(np.nanpercentile(null, 95)), _NAN),
            ('p', None, float((1 + (null >= observed).sum()) / (1 + n_perm)), _NAN),
            ('share_of_pairs_in_clusters_with_several_families', None, round(float(several.mean()), 2), _NAN)]
    return _stats('cluster_variance_of_sharing', rows, int(ok.sum()), dict(null=null, seed=seed))


_FIXED_NAMES = ('cp_plain', 'cp_cluster_fixed_effects', 'cp_between_clusters', 'fixed_effects_minus_plain')


def cluster_fixed_effects(pi, cluster, y1, y2, family, *, strata=None, n_blocks=100, min_pairs=200):
    """Cross-product slope on sharing among the pairs given (typically pairs in one cluster):
    plain, within clusters (cluster fixed effects), and between cluster means (weighted by
    pairs).  Reference: zipmech_lib.zip_fixed_effects."""
    pi = np.asarray(pi, dtype=float)
    prods = _mean_products(y1, y2, len(pi))
    ok = np.isfinite(pi) & np.isfinite(prods) & np.array([z is not None and z == z for z in cluster], dtype=bool)
    if ok.sum() < min_pairs:
        return None
    grp = _grp(strata, ok)
    zc = np.asarray(cluster, dtype=object)[ok].astype(str)
    x, z = center(pi[ok], grp), center(prods[ok], grp)
    code = np.unique(zc, return_inverse=True)[1]
    n_cl = int(code.max()) + 1
    zip_block = assign_blocks(zc, n_blocks=n_blocks)
    cl_blk = np.empty(n_cl, dtype=np.int64)
    cl_blk[code] = zip_block
    nc = np.bincount(code, minlength=n_cl).astype(float)
    sxc = np.bincount(code, weights=x, minlength=n_cl)
    szc = np.bincount(code, weights=z, minlength=n_cl)
    den_c = np.where(nc > 0, nc, 1.0)
    mxc, mzc = sxc / den_c, szc / den_c
    xi, zi = x - mxc[code], z - mzc[code]
    bn = np.bincount(zip_block, minlength=n_blocks).astype(float)
    bsx = np.bincount(zip_block, weights=x, minlength=n_blocks)
    bsz = np.bincount(zip_block, weights=z, minlength=n_blocks)
    bsxx = np.bincount(zip_block, weights=x * x, minlength=n_blocks)
    bsxz = np.bincount(zip_block, weights=x * z, minlength=n_blocks)
    bin_xx = np.bincount(zip_block, weights=xi * xi, minlength=n_blocks)
    bin_xz = np.bincount(zip_block, weights=xi * zi, minlength=n_blocks)
    bac_xx = np.bincount(cl_blk, weights=nc * mxc * mxc, minlength=n_blocks)
    bac_xz = np.bincount(cl_blk, weights=nc * mxc * mzc, minlength=n_blocks)

    def _cfe_from_sums(kn, sx, sz, sxx, sxz, in_xx, in_xz, ac_xx, ac_xz):
        with np.errstate(invalid='ignore', divide='ignore'):
            xx = sxx - (sx * sx) / kn
            xz = sxz - (sx * sz) / kn
            valid_k = (kn >= min_pairs) & (xx > 0)
            plain = np.where(valid_k, xz / xx, _NAN)
            inside = np.where(valid_k & (in_xx > 0), in_xz / in_xx, _NAN)
            b_xx = ac_xx - (sx * sx) / kn
            b_xz = ac_xz - (sx * sz) / kn
            across = np.where(valid_k & (b_xx > 0), b_xz / b_xx, _NAN)
            diff = np.where(valid_k, inside - plain, _NAN)
        return np.stack([plain, inside, across, diff], axis=-1)

    t_n, t_sx, t_sz = bn.sum(), bsx.sum(), bsz.sum()
    t_sxx, t_sxz = bsxx.sum(), bsxz.sum()
    t_in_xx, t_in_xz = bin_xx.sum(), bin_xz.sum()
    t_ac_xx, t_ac_xz = bac_xx.sum(), bac_xz.sum()
    full = _cfe_from_sums(t_n, t_sx, t_sz, t_sxx, t_sxz, t_in_xx, t_in_xz, t_ac_xx, t_ac_xz)
    loo = _cfe_from_sums(t_n - bn, t_sx - bsx, t_sz - bsz, t_sxx - bsxx, t_sxz - bsxz,
                         t_in_xx - bin_xx, t_in_xz - bin_xz, t_ac_xx - bac_xx, t_ac_xz - bac_xz)
    rows = []
    for k, name in enumerate(_FIXED_NAMES):
        fin = np.isfinite(loo[:, k])
        rows.append((name, None, full[k], jackknife_se(loo[fin, k]) if fin.sum() > n_blocks // 2 else _NAN))
    fam_block = assign_blocks(np.asarray(family, dtype=object)[ok], n_blocks=n_blocks)
    fn = np.bincount(fam_block, minlength=n_blocks).astype(float)
    fsx = np.bincount(fam_block, weights=x, minlength=n_blocks)
    fsz = np.bincount(fam_block, weights=z, minlength=n_blocks)
    fsxx = np.bincount(fam_block, weights=x * x, minlength=n_blocks)
    fsxz = np.bincount(fam_block, weights=x * z, minlength=n_blocks)
    kn = t_n - fn
    kx, kz = t_sx - fsx, t_sz - fsz
    with np.errstate(invalid='ignore', divide='ignore'):
        kxx = (t_sxx - fsxx) - (kx * kx) / kn
        kxz = (t_sxz - fsxz) - (kx * kz) / kn
        loo_f = np.where((kn >= min_pairs) & (kxx > 0), kxz / kxx, _NAN)
    rows.append(('se_family_jackknife', None, jackknife_se(loo_f), _NAN))
    return _stats('cluster_fixed_effects', rows, int(ok.sum()), dict(loo=loo, loo_family=loo_f))


def sharing_gap(pi, flag, family, *, strata=None, n_blocks=100, min_pairs=200):
    """Difference in mean sharing between flag = 1 and flag = 0 pairs (within stratum), and the
    reverse regression of the flag on sharing.  Reference: sibibd_lib.relatedness_gap."""
    pi, flag = np.asarray(pi, dtype=float), np.asarray(flag, dtype=float)
    ok = ~(np.isnan(pi) | np.isnan(flag))
    rows_nan = [('gap', None, _NAN, _NAN), ('z', None, _NAN, _NAN), ('share', None, _NAN, _NAN), ('slope', None, _NAN, _NAN)]
    if ok.sum() < min_pairs or flag[ok].std() == 0:
        return _stats('sharing_gap', rows_nan, int(ok.sum()))
    grp = _grp(strata, ok)
    block = assign_blocks(np.asarray(family, dtype=object)[ok], n_blocks=n_blocks)
    gap, loo_gap = slope_loo(flag[ok], pi[ok], grp, block, n_blocks)
    h2, loo_h2 = slope_loo(pi[ok], flag[ok], grp, block, n_blocks)
    se = jackknife_se(loo_gap)
    rows = [('gap', None, gap, se), ('z', None, gap / se if se > 0 else _NAN, _NAN),
            ('share', None, float(flag[ok].mean()), _NAN), ('slope', None, h2, jackknife_se(loo_h2))]
    return _stats('sharing_gap', rows, int(ok.sum()), dict(loo_gap=loo_gap, loo_slope=loo_h2))


def sharing_gap_given(pi, flag, other, family, *, strata=None, n_blocks=100, min_pairs=200):
    """Sharing regressed on two pair flags jointly (all stratum-centered), family-block
    jackknife.  Reference: sibibd_lib.gap_given."""
    pi, flag, other = (np.asarray(v, dtype=float) for v in (pi, flag, other))
    ok = np.isfinite(pi) & np.isfinite(flag) & np.isfinite(other)
    nan_rows = [('gap', None, _NAN, _NAN), ('z', None, _NAN, _NAN), ('gap_other', None, _NAN, _NAN), ('z_other', None, _NAN, _NAN)]
    if ok.sum() < min_pairs:
        return _stats('sharing_gap_given', nan_rows, int(ok.sum()))
    grp = _grp(strata, ok)
    X = np.column_stack([center(flag[ok], grp), center(other[ok], grp)])
    y = center(pi[ok], grp)
    if X.std(axis=0).min() == 0 or abs(np.corrcoef(X.T)[0, 1]) > 0.999:
        return _stats('sharing_gap_given', nan_rows, int(ok.sum()))
    block = assign_blocks(np.asarray(family, dtype=object)[ok], n_blocks=n_blocks)
    xtx, xty = np.zeros((n_blocks, 2, 2)), np.zeros((n_blocks, 2))
    for b in np.unique(block):
        m = block == b
        xtx[b], xty[b] = X[m].T @ X[m], X[m].T @ y[m]
    beta = np.linalg.solve(xtx.sum(0), xty.sum(0))
    loo = np.array([np.linalg.solve(xtx.sum(0) - xtx[b], xty.sum(0) - xty[b]) for b in range(n_blocks)])
    se = _jk_se_arr(loo, axis=0)
    rows = [('gap', None, beta[0], se[0]), ('z', None, beta[0] / se[0] if se[0] > 0 else _NAN, _NAN),
            ('gap_other', None, beta[1], se[1]), ('z_other', None, beta[1] / se[1] if se[1] > 0 else _NAN, _NAN)]
    return _stats('sharing_gap_given', rows, int(ok.sum()), dict(loo=loo))


def sharing_slope(pi, z, family, *, strata=None, keep=None, n_blocks=100, min_pairs=200):
    """Slope of a pair-level quantity z on sharing with stratum intercepts and a family-block
    jackknife, on the pairs in `keep` (default all).  Reference: sibibd_lib.expected_multiplier."""
    x, t = np.asarray(pi, dtype=float), np.asarray(z, dtype=float)
    ok = np.isfinite(x) & np.isfinite(t)
    if keep is not None:
        ok &= np.asarray(keep, dtype=bool)
    if ok.sum() < min_pairs:
        return _stats('sharing_slope', [('slope', None, _NAN, _NAN)], int(ok.sum()))
    grp = _grp(strata, ok)
    b, loo = slope_loo(x[ok], t[ok], grp, assign_blocks(np.asarray(family, dtype=object)[ok], n_blocks=n_blocks), n_blocks)
    return _stats('sharing_slope', [('slope', None, b, jackknife_se(loo))], int(ok.sum()), dict(loo=loo))


_BIAS_NAMES = ('slope_flag_on_sharing', 'extra_cross_product_flag', 'implied_bias', 'cp_pooled', 'cp_adjusted_for_flag',
               'cp_within_flag_1', 'cp_within_flag_0', 'flag_1_minus_flag_0')


def flag_bias(pi, flag, y1, y2, family, *, strata=None, n_blocks=100, min_pairs=200):
    """Decomposition of the cross-product slope by a pair flag.
    Reference: zipmech_lib.coresidence_bias."""
    pi = np.asarray(pi, dtype=float)
    prods = _mean_products(y1, y2, len(pi))
    flag = np.asarray(flag, dtype=float)
    ok = np.isfinite(pi) & np.isfinite(flag) & np.isfinite(prods)
    if ok.sum() < min_pairs:
        return None
    grp = _grp(strata, ok)
    x, s, z = center(pi[ok], grp), center(flag[ok], grp), center(prods[ok], grp)
    kind = flag[ok] == 1
    inside = np.array(['%s|%s' % (g, k) for g, k in zip(grp, kind)], dtype=object)
    xw, zw = center(pi[ok], inside), center(prods[ok], inside)
    block = assign_blocks(np.asarray(family, dtype=object)[ok], n_blocks=n_blocks)
    s_xx = np.bincount(block, weights=x * x, minlength=n_blocks)
    s_xs = np.bincount(block, weights=x * s, minlength=n_blocks)
    s_ss = np.bincount(block, weights=s * s, minlength=n_blocks)
    s_xz = np.bincount(block, weights=x * z, minlength=n_blocks)
    s_sz = np.bincount(block, weights=s * z, minlength=n_blocks)
    k1 = kind.astype(float)
    k0 = (~kind).astype(float)
    n1 = np.bincount(block, weights=k1, minlength=n_blocks)
    n0 = np.bincount(block, weights=k0, minlength=n_blocks)
    w1_xx = np.bincount(block, weights=k1 * xw * xw, minlength=n_blocks)
    w1_xz = np.bincount(block, weights=k1 * xw * zw, minlength=n_blocks)
    w0_xx = np.bincount(block, weights=k0 * xw * xw, minlength=n_blocks)
    w0_xz = np.bincount(block, weights=k0 * xw * zw, minlength=n_blocks)

    def _bias_from_sums(xx, xs, ss, xz, sz, c1, v1, xz1, c0, v0, xz0, drop_b=None):
        if xx <= 0:
            return np.full(len(_BIAS_NAMES), np.nan)
        gamma, pooled = float(xs / xx), float(xz / xx)
        det = xx * ss - xs * xs
        if det > 1e-24 * max(xx * ss, 1e-300):
            adjusted = float((ss * xz - xs * sz) / det)
            delta = float((xx * sz - xs * xz) / det)
        else:
            keep = np.ones(len(x), dtype=bool) if drop_b is None else (block != drop_b)
            adjusted, delta = (float(v) for v in np.linalg.lstsq(
                np.column_stack([x[keep], s[keep]]), z[keep], rcond=None)[0])
        w1 = float(xz1 / v1) if c1 >= min_pairs and v1 > 0 else _NAN
        w0 = float(xz0 / v0) if c0 >= min_pairs and v0 > 0 else _NAN
        return np.array([gamma, delta, gamma * delta, pooled, adjusted, w1, w0, w1 - w0])

    t = (s_xx.sum(), s_xs.sum(), s_ss.sum(), s_xz.sum(), s_sz.sum(),
         n1.sum(), w1_xx.sum(), w1_xz.sum(), n0.sum(), w0_xx.sum(), w0_xz.sum())
    full = _bias_from_sums(*t)
    loo = np.array([_bias_from_sums(
        t[0] - s_xx[b], t[1] - s_xs[b], t[2] - s_ss[b], t[3] - s_xz[b], t[4] - s_sz[b],
        t[5] - n1[b], t[6] - w1_xx[b], t[7] - w1_xz[b], t[8] - n0[b], t[9] - w0_xx[b], t[10] - w0_xz[b],
        drop_b=b) for b in range(n_blocks)])
    ses = _jk_se_arr(loo, axis=0)
    rows = [(name, None, full[k], float(ses[k])) for k, name in enumerate(_BIAS_NAMES)]
    return _stats('flag_bias', rows, int(ok.sum()), dict(loo=loo))


def held_fixed_regression(pi, y1, y2, covariate, family, *, strata=None, keep=None, n_blocks=100, min_pairs=200):
    """The three regressions on a subset of pairs (`keep`), with the squared sum, squared
    difference and cross-product each averaged over the traits observed for that pair, plus the
    cross-product and squared-difference slopes with a pair covariate (e.g. log distance) added
    beside sharing.  Reference: zipmech_lib.apart_regression."""
    pi = np.asarray(pi, dtype=float)
    n = len(pi)
    y1, y2 = (np.asarray(a, dtype=float).reshape(n, -1) for a in (y1, y2))
    keep = np.ones(n, dtype=bool) if keep is None else np.asarray(keep, dtype=bool)
    grp = np.asarray(strata, dtype=object) if strata is not None else np.zeros(n, dtype=object)
    fam = np.asarray(family, dtype=object)
    both = np.isfinite(y1) & np.isfinite(y2)
    count = both.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        sums = np.where(both, (y1 + y2) ** 2, 0.0).sum(axis=1) / np.where(count > 0, count, np.nan)
        diffs = np.where(both, (y1 - y2) ** 2, 0.0).sum(axis=1) / np.where(count > 0, count, np.nan)
        prods = np.where(both, y1 * y2, 0.0).sum(axis=1) / np.where(count > 0, count, np.nan)
    names = ('var_a', 'var_a_sq_sum', 'var_a_sq_diff', 'var_a_cross_product', 'extremeness',
             'var_a_cross_product_held_fixed', 'var_a_sq_diff_held_fixed')
    vals = {k: (_NAN, _NAN) for k in names}
    ok = keep & np.isfinite(pi) & np.isfinite(sums)
    extra = {}
    if ok.sum() >= min_pairs:
        block = assign_blocks(fam[ok], n_blocks=n_blocks)
        bs, loo_s = slope_loo(pi[ok], sums[ok], grp[ok], block, n_blocks)
        bd, loo_d = slope_loo(pi[ok], diffs[ok], grp[ok], block, n_blocks)
        hs, hd, loo_s, loo_d = bs / 2, -bd / 2, loo_s / 2, -loo_d / 2
        vs, vd = jackknife_se(loo_s) ** 2, jackknife_se(loo_d) ** 2
        w = vs / (vs + vd) if vs + vd > 0 else 0.5
        vals.update(var_a=(w * hd + (1 - w) * hs, jackknife_se(w * loo_d + (1 - w) * loo_s)),
                    var_a_sq_sum=(hs, math.sqrt(vs)), var_a_sq_diff=(hd, math.sqrt(vd)),
                    var_a_cross_product=((hs + hd) / 2, jackknife_se((loo_s + loo_d) / 2)),
                    extremeness=(hs - hd, jackknife_se(loo_s - loo_d)))
        extra.update(weight=w, loo_sq_sum=loo_s, loo_sq_diff=loo_d)
        if covariate is not None:
            d = np.asarray(covariate, dtype=float)
            okd = ok & np.isfinite(d)
            if okd.sum() >= min_pairs:
                x, k = center(pi[okd], grp[okd]), center(d[okd], grp[okd])
                block_d = assign_blocks(fam[okd], n_blocks=n_blocks)
                nb_ = np.bincount(block_d, minlength=n_blocks)
                s_xx = np.bincount(block_d, weights=x * x, minlength=n_blocks)
                s_xk = np.bincount(block_d, weights=x * k, minlength=n_blocks)
                s_kk = np.bincount(block_d, weights=k * k, minlength=n_blocks)
                t_n, t_xx, t_xk, t_kk = int(nb_.sum()), float(s_xx.sum()), float(s_xk.sum()), float(s_kk.sum())

                def _held_jk(target, sc):
                    zz = center(target[okd], grp[okd])
                    s_xz = np.bincount(block_d, weights=x * zz, minlength=n_blocks)
                    s_kz = np.bincount(block_d, weights=k * zz, minlength=n_blocks)
                    t_xz, t_kz = float(s_xz.sum()), float(s_kz.sum())

                    def _one(cnt, xx, xk, kk, xz, kz, drop_b=None):
                        if cnt < min_pairs:
                            return _NAN
                        det = xx * kk - xk * xk
                        if det > 1e-24 * max(xx * kk, 1e-300):
                            return float(sc * (kk * xz - xk * kz) / det)
                        use = np.ones(len(x), dtype=bool) if drop_b is None else (block_d != drop_b)
                        return float(sc * np.linalg.lstsq(
                            np.column_stack([x[use], k[use]]), zz[use], rcond=None)[0][0])

                    full = _one(t_n, t_xx, t_xk, t_kk, t_xz, t_kz)
                    loo = np.array([_one(t_n - int(nb_[b]), t_xx - s_xx[b], t_xk - s_xk[b], t_kk - s_kk[b],
                                         t_xz - s_xz[b], t_kz - s_kz[b], drop_b=b)
                                    for b in range(n_blocks)], dtype=float)
                    return _jk_finite(full, loo, n_blocks // 2)

                vals['var_a_sq_diff_held_fixed'] = _held_jk(diffs, -0.5)
                vals['var_a_cross_product_held_fixed'] = _held_jk(prods, 1.0)
    return _stats('held_fixed_regression', [(k, None, vals[k][0], vals[k][1]) for k in names], int(ok.sum()), extra)


def sharing_predictors(pi, predictors, family, *, strata=None, n_blocks=100, joint_coverage=0.9, min_pairs=200):
    """Standardized regressions of sharing on pair properties, one at a time and jointly.
    Reference: sibibd_lib.relatedness_predictors."""
    import pandas as pd
    if not isinstance(predictors, pd.DataFrame):
        predictors = pd.DataFrame(predictors)
    pi = np.asarray(pi, dtype=float)
    fam = np.asarray(family, dtype=object)
    grp = np.asarray(strata, dtype=object) if strata is not None else np.zeros(len(pi), dtype=object)
    have = np.isfinite(pi)
    rows = {}
    for col in predictors.columns:
        x = pd.to_numeric(predictors[col], errors='coerce').to_numpy(dtype=float)
        ok = have & np.isfinite(x)
        row = dict(predictor=col, coverage=float(ok.sum() / max(have.sum(), 1)), coef_alone=np.nan, se_alone=np.nan,
                   z_alone=np.nan, coef_joint=np.nan, se_joint=np.nan, z_joint=np.nan)
        if ok.sum() >= min_pairs:
            xc, yc = center(x[ok], grp[ok]), center(pi[ok], grp[ok])
            if xc.std() > 0 and yc.std() > 0:
                b, loo = slope_loo(xc / xc.std(), yc / yc.std(), np.zeros(int(ok.sum()), dtype=object),
                                   assign_blocks(fam[ok], n_blocks=n_blocks), n_blocks)
                se = jackknife_se(loo)
                row.update(coef_alone=float(b), se_alone=se, z_alone=float(b / se) if se > 0 else np.nan)
        rows[col] = row
    info = dict(r2_joint=_NAN, n_joint=0)
    cols = [c for c in predictors.columns
            if predictors[c].notna().to_numpy()[have].mean() >= joint_coverage and predictors[c].std() > 0]
    X = predictors[cols].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float) if cols else np.zeros((len(pi), 0))
    ok = have & np.isfinite(X).all(axis=1)
    if cols and ok.sum() >= max(min_pairs, 5 * len(cols)):
        Xc = np.column_stack([center(X[ok, j], grp[ok]) for j in range(len(cols))])
        sd = Xc.std(axis=0)
        kp = sd > 0
        Xc, used = Xc[:, kp] / sd[kp], [c for c, k in zip(cols, kp) if k]
        y = center(pi[ok], grp[ok])
        y = y / y.std()
        block = assign_blocks(fam[ok], n_blocks=n_blocks)
        k = Xc.shape[1]
        xtx, xty = np.zeros((n_blocks, k, k)), np.zeros((n_blocks, k))
        for b in range(n_blocks):
            m = block == b
            xtx[b], xty[b] = Xc[m].T @ Xc[m], Xc[m].T @ y[m]
        ridge = 1e-9 * np.eye(k)
        beta = np.linalg.solve(xtx.sum(0) + ridge, xty.sum(0))
        loo = np.array([np.linalg.solve(xtx.sum(0) - xtx[b] + ridge, xty.sum(0) - xty[b]) for b in range(n_blocks)])
        se = _jk_se_arr(loo, axis=0)
        for j, col in enumerate(used):
            rows[col].update(coef_joint=float(beta[j]), se_joint=float(se[j]),
                             z_joint=float(beta[j] / se[j]) if se[j] > 0 else np.nan)
        info = dict(r2_joint=float(1 - ((y - Xc @ beta) ** 2).sum() / (y ** 2).sum()), n_joint=k)
    return pd.DataFrame(list(rows.values())), info


def split_correlation(a, b, family, *, whole=None, strata=None, n_blocks=100, trim=None, min_pairs=200):
    """Correlation between sharing measured on two independently segregating genome halves
    (e.g. odd and even chromosomes), stratum-centered.  Reference: sibibd_lib.split_correlation."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    w = (a + b) / 2 if whole is None else np.asarray(whole, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(w)
    names = ('r', 'z', 'family_sd', 'share')
    nan_rows = [(k, None, _NAN, _NAN) for k in names]
    if ok.sum() < min_pairs:
        return _stats('split_correlation', nan_rows, int(ok.sum()))
    grp = np.asarray(strata, dtype=object) if strata is not None else np.zeros(len(a), dtype=object)
    fam = np.asarray(family, dtype=object)
    if trim is not None:
        ac, bc = center(a[ok], grp[ok]), center(b[ok], grp[ok])
        inside = (np.abs(ac) <= trim * ac.std()) & (np.abs(bc) <= trim * bc.std())
        ok[np.flatnonzero(ok)[~inside]] = False
        if ok.sum() < min_pairs:
            return _stats('split_correlation', nan_rows, int(ok.sum()))
    ac, bc, wc = center(a[ok], grp[ok]), center(b[ok], grp[ok]), center(w[ok], grp[ok])
    block = assign_blocks(fam[ok], n_blocks=n_blocks)
    sums = [np.bincount(block, weights=v, minlength=n_blocks) for v in (ac * bc, ac * ac, bc * bc, wc * wc, np.ones(len(ac)))]
    tot = [v.sum() for v in sums]
    r = tot[0] / np.sqrt(tot[1] * tot[2])
    share = tot[0] / tot[3]
    with np.errstate(invalid='ignore', divide='ignore'):
        rest = [t - v for t, v in zip(tot, sums)]
        loo_r, loo_share = rest[0] / np.sqrt(rest[1] * rest[2]), rest[0] / rest[3]
    cov = tot[0] / tot[4]
    se_r = jackknife_se(loo_r)
    rows = [('r', None, r, se_r), ('z', None, r / se_r if se_r > 0 else _NAN, _NAN),
            ('family_sd', None, float(np.sqrt(max(cov, 0.0))), _NAN), ('share', None, share, jackknife_se(loo_share))]
    return _stats('split_correlation', rows, int(ok.sum()), dict(loo_r=loo_r, loo_share=loo_share))


# ---------------------------------------------------------------------------------------------
# links between pair properties (chain_lib)
# ---------------------------------------------------------------------------------------------

def rank_link(x, y, block, n_blocks=100, min_pairs=200, group=None):
    """Spearman-type correlation of two pair properties on the pairs with both, with a
    jackknife SE.  Reference: chain_lib.rank_link."""
    import pandas as pd
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    group = None if group is None else np.asarray(group, dtype=object)

    def ranks(v, g):
        if g is None:
            return pd.Series(v).rank().to_numpy()
        r = pd.Series(v).groupby(g).rank(pct=True)
        return (r - r.groupby(g).transform('mean')).to_numpy()

    def stat(keep):
        ok = keep & np.isfinite(x) & np.isfinite(y)
        if ok.sum() < min_pairs:
            return _NAN
        g = None if group is None else group[ok]
        a, b = ranks(x[ok], g), ranks(y[ok], g)
        return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else _NAN
    return jackknife_statistic(stat, block, n_blocks)


def _flag_gap_value(flag, y, ok, min_side, hold=None):
    yes, no = ok & (flag == 1), ok & (flag == 0)
    if min(int(yes.sum()), int(no.sum())) < min_side:
        return _NAN
    if hold is None:
        return float(y[yes].mean() - y[no].mean())
    use = yes | no
    A = np.column_stack([np.ones(int(use.sum())), flag[use], hold[use]])
    return float(np.linalg.lstsq(A, y[use], rcond=None)[0][1])


def flag_gap(flag, y, block, n_blocks=100, min_side=100, hold=None):
    """Mean of y among flag = 1 pairs minus flag = 0 pairs (or, with `hold`, the flag's
    coefficient in an OLS with the held columns), jackknifed over `block`; NaN when either side
    has fewer than min_side pairs.  Reference: chain_lib.flag_gap."""
    flag, y = np.asarray(flag, dtype=float), np.asarray(y, dtype=float)
    block = np.asarray(block)
    base = np.isfinite(flag) & np.isfinite(y)
    if hold is not None:
        hold = np.asarray(hold, dtype=float).reshape(len(y), -1)
        base &= np.isfinite(hold).all(axis=1)
    use = base & ((flag == 1) | (flag == 0))
    f_u, y_u = flag[use], y[use]
    blk_raw = block[use]
    if blk_raw.dtype.kind in 'iu':
        blk = np.where((blk_raw >= 0) & (blk_raw < n_blocks), blk_raw, n_blocks).astype(np.int64)
    else:
        blk = np.full(len(blk_raw), n_blocks, dtype=np.int64)
        for b in range(n_blocks):
            blk[blk_raw == b] = b
    B1 = n_blocks + 1
    is1 = f_u == 1
    n1_b = np.bincount(blk, weights=is1.astype(float), minlength=B1)
    n0_b = np.bincount(blk, weights=(~is1).astype(float), minlength=B1)
    t_n1, t_n0 = float(n1_b.sum()), float(n0_b.sum())
    if hold is None:
        y1_b = np.bincount(blk, weights=np.where(is1, y_u, 0.0), minlength=B1)
        y0_b = np.bincount(blk, weights=np.where(~is1, y_u, 0.0), minlength=B1)
        t_y1, t_y0 = float(y1_b.sum()), float(y0_b.sum())
        full = float(t_y1 / t_n1 - t_y0 / t_n0) if min(t_n1, t_n0) >= min_side else _NAN
        kn1, kn0 = t_n1 - n1_b[:n_blocks], t_n0 - n0_b[:n_blocks]
        with np.errstate(invalid='ignore', divide='ignore'):
            loo = np.where(np.minimum(kn1, kn0) >= min_side,
                           (t_y1 - y1_b[:n_blocks]) / kn1 - (t_y0 - y0_b[:n_blocks]) / kn0, _NAN)
    else:
        A = np.column_stack([np.ones(len(y_u)), f_u, hold[use]])
        G_b = _block_xtx(A, blk, B1)
        h_b = _block_xtz(A, y_u, blk, B1)
        G_tot, h_tot = G_b.sum(0), h_b.sum(0)

        def _solve_gap(G, h, c1, c0, drop_b=None):
            if min(c1, c0) < min_side:
                return _NAN
            ev = np.linalg.eigvalsh(G)
            if ev[-1] > 0 and ev[0] > 1e-12 * ev[-1]:
                try:
                    return float(np.linalg.solve(G, h)[1])
                except np.linalg.LinAlgError:
                    pass
            m_u = np.ones(len(y_u), dtype=bool) if drop_b is None else (blk != drop_b)
            return float(np.linalg.lstsq(A[m_u], y_u[m_u], rcond=None)[0][1])

        full = _solve_gap(G_tot, h_tot, t_n1, t_n0)
        loo = np.array([_solve_gap(G_tot - G_b[b], h_tot - h_b[b], t_n1 - n1_b[b], t_n0 - n0_b[b], drop_b=b)
                        for b in range(n_blocks)], dtype=float)
    return _jk_finite(full, loo, n_blocks // 2)
