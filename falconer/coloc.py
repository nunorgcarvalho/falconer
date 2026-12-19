"""Colocalisation: the suite's single implementation.

Single causal variant (Giambartolomei et al. 2014; `coloc.abf` of the R package coloc).
For every SNP of a region an approximate Bayes factor (Wakefield) is computed for each
trait, and the five hypotheses

    H0 no association      H1 trait 1 only      H2 trait 2 only
    H3 both, different causal variants          H4 both, one shared causal variant

get posterior probabilities from sums of those Bayes factors and the prior probabilities
p1, p2, p12 that a SNP is causal for trait 1, trait 2, or both:  labf, combine, abf.

Several causal variants (Wallace 2021; `coloc.susie`).  The same five hypotheses are
evaluated for every pair of credible sets of two SuSiE fits, from the per-variant log Bayes
factors of the single effects:  bf_bf, susie, and susie_multi for all pairs of many traits.

Used by fasttwas (--coloc_P) and by the fine-mapping tool (finemap/finemap.py).
"""
import numpy as np


def labf(beta, varbeta, sd_prior=0.15):
    """log approximate Bayes factor of each SNP: effect ~ N(0, sd_prior^2) against 0, given
    the estimate `beta` with sampling variance `varbeta` (quantitative trait with unit
    variance: sd_prior = 0.15; case-control: 0.2)."""
    beta, varbeta = np.asarray(beta, dtype=np.float64), np.asarray(varbeta, dtype=np.float64)
    r = sd_prior ** 2 / (sd_prior ** 2 + varbeta)
    return 0.5 * (np.log(1.0 - r) + r * beta * beta / varbeta)


def _logsum(x):
    m = np.max(x)
    return m + np.log(np.sum(np.exp(x - m)))


def _logdiff(x, y):
    m = max(x, y)
    # x >= y in exact arithmetic; clamp a rounding-negative difference to log(0) = -inf
    return m + np.log(max(np.exp(x - m) - np.exp(y - m), 0.0))


def combine(l1, l2, p1=1e-4, p2=1e-4, p12=1e-5):
    """posterior probabilities of H0..H4 from the per-SNP log Bayes factors of two traits"""
    l1, l2 = np.asarray(l1, dtype=np.float64), np.asarray(l2, dtype=np.float64)
    lsum = l1 + l2
    s1, s2, s12 = _logsum(l1), _logsum(l2), _logsum(lsum)
    with np.errstate(divide='ignore', invalid='ignore'):
        h = np.array([0.0,
                      np.log(p1) + s1,
                      np.log(p2) + s2,
                      np.log(p1) + np.log(p2) + _logdiff(s1 + s2, s12),
                      np.log(p12) + s12])
    return np.exp(h - _logsum(h))


def abf(beta1, varbeta1, beta2, varbeta2, sd_prior1=0.15, sd_prior2=0.15, p1=1e-4, p2=1e-4, p12=1e-5):
    """coloc.abf for two traits measured at the same SNPs (aligned vectors).  SNPs with a
    missing or non-finite estimate in either trait are left out.
    Returns (number of SNPs used, array of PP.H0 .. PP.H4), or (0, None)."""
    b1, v1, b2, v2 = [np.asarray(a, dtype=np.float64) for a in (beta1, varbeta1, beta2, varbeta2)]
    ok = np.isfinite(b1) & np.isfinite(v1) & np.isfinite(b2) & np.isfinite(v2) & (v1 > 0) & (v2 > 0)
    if not ok.any():
        return 0, None
    pp = combine(labf(b1[ok], v1[ok], sd_prior1), labf(b2[ok], v2[ok], sd_prior2), p1, p2, p12)
    return int(ok.sum()), pp


# --------------------------------------------------------------------------
# colocalisation of credible sets (coloc.bf_bf / coloc.susie of the R package coloc)
# --------------------------------------------------------------------------
def _rowlogsum(M):
    m = M.max(1)
    with np.errstate(invalid='ignore'):
        return m + np.log(np.exp(M - m[:, None]).sum(1))


def pair_logsum(A, B):
    """S[i, j] = log sum_k exp(A[i, k] + B[j, k]) for all pairs of rows, as one matrix
    product:  S = a_i + b_j + log(E_A E_B')[i, j]  with a, b the row maxima and
    E = exp(row - max).  Pairs whose product underflows (two sets with no common support)
    are recomputed directly."""
    A, B = np.atleast_2d(np.asarray(A, dtype=np.float64)), np.atleast_2d(np.asarray(B, dtype=np.float64))
    ma, mb = A.max(1), B.max(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        P = np.exp(A - ma[:, None]).dot(np.exp(B - mb[:, None]).T)
        S = ma[:, None] + mb[None, :] + np.log(P)
    bad = ~(P > 1e-200) | ~np.isfinite(ma)[:, None] | ~np.isfinite(mb)[None, :]
    for i, j in zip(*np.nonzero(bad)):
        v = A[i] + B[j]
        m = v.max()
        S[i, j] = m + np.log(np.exp(v - m).sum()) if np.isfinite(m) else m
    return S


def _logbf_to_pp(bf, pi, last_is_null):
    n = bf.shape[1] - 1 if last_is_null else bf.shape[1]
    if pi > 1.0 / n:
        pi = 1.0 / n
    pv = np.append(np.full(n, pi), 1.0 - n * pi) if last_is_null else np.full(n, pi)
    if np.any(pv == 0):
        pv[pv == 0] = 1e-16
        pv = pv / pv.sum()
    x = bf + np.log(pv)
    return np.exp(x - _rowlogsum(x)[:, None])


def _combine_pairs(ls1, ls2, ls12, p1, p2, p12):
    """PP.H0 .. PP.H4 for many pairs from the per-set and per-pair log sums"""
    s = ls1 + ls2
    m = np.maximum(s, ls12)
    with np.errstate(divide='ignore', invalid='ignore'):
        ldiff = m + np.log(np.maximum(np.exp(s - m) - np.exp(ls12 - m), 0.0))
        h = np.column_stack([np.zeros(len(s)), np.log(p1) + ls1, np.log(p2) + ls2,
                             np.log(p1) + np.log(p2) + ldiff, np.log(p12) + ls12])
    return np.exp(h - _rowlogsum(h)[:, None])


PP_COLS = ['PP.H0.abf', 'PP.H1.abf', 'PP.H2.abf', 'PP.H3.abf', 'PP.H4.abf']


def bf_bf(bf1, bf2, snps1=None, snps2=None, p1=1e-4, p2=1e-4, p12=5e-6, overlap_min=0.5,
          trim_by_posterior=True, prior_weights1=None, prior_weights2=None):
    """Colocalisation of every row of bf1 with every row of bf2 (rows: log Bayes factors of
    one signal across variants; coloc::coloc.bf_bf).  snps1 / snps2 name the columns
    (default: the same variants in the same order); a column named 'null' is the null
    model.  Pairs in which either signal has less than overlap_min of its posterior on the
    shared variants are left out.  prior_weights: per-variant prior weights of each trait.

    Returns None when the two sets of variants do not overlap, else a dict with
      summary  DataFrame: nsnps, hit1, hit2, PP.H0.abf .. PP.H4.abf, idx1, idx2 (0-based rows)
      results  pairs x variants array: posterior of each shared variant under H4
      snps     the shared variants."""
    import pandas as pd
    bf1, bf2 = np.atleast_2d(np.asarray(bf1, dtype=np.float64)), np.atleast_2d(np.asarray(bf2, dtype=np.float64))
    same = snps1 is None and snps2 is None
    if snps1 is None:
        snps1 = np.arange(bf1.shape[1])
    if snps2 is None:
        snps2 = np.arange(bf2.shape[1])
    snps1, snps2 = np.asarray(snps1, dtype=object), np.asarray(snps2, dtype=object)
    if len(snps1) != bf1.shape[1] or len(snps2) != bf2.shape[1]:
        raise ValueError('snps1 / snps2 must name the columns of bf1 / bf2')
    for w, b, nm in ((prior_weights1, bf1, 'prior_weights1'), (prior_weights2, bf2, 'prior_weights2')):
        if w is not None:
            w = np.asarray(w, dtype=np.float64)
            if len(w) != b.shape[1]:
                raise ValueError('Length of %s must match the size of its dataset' % nm)
            if np.any(np.isnan(w)) or np.any(w <= 0):
                raise ValueError(nm + ' must contain positive weights.')

    def null_last(bf, snps, w):
        k = np.flatnonzero(snps == 'null')
        if len(k) == 0:
            return bf, snps, w, False
        o = np.append(np.delete(np.arange(len(snps)), k[0]), k[0])
        # the prior weights follow the columns they belong to
        w = None if w is None else np.asarray(w, dtype=np.float64)[o]
        return bf[:, o] - bf[:, k[:1]], snps[o], w, True
    bf1, snps1, prior_weights1, null1 = null_last(bf1, snps1, prior_weights1)
    bf2, snps2, prior_weights2, null2 = null_last(bf2, snps2, prior_weights2)
    n1, n2 = bf1.shape[1] - null1, bf2.shape[1] - null2
    if same or (n1 == n2 and np.array_equal(snps1[:n1], snps2[:n2])):
        k1 = k2 = np.arange(n1)
    else:
        where = {s: k for k, s in enumerate(snps2[:n2])}
        k1 = np.array([k for k, s in enumerate(snps1[:n1]) if s in where], dtype=np.int64)
        k2 = np.array([where[snps1[k]] for k in k1], dtype=np.int64)
    if len(k1) == 0:
        return None
    isnps = snps1[k1]
    pp1, pp2 = _logbf_to_pp(bf1, p1, null1), _logbf_to_pp(bf2, p2, null2)
    prop1 = pp1[:, k1].sum(1) / pp1[:, :n1].sum(1)
    prop2 = pp2[:, k2].sum(1) / pp2[:, :n2].sum(1)
    r1, r2 = bf1.shape[0], bf2.shape[0]
    ti, tj = np.tile(np.arange(r1), r2), np.repeat(np.arange(r2), r1)      # i varies fastest
    if trim_by_posterior:
        keep = ~((prop1[ti] < overlap_min) | (prop2[tj] < overlap_min))
        if not keep.any():
            # without a null column the null has no prior mass: PP.H0 is 0 (1 - sum(pp) is
            # only that up to rounding, and can come out negative)
            ph0_1 = pp1[:, -1] if null1 else np.zeros(pp1.shape[0])
            ph0_2 = pp2[:, -1] if null2 else np.zeros(pp2.shape[0])
            s = pd.DataFrame({'nsnps': len(isnps), 'hit1': snps1[pp1.argmax(1)][ti], 'hit2': snps2[pp2.argmax(1)][tj],
                              'PP.H0.abf': np.minimum(ph0_1[ti], ph0_2[tj])})
            for c in PP_COLS[1:]:
                s[c] = np.nan
            s['idx1'], s['idx2'] = ti, tj
            return dict(summary=s, results=None, snps=isnps)
        ti, tj = ti[keep], tj[keep]
    w1 = None if prior_weights1 is None else np.asarray(prior_weights1, dtype=np.float64)[k1]
    w2 = None if prior_weights2 is None else np.asarray(prior_weights2, dtype=np.float64)[k2]
    A, B = np.ascontiguousarray(bf1[:, k1]), np.ascontiguousarray(bf2[:, k2])
    ui, uj = np.unique(ti), np.unique(tj)
    Au, Bu = A[ui], B[uj]
    ii, jj = np.searchsorted(ui, ti), np.searchsorted(uj, tj)
    ls12 = pair_logsum(Au, Bu)[ii, jj]
    if w1 is None and w2 is None:
        pp = _combine_pairs(_rowlogsum(Au)[ii], _rowlogsum(Bu)[jj], ls12, p1, p2, p12)
    else:
        Q = len(isnps)
        p1v = np.full(Q, p1) if w1 is None else Q * p1 * w1 / w1.sum()
        p2v = np.full(Q, p2) if w2 is None else Q * p2 * w2 / w2.sum()
        p12v = p1v * p2v * (p12 / (p1 * p2))
        Aw, Bw = Au + np.log(p1v), Bu + np.log(p2v)
        l1, l2 = _rowlogsum(Aw)[ii], _rowlogsum(Bw)[jj]
        l12w = pair_logsum(Aw, Bw)[ii, jj]
        l4 = pair_logsum(Au + np.log(p12v), Bu)[ii, jj]
        s = l1 + l2
        m = np.maximum(s, l12w)
        with np.errstate(divide='ignore', invalid='ignore'):
            h = np.column_stack([np.zeros(len(s)), l1, l2,
                                 m + np.log(np.maximum(np.exp(s - m) - np.exp(l12w - m), 0.0)), l4])
        pp = np.exp(h - _rowlogsum(h)[:, None])
    with np.errstate(invalid='ignore', over='ignore'):
        if w1 is None and w2 is None:
            PP = np.exp(A[ti] + B[tj] - ls12[:, None])
        else:
            # posterior of each shared variant under H4 includes its prior p12_k
            PP = np.exp(A[ti] + B[tj] + np.log(p12v)[None, :] - l4[:, None])
    bad = np.isnan(PP).all(1)
    pp[bad] = [1.0, 0.0, 0.0, 0.0, 0.0]
    s = pd.DataFrame({'nsnps': len(isnps), 'hit1': isnps[A.argmax(1)][ti], 'hit2': isnps[B.argmax(1)][tj]})
    for k, c in enumerate(PP_COLS):
        s[c] = pp[:, k]
    s['idx1'], s['idx2'] = ti, tj
    return dict(summary=s, results=PP, snps=isnps)


def _fit_names(fit):
    if getattr(fit, 'names', None) is not None:
        return np.asarray(fit.names, dtype=object)
    p = fit.lbf_variable.shape[1]
    names = np.arange(p).astype(object)
    if getattr(fit, 'null_index', -1) >= 0:
        names[fit.null_index] = 'null'
    return names


def susie(fit1, fit2, **kwargs):
    """Colocalisation of every credible set of one SuSiE fit with every credible set of
    another (coloc::coloc.susie).  The fits are matched on their variant names (or assumed
    to be over the same variants).  Keyword arguments as bf_bf.  Returns as bf_bf, with
    idx1 / idx2 the effect index (fit.sets.cs_index) of each set; None when either fit has
    no credible set."""
    s1, s2 = fit1.sets, fit2.sets
    if s1 is None or s2 is None or len(s1) == 0 or len(s2) == 0:
        return None
    ret = bf_bf(fit1.lbf_variable[s1.cs_index], fit2.lbf_variable[s2.cs_index],
                _fit_names(fit1), _fit_names(fit2), **kwargs)
    if ret is not None:
        ret['summary']['idx1'] = np.asarray(s1.cs_index)[ret['summary']['idx1'].values]
        ret['summary']['idx2'] = np.asarray(s2.cs_index)[ret['summary']['idx2'].values]
    return ret


def susie_multi(fits, labels=None, p1=1e-4, p2=1e-4, p12=5e-6):
    """SuSiE colocalisation of all pairs of many traits fitted over the same variants:
    every credible set of every trait against every credible set of every other trait, in
    one pass.  Each row equals the corresponding row of susie(fits[a], fits[b]).
    Returns a DataFrame: trait1, trait2, nsnps, hit1, hit2, PP.H0.abf .. PP.H4.abf, idx1,
    idx2 (empty when fewer than two traits have a credible set)."""
    import pandas as pd
    labels = ['trait%d' % (t + 1) for t in range(len(fits))] if labels is None else list(labels)
    names = _fit_names(fits[0])
    tr, idx, rows = [], [], []
    for t, f in enumerate(fits):
        if f.lbf_variable.shape[1] != len(names):
            raise ValueError('all fits must be over the same variants in the same order')
        if f.sets is not None and len(f.sets):
            tr += [t] * len(f.sets)
            idx += list(f.sets.cs_index)
            rows.append(f.lbf_variable[f.sets.cs_index])
    tr, idx = np.array(tr, dtype=np.int64), np.array(idx, dtype=np.int64)
    if len(np.unique(tr)) < 2:
        return pd.DataFrame()
    BF = np.vstack(rows)
    k = np.flatnonzero(names == 'null')
    if len(k):
        BF = np.delete(BF, k[0], axis=1) - BF[:, k[:1]]
        names = np.delete(names, k[0])
    S = pair_logsum(BF, BF)
    a, b = np.nonzero(tr[:, None] < tr[None, :])
    o = np.lexsort((a, b, tr[b], tr[a]))
    a, b = a[o], b[o]
    ls = _rowlogsum(BF)
    pp = _combine_pairs(ls[a], ls[b], S[a, b], p1, p2, p12)
    hit = names[BF.argmax(1)]
    out = pd.DataFrame({'trait1': [labels[t] for t in tr[a]], 'trait2': [labels[t] for t in tr[b]],
                        'nsnps': len(names), 'hit1': hit[a], 'hit2': hit[b]})
    for c, col in enumerate(PP_COLS):
        out[col] = pp[:, c]
    out['idx1'], out['idx2'] = idx[a], idx[b]
    return out
