"""Validation metrics of pedImpute's pair posteriors against the true types of a simulated
cohort (design section 9).  Pure numpy; the plots of these numbers are in `plots`, and the
command that simulates a cohort, runs layer 1 and writes both is
`ped_impute/sim/check_pairs.py`.

Conventions.  `P` is an (n, K) matrix of posterior probabilities, `Y` the true class index of
each row.  A class is a type (`pairs.PairResult.codes`) or, after `PairResult.degree_probs`,
a degree.  Metrics reported:

* log score (mean log probability of the truth) and Brier score (sum over classes);
* top-1 accuracy and the expected calibration error of the top-1 probability, ECE;
* reliability: predicted probability against observed frequency, pooled over every
  (pair, class) probability and per class (`reliability_by_class`);
* the expected number of pairs of a class (sum of its probabilities) against the observed one;
* confusion: true class by most probable class (counts) and by expected probability
  (`confusion`);
* the split of a degree into its types against the truth (`evaluate`: second and third degree)
  and the age fit from the true pairs (`oracle_ages`);
* layer 1 against the pedigree layer on the same pairs (`compare_layers`): the metrics above
  for each, and by true type (orientation folded, `TYPE_GROUPS`) the mean log probability of
  the true type, of the true degree and of the type within the degree, top-1 accuracy, and the
  direction of parent-offspring pairs; `group_probs` sums a posterior over the groups for
  reliability by type, and `mix` gives the floored posterior
  $(1 - \\varepsilon) P + \\varepsilon Q$.

Public names: evaluate, metrics, reliability_by_class, confusion, metrics_table,
degree_table, truth_classes, align_truth, oracle_ages, compare_layers, group_probs, mix,
within_degree, TYPE_GROUPS.
"""
import numpy as np

from .. import pairs as Pa
from .. import types as T

__all__ = ['evaluate', 'metrics', 'reliability_by_class', 'confusion', 'metrics_table',
           'degree_table', 'truth_classes', 'align_truth', 'scored_truth', 'oracle_ages',
           'THIRD', 'SECOND',
           'compare_layers', 'group_probs', 'mix', 'within_degree', 'TYPE_GROUPS']

THIRD = {'1C': ['u2v2a2'], 'HAV': ['u2v1a1', 'u1v2a1'], 'GAV': ['u3v1a2', 'u1v3a2'],
         'GGP': ['u3v0a1', 'u0v3a1']}
SECOND = {'HS': ['u1v1a1'], 'GP': ['u2v0a1', 'u0v2a1'], 'AV': ['u2v1a2', 'u1v2a2'],
          'DFC': ['u2v2a4']}

# true types with the orientation folded, in the order tables and figures show them
TYPE_GROUPS = {'TW': ['u0v0a1'], 'PO': ['u1v0a1', 'u0v1a1'], 'FS': ['u1v1a2'],
               'HS': ['u1v1a1'], 'GP': ['u2v0a1', 'u0v2a1'], 'AV': ['u2v1a2', 'u1v2a2'],
               'DFC': ['u2v2a4'], '1C': ['u2v2a2'], 'HAV': ['u2v1a1', 'u1v2a1'],
               'GAV': ['u3v1a2', 'u1v3a2'], 'GGP': ['u3v0a1', 'u0v3a1'],
               'deg4': ['deg4'], 'deg5': ['deg5'], 'deg6': ['deg6'], 'DS': ['DS'], 'UN': ['UN']}

REL_BINS = np.array([0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99,
                     1.0 + 1e-12])


def metrics(P, Y, labels):
    """P (n, K) probabilities, Y (n,) true column index."""
    n, K = P.shape
    py = np.clip(P[np.arange(n), Y], 1e-300, 1)
    onehot = np.zeros_like(P)
    onehot[np.arange(n), Y] = 1
    brier = float(((P - onehot) ** 2).sum(axis=1).mean())
    top = P.argmax(axis=1)
    # reliability over every (pair, class) probability
    bins = REL_BINS
    pf, yf = P.ravel(), onehot.ravel()
    b = np.digitize(pf, bins) - 1
    rel = []
    ece = 0.0
    for q in range(bins.size - 1):
        m = b == q
        if m.any():
            rel.append({'bin': [float(bins[q]), float(min(bins[q + 1], 1.0))],
                        'n': int(m.sum()), 'mean_p': float(pf[m].mean()),
                        'freq': float(yf[m].mean())})
            ece += m.sum() * abs(pf[m].mean() - yf[m].mean())
    # ECE over the top-1 probabilities (the usual definition)
    conf = P.max(axis=1)
    acc = (top == Y).astype(float)
    bt = np.digitize(conf, np.linspace(0, 1, 11)[1:-1])
    ece_top = sum((bt == q).sum() * abs(conf[bt == q].mean() - acc[bt == q].mean())
                  for q in range(10) if (bt == q).any()) / n
    counts = {labels[q]: {'expected': float(P[:, q].sum()), 'observed': int((Y == q).sum())}
              for q in range(K) if P[:, q].sum() > 0.5 or (Y == q).any()}
    return {'n': int(n), 'log_score': float(np.log(py).mean()), 'brier': brier,
            'top1': float(acc.mean()), 'ece_top1': float(ece_top),
            'ece_all': float(ece / pf.size), 'reliability': rel, 'counts': counts}


def truth_classes(truth, d_max, d_distant=None):
    """The scored class of each listed pair's true type (`pairs.truth_class`)."""
    return np.array([Pa.truth_class(c, d, d_max, d_distant)
                     for c, d in zip(truth['code'], truth['degree'])], dtype=object)


def scored_truth(truth, d_max, d_distant=None):
    """`truth_classes` with complex ('CX') pairs assigned by their pedigree kinship: degree
    4 to `d_max` to that degree class, `d_max` + 1 to `d_distant` to 'DS' (when given),
    anything more distant to 'UN', and a close complex pair left as 'CX' (not scored).  An
    object array, so that a class longer than the codes of a small input is not
    truncated."""
    tc = truth_classes(truth, d_max, d_distant).astype(object)
    kin = np.asarray(truth['kinship'])
    for q in np.flatnonzero(tc == 'CX'):
        d = T.degree_of_kinship(kin[q])
        if d is None or d > d_max:
            tc[q] = 'DS' if d is not None and d_distant is not None and d <= d_distant \
                else 'UN'
        elif d >= 4:
            tc[q] = T.degree_class(d)
    return tc


def align_truth(res, truth):
    """The truth table (dict of arrays) restricted to the rows `res` scored, when it is aligned
    with the input's pair_summary instead (longer than the result, as after the pre-filter or
    with several profiles): rows `res.rows`.  Returned unchanged when it already has one row
    per scored pair."""
    n = res.post.shape[0]
    first = np.asarray(next(iter(truth.values())))
    rows = getattr(res, 'rows', None)
    if first.shape[0] == n or rows is None:
        return truth
    return {k: np.asarray(v)[rows] for k, v in truth.items()}


def oracle_ages(res, truth, d_max):
    """The age parameters `learn` would fit from the true parent-offspring and full-sibling
    pairs of the cohort (the same likelihood and prior): what the age fit can reach when the
    pair types are known, so a gap from the realized values that remains here is the
    simulator's, not the inference's."""
    from dataclasses import replace
    from .. import ages as A, learn as Le
    tc = truth_classes(align_truth(res, truth), d_max)
    col = {c: q for q, c in enumerate(res.codes)}
    gamma = np.zeros((tc.size, len(res.codes)))
    for c in ('u1v0a1', 'u0v1a1', 'u1v1a2'):
        if c in col:
            gamma[tc == c, col[c]] = 1.0
    sp = replace(res.params, ages=A.AgeParams.default(), provenance={})
    sp, n_po, n_fs = Le._update_ages(sp, res.data, res.codes, gamma, set())
    ap = sp.ages
    return {'mother_mean': ap.mean_mother, 'father_mean': ap.mean_father,
            'parent_sd': float(np.hypot(ap.sd_interval, ap.sd_spacing)),
            'sibling_sd': float(np.sqrt(2.0) * ap.sd_spacing), 'n_po': n_po, 'n_fs': n_fs}


def evaluate(res, truth, d_max):
    codes = res.codes
    col = {c: q for q, c in enumerate(codes)}
    tc = scored_truth(align_truth(res, truth), d_max, getattr(res, 'd_distant', None))
    keep = np.array([c in col for c in tc])
    out = {'n_pairs': int(tc.size), 'n_close_complex_excluded': int((~keep).sum())}
    Pm = res.post[keep]
    Y = np.array([col[c] for c in tc[keep]])
    labels = [T.label(c) for c in codes]
    out['type'] = metrics(Pm, Y, labels)
    out['type_by_class'] = reliability_by_class(Pm, Y, labels)
    out['type_confusion'] = confusion(Pm, Y, labels)
    D, dl = res.degree_probs()
    deg = T.degree_array(codes)
    dlab = Pa.degree_labels(codes)
    ydeg = np.array([dl.index(dlab[y]) for y in Y])
    out['degree'] = metrics(D[keep], ydeg, dl)
    out['degree_by_class'] = reliability_by_class(D[keep], ydeg, dl)
    out['degree_confusion'] = confusion(D[keep], ydeg, dl)
    # related only (true degree <= 3): the within-degree problem
    rel = np.array([deg[y] in (1, 2, 3) for y in Y])
    if rel.any():
        out['type_close'] = metrics(Pm[rel], Y[rel], labels)
    # splits within degrees 2 and 3: posterior mass vs truth, over pairs with P(degree) mass
    for name, groups, d in (('third_degree_split', THIRD, 3), ('second_degree_split', SECOND, 2)):
        dmass = res.post[:, deg == d].sum()
        tot_true = sum(int(np.isin(tc, v).sum()) for v in groups.values())
        out[name] = {g: {'posterior': float(res.post[:, [col[c] for c in v if c in col]].sum()
                                            / max(dmass, 1e-12)),
                         'truth': float(np.isin(tc, v).sum() / max(tot_true, 1)),
                         'n_true': int(np.isin(tc, v).sum())}
                     for g, v in groups.items()}
        # the split the prior alone gives (ages and the demographic model, no genetics)
        lp = np.exp(res.logprior)
        w = lp[:, deg == d].sum(axis=1, keepdims=True)
        prior_share = (lp / np.maximum(w, 1e-300)) * res.post[:, deg == d].sum(axis=1,
                                                                              keepdims=True)
        for g, v in groups.items():
            out[name][g]['prior'] = float(prior_share[:, [col[c] for c in v if c in col]].sum()
                                          / max(dmass, 1e-12))
    return out


def reliability_by_class(P, Y, labels, bins=REL_BINS):
    """One-vs-rest reliability of each class: {label: {'bins': [...], 'n', 'mean_p', 'freq',
    'ece', 'expected', 'observed'}}.  `ece` is the count-weighted mean absolute gap of the
    populated bins."""
    out = {}
    for q, lab in enumerate(labels):
        p, y = P[:, q], (Y == q).astype(float)
        if p.sum() < 0.5 and not y.any():
            continue
        b = np.digitize(p, bins) - 1
        rows = []
        gap = 0.0
        for k in range(bins.size - 1):
            m = b == k
            if m.any():
                rows.append({'bin': [float(bins[k]), float(min(bins[k + 1], 1.0))],
                             'n': int(m.sum()), 'mean_p': float(p[m].mean()),
                             'freq': float(y[m].mean())})
                gap += m.sum() * abs(p[m].mean() - y[m].mean())
        out[lab] = {'reliability': rows, 'ece': float(gap / p.size),
                    'expected': float(p.sum()), 'observed': int(y.sum())}
    return out


def confusion(P, Y, labels):
    """Confusion of a classification: `hard[i, j]` the number of pairs of true class i whose
    most probable class is j, `soft[i, j]` the summed probability of class j over the pairs of
    true class i.  Both (K, K) with the class `labels` in order; rows with no pair are zero."""
    K = P.shape[1]
    top = P.argmax(axis=1)
    hard = np.zeros((K, K))
    np.add.at(hard, (Y, top), 1.0)
    soft = np.zeros((K, K))
    np.add.at(soft, Y, P)
    return {'labels': list(labels), 'hard': hard.tolist(), 'soft': soft.tolist(),
            'n_true': np.bincount(Y, minlength=K).tolist()}


def metrics_table(ev):
    """Rows (list of dicts) of the headline metrics from an `evaluate` result: one row for
    each level of scoring ('type', 'type_close' = degrees 1 to 3, 'degree')."""
    rows = []
    for lvl in ('type', 'type_close', 'degree'):
        if lvl in ev:
            m = ev[lvl]
            rows.append({'level': lvl, 'n': m['n'], 'log_score': m['log_score'],
                         'brier': m['brier'], 'top1': m['top1'], 'ece_top1': m['ece_top1']})
    return rows


def degree_table(ev):
    """Per-degree rows from an `evaluate` result: the expected and observed number of pairs,
    their ratio, one-vs-rest ECE, and recall (share of the true pairs of that degree whose
    most probable degree is right)."""
    labels = ev['degree_confusion']['labels']
    hard = np.asarray(ev['degree_confusion']['hard'])
    rows = []
    for q, lab in enumerate(labels):
        r = ev['degree_by_class'].get(lab)
        if r is None:
            continue
        n_true = hard[q].sum()
        rows.append({'degree': lab, 'expected': r['expected'], 'observed': r['observed'],
                     'ratio': r['expected'] / r['observed'] if r['observed'] else float('nan'),
                     'ece_ovr': r['ece'],
                     'recall': float(hard[q, q] / n_true) if n_true else float('nan'),
                     'precision': float(hard[q, q] / hard[:, q].sum())
                     if hard[:, q].sum() else float('nan')})
    return rows


# ---- layer 1 against the pedigree layer (task B6) ------------------------------------------

def mix(P, Q, eps):
    """The floored posterior $(1 - \\varepsilon) P + \\varepsilon Q$ (rows of P and Q sum to
    one): a pedigree posterior P mixed with the layer-1 posterior Q so that no type the
    pairwise evidence supports has probability 0."""
    return (1.0 - eps) * np.asarray(P) + eps * np.asarray(Q)


def within_degree(P_type, P_degree, codes):
    """The posterior that takes each pair's degree from `P_degree` and the split of a degree
    into its types from `P_type`: $P(R) = P_{\\text{degree}}(d(R))\\,
    P_{\\text{type}}(R \\mid d(R))$, with 'DS' and 'UN' degrees of their own. Where `P_type`
    gives a degree no mass, the split of `P_degree` is kept. With `P_type` the pedigree layer
    and `P_degree` layer 1 it isolates what the pedigree layer adds by resolving types within a
    degree."""
    P_type, P_degree = np.asarray(P_type, float), np.asarray(P_degree, float)
    deg = Pa.degree_labels(codes)
    out = np.empty_like(P_type)
    for d in np.unique(deg):
        k = deg == d
        st, sd = P_type[:, k].sum(axis=1), P_degree[:, k].sum(axis=1)
        split = np.where(st[:, None] > 0, P_type[:, k] / np.maximum(st, 1e-300)[:, None],
                         P_degree[:, k] / np.maximum(sd, 1e-300)[:, None])
        out[:, k] = sd[:, None] * split
    return out


def group_probs(P, codes, groups=None):
    """((n, G) probabilities, labels): P summed over the codes of each group present
    (default `TYPE_GROUPS`, orientation folded); a code in no group is added to 'UN'."""
    groups = TYPE_GROUPS if groups is None else groups
    col = {c: k for k, c in enumerate(codes)}
    labels = [g for g, cs in groups.items() if any(c in col for c in cs)]
    out = np.zeros((P.shape[0], len(labels)))
    used = set()
    for q, g in enumerate(labels):
        ks = [col[c] for c in groups[g] if c in col]
        used.update(ks)
        out[:, q] = P[:, ks].sum(axis=1)
    rest = [k for k in range(len(codes)) if k not in used]
    if rest and 'UN' in labels:
        out[:, labels.index('UN')] += P[:, rest].sum(axis=1)
    return out, labels


def _group_of(codes, groups):
    g_of = {}
    for g, cs in groups.items():
        for c in cs:
            g_of[c] = g
    return np.array([g_of.get(c, 'UN') for c in codes], dtype=object)


def compare_layers(posts, Y, codes, groups=None, floor=1e-300):
    """Layers compared on the same pairs.

    posts   {name: (n, K) posterior over `codes`} (e.g. {'layer1': ..., 'layer3': ...})
    Y       (n,) true column index (orientation as in the posteriors)

    Returns {'n', 'overall': {name: metrics at the type level}, 'degree': {name: metrics at the
    degree level}, 'by_type': {group: {'n', name: {...}}}, 'po_direction': ...}.  Per true
    group and layer: `log_type` the mean log probability of the true type, `log_degree` of the
    true degree, `log_within` of the type given the degree (their difference), `p_type` the
    mean probability of the true type, `top1` and `top1_degree` accuracy, `top1_within` the
    accuracy among the types of the true degree, and `n_zero` the pairs whose true type has
    probability below 1e-12 (a structure that rules the truth out).  Log probabilities are
    clipped at `floor` here and in `log_score_clip` of 'overall' and 'degree' ('log_score'
    there is `metrics`', clipped at 1e-300), so that a few pairs the model rules out do not
    hide everything else."""
    groups = TYPE_GROUPS if groups is None else groups
    Y = np.asarray(Y, dtype=np.int64)
    n = Y.size
    labels = [T.label(c) for c in codes]
    deg = Pa.degree_labels(codes).astype(str)
    gy = _group_of([codes[y] for y in Y], groups)
    ar = np.arange(n)
    dsame = deg[None, :] == deg[Y][:, None]          # (n, K) types of the true degree
    out = {'n': int(n), 'overall': {}, 'degree': {}, 'by_type': {}}
    per = {}
    for name, P in posts.items():
        P = np.asarray(P)
        pt = P[ar, Y]
        pd_ = np.where(dsame, P, 0.0).sum(axis=1)
        top = P.argmax(axis=1)
        within = np.where(dsame, P, -1.0).argmax(axis=1)
        per[name] = (pt, pd_, top, within)
        out['overall'][name] = {k: v for k, v in metrics(P, Y, labels).items()
                                if k != 'reliability'}
        out['overall'][name]['log_score_clip'] = float(np.log(np.clip(pt, floor, 1.0)).mean())
        dlab = Pa.degree_labels(codes)
        dl = Pa.degree_label_order(dlab)
        D = np.zeros((n, len(dl)))
        for k, g in enumerate(dl):
            D[:, k] = P[:, dlab == g].sum(axis=1)
        yd = np.array([dl.index(dlab[y]) for y in Y])
        out['degree'][name] = {k: v for k, v in metrics(D, yd, dl).items()
                               if k != 'reliability'}
        out['degree'][name]['log_score_clip'] = float(np.log(np.clip(D[ar, yd], floor,
                                                                    1.0)).mean())
    for g in list(groups) + ['all']:
        sel = np.ones(n, bool) if g == 'all' else gy == g
        if not sel.any():
            continue
        row = {'n': int(sel.sum())}
        for name, (pt, pd_, top, within) in per.items():
            lt = np.log(np.clip(pt[sel], floor, 1.0))
            ld = np.log(np.clip(pd_[sel], floor, 1.0))
            row[name] = {'log_type': float(lt.mean()), 'log_degree': float(ld.mean()),
                         'log_within': float((lt - ld).mean()), 'p_type': float(pt[sel].mean()),
                         'top1': float((top[sel] == Y[sel]).mean()),
                         'top1_degree': float((deg[top[sel]] == deg[Y[sel]]).mean()),
                         'top1_within': float((within[sel] == Y[sel]).mean()),
                         'n_zero': int((pt[sel] < 1e-12).sum())}
        out['by_type'][g] = row
    # parent-offspring direction: P(true direction | parent-offspring)
    col = {c: k for k, c in enumerate(codes)}
    po = [col[c] for c in ('u1v0a1', 'u0v1a1') if c in col]
    sel = np.isin(Y, po)
    if len(po) == 2 and sel.any():
        o = {'n': int(sel.sum())}
        for name, P in posts.items():
            P = np.asarray(P)
            pt = P[sel, Y[sel]]
            pp = P[sel][:, po].sum(axis=1)
            q = pt / np.maximum(pp, 1e-300)
            o[name] = {'mean_p_direction': float(q.mean()),
                       'right_direction': float((q > 0.5).mean())}
        out['po_direction'] = o
    return out
