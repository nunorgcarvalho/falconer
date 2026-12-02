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
  and the age fit from the true pairs (`oracle_ages`).

Public names: evaluate, metrics, reliability_by_class, confusion, metrics_table,
degree_table, truth_classes, oracle_ages.
"""
import numpy as np

from . import pairs as Pa
from . import types as T

__all__ = ['evaluate', 'metrics', 'reliability_by_class', 'confusion', 'metrics_table',
           'degree_table', 'truth_classes', 'scored_truth', 'oracle_ages', 'THIRD', 'SECOND']

THIRD = {'1C': ['u2v2a2'], 'HAV': ['u2v1a1', 'u1v2a1'], 'GAV': ['u3v1a2', 'u1v3a2'],
         'GGP': ['u3v0a1', 'u0v3a1']}
SECOND = {'HS': ['u1v1a1'], 'GP': ['u2v0a1', 'u0v2a1'], 'AV': ['u2v1a2', 'u1v2a2'],
          'DFC': ['u2v2a4']}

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


def truth_classes(truth, d_max):
    """The scored class of each listed pair's true type."""
    return np.array([Pa.truth_class(c, d, d_max) for c, d in zip(truth['code'],
                                                                  truth['degree'])])


def scored_truth(truth, d_max):
    """`truth_classes` with complex ('CX') pairs assigned by their pedigree kinship: degree
    4 to `d_max` to that degree class, anything more distant to 'UN', and a close complex
    pair left as 'CX' (not scored)."""
    tc = truth_classes(truth, d_max)
    kin = np.asarray(truth['kinship'])
    for q in np.flatnonzero(tc == 'CX'):
        d = T.degree_of_kinship(kin[q])
        if d is None or d > d_max:
            tc[q] = 'UN'
        elif d >= 4:
            tc[q] = T.degree_class(d)
    return tc


def oracle_ages(res, truth, d_max):
    """The age parameters `learn` would fit from the true parent-offspring and full-sibling
    pairs of the cohort (the same likelihood and prior): what the age fit can reach when the
    pair types are known, so a gap from the realized values that remains here is the
    simulator's, not the inference's."""
    from dataclasses import replace
    from . import ages as A, learn as Le
    tc = truth_classes(truth, d_max)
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
    tc = scored_truth(truth, d_max)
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
    ydeg = np.array([dl.index('UN') if deg[y] < 0 else dl.index(str(deg[y])) for y in Y])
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
