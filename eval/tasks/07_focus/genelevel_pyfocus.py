#!/usr/bin/env python3
"""Gene-level FOCUS with the published code: for every region of a genelevel.<set>.npz file
(TWAS z-scores, correlation matrix of predicted expression, prior probability) compute the
posterior inclusion probabilities exactly as pyfocus.finemap.calculate_pips does - the same
prior chi-square (z' R^+ z by least squares), the same enumeration of gene sets of size
<= max_genes, pyfocus's own bayes_factor() - and the credible set of
pyfocus.finemap.add_credible_set (null model included).  Run with the Python that has pyfocus.

usage: genelevel_pyfocus.py IN.npz OUT.tsv
output: region gene pip in_cred_set    (gene = 0-based index within the region; -1 = null model)
"""
import sys
from itertools import chain, combinations

import numpy as np
import scipy.linalg as lin
from pyfocus.finemap import bayes_factor

d = np.load(sys.argv[1])
max_genes = int(d['max_genes'])
with open(sys.argv[2], 'w') as out:
    out.write('region\tgene\tpip\tin_cred_set\n')
    zall, Rall, off, ng = d['z'], d['R'], d['offset'].astype(np.int64), d['n_genes'].astype(np.int64)
    roff = np.concatenate([[0], np.cumsum(ng * ng)[:-1]])
    for r, rid in enumerate(d['region']):
        m = int(ng[r])
        z = zall[off[r]:off[r] + m]
        wcor = Rall[roff[r]:roff[r] + m * m].reshape(m, m)
        prior_prob = float(d['prior_prob'][r])
        solution, resid, rank_wcor, svs = lin.lstsq(wcor, z)
        prior_chisq = np.dot(z, solution)
        k = m if max_genes > m else max_genes
        pips = np.zeros(m)
        null_res = m * np.log(1 - prior_prob)
        marginal = null_res
        for subset in chain.from_iterable(combinations(range(m), n) for n in range(1, k + 1)):
            local_bf, local_prior = bayes_factor(z, subset, wcor, prior_chisq, prior_prob)
            local = local_bf + local_prior
            marginal = np.logaddexp(local, marginal)
            for idx in subset:
                pips[idx] = local if pips[idx] == 0 else np.logaddexp(pips[idx], local)
        pips = np.exp(pips - marginal)
        null_res = np.exp(null_res - marginal)
        p = np.concatenate([pips, [null_res]])
        order = np.argsort(-p, kind='stable')
        csum = np.cumsum(p[order] / p.sum())
        cs = np.zeros(m + 1, dtype=int)
        for i, v in zip(order, csum):
            cs[i] = 1
            if v >= 0.9:
                break
        for g in range(m + 1):
            out.write('%s\t%d\t%.8g\t%d\n' % (rid, g if g < m else -1, p[g], cs[g]))
