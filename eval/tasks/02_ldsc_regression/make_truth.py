#!/usr/bin/env python3
"""Truth of the quantities LD Score regression estimates, for traits simulated by
suite/ldsc/sim/simulate_sumstats.py (called by setup/stage_ldsc_family.sh sim02).

The simulator draws effects on all reference SNPs with E[beta_j^2] proportional to
w_j = [2p(1-p)]^(1+alpha) * prod(fold of the enriched annotations containing j), scaled so
that the sum over all SNPs is the trait's h2.  LDSC (with .l2.M_5_50) estimates the
heritability of SNPs with minor-allele frequency > 5%, so the truth it is compared with is

    h2_common      = h2 * sum_{MAF>5%} w / sum_all w
    prop_h2(c)     = sum_{MAF>5%} w a_c / sum_{MAF>5%} w          (annotation c)
    enrichment(c)  = prop_h2(c) / (sum_{MAF>5%} a_c / M_5_50)

(expected values over the random choice of causal SNPs).  Causal SNPs are nested between
traits (SNP j is causal for trait t when u_j < p_causal_t) and their effects have
correlation Rg, so the genetic correlation of traits i and j is

    rg(i, j) = Rg[i, j] * sqrt(min(p_i, p_j) / max(p_i, p_j)).

Writes <truth>.h2.tsv, <truth>.enrichment.tsv, <truth>.rg.tsv next to <truth>.truth.tsv.
"""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--frq-chr', required=True)
ap.add_argument('--annot-chr', required=True)
ap.add_argument('--truth', required=True, help='prefix of the simulator outputs (.truth.tsv, .truth_rg.tsv)')
ap.add_argument('--alpha', type=float, required=True)
ap.add_argument('--enrich', default='')
ap.add_argument('--n-traits', type=int, default=0, help='keep the first N traits (0 = all)')
a = ap.parse_args()
enrich = {x.split(':')[0]: float(x.split(':')[1]) for x in a.enrich.split(',') if x}

tot = totc = mc = 0.0
num = den = None
names = None
for c in range(1, 23):
    frq = pd.read_csv('%s%d.frq' % (a.frq_chr, c), sep=r'\s+', usecols=['SNP', 'MAF'])
    ann = pd.read_csv('%s%d.annot.gz' % (a.annot_chr, c), sep='\t')
    if not (ann.SNP.values == frq.SNP.values).all():
        raise SystemExit('annot and frq differ on chr%d' % c)
    maf = np.minimum(frq.MAF.values, 1 - frq.MAF.values)
    A = ann.iloc[:, 4:]
    if names is None:
        names = list(A.columns)
        num, den = np.zeros(len(names)), np.zeros(len(names))
    w = np.power(2 * maf * (1 - maf), 1.0 + a.alpha)
    w[maf <= 0] = 0.0                                  # monomorphic SNPs are not simulated
    for nm, fold in enrich.items():
        w = w * np.where(ann[nm].values > 0, fold, 1.0)
    com = maf > 0.05
    tot += w.sum()
    totc += w[com].sum()
    mc += com.sum()
    Av = A.values[com].astype(float)
    num += (Av * w[com][:, None]).sum(axis=0)
    den += Av.sum(axis=0)
    print('chr%d done' % c, flush=True)

frac = totc / tot
t = pd.read_csv(a.truth + '.truth.tsv', sep='\t')
Rg = pd.read_csv(a.truth + '.truth_rg.tsv', sep='\t', header=None).values
Ce = pd.read_csv(a.truth + '.truth_intercepts.tsv', sep='\t', header=None).values
if a.n_traits:
    t = t.iloc[:a.n_traits]
t['trait'] = ['sim.%d' % k for k in t.trait]
t['h2_common'] = t.h2 * frac
t[['trait', 'h2', 'h2_common', 'N', 'p_causal', 'frac_missing', 'alleles_flipped']].to_csv(
    a.truth + '.h2.tsv', sep='\t', index=False)
e = pd.DataFrame({'Category': names, 'prop_snps': den / mc, 'prop_h2': num / totc})
e['enrichment'] = e.prop_h2 / e.prop_snps
e['simulated_fold'] = [enrich.get(n, np.nan) for n in names]
e.to_csv(a.truth + '.enrichment.tsv', sep='\t', index=False)
rows = []
p = t.p_causal.values
for i in range(len(t)):
    for j in range(len(t)):
        if i != j:
            rows.append((t.trait[i], t.trait[j], Rg[i, j] * np.sqrt(min(p[i], p[j]) / max(p[i], p[j])), Rg[i, j], Ce[i, j]))
pd.DataFrame(rows, columns=['p1', 'p2', 'rg', 'rg_of_shared_causal_effects', 'noise_correlation']).to_csv(
    a.truth + '.rg.tsv', sep='\t', index=False)
print('fraction of h2 in SNPs with MAF > 5%%: %.4f' % frac)
print(e[e.simulated_fold.notnull()].to_string())
