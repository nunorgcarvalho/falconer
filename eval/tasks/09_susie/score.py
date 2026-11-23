#!/usr/bin/env python3
"""Task 09 (SuSiE fine-mapping): compare a submission with susieR's output (Track A) and
score PIPs and credible sets against the simulated causal variants (Track B)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lib'))
import evalcore as E  # noqa: E402

PIP_ATOL = 1e-5          # absolute tolerance on every PIP
CS_ATOL = 1e-5           # absolute tolerance on coverage and purity of matched credible sets
PIP_BINS = [0.0, 0.01, 0.1, 0.5, 0.9, 1.0 + 1e-12]
NUM = ['coverage', 'min_abs_corr', 'mean_abs_corr', 'median_abs_corr']

a = E.args('09_susie')
tdir = os.path.join(a.task_dir, 'truth', a.set)
loci = pd.read_csv(os.path.join(tdir, 'loci.tsv'), sep='\t')
causal = pd.read_csv(os.path.join(tdir, 'causal.tsv'), sep='\t')
causal = causal[causal.in_data == 1]
ldc = pd.read_csv(os.path.join(tdir, 'ldclass.tsv.gz'), sep='\t')
ldclass = {l: dict(zip(g.SNP, g.ldclass)) for l, g in ldc.groupby('locus')}


def read(d, locus, what):
    f = os.path.join(d, locus + ('.pip.tsv.gz' if what == 'pip' else '.cs.tsv'))
    if not os.path.exists(f):
        return None
    return pd.read_csv(f, sep='\t', dtype={'variants': str, 'trait': str, 'cs': str} if what == 'cs' else None)


def sets_of(cs):
    """{trait: [(frozenset of variants, row), ...]}"""
    out = {}
    if cs is not None:
        for r in cs.itertuples(index=False):
            out.setdefault(r.trait, []).append((frozenset(str(r.variants).split(',')), r))
    return out


def compare_sets(locus, ref, sub, traits):
    """per fit: 'identical', 'equivalent' (same sets up to exchanging variants with identical
    genotypes in the LD panel) or 'different'; and the largest difference in coverage / purity
    between matched sets"""
    cl = ldclass[locus]
    res = dict(identical=0, equivalent=0, different=0, sets_reference=0, sets_submission=0, max_abs_diff=0.0, different_fits=[])
    R, S = sets_of(ref), sets_of(sub)
    for t in traits:
        r, s = R.get(t, []), list(S.get(t, []))
        res['sets_reference'] += len(r)
        res['sets_submission'] += len(s)
        status = 'identical' if len(r) == len(s) else 'different'
        for vs, row in r:
            k = next((i for i, (v2, _) in enumerate(s) if v2 == vs), None)
            if k is None:
                key = sorted(cl.get(v, v) for v in vs)
                k = next((i for i, (v2, _) in enumerate(s) if len(v2) == len(vs) and sorted(cl.get(v, v) for v in v2) == key), None)
                status = 'different' if k is None else ('equivalent' if status == 'identical' else status)
            if k is not None:
                row2 = s.pop(k)[1]
                d = max(abs(float(getattr(row, c)) - float(getattr(row2, c))) for c in NUM)
                res['max_abs_diff'] = max(res['max_abs_diff'], d if np.isfinite(d) else np.inf)
        res[status] += 1
        if status == 'different':
            res['different_fits'].append('%s/%s' % (locus, t))
    return res


checks, cs_tot = {}, None
pips, sets_rows, missing = [], [], []
for locus, group in zip(loci.locus, loci.group):
    rp, sp = read(a.reference, locus, 'pip'), read(a.submission, locus, 'pip')
    rc, sc = read(a.reference, locus, 'cs'), read(a.submission, locus, 'cs')
    if sp is None or sc is None:
        checks[locus + '.pip'] = {'pass': False, 'error': 'missing %s.pip.tsv.gz or %s.cs.tsv' % (locus, locus)}
        missing.append(locus)
        continue
    traits = [c for c in sp.columns if c != 'SNP']
    if rp is None or rc is None:
        checks[locus + '.pip'] = {'pass': False, 'error': 'no reference output for ' + locus}
    else:
        checks[locus + '.pip'] = E.compare_tables(rp, sp, 'SNP', rtol=0.0, atol=PIP_ATOL)
        c = compare_sets(locus, rc, sc, [c for c in rp.columns if c != 'SNP'])
        if cs_tot is None:
            cs_tot = c
        else:
            for k, v in c.items():
                cs_tot[k] = max(cs_tot[k], v) if k == 'max_abs_diff' else cs_tot[k] + v
    # Track B
    cz = {t: set(g.SNP) for t, g in causal[causal.locus == locus].groupby('trait')}
    S = sets_of(sc)
    for t in traits:
        cset = cz.get(t, set())
        is_c = sp.SNP.isin(cset).values
        pips.append(pd.DataFrame({'group': group, 'pip': sp[t].values, 'causal': is_c}))
        in_cs = set().union(*[v for v, _ in S.get(t, [])]) if S.get(t) else set()
        for v, _ in S.get(t, []):
            sets_rows.append(dict(group=group, kind='set', size=len(v), hit=bool(v & cset)))
        pip_t = dict(zip(sp.SNP, sp[t].values))
        for v in cset:
            sets_rows.append(dict(group=group, kind='causal', in_cs=v in in_cs, pip50=pip_t.get(v, 0.0) > 0.5))

if cs_tot is not None:
    cs_tot['atol'] = CS_ATOL
    cs_tot['pass'] = bool(cs_tot['different'] == 0 and cs_tot['max_abs_diff'] <= CS_ATOL)
    cs_tot['different_fits'] = cs_tot['different_fits'][:20]
    checks['credible_sets'] = cs_tot


def metrics(P, Srows):
    out = {}
    sets = [r for r in Srows if r['kind'] == 'set']
    cv = [r for r in Srows if r['kind'] == 'causal']
    out['n_sets'], out['n_causal'] = len(sets), len(cv)
    out['cs_coverage'] = float(np.mean([r['hit'] for r in sets])) if sets else float('nan')
    out['cs_power'] = float(np.mean([r['in_cs'] for r in cv])) if cv else float('nan')
    out['pip50_power'] = float(np.mean([r['pip50'] for r in cv])) if cv else float('nan')
    out['cs_mean_size'] = float(np.mean([r['size'] for r in sets])) if sets else float('nan')
    out['cs_median_size'] = float(np.median([r['size'] for r in sets])) if sets else float('nan')
    b = np.digitize(P.pip.values, PIP_BINS) - 1
    bins, num, den = [], 0.0, 0
    for k in range(len(PIP_BINS) - 1):
        m = b == k
        n = int(m.sum())
        row = dict(pip_from=PIP_BINS[k], pip_to=min(PIP_BINS[k + 1], 1.0), n=n,
                   mean_pip=float(P.pip.values[m].mean()) if n else None, fraction_causal=float(P.causal.values[m].mean()) if n else None)
        bins.append(row)
        if n and PIP_BINS[k] >= 0.1:
            num += n * abs(row['mean_pip'] - row['fraction_causal'])
            den += n
    out['pip_calibration_error'] = num / den if den else float('nan')
    hi = P.pip.values >= 0.9
    out['pip90_false_discoveries'] = float(1.0 - P.causal.values[hi].mean()) if hi.any() else float('nan')
    out['pip_bins'] = bins
    return out


accuracy = None
if pips:
    P = pd.concat(pips, ignore_index=True)
    allm = metrics(P, sets_rows)
    accuracy = dict(headline={k: round(allm[k], 4) for k in ('cs_coverage', 'cs_power', 'pip50_power', 'cs_mean_size',
                                                             'pip_calibration_error', 'pip90_false_discoveries')},
                    all=allm, by_group={g: metrics(P[P.group == g], [r for r in sets_rows if r['group'] == g]) for g in loci.group.unique()},
                    loci_missing=missing)
E.finish(a, equivalence=E.merge_checks(checks), accuracy=accuracy, steps=lambda label: label.split('.')[0],
         notes='Track A: every PIP within %g of susieR and every credible set identical or equivalent (see task.md). '
               'Performance steps: ld = building the dense LD matrix (published tool only), susie = the fits.' % PIP_ATOL)
