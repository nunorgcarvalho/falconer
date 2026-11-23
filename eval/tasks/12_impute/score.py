#!/usr/bin/env python3
"""Task 12 (summary-statistics imputation): score imputed Z-scores against the hidden ones
(Track B) and, when a published-tool run is recorded, against RAISS (Track A)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lib'))
import evalcore as E  # noqa: E402

TOL_Z = 0.02       # Track A: |Z difference| of an imputed SNP, on the conditional-mean scale
TOL_R2 = 0.01      # Track A: |predicted r2 difference|
BINS = [0.6, 0.8, 0.9, 0.95, 1.0000001]

a = E.args('12_impute')
tdir = os.path.join(a.task_dir, 'truth', a.set)
traits = sorted(f[:-4] for f in os.listdir(tdir) if f.endswith('.tsv'))


def read(d, t):
    p = os.path.join(d, 'imp.%s.sumstats.gz' % t)
    if not os.path.exists(p):
        return None
    return pd.read_csv(p, sep='\t', dtype={'SNP': str, 'A1': str, 'A2': str})


def against_truth(t, sub):
    tr = pd.read_csv(os.path.join(tdir, t + '.tsv'), sep='\t', dtype={'SNP': str})
    if sub is None:
        return dict(hidden=int(len(tr)), imputed=0), None
    m = tr.merge(sub[sub.IMPUTED == 1], on='SNP', suffixes=('_true', ''))
    sign = np.where(m.A1.values == m.A1_true.values, 1.0, np.where(m.A1.values == m.A2_true.values, -1.0, np.nan))
    m = m[np.isfinite(sign)].assign(zt=lambda x: x.Z_true.values, zi=(m.Z.values * sign)[np.isfinite(sign)])
    out = dict(hidden=int(len(tr)), imputed=int(len(m)), coverage=float(len(m) / max(len(tr), 1)))
    if len(m) > 10:
        mu = m.zi.values * np.sqrt(m.R2.values)                      # conditional mean
        out.update(correlation=float(np.corrcoef(m.zi, m.zt)[0, 1]),
                   rmse=float(np.sqrt(np.mean((mu - m.zt.values) ** 2))),
                   slope=float(mu @ m.zt.values / (mu @ mu)), mean_r2=float(m.R2.mean()))
    return out, m[['zt', 'zi', 'R2']]


per, pooled, checks, common = {}, [], {}, []
ref_ok = os.path.abspath(a.reference) != os.path.abspath(a.submission) and \
    os.path.exists(os.path.join(a.reference, 'imp.%s.sumstats.gz' % traits[0]))
for t in traits:
    sub = read(a.submission, t)
    per[t], m = against_truth(t, sub)
    if m is not None:
        pooled.append(m)
    if ref_ok and sub is not None:
        ref = read(a.reference, t)
        r, s = ref[ref.IMPUTED == 1].set_index('SNP'), sub[sub.IMPUTED == 1].set_index('SNP')
        k = r.index.intersection(s.index)
        dz = np.abs(r.loc[k].Z * np.sqrt(r.loc[k].R2) - s.loc[k].Z * np.sqrt(s.loc[k].R2))
        dr = np.abs(r.loc[k].R2 - s.loc[k].R2)
        tr = pd.read_csv(os.path.join(tdir, t + '.tsv'), sep='\t', dtype={'SNP': str}).set_index('SNP')
        kk = k.intersection(tr.index)
        if len(kk):
            common.append(pd.DataFrame({'zt': tr.loc[kk].Z.values, 'sub': s.loc[kk].Z.values, 'ref': r.loc[kk].Z.values}))
        checks[t] = {'pass': bool(len(k) == len(r) == len(s) and dz.max() <= TOL_Z and dr.max() <= TOL_R2),
                     'imputed_reference': int(len(r)), 'imputed_submission': int(len(s)), 'in_both': int(len(k)),
                     'max_abs_diff_mean': float(dz.max()) if len(k) else None, 'max_abs_diff_r2': float(dr.max()) if len(k) else None}
head = {}
if pooled:
    m = pd.concat(pooled)
    mu = m.zi.values * np.sqrt(m.R2.values)
    hidden = sum(v['hidden'] for v in per.values())
    cal = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        x = m[(m.R2 >= lo) & (m.R2 < hi)]
        if len(x) > 50:
            cal.append(dict(r2_bin='%.2f-%.2f' % (lo, min(hi, 1.0)), snps=int(len(x)), predicted_r2=float(x.R2.mean()),
                            realised_r2=float(np.corrcoef(x.zi, x.zt)[0, 1] ** 2)))
    head = dict(coverage=round(len(m) / hidden, 4), correlation=round(float(np.corrcoef(m.zi, m.zt)[0, 1]), 4),
                rmse=round(float(np.sqrt(np.mean((mu - m.zt.values) ** 2))), 4),
                slope=round(float(mu @ m.zt.values / (mu @ mu)), 4),
                r2_calibration_error=round(float(np.mean([abs(c['predicted_r2'] - c['realised_r2']) for c in cal])), 4) if cal else None,
                complete=all(v['imputed'] > 0 for v in per.values()))
else:
    head = dict(complete=False)
acc = dict(headline=head, traits=per, r2_calibration=cal if pooled else None,
           note='hidden SNPs only; correlation is between the imputed and the hidden Z, rmse and slope are for the '
                'conditional mean Z * sqrt(R2), coverage is the fraction of hidden SNPs written with IMPUTED = 1')
if common:
    c = pd.concat(common)
    # hidden SNPs that both the submission and the published tool imputed: the like-for-like comparison
    # (alleles are the panel's in both, so no sign change is needed)
    acc['on_snps_imputed_by_both'] = dict(snps=int(len(c)), correlation_submission=float(np.corrcoef(c['sub'], c.zt)[0, 1]),
                                          correlation_published=float(np.corrcoef(c['ref'], c.zt)[0, 1]))
E.finish(a, equivalence=E.merge_checks(checks) if checks else None, accuracy=acc,
         notes=None if ref_ok else 'No published-tool recording for this set: truth-based scoring only.')
