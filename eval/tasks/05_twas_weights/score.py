#!/usr/bin/env python3
"""Task 05 (expression prediction weights).

Track A: the deterministic outputs of FUSION.compute_weights.R (heritability gate, h2, the
top1 / enet / blup weights and their cross-validated R2) reproduced within tolerance; the
lasso (random penalty in FUSION) is reported but does not count.
Track B: out-of-sample r2 between predicted expression and the true genetic value."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lib'))
import evalcore as E  # noqa: E402

sys.path.insert(0, os.path.join(E.EVAL, 'suite', 'twas'))
from fasttwas import plinkio  # noqa: E402

a = E.args('05_twas_weights')
BATCHES = {'dev': ['d1'], 'test': ['t1', 't2'], 'multi': ['m1']}[a.set]
DATA = os.path.join(E.EVAL, 'data', 'twas')
DET = ['top1', 'enet', 'blup']            # deterministic in FUSION: Track A
ALL = ['top1', 'lasso', 'enet', 'blup']
W_RTOL = 1e-3                              # max |w_sub - w_ref| / max |w_ref| per gene and model
CV_ATOL = 1e-3                             # cross-validated R2
HSQ_ATOL = 1e-3
GATE_BAND = (0.005, 0.02)                  # reference LRT P-values this close to the 0.01 gate may fall either side


def load(d, b):
    s, w = os.path.join(d, b + '.summary.tsv'), os.path.join(d, b + '.weights.tsv.gz')
    if not (os.path.exists(s) and os.path.exists(w)):
        return None, None
    return pd.read_csv(s, sep='\t').set_index('gene'), pd.read_csv(w, sep='\t')


def track_a(rs, rw, ss, sw):
    out = {}
    rg, sg = set(rs.index[rs.has_weights == 1]), set(ss.index[ss.has_weights == 1])
    band = set(rs.index[(rs.hsq_pv >= GATE_BAND[0]) & (rs.hsq_pv <= GATE_BAND[1])])
    wrong = sorted((rg ^ sg) - band)
    out['gate'] = dict(genes_reference=len(rg), genes_submission=len(sg), differ=len(rg ^ sg),
                       differ_outside_band=wrong[:20], **{'pass': not wrong})
    both = rs.index.intersection(ss.index)
    ok = rs.loc[both, 'hsq'].notna()
    d = (rs.loc[both, 'hsq'] - ss.loc[both, 'hsq'])[ok].abs()
    out['hsq'] = dict(genes=int(ok.sum()), max_abs_diff=float(d.max()) if len(d) else 0.0, mean_diff=float(
        (ss.loc[both, 'hsq'] - rs.loc[both, 'hsq'])[ok].mean()), outside_tolerance=int((~(d <= HSQ_ATOL)).sum()), atol=HSQ_ATOL)
    out['hsq']['pass'] = out['hsq']['outside_tolerance'] == 0
    common = sorted(rg & sg)
    R = {g: t.set_index('SNP') for g, t in rw.groupby('gene')}
    S = {g: t.set_index('SNP') for g, t in sw.groupby('gene')}
    for m in ALL:
        if m not in rw.columns:
            continue
        rel, cor, bad, snp_mismatch = [], [], 0, 0
        for g in common:
            r, s = R[g], S.get(g)
            if s is None or m not in s.columns or set(r.index) != set(s.index):
                snp_mismatch += 1
                bad += 1
                continue
            s = s.loc[r.index]
            y = s[m].values * np.where(s.A1.values == r.A1.values, 1.0, -1.0)
            x = r[m].values
            rel.append(np.abs(x - y).max() / max(np.abs(x).max(), 1e-300))
            cor.append(np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else float(np.allclose(x, y)))
            bad += rel[-1] > W_RTOL
        c = 'cv_r2_' + m
        dcv = (ss.loc[common, c] - rs.loc[common, c]) if c in ss.columns and c in rs.columns else pd.Series(np.nan, index=common)
        res = dict(genes=len(common), genes_outside_weight_tolerance=int(bad), snp_sets_differ=snp_mismatch,
                   max_rel_weight_diff=float(np.max(rel)) if rel else None,
                   median_weight_correlation=float(np.median(cor)) if cor else None,
                   min_weight_correlation=float(np.min(cor)) if cor else None,
                   cv_r2_reference=float(rs.loc[common, c].mean()) if c in rs.columns and common else None,
                   cv_r2_submission=float(ss.loc[common, c].mean()) if c in ss.columns and common else None,
                   cv_r2_max_abs_diff=float(dcv.abs().max()) if len(dcv) else None,
                   cv_r2_outside_tolerance=int((~(dcv.abs() <= CV_ATOL)).sum()), rtol=W_RTOL, cv_atol=CV_ATOL)
        res['pass'] = bool(bad == 0 and res['cv_r2_outside_tolerance'] == 0)
        if m not in DET:
            res['counts_for_track_A'] = False
        out[m] = res
    out['pass'] = bool(out['gate']['pass'] and out['hsq']['pass'] and all(out[m]['pass'] for m in DET if m in out))
    return out


def track_b(b, ss, sw):
    """per gene: r2 between prediction and true genetic value in the reference-panel samples
    that were not in the eQTL study; weights are applied to standardised genotypes"""
    tdir = os.path.join(a.task_dir, 'truth', a.set)
    genes = pd.read_csv(os.path.join(tdir, b + '.genes.tsv'), sep='\t').set_index('gene')
    truth = {g: t for g, t in pd.read_csv(os.path.join(tdir, b + '.truth_beta.tsv.gz'), sep='\t').groupby('gene')}
    S = {g: t for g, t in sw.groupby('gene')}
    beds, rows = {}, []
    for g in genes.index:
        c = int(genes.loc[g, 'chr'])
        if c not in beds:
            bed = plinkio.Bed(os.path.join(DATA, 'LDREF', '1000G.EUR.%d' % c))
            study = set(pd.read_csv(os.path.join(DATA, 'weights', b, 'study.%d.fam' % c), sep=r'\s+', header=None, dtype=str)[1])
            held = np.nonzero(~bed.fam['IID'].astype(str).isin(study).values)[0]
            beds[c] = (bed, held, {s: i for i, s in enumerate(bed.bim['SNP'])}, bed.bim['A1'].values)
        bed, held, where, a1 = beds[c]
        row = dict(gene=g, h2=genes.loc[g, 'h2'], has_weights=int(g in S), heritable=False)
        t = truth.get(g)
        if t is not None and genes.loc[g, 'h2'] > 0:
            cols = np.array([where[s] for s in t.SNP])
            gv = bed.dosage(cols, held) @ (t.beta.values * np.where(a1[cols] == t.A1.values, 1.0, -1.0))
            row['heritable'] = bool(gv.std() > 0)
        if row['heritable'] and g in S:
            w = S[g]
            w = w[w.SNP.isin(where)]
            cols = np.array([where[s] for s in w.SNP])
            sgn = np.where(a1[cols] == w.A1.values, 1.0, -1.0)
            Dm = bed.dosage(cols)
            sd = Dm.std(axis=0, ddof=1)
            Z = ((Dm - Dm.mean(axis=0)) / np.where(sd > 0, sd, 1.0))[held]
            for m in ALL:
                if m not in w.columns:
                    continue
                wm = np.nan_to_num(w[m].values) * sgn
                if m == 'top1':             # FUSION predicts with the single best SNP of top1
                    j = int(np.argmax(wm ** 2))
                    x = Z[:, j] * wm[j]
                else:
                    x = Z @ wm
                row['r2_' + m] = float(np.corrcoef(x, gv)[0, 1] ** 2) if x.std() > 0 else 0.0
            cv = {m: ss.loc[g, 'cv_r2_' + m] for m in ALL if 'cv_r2_' + m in ss.columns and g in ss.index
                  and np.isfinite(ss.loc[g, 'cv_r2_' + m]) and 'r2_' + m in row}
            row['best_model'] = max(cv, key=cv.get) if cv else next((m for m in ALL if 'r2_' + m in row), None)
            row['r2_best'] = row.get('r2_' + str(row['best_model']), 0.0)
        rows.append(row)
    return pd.DataFrame(rows), len(held)


checks, per_gene, missing = {}, [], []
for b in BATCHES:
    ss, sw = load(a.submission, b)
    if ss is None:
        checks[b] = {'pass': False, 'error': 'missing %s.summary.tsv / %s.weights.tsv.gz' % (b, b)}
        missing.append(b)
        continue
    rs, rw = load(a.reference, b)
    if rs is not None:
        checks[b] = track_a(rs, rw, ss, sw)
    t, nheld = track_b(b, ss, sw)
    t['batch'] = b
    per_gene.append(t)
acc = None
if per_gene:
    t = pd.concat(per_gene)
    t.to_csv(os.path.join(a.submission, 'accuracy_per_gene.tsv'), sep='\t', index=False, na_rep='NA')
    h = t[t.heritable]

    def summ(x):
        w = x[x.has_weights == 1]
        o = dict(heritable_genes=int(len(x)), with_weights=int(len(w)),
                 r2_best_all_heritable_genes=float(x.r2_best.fillna(0).sum() / max(len(x), 1)) if 'r2_best' in x else 0.0,
                 r2_best_genes_with_weights=float(w.r2_best.mean()) if len(w) else None)
        for m in ALL:
            if 'r2_' + m in w.columns:
                o['r2_' + m] = float(w['r2_' + m].mean())
        return o
    acc = dict(metric='mean squared correlation between predicted expression and the true genetic value in held-out '
                      'reference-panel samples; "best" = the model with the highest cross-validated R2 reported by the '
                      'submission; a heritable gene without weights counts as 0 in r2_best_all_heritable_genes',
               overall=summ(h), by_batch={b: summ(x) for b, x in h.groupby('batch')},
               null_genes=int((~t.heritable).sum()), null_genes_given_weights=int(((~t.heritable) & (t.has_weights == 1)).sum()),
               batches_missing=missing)
    o = acc['overall']
    acc['headline'] = dict(r2_best=round(o['r2_best_all_heritable_genes'], 4),
                           genes_with_weights='%d/%d' % (o['with_weights'], o['heritable_genes']),
                           **{'r2_' + m: round(o['r2_' + m], 4) for m in ALL if 'r2_' + m in o})
E.finish(a, equivalence=E.merge_checks(checks), accuracy=acc, steps=lambda label: label.split('.')[1],
         notes='Track A counts gate, h2, top1, enet and blup; lasso is informational (FUSION draws its penalty at random).')
