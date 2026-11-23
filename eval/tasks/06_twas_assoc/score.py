#!/usr/bin/env python3
"""Task 06 (TWAS association test and joint / conditional analysis).

Track A: every output table equal to FUSION's up to print rounding.
Track B: on the simulated GWAS, power for the causal genes and false-positive rate among
genes far from any causal gene, at the Bonferroni threshold of the panel."""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lib'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalcore as E  # noqa: E402
import printed  # noqa: E402

a = E.args('06_twas_assoc')
MULTI = a.set == 'multi'
REAL = {'dev': [17, 22], 'test': [19, 20, 21], 'multi': []}[a.set]
SIMC = {'dev': list(range(16, 23)), 'test': list(range(9, 16)), 'multi': [21, 22]}[a.set]
TRAITS = range(1, 51) if MULTI else range(1, 9)
STEM = 'sim50' if MULTI else 'sim'          # multi: 50 simulated traits x the real CMC panel
FAR = 2e6                      # "far from any causal gene": no causal gene of the trait within 2 Mb
DATA = os.path.join(E.EVAL, 'data', 'twas')

# ---- Track A
# the SNP with the largest |Z| is not unique when two SNPs have exactly the same Z (e.g. both imputed, in perfect LD)
TIES = {'BEST.GWAS.ID': 'BEST.GWAS.Z', 'EQTL.ID': 'EQTL.Z'}
checks = {}
for c in REAL:
    checks['PRAD.%d.dat' % c] = printed.compare(os.path.join(a.reference, 'PRAD.%d.dat' % c),
                                                os.path.join(a.submission, 'PRAD.%d.dat' % c), key='ID', ignore=('PANEL', 'FILE'), ties=TIES)
for t in TRAITS:
    for c in SIMC:
        f = '%s.%d.%d.dat' % (STEM, t, c)
        checks[f] = printed.compare(os.path.join(a.reference, f), os.path.join(a.submission, f), key='ID', ignore=('PANEL', 'FILE'), ties=TIES)
post = sorted(os.path.basename(p) for c in REAL for pat in ('joint_included.dat', 'joint_dropped.dat', 'loc_*.cond')
              for p in glob.glob(os.path.join(a.reference, 'PRAD.%d.%s' % (c, pat))))
for f in post:
    # each side runs on its own TWAS table, whose Z may differ by one printed unit: that moves
    # conditional statistics in the third significant digit
    checks[f] = printed.compare(os.path.join(a.reference, f), os.path.join(a.submission, f),
                                key='SNP' if f.endswith('.cond') else 'ID', ignore=('FILE',), ulp=1.0, rtol=5e-3)
extra = sorted(os.path.basename(p) for c in REAL for pat in ('joint_included.dat', 'joint_dropped.dat', 'loc_*.cond')
               for p in glob.glob(os.path.join(a.submission, 'PRAD.%d.%s' % (c, pat))) if os.path.basename(p) not in post)
eq = E.merge_checks(checks)
tot = lambda k: int(sum(v.get(k, 0) for v in checks.values()))      # noqa: E731
eq['summary'] = dict(files=len(checks), files_pass=int(sum(v.get('pass', False) for v in checks.values())), cells=tot('cells'),
                     cells_identical=tot('cells_identical'), cells_within_tolerance=tot('cells_within_tolerance'),
                     cells_outside_tolerance=tot('cells_outside_tolerance'), id_ties=tot('id_ties'), post_files_not_in_reference=extra)
if extra:
    eq['pass'] = False

# ---- Track B (no truth for the multi set: its traits were not simulated from this panel's genes)
acc = None
if not MULTI:
    tdir = os.path.join(a.task_dir, 'truth', a.set)
    truth = pd.read_csv(os.path.join(tdir, 'sim.truth.tsv'), sep='\t')
    coord = pd.read_csv(os.path.join(tdir, 'sim.genes.tsv'), sep='\t').set_index('gene')
    panel = pd.read_csv(os.path.join(DATA, 'panels', 'SIM.%s.pos' % a.set), sep='\t')
    thr = 0.05 / len(panel)
    rows, missing = [], 0
    for t in TRAITS:
        got = []
        for c in SIMC:
            p = os.path.join(a.submission, 'sim.%d.%d.dat' % (t, c))
            if os.path.exists(p) and os.path.getsize(p) > 0:
                got.append(pd.read_csv(p, sep='\t', usecols=['ID', 'TWAS.Z', 'TWAS.P']))
            else:
                missing += 1
        got = pd.concat(got).drop_duplicates('ID').set_index('ID') if got else pd.DataFrame(columns=['TWAS.Z', 'TWAS.P'])
        cz = truth[truth.trait == t]
        cgenes = set(cz.gene)
        cpos = [(coord.loc[g, 'chr'], 0.5 * (coord.loc[g, 'start'] + coord.loc[g, 'end'])) for g in cgenes]
        for r in panel.itertuples():
            mid = 0.5 * (r.P0 + r.P1)
            d = min([abs(mid - x) for ch, x in cpos if ch == r.CHR] or [np.inf])
            z = pd.to_numeric(got['TWAS.Z'].get(r.ID, np.nan), errors='coerce')
            p = pd.to_numeric(got['TWAS.P'].get(r.ID, np.nan), errors='coerce')
            rows.append((t, r.ID, 'causal' if r.ID in cgenes else ('far' if d > FAR else 'near'), z, p))
        for g in cgenes - set(panel.ID):
            rows.append((t, g, 'causal_not_in_panel', np.nan, np.nan))
    d = pd.DataFrame(rows, columns=['trait', 'gene', 'cls', 'z', 'p'])
    d['sig'] = d.p < thr
    d.to_csv(os.path.join(a.submission, 'accuracy_per_gene.tsv'), sep='\t', index=False, na_rep='NA')
    ca, far, near = d[d.cls == 'causal'], d[d.cls == 'far'], d[d.cls == 'near']
    acc = dict(threshold_p=thr, panel_genes=int(len(panel)), traits=len(TRAITS), tables_missing=missing,
               causal_pairs_simulated=int(len(truth)), causal_pairs_in_panel=int(len(ca)), causal_significant=int(ca.sig.sum()),
               power=float(ca.sig.mean()), mean_chisq_causal=float((ca.z ** 2).mean()),
               far_pairs=int(len(far)), far_significant=int(far.sig.sum()), false_positive_rate=float(far.sig.mean()),
               mean_chisq_far=float((far.z ** 2).mean()),
               near_pairs=int(len(near)), near_significant=int(near.sig.sum()), near_significant_rate=float(near.sig.mean()) if len(near) else None,
               tests_reported=int(d.p.notna().sum()),
               metric='causal = gene-trait pairs with a simulated effect of expression on the trait whose gene is in the panel; '
                      'far = non-causal panel genes with no causal gene of the trait within 2 Mb; significant = TWAS.P < 0.05 / panel genes')
    acc['headline'] = dict(power='%d/%d' % (acc['causal_significant'], acc['causal_pairs_in_panel']),
                           false_positive_rate=round(acc['false_positive_rate'], 4),
                           mean_chisq_causal=round(acc['mean_chisq_causal'], 1))
E.finish(a, equivalence=eq, accuracy=acc, steps=lambda label: 'assoc.sim' if label.startswith('assoc.sim') else '.'.join(label.split('.')[:2]),
         notes='multi: Track A and performance only (no simulation truth for these traits).' if MULTI else None)
