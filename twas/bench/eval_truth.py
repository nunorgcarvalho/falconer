#!/usr/bin/env python3
"""Out-of-sample accuracy of weight sets against the simulated truth.

For every gene with weights, the true genetic value g = G beta_true (G = allele dosages)
and the predictions Z w of every model are computed in samples that were NOT part of the
eQTL study (the samples of --bfile-chr that are not in --study-fam), and r2(Z w, g) is
reported: the fraction of the genetic component of expression that the model recovers.
Z = genotypes standardised in the whole panel, which is how FUSION applies weights (its
cross-validation and FUSION.assoc_test.R multiply wgt.matrix with scale()d genotypes).
Several weight runs of the same data can be given; genes present in all of them are compared.

usage: eval_truth.py --truth SIM/truth_beta.tsv.gz --genes SIM/genes.tsv --bfile-chr PANEL.
                     --study-fam SIM/study.1.fam  RUN_A [RUN_B ...]
       (RUN = directory with <gene>.wgt.RDat files)
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fasttwas import plinkio, rdata  # noqa: E402
from fasttwas.panel import _num  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--truth', required=True)
ap.add_argument('--genes', required=True)
ap.add_argument('--bfile-chr', required=True)
ap.add_argument('--study-fam', required=True)
ap.add_argument('runs', nargs='+')
a = ap.parse_args()

truth = pd.read_csv(a.truth, sep='\t')
truth = {g: d for g, d in truth.groupby('gene')}
genes = pd.read_csv(a.genes, sep='\t').set_index('gene')
study = set(pd.read_csv(a.study_fam, sep=r'\s+', header=None, dtype=str)[1])
runs = [r.rstrip('/') for r in a.runs]
ids = None
for r in runs:
    s = set(os.path.basename(f)[:-len('.wgt.RDat')] for f in glob.glob(os.path.join(r, '*.wgt.RDat')))
    ids = s if ids is None else ids & s
ids = sorted(i for i in ids if i in truth and i in genes.index)
beds = {}
acc = {}                                    # (run, model) -> list of r2 per gene
for g in ids:
    c = str(genes.loc[g, 'chr'])
    if c not in beds:
        bed = plinkio.Bed(a.bfile_chr + c)
        held = np.nonzero(~bed.fam['IID'].astype(str).isin(study).values)[0]
        beds[c] = (bed, held, {s: i for i, s in enumerate(bed.bim['SNP'])}, bed.bim['A1'].values)
    bed, held, where, a1 = beds[c]
    t = truth[g]
    cols = np.array([where[s] for s in t.SNP])
    sgn = np.where(a1[cols] == t.A1.values, 1.0, -1.0)
    gv = bed.dosage(cols, held) @ (t.beta.values * sgn)       # per-allele effects of A1
    if gv.std() == 0:
        continue
    for r in runs:
        d = rdata.load(os.path.join(r, g + '.wgt.RDat'))
        W = np.nan_to_num(_num(d['wgt.matrix']))
        snps = list(d['snps'].values())
        sid, wa1 = np.asarray(snps[1]).astype(str), np.asarray(snps[4]).astype(str)
        keep = np.array([s in where for s in sid])
        cols = np.array([where[s] for s in sid[keep]])
        sgn = np.where(a1[cols] == wa1[keep], 1.0, -1.0)
        D = bed.dosage(cols)                                  # all panel samples, missing -> mean
        sd = D.std(axis=0, ddof=1)
        Z = ((D - D.mean(axis=0)) / np.where(sd > 0, sd, 1.0))[held]
        P = Z @ (W[keep] * sgn[:, None])
        for k, m in enumerate(d['wgt.matrix'].colnames):
            x = P[:, k]
            if m == 'top1':                 # FUSION predicts with the single best SNP of top1
                j = int(np.argmax(W[keep, k] ** 2))
                x = Z[:, j] * (W[keep, k][j] * sgn[j])
            r2 = np.corrcoef(x, gv)[0, 1] ** 2 if x.std() > 0 else 0.0
            acc.setdefault((r, m), []).append(r2)
n_held = len(held)
print('%d genes with weights in all runs and a genetic signal; %d held-out samples' % (len(ids), n_held))
models = []
for (r, m) in acc:
    if m not in models:
        models.append(m)
print('mean r2 between prediction and true genetic value (held-out samples)')
print('%-40s' % 'run' + ''.join('%10s' % m for m in models))
for r in runs:
    print('%-40s' % os.path.basename(r) + ''.join('%10.4f' % np.mean(acc[(r, m)]) if (r, m) in acc else '%10s' % '-' for m in models))
if len(runs) > 1:
    print('per-gene correlation of r2 with the first run')
    for r in runs[1:]:
        print('%-40s' % os.path.basename(r) + ''.join(
            '%10.4f' % np.corrcoef(acc[(runs[0], m)], acc[(r, m)])[0, 1] if (r, m) in acc and (runs[0], m) in acc else '%10s' % '-' for m in models))
