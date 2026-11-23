#!/usr/bin/env python3
"""Build a FOCUS weight database (sqlite, the schema of pyfocus) from a FUSION weight
panel, applying the model-selection rules of `focus import ... fusion`:

  * per gene, the model with the best cross-validated R2 among the non-top1 models
    (top1 only if nothing else exists);
  * SNPs whose weight is (numerically) zero are not stored;
  * attributes cv.R2 and cv.R2.pval.

`focus import` additionally looks every gene up at mygene.info to attach an Ensembl id;
here the gene id of the panel is used (which is also what `focus import` falls back to),
so no network access or rpy2 is needed.

usage: make_focus_db.py PANEL(.npz or .pos) WEIGHTS_DIR OUT.db [--name N] [--tissue T] [--assay A]
       [--chr C[,C]]   (run with a Python that has pyfocus installed, to create the schema)
"""
import argparse
import os
import sqlite3
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fasttwas.panel import Panel  # noqa: E402
from fasttwas.focus import select_focus_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('panel'); ap.add_argument('weights_dir'); ap.add_argument('out')
ap.add_argument('--name', default='ref'); ap.add_argument('--tissue', default='tissue')
ap.add_argument('--assay', default='rnaseq'); ap.add_argument('--chr', default=None)
ap.add_argument('--ids', default=None,
                help='file with gene IDs: only these genes, model ids = line numbers.  For MA-FOCUS '
                     'pyfocus pairs the models of the per-ancestry databases by (gene, model id, tissue, '
                     'ref_name), so build them with the same --ids list, --name and --tissue.')
a = ap.parse_args()

if os.path.exists(a.out):
    os.remove(a.out)
import pyfocus  # noqa: E402
ssn = pyfocus.load_db(a.out)     # creates the tables
ssn.commit(); ssn.close()

panel = Panel(a.panel, a.weights_dir)
chroms = set(a.chr.split(',')) if a.chr else None
con = sqlite3.connect(a.out)
cur = con.cursor()
cur.execute('INSERT INTO refpanel (id, ref_name, tissue, assay) VALUES (1, ?, ?, ?)', (a.name, a.tissue, a.assay))
mid = 0
nmod = 0
idnum = {l.strip(): k + 1 for k, l in enumerate(open(a.ids))} if a.ids else None
wrows, arows, mrows, frows = [], [], [], []
for i in range(panel.n_genes):
    row = panel.pos.iloc[i]
    if chroms is not None and str(row['CHR']) not in chroms:
        continue
    if idnum is not None and row['ID'] not in idnum:
        continue
    g = panel.gene(i)
    sel = select_focus_model(g)
    if sel is None:
        continue
    method, w, r2, pval, keep = sel
    mid = mid + 1 if idnum is None else idnum[row['ID']]
    nmod += 1
    frows.append((mid, row['ID'], None, row['ID'], None, str(row['CHR']), int(float(row['P0'])), int(float(row['P1']))))
    mrows.append((mid, method, 1, mid))
    arows.append(('cv.R2', None if np.isnan(r2) else float(r2), mid))
    arows.append(('cv.R2.pval', None if np.isnan(pval) else float(pval), mid))
    for k in np.nonzero(keep)[0]:
        wrows.append((str(g.snp[k]), str(g.chr[k]), int(g.pos[k]), str(g.a1[k]), str(g.a2[k]), float(w[k]), None, mid))
cur.executemany('INSERT INTO molecularfeature (id, ens_gene_id, ens_tx_id, mol_name, type, chrom, tx_start, tx_stop) '
                'VALUES (?,?,?,?,?,?,?,?)', frows)
cur.executemany('INSERT INTO model (id, inference, ref_id, mol_id) VALUES (?,?,?,?)', mrows)
cur.executemany('INSERT INTO modelattribute (attr_name, value, model_id) VALUES (?,?,?)', arows)
cur.executemany('INSERT INTO weight (snp, chrom, pos, effect_allele, alt_allele, effect, std_error, model_id) '
                'VALUES (?,?,?,?,?,?,?,?)', wrows)
con.commit(); con.close()
print('wrote %s: %d models, %d weights' % (a.out, nmod, len(wrows)))
