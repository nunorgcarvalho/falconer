#!/usr/bin/env python3
"""Compare two `fasttwas focus` tables of the same data (enumeration vs --finemap susie).
usage: compare_focus_modes.py ENUM.focus.tsv SUSIE.focus.tsv"""
import sys

import numpy as np
import pandas as pd

a, b = [pd.read_csv(f, sep='\t') for f in sys.argv[1:3]]
k = ['block', 'ens_gene_id', 'mol_name', 'tissue']
a, b = a.drop_duplicates(k), b.drop_duplicates(k)
m = a.merge(b, on=k, suffixes=('_enum', '_susie'))
m = m[m.ens_gene_id != 'NULL.MODEL']
x, y = m.pips_pop1_enum.values, m.pips_pop1_susie.values
print('%d gene models in %d regions; PIP correlation %.4f, mean |difference| %.4f; PIP > 0.5: both %d, enumeration only %d, '
      'susie only %d; genes in the 90%% set: enumeration %d, susie %d' % (
          len(m), m.block.nunique(), np.corrcoef(x, y)[0, 1], np.abs(x - y).mean(), ((x > .5) & (y > .5)).sum(),
          ((x > .5) & (y <= .5)).sum(), ((x <= .5) & (y > .5)).sum(), m.in_cred_set_pop1_enum.sum(), m.in_cred_set_pop1_susie.sum()))
nb = m.groupby('block').size()
print('genes per region: median %d, max %d' % (nb.median(), nb.max()))
