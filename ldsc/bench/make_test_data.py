#!/usr/bin/env python3
"""Small PLINK test set with MISSING genotypes plus annotation / filter files, cut from a
real reference panel, for the equivalence tests (tests the code paths that the 1000G
panel itself -- which has no missing calls -- does not exercise).

usage: make_test_data.py BFILE OUT_PREFIX [N_SNPS=6000] [SEED=1]
writes OUT.bed/.bim/.fam, OUT.annot.gz (CHR BP SNP CM + 6 annotations, binary and
continuous), OUT.thin.annot.gz, OUT.int.annot.gz (integer-only), OUT.cts (SNP, value),
OUT.keep (individuals), OUT.extract / OUT.print (SNPs)
"""
import sys

import numpy as np
import pandas as pd

bfile, out = sys.argv[1], sys.argv[2]
m = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
bim = pd.read_csv(bfile + '.bim', sep=r'\s+', header=None).iloc[:m]
fam = pd.read_csv(bfile + '.fam', sep=r'\s+', header=None)
n = len(fam)
bps = (n + 3) // 4
raw = np.fromfile(bfile + '.bed', dtype=np.uint8, count=3 + bps * m)
bed = raw[3:].reshape(m, bps).copy()
# missing calls: 30% of SNPs get between 1 call and 30% of calls set to missing (code 01)
for j in np.nonzero(rng.random(m) < 0.3)[0]:
    k = max(1, int(n * rng.choice([0.002, 0.01, 0.05, 0.3])))
    for i in rng.choice(n, k, replace=False):
        byte, sh = i // 4, 2 * (i % 4)
        bed[j, byte] = (bed[j, byte] & ~(3 << sh)) | (1 << sh)
with open(out + '.bed', 'wb') as f:
    f.write(bytes([0x6c, 0x1b, 0x01]))
    f.write(bed.tobytes())
bim.to_csv(out + '.bim', sep='\t', header=False, index=False)
fam.to_csv(out + '.fam', sep=' ', header=False, index=False)
ann = pd.DataFrame({'CHR': bim[0], 'BP': bim[3], 'SNP': bim[1], 'CM': bim[2]})
ann['base'] = 1
ann['dense'] = (rng.random(m) < 0.5).astype(int)
ann['sparse'] = (rng.random(m) < 0.02).astype(int)
seg = np.zeros(m, dtype=int)
for s in rng.choice(m, 20):
    seg[s:s + rng.integers(5, 80)] = 1
ann['segments'] = seg
ann['continuous'] = np.round(rng.normal(size=m), 6)
ann['rare_cont'] = np.where(rng.random(m) < 0.05, np.round(rng.uniform(0, 3, m), 3), 0)
ann.to_csv(out + '.annot.gz', sep='\t', index=False, compression='gzip')
ann.iloc[:, 4:].to_csv(out + '.thin.annot.gz', sep='\t', index=False, compression='gzip')
ann[['CHR', 'BP', 'SNP', 'CM', 'base', 'dense', 'sparse', 'segments']].to_csv(
    out + '.int.annot.gz', sep='\t', index=False, compression='gzip')
pd.DataFrame({'SNP': bim[1], 'V': np.round(rng.uniform(0, 1, m), 4)}).to_csv(
    out + '.cts', sep='\t', header=False, index=False)
fam.iloc[np.sort(rng.choice(n, int(n * 0.8), replace=False)), [1]].to_csv(
    out + '.keep', header=False, index=False)
bim.iloc[np.sort(rng.choice(m, m // 2, replace=False)), [1]].to_csv(out + '.extract', header=False, index=False)
bim.iloc[np.sort(rng.choice(m, m // 3, replace=False)), [1]].to_csv(out + '.print', header=False, index=False)
print('wrote', out, m, 'SNPs', n, 'individuals')
