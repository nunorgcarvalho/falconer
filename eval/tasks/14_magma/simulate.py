#!/usr/bin/env python3
"""Simulate GWAS summary statistics with known causal genes and enriched gene sets on the
genotypes of a reference panel (task 14; the simulation is described in task.md).

  z_t = sum_j delta_tj r_j  +  e_t

  e_t      null part: X'u / sqrt(n - 1) with u ~ N(0, I_n), X the standardised genotypes of the
           panel, drawn independently for every block of about 8 Mb (block boundaries are put
           between genes), so that cov(e) is exactly the panel's LD within a block and zero
           between blocks and between chromosomes;
  delta_tj shift of the Z-score of causal SNP j (uniform in --shift, random sign); r_j the
           panel's correlation of every SNP within 1 Mb with SNP j (zero beyond).

Causal SNPs (one or two) are drawn inside the body of each causal gene.  Causal genes of a
trait: a fraction --set-frac of the genes of --n-enriched randomly chosen gene sets, plus
--n-random genes drawn from all genes.  The last --n-null traits have no causal SNP at all.
A gene is 'null' for a trait when its body +- 50 kb does not come within 1 Mb of any causal
SNP of that trait (its statistics are then exactly null), 'near' otherwise unless 'causal'.

Outputs: DATA/<name>.sumstats.gz (SNP A1 A2 Z N), DATA/traits.txt; TRUTH/genes.tsv (trait gene
status), TRUTH/sets.tsv (trait set status: enriched | random | other), TRUTH/traits.tsv.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--bfile', required=True)
ap.add_argument('--gene-loc', required=True)
ap.add_argument('--sets', required=True, help='set file of the task (random sets are named RANDOM_*)')
ap.add_argument('--chr', nargs='+', default=None)
ap.add_argument('--prefix', default='sim')
ap.add_argument('--n-traits', type=int, required=True)
ap.add_argument('--n-null', type=int, default=0)
ap.add_argument('--n-enriched', type=int, default=3)
ap.add_argument('--set-frac', type=float, default=0.3)
ap.add_argument('--set-min', type=int, default=15, help='smallest gene set (genes with SNPs) that can be chosen as enriched')
ap.add_argument('--n-random', type=int, default=20)
ap.add_argument('--shift', default='3.5,5.5')
ap.add_argument('--n-gwas', default='40000,120000')
ap.add_argument('--n-sparse', type=int, default=0, help='this many traits (after the first ones) each lack a random 2%% of the SNPs')
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--data', required=True)
ap.add_argument('--truth', required=True)
ap.add_argument('--suite', required=True, help='repository root (for falconer.geno)')
a = ap.parse_args()
sys.path.insert(0, a.suite)
from falconer import geno  # noqa: E402

rng = np.random.default_rng(a.seed)
os.makedirs(a.data, exist_ok=True)
os.makedirs(a.truth, exist_ok=True)
bed = geno.Bed(a.bfile, mmap=True)
bim, n, T = bed.bim, bed.n, a.n_traits
chrs = [str(c) for c in (a.chr or sorted(bim.CHR.unique(), key=int))]
bim_chr, bp = bim.CHR.values, bim.BP.values.astype(np.int64)
loc = pd.read_csv(a.gene_loc, sep=r'\s+', header=None, dtype={0: str, 1: str}).iloc[:, :4]
loc.columns = ['gene', 'chr', 'start', 'stop']
loc = loc[loc.chr.isin(chrs)].reset_index(drop=True)
Z = np.full((bed.m, T), np.nan)
lo, hi = [float(x) for x in a.shift.split(',')]
nlo, nhi = [int(x) for x in a.n_gwas.split(',')]

# ---- null part, block by block
nblock = 0
for c in chrs:
    idx = np.flatnonzero(bim_chr == c)
    g = loc[loc.chr == c]
    pos = bp[idx]
    cuts = []
    covered = np.zeros(int(pos.max() // 1000) + 200, dtype=bool)          # 1 kb grid: inside a gene +- 50 kb
    for s, e in zip(g.start.values, g.stop.values):
        covered[max(0, (s - 50000) // 1000):(e + 50000) // 1000 + 1] = True
    for target in range(8000000, int(pos.max()), 8000000):
        w = np.arange(max(0, target // 1000 - 2000), min(len(covered), target // 1000 + 2000))
        free = w[~covered[w]]
        if len(free):
            cuts.append(int(free[np.argmin(np.abs(free - target // 1000))]) * 1000 + 500)
    edges = np.searchsorted(pos, [0] + cuts + [pos.max() + 1])
    for b0, b1 in zip(edges[:-1], edges[1:]):
        if b1 <= b0:
            continue
        U = rng.standard_normal((n, T))
        nblock += 1
        for s in range(b0, b1, 4000):
            cols = idx[s:min(s + 4000, b1)]
            X, mu, sd = bed.standardized(cols, mode=2, zero_mono=True, want_stats=True)
            z = X @ U / np.sqrt(n - 1.0)
            z[~(sd > 0)] = np.nan                                         # monomorphic in the panel: not reported
            Z[cols] = z
print('%d SNPs on %d chromosomes, %d independent noise blocks' % (int((~np.isnan(Z[:, 0])).sum()), len(chrs), nblock))

# ---- causal genes and SNPs
sets = {}
for line in open(a.sets):
    x = line.split()
    sets[x[0]] = [g for g in x[1:]]
gene_row = {g: i for i, g in enumerate(loc.gene.values)}
body_snps = {}
for c in chrs:
    idx = np.flatnonzero(bim_chr == c)
    ok = idx[~np.isnan(Z[idx, 0])]
    pos = bp[ok]
    for i in np.flatnonzero(loc.chr.values == c):
        l, r = np.searchsorted(pos, loc.start.values[i]), np.searchsorted(pos, loc.stop.values[i], 'right')
        if r > l:
            body_snps[i] = ok[l:r]
usable = np.array(sorted(body_snps))
cand_sets = [s for s, m in sets.items() if not s.startswith('RANDOM_') and a.set_min <= sum(gene_row.get(g, -1) in body_snps for g in m) <= 200]
gt, st, tt = [], [], []
for t in range(T):
    name = '%s%d' % (a.prefix, t + 1)
    null = t >= T - a.n_null
    N = int(rng.integers(nlo, nhi + 1))
    status = np.array(['null'] * len(loc), dtype=object)
    enriched, csnps = [], []
    if not null:
        causal = set(rng.choice(usable, size=min(a.n_random, len(usable)), replace=False).tolist())
        enriched = list(rng.choice(cand_sets, size=min(a.n_enriched, len(cand_sets)), replace=False))
        for s in enriched:
            mem = [gene_row[g] for g in sets[s] if gene_row.get(g, -1) in body_snps]
            causal |= set(rng.choice(mem, size=max(3, int(np.ceil(a.set_frac * len(mem)))), replace=False).tolist())
        for i in sorted(causal):
            for j in rng.choice(body_snps[i], size=min(len(body_snps[i]), int(rng.integers(1, 3))), replace=False):
                delta = rng.uniform(lo, hi) * rng.choice([-1.0, 1.0])
                csnps.append((int(j), delta))
        for j, delta in csnps:
            w = np.flatnonzero((bim_chr == bim_chr[j]) & (np.abs(bp - bp[j]) <= 1000000))
            w = w[~np.isnan(Z[w, t])]
            X = bed.standardized(np.append(w, j), mode=2, zero_mono=True)
            Z[w, t] += delta * (X[:-1] @ X[-1]) / (n - 1.0)
            near = (loc.chr.values == bim_chr[j]) & (loc.start.values - 50000 <= bp[j] + 1000000) & (loc.stop.values + 50000 >= bp[j] - 1000000)
            status[near] = 'near'
        status[sorted(causal)] = 'causal'
    gt.append(pd.DataFrame({'trait': name, 'gene': loc.gene.values, 'status': status}))
    st.append(pd.DataFrame({'trait': name, 'set': list(sets), 'status': ['enriched' if s in enriched else ('random' if s.startswith('RANDOM_') else 'other') for s in sets]}))
    keep = ~np.isnan(Z[:, t])
    sparse = (T - a.n_null - a.n_sparse) <= t < (T - a.n_null) if a.n_sparse else False
    if sparse:
        keep &= rng.random(bed.m) >= 0.02
    tt.append(dict(trait=name, N=N, null=int(null), causal_genes=int((status == 'causal').sum()), causal_snps=len(csnps),
                   enriched_sets=','.join(enriched), snps=int(keep.sum()), lacks_2pct_of_snps=int(bool(sparse))))
    pd.DataFrame({'SNP': bim.SNP.values[keep], 'A1': bim.A1.values[keep], 'A2': bim.A2.values[keep],
                  'Z': np.round(Z[keep, t], 5), 'N': N}).to_csv(os.path.join(a.data, name + '.sumstats.gz'), sep='\t', index=False)
    print(tt[-1])
pd.concat(gt).to_csv(os.path.join(a.truth, 'genes.tsv'), sep='\t', index=False)
pd.concat(st).to_csv(os.path.join(a.truth, 'sets.tsv'), sep='\t', index=False)
pd.DataFrame(tt).to_csv(os.path.join(a.truth, 'traits.tsv'), sep='\t', index=False)
