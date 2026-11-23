#!/usr/bin/env python3
"""Simulate one set of the SMR task: eQTL summary data (BESD), GWAS (.ma) and the truth, on
real genotypes with known causal structure.

usage: simulate_smr.py --suite REPO --bfile PANEL.@ --chr 22 21 --genes GENES.tsv --seed 1 \\
           --traits 6 [--patterns 20:1,10:0.9] [--split] --data DIR --truth DIR

Genotypes.  X = standardised genotypes of the study sample: all individuals of the panel,
or with --split a random half of them, the other half being written as the reference panel
that the tools get (then the LD of the summary statistics and of the reference differ as
two samples of ~245 people do).  Summary statistics are drawn so that their LD is that of
the study sample:

    z = sqrt(N) * R_local b + X'e / sqrt(n),    e ~ N(0, I_n),   R = X'X / n

"R_local": the signal of a causal variant is spread to SNPs within --band kb only (LD from
the sample, zero beyond); the noise has the sample's full LD.  Without this the chance
long-range correlations of a few hundred people carry strong trait signals across the
chromosome and no gene is null.

Genes (probes): protein-coding genes of the chromosomes (GENES.tsv: chr, tss, name), cis
SNPs within --cis kb of the TSS.  A fraction --p-eqtl of the genes has a cis-eQTL: one
causal variant (70%) or two (30%) drawn among the cis SNPs with MAF >= 5%, cis-heritability
uniform in --h2; the others are pure noise.  eQTL sample size --n-eqtl.

Traits.  For every trait, genes with an eQTL are visited in random order and made "active"
when their causal variant is at least --spacing kb from every causal variant already
chosen for the trait; active genes alternate between two classes:
    causal    the trait is affected through expression: every eQTL variant of the gene has
              the trait effect alpha x (its effect on expression); alpha^2 x h2 = q2
    linkage   one other variant, in LD with the gene's main eQTL variant (--ld-range r2),
              that is not an eQTL of the gene, affects the trait with variance q2
q2 is uniform in --q2, GWAS sample size log-uniform in --n-gwas.  Every other gene with an
eQTL is, for that trait,
    null      if all its eQTL variants are more than 2 x band from every causal variant of
              the trait (its statistics carry no trait signal at all), or
    near      otherwise (a causal variant of another gene is nearby: realistic, not scored
              in the headline numbers).

File realism: the eQTL effect allele is the panel's second allele for 30% of the SNPs and
each GWAS reports the other allele for 30%; per-allele effects and standard errors are
derived from z, N and the study-sample frequency (se = 1 / sqrt(2 f (1 - f) (N + z^2)));
BESD values are single precision as in real files.  --patterns COUNT:FRACTION,... makes
groups of traits that report the same random FRACTION of the SNPs.

Output
  DATA/eqtl.{besd,esi,epi}   sparse BESD (the .esi has the study-sample frequency)
  DATA/ref.{bed,bim,fam}     reference panel of the set (all chromosomes merged)
  DATA/gwas/<trait>.ma, DATA/traits.txt
  TRUTH/genes.tsv            probe chr bp n_cis has_eqtl h2 causal_snps
  TRUTH/pairs.tsv            trait probe class q2 r2 trait_snp     (genes with an eQTL)
  TRUTH/traits.tsv           trait N n_snps pattern
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--suite', required=True)
ap.add_argument('--bfile', required=True)
ap.add_argument('--chr', nargs='+', required=True)
ap.add_argument('--genes', required=True)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--traits', type=int, default=6)
ap.add_argument('--patterns', default=None)
ap.add_argument('--split', action='store_true')
ap.add_argument('--cis', type=int, default=1000)
ap.add_argument('--band', type=int, default=500)
ap.add_argument('--spacing', type=int, default=3000)
ap.add_argument('--p-eqtl', type=float, default=0.7)
ap.add_argument('--h2', default='0.03,0.25')
ap.add_argument('--q2', default='1e-4,6e-4')
ap.add_argument('--n-eqtl', type=int, default=1000)
ap.add_argument('--n-gwas', default='50000,300000')
ap.add_argument('--ld-range', default='0.3,0.9')
ap.add_argument('--max-genes', type=int, default=0)
ap.add_argument('--prefix', default='sim')
ap.add_argument('--data', required=True)
ap.add_argument('--truth', required=True)
a = ap.parse_args()
sys.path.insert(0, a.suite)
from falconer import geno, smr as S  # noqa: E402

rng = np.random.default_rng(a.seed)
rr = lambda spec: [float(v) for v in spec.split(',')]  # noqa: E731
os.makedirs(os.path.join(a.data, 'gwas'), exist_ok=True)
os.makedirs(a.truth, exist_ok=True)
T = a.traits
pat = [(T, 1.0)] if not a.patterns else [(int(c), float(f)) for c, f in (p.split(':') for p in a.patterns.split(','))]
assert sum(c for c, _ in pat) == T
pattern = np.repeat(np.arange(len(pat)), [c for c, _ in pat])
names = ['%s%d' % (a.prefix, t + 1) for t in range(T)]
Ng = np.round(np.exp(rng.uniform(*np.log(rr(a.n_gwas)), T)))
genes = pd.read_csv(a.genes, sep=r'\s+', header=None, names=['chr', 'tss', 'name'], dtype={'chr': str})
cis, band, spacing = a.cis * 1000, a.band * 1000, a.spacing * 1000


def pack(G):
    """dosages of A1 (m x n, integers 0..2) -> .bed bytes"""
    m, n = G.shape
    code = np.array([3, 2, 0], dtype=np.uint8)[G.astype(np.int8)]
    pad = np.zeros((m, (n + 3) // 4 * 4), dtype=np.uint8)
    pad[:, :n] = code
    return (pad[:, 0::4] | (pad[:, 1::4] << 2) | (pad[:, 2::4] << 4) | (pad[:, 3::4] << 6)).tobytes()


esi_parts, epi_rows, entries, gene_rows, pair_rows = [], [], [], [], []
ma_parts = [[] for _ in range(T)]
snp_off = 0
bedf = open(os.path.join(a.data, 'ref.bed'), 'wb')
bedf.write(bytes([0x6c, 0x1b, 1]))
bimf = open(os.path.join(a.data, 'ref.bim'), 'w')
study = ref_rows = None
for c in a.chr:
    bed = geno.Bed(a.bfile.replace('@', c))
    if bed.fam is not None and study is None:
        n_all = bed.n
        if a.split:
            perm = rng.permutation(n_all)
            study, ref_rows = np.sort(perm[:(n_all + 1) // 2]), np.sort(perm[(n_all + 1) // 2:])
        else:
            study = ref_rows = np.arange(n_all)
        bed.fam.iloc[ref_rows].to_csv(os.path.join(a.data, 'ref.fam'), sep=' ', header=False, index=False)
    n = len(study)
    bim = bed.bim
    allc = np.arange(bed.m)
    raw = bed.standardized(allc, rows=ref_rows, mode=-1)                  # reference half, raw calls
    ok_ref = (raw >= 0).all(axis=1) & (raw.std(axis=1) > 0)
    X, mu, sd = bed.standardized(allc, rows=study, mode=2, zero_mono=True, want_stats=True)
    keep = np.flatnonzero((sd > 0) & ok_ref & ~bim['SNP'].duplicated().values)
    bedf.write(pack(raw[keep]))
    del raw
    X = np.ascontiguousarray(X[keep], dtype=np.float32)
    f1 = mu[keep] / 2.0                                                   # study frequency of the panel's A1
    bp = bim['BP'].values[keep].astype(np.int64)
    snp, b1, b2 = bim['SNP'].values[keep], bim['A1'].values[keep], bim['A2'].values[keep]
    for s, p, x, y in zip(snp, bp, b1, b2):
        bimf.write('%s\t%s\t0\t%d\t%s\t%s\n' % (c, s, p, x, y))
    m = len(keep)
    eswap = rng.random(m) < 0.3                                           # eQTL effect allele = panel A2
    esi_parts.append(pd.DataFrame({'chr': c, 'SNP': snp, 'bp': bp, 'A1': np.where(eswap, b2, b1), 'A2': np.where(eswap, b1, b2),
                                   'freq': np.where(eswap, 1 - f1, f1)}))
    sdg = np.sqrt(2 * f1 * (1 - f1))
    maf = np.minimum(f1, 1 - f1)
    gz = np.zeros((T, m))                                                 # trait signal
    for t in range(T):
        gz[t] = X @ rng.standard_normal(n).astype(np.float32) / np.sqrt(n)

    def spread(j, scale):
        """sqrt(N) b r for the SNPs within the band of causal SNP j"""
        lo, hi = np.searchsorted(bp, bp[j] - band), np.searchsorted(bp, bp[j] + band, side='right')
        return lo, hi, scale * (X[lo:hi] @ X[j]) / n
    gc = genes[genes.chr == c].drop_duplicates('name').sort_values('tss')
    if a.max_genes:
        gc = gc.iloc[np.sort(rng.choice(len(gc), min(a.max_genes, len(gc)), replace=False))]
    info = []
    for g in gc.itertuples():
        lo, hi = np.searchsorted(bp, g.tss - cis), np.searchsorted(bp, g.tss + cis, side='right')
        if hi - lo < 50:
            continue
        idx = np.arange(lo, hi)
        z = X[lo:hi] @ rng.standard_normal(n).astype(np.float32) / np.sqrt(n)
        z = z.astype(np.float64)
        causal, beta, h2 = [], [], 0.0
        common = idx[maf[lo:hi] >= 0.05]
        if rng.random() < a.p_eqtl and len(common) > 10:
            h2 = rng.uniform(*rr(a.h2))
            k = 1 if rng.random() < 0.7 else 2
            causal = list(rng.choice(common, k, replace=False))
            w = np.array([1.0] if k == 1 else [0.7, 0.3])
            beta = list(np.sqrt(h2 * w) * rng.choice([-1.0, 1.0], k))
            for j, bj in zip(causal, beta):
                z += np.sqrt(a.n_eqtl) * bj * (X[lo:hi] @ X[j]).astype(np.float64) / n
        se = 1.0 / (sdg[lo:hi] * np.sqrt(a.n_eqtl + z * z))
        b = np.where(eswap[lo:hi], -z, z) * se
        entries.append((idx + snp_off, b.astype(np.float32), se.astype(np.float32)))
        epi_rows.append((c, g.name, g.tss, g.name))
        gene_rows.append((g.name, c, g.tss, hi - lo, int(len(causal) > 0), h2, ','.join(snp[j] for j in causal)))
        info.append((g.name, causal, beta, h2))
    with_eqtl = [x for x in info if x[1]]
    for t in range(T):
        placed, cls, k = [], {}, 0
        for gi in rng.permutation(len(with_eqtl)):
            name, causal, beta, h2 = with_eqtl[gi]
            j0 = causal[0]
            if any(abs(bp[j0] - bp[q]) < spacing for q in placed):
                continue
            q2 = rng.uniform(*rr(a.q2))
            kind = 'causal' if k % 2 == 0 else 'linkage'
            tj, r2 = j0, 1.0
            if kind == 'linkage':
                lo, hi = np.searchsorted(bp, bp[j0] - band), np.searchsorted(bp, bp[j0] + band, side='right')
                r2v = ((X[lo:hi] @ X[j0]) / n) ** 2
                lr = rr(a.ld_range)
                cand = np.flatnonzero((r2v >= lr[0]) & (r2v < lr[1])) + lo
                cand = cand[~np.isin(cand, causal)]
                if len(cand) == 0:
                    kind = 'causal'
                else:
                    tj = int(rng.choice(cand))
                    r2 = float(r2v[tj - lo])
            if kind == 'causal':
                alpha = np.sqrt(q2 / h2) * rng.choice([-1.0, 1.0])
                for j, bj in zip(causal, beta):
                    lo, hi, v = spread(j, np.sqrt(Ng[t]) * alpha * bj)
                    gz[t, lo:hi] += v
                placed += causal
            else:
                lo, hi, v = spread(tj, np.sqrt(Ng[t] * q2) * rng.choice([-1.0, 1.0]))
                gz[t, lo:hi] += v
                placed.append(tj)
            cls[name] = (kind, q2, r2, snp[tj])
            k += 1
        pb = bp[np.array(placed, dtype=np.int64)] if placed else np.zeros(0)
        for name, causal, beta, h2 in with_eqtl:
            if name in cls:
                pair_rows.append((names[t], name) + cls[name])
            else:
                far = all(np.all(np.abs(pb - bp[j]) > 2 * band) for j in causal)
                pair_rows.append((names[t], name, 'null' if far else 'near', 0.0, np.nan, ''))
        zt = gz[t]
        gswap = rng.random(m) < 0.3
        se = 1.0 / (sdg * np.sqrt(Ng[t] + zt * zt))
        ma_parts[t].append(pd.DataFrame({'SNP': snp, 'A1': np.where(gswap, b2, b1), 'A2': np.where(gswap, b1, b2),
                                         'freq': np.round(np.where(gswap, 1 - f1, f1), 6), 'b': np.where(gswap, -zt, zt) * se,
                                         'se': se, 'p': S.pchisq1(zt * zt), 'n': int(Ng[t])}))
    snp_off += m
    print('chr%s: %d SNPs, %d probes (%d with an eQTL)' % (c, m, len(info), len(with_eqtl)), flush=True)
bedf.close()
bimf.close()
esi = pd.concat(esi_parts, ignore_index=True)
epi = pd.DataFrame(epi_rows, columns=['chr', 'probe', 'bp', 'gene'])
S.write_besd(os.path.join(a.data, 'eqtl'), esi, epi, entries, sample_size=a.n_eqtl)
pd.DataFrame(gene_rows, columns=['probe', 'chr', 'bp', 'n_cis', 'has_eqtl', 'h2', 'causal_snps']).to_csv(
    os.path.join(a.truth, 'genes.tsv'), sep='\t', index=False)
pd.DataFrame(pair_rows, columns=['trait', 'probe', 'class', 'q2', 'r2', 'trait_snp']).to_csv(
    os.path.join(a.truth, 'pairs.tsv'), sep='\t', index=False)
rows = []
for t in range(T):
    d = pd.concat(ma_parts[t], ignore_index=True)
    frac = pat[pattern[t]][1]
    if frac < 1:                                    # the SNPs this group of traits reports
        d = d[np.random.default_rng(a.seed * 1000 + pattern[t]).random(len(d)) < frac]
    d.to_csv(os.path.join(a.data, 'gwas', names[t] + '.ma'), sep='\t', index=False, float_format='%.8g')
    rows.append((names[t], int(Ng[t]), len(d), int(pattern[t])))
pd.DataFrame(rows, columns=['trait', 'N', 'n_snps', 'pattern']).to_csv(os.path.join(a.truth, 'traits.tsv'), sep='\t', index=False)
with open(os.path.join(a.data, 'traits.txt'), 'w') as f:
    f.write('\n'.join(names) + '\n')
pr = pd.DataFrame(pair_rows, columns=['trait', 'probe', 'class', 'q2', 'r2', 'trait_snp'])
print('%d probes, %d SNPs, %d BESD entries; pairs: %s' % (len(epi), len(esi), sum(len(e[0]) for e in entries),
                                                         pr['class'].value_counts().to_dict()))
