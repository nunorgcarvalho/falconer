#!/usr/bin/env python3
"""
Simulate GWAS summary statistics of traits that are partly mediated by gene expression,
for testing a TWAS / fine-mapping pipeline end to end.

Genotypes X (n individuals of a reference panel, standardised) play the role of the GWAS
sample, so the association statistics have exactly the LD of the panel:

    g_t  = sum_{causal genes} alpha_gt * E_g  +  X b_t          (genetic value of trait t)
    z_t  = sqrt(N_t) * X'g_t / n  +  sqrt(1 - h2) * X'e_t / sqrt(n),   e_t ~ N(0, I_n)

where E_g = X_cis beta_g is the genetically regulated expression of gene g computed from
the TRUE eQTL effects of an expression simulation (sim/simulate_expression.py), a few
genes per trait are causal (alpha != 0) and b_t is a sparse polygenic background.  Nearby
non-causal genes are therefore associated through LD and shared eQTLs, as in real data.

File realism: per-trait missing SNPs, a fraction of SNPs reported for the other allele
(sign of Z changed), varying per-SNP N.

Output: OUT.<t>.sumstats.gz (CHR SNP BP A1 A2 Z N), OUT.truth.tsv (trait gene alpha),
OUT.traits.tsv (trait N h2_expr h2_bg file).

For a second ancestry run the script on that panel / expression simulation with
--causal-from OUT.truth.tsv of the first run: the same genes are causal, with the same
effects of expression on the trait.
"""
import argparse
import gzip
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from fasttwas import plinkio  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ref-chr', required=True, help='PLINK prefix of the panel; chromosome is appended')
    ap.add_argument('--expr-sim', required=True, help='directory written by simulate_expression.py')
    ap.add_argument('--chroms', default='1-22')
    ap.add_argument('--n-traits', type=int, default=5)
    ap.add_argument('--n-causal', type=int, default=10, help='causal genes per trait')
    ap.add_argument('--h2-expr', default='0.02,0.05', help='trait variance mediated by expression (range)')
    ap.add_argument('--h2-bg', default='0.1,0.4', help='polygenic background (range)')
    ap.add_argument('--p-bg', type=float, default=0.005, help='fraction of SNPs with a background effect')
    ap.add_argument('--n-gwas', default='50000,300000')
    ap.add_argument('--miss', default='0,0.03')
    ap.add_argument('--flip', type=float, default=0.3, help='fraction of traits with flipped alleles')
    ap.add_argument('--causal-from', default=None)
    ap.add_argument('--block', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    T = a.n_traits
    chroms = []
    for part in a.chroms.split(','):
        lo, hi = (part.split('-') + [part])[:2]
        chroms += list(range(int(lo), int(hi) + 1))

    def rr(spec, size, log=False):
        lo, hi = [float(v) for v in spec.split(',')] if ',' in spec else (float(spec), float(spec))
        return np.exp(rng.uniform(np.log(lo), np.log(hi), size)) if log else rng.uniform(lo, hi, size)

    genes = pd.read_csv(os.path.join(a.expr_sim, 'genes.tsv'), sep='\t')
    genes = genes[genes.chr.isin(chroms)]
    tb = pd.read_csv(os.path.join(a.expr_sim, 'truth_beta.tsv.gz'), sep='\t')
    her = genes[genes.h2 > 0].gene.values
    if a.causal_from:
        truth = pd.read_csv(a.causal_from, sep='\t')
        truth = truth[truth.gene.isin(her)]
        T = int(truth.trait.max())
    else:
        rows = []
        for t in range(1, T + 1):
            cg = rng.choice(her, min(a.n_causal, len(her)), replace=False)
            al = rng.normal(size=len(cg))
            for g, x in zip(cg, al):
                rows.append((t, g, x))
        truth = pd.DataFrame(rows, columns=['trait', 'gene', 'alpha'])
    h2e, h2b = rr(a.h2_expr, T), rr(a.h2_bg, T)
    Ns = np.round(rr(a.n_gwas, T, log=True))
    miss = rr(a.miss, T)
    flip_trait = rng.random(T) < a.flip

    beds = {}
    n = None
    Ge = None
    Gb = None
    bg = {}
    gene_chr = dict(zip(genes.gene, genes.chr))
    for c in chroms:                         # pass 1: genetic values
        bed = plinkio.Bed(a.ref_chr + str(c))
        beds[c] = bed
        if n is None:
            n = bed.n
            Ge, Gb = np.zeros((n, T)), np.zeros((n, T))
        snp_index = pd.Index(bed.bim.SNP.values)
        for g, d in tb[tb.gene.isin(truth.gene.unique())].groupby('gene'):
            if gene_chr.get(g) != c:
                continue
            idx = snp_index.get_indexer(d.SNP.values)
            ok = idx >= 0
            if not ok.any():
                continue
            Xc = bed.standardized(idx[ok], None, mode=1)            # centred dosages of A1
            sign = np.where(d.A1.values[ok] == bed.bim.A1.values[idx[ok]], 1.0, -1.0)
            e = (d.beta.values[ok] * sign) @ Xc
            if e.std() == 0:
                continue
            e = e / e.std()
            for r in truth[truth.gene == g].itertuples():
                Ge[:, r.trait - 1] += r.alpha * e
        nb = max(1, int(round(bed.m * a.p_bg)))
        cols = np.sort(rng.choice(bed.m, nb, replace=False))
        Xs = bed.standardized(cols, None, mode=2, zero_mono=True)
        Gb += Xs.T @ rng.normal(size=(nb, T))
    for t in range(T):
        if Ge[:, t].std() > 0:
            Ge[:, t] *= np.sqrt(h2e[t]) / Ge[:, t].std()
        else:
            h2e[t] = 0.0
        Gb[:, t] *= np.sqrt(h2b[t]) / Gb[:, t].std()
    Gv = Ge + Gb
    E = rng.normal(size=(n, T)) * np.sqrt(np.clip(1.0 - h2e - h2b, 0.05, 1.0))[None, :]
    V = Gv * (np.sqrt(Ns) / n)[None, :] + E / np.sqrt(n)

    files = [gzip.open('%s.%d.sumstats.gz' % (a.out, t + 1), 'wt', compresslevel=4) for t in range(T)]
    for f in files:
        f.write('CHR\tSNP\tBP\tA1\tA2\tZ\tN\n')
    for c in chroms:                         # pass 2: association statistics
        bed = beds[c]
        Z = np.empty((bed.m, T))
        for lo in range(0, bed.m, a.block):
            cols = np.arange(lo, min(bed.m, lo + a.block))
            Z[cols] = bed.standardized(cols, None, mode=2, zero_mono=True) @ V
        poly = np.abs(Z).sum(axis=1) > 0
        chr_, snp, bp = bed.bim.CHR.values, bed.bim.SNP.values, bed.bim.BP.values
        A1, A2 = bed.bim.A1.values, bed.bim.A2.values
        for t in range(T):
            z = Z[:, t].copy()
            a1, a2 = A1.copy(), A2.copy()
            if flip_trait[t]:
                fl = rng.random(bed.m) < 0.5
                a1[fl], a2[fl] = A2[fl], A1[fl]
                z[fl] = -z[fl]
            nn = np.full(bed.m, Ns[t])
            low = rng.random(bed.m) < 0.2
            nn[low] = np.round(Ns[t] * rng.uniform(0.7, 1.0, int(low.sum())))
            keep = (rng.random(bed.m) >= miss[t]) & poly
            df = pd.DataFrame({'CHR': chr_, 'SNP': snp, 'BP': bp, 'A1': a1, 'A2': a2,
                               'Z': ['%.4f' % v for v in z], 'N': nn.astype(np.int64)})
            df[keep].to_csv(files[t], sep='\t', index=False, header=False)
        print('chr%d: %d SNPs' % (c, bed.m), flush=True)
    for f in files:
        f.close()
    truth.to_csv(a.out + '.truth.tsv', sep='\t', index=False)
    pd.DataFrame({'trait': np.arange(1, T + 1), 'N': Ns.astype(np.int64), 'h2_expr': h2e, 'h2_bg': h2b,
                  'frac_missing': miss, 'alleles_flipped': flip_trait,
                  'file': ['%s.%d.sumstats.gz' % (a.out, t + 1) for t in range(T)]}).to_csv(
        a.out + '.traits.tsv', sep='\t', index=False)


if __name__ == '__main__':
    main()
