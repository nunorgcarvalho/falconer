#!/usr/bin/env python3
"""
Simulate an individual-level cohort (genotypes + phenotypes + covariates) of arbitrary
size with realistic LD, allele frequencies and mild population structure, for testing
and benchmarking GREML software.

Genotypes: every simulated individual is a mosaic of real reference-panel individuals
(e.g. 1000 Genomes EUR): the genome is cut into --seg-cm centiMorgan segments and each
segment is copied from a donor.  Donors are drawn with probabilities that depend on a
latent ancestry coordinate of the individual and on the donor's position on the panel's
first principal component, which gives a continuous ancestry cline (a few large GRM
eigenvalues, as in real cohorts), while relatedness between individuals stays at the
level of distant cryptic relatedness.

Phenotypes (all in one CSV):
  q1..qT   quantitative traits: sparse, MAF-dependent, annotation-enriched SNP effects +
           covariate effects + ancestry-correlated environment + noise.  Traits come in
           pairs (q1,q2), (q3,q4), ... with a chosen genetic and residual correlation.
  b1..bT   binary traits: liability-threshold versions of the q traits (random
           prevalences)
  t1..tT / e1..eT  survival times and event indicators: proportional-hazards model with
           Weibull baseline, log-hazard = covariates + genetic value, random censoring

SNP partitions written to OUT.snp_info.csv (one column per component, MPH format):
  chr1..chr22                       by chromosome
  g1..g10                           chromosomes pooled into 10 groups ((chr-1) mod 10)
  h1..h4                            chromosomes pooled into 4 groups ((chr-1) mod 4)
  ld1..ld6                          3 MAF bins x 2 interleaved 'functional' block classes
  all                               every SNP

OUT.truth.tsv has, per trait and component, the realised genetic variance (the quantity
a correctly specified multi-component REML estimates).

usage: simulate_cohort.py --bfile-chr PANEL. --n 20000 --n-snps 200000 --out OUT
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd


def read_bed_codes(prefix):
    bim = pd.read_csv(prefix + '.bim', sep=r'\s+', header=None,
                      names=['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2'])
    fam = pd.read_csv(prefix + '.fam', sep=r'\s+', header=None)
    n, m = len(fam), len(bim)
    bps = (n + 3) // 4
    raw = np.fromfile(prefix + '.bed', dtype=np.uint8)
    assert raw[0] == 0x6c and raw[1] == 0x1b and raw[2] == 1 and len(raw) == 3 + bps * m
    b = raw[3:].reshape(m, bps)
    codes = np.empty((m, bps * 4), dtype=np.uint8)
    for k in range(4):
        codes[:, k::4] = (b >> (2 * k)) & 3
    return bim, codes[:, :n]          # m x n_donors, PLINK 2-bit codes (1 = missing)


DOS = np.array([0, 0, 1, 2], dtype=np.int8)   # code -> dosage (missing never occurs here)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bfile-chr', required=True)
    ap.add_argument('--chroms', default='1-22')
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--n-snps', type=int, default=200000, help='approximate number of SNPs kept')
    ap.add_argument('--min-maf', type=float, default=0.01)
    ap.add_argument('--seg-cm', type=float, default=0.5)
    ap.add_argument('--structure', type=float, default=1.0, help='strength of the ancestry cline')
    ap.add_argument('--n-pairs', type=int, default=5, help='number of trait pairs (T = 2 x pairs)')
    ap.add_argument('--alpha', type=float, default=-0.38)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    lo, hi = (a.chroms.split('-') + [a.chroms])[:2]
    chroms = list(range(int(lo), int(hi) + 1))
    n, T = a.n, 2 * a.n_pairs
    t0 = time.time()

    # ---- panel: SNP counts and first principal component ----
    m_tot = sum(sum(1 for _ in open(a.bfile_chr + '%d.bim' % c)) for c in chroms)
    keep_frac = min(1.0, a.n_snps / m_tot)
    bim22, c22 = read_bed_codes(a.bfile_chr + str(chroms[-1]))
    d = DOS[c22].astype(np.float32)
    d = d[d.std(axis=1) > 0]
    d = (d - d.mean(axis=1, keepdims=True)) / d.std(axis=1, keepdims=True)
    nd = d.shape[1]
    w, v = np.linalg.eigh(d.T @ d / d.shape[0])
    pc1 = v[:, -1] / v[:, -1].std()
    anc = rng.uniform(-1, 1, n)                                   # latent ancestry
    logit = a.structure * np.outer(anc, pc1)
    pd_ = np.exp(logit - logit.max(axis=1, keepdims=True))
    cdf = np.cumsum(pd_ / pd_.sum(axis=1, keepdims=True), axis=1)  # n x n_donors

    # ---- trait architecture ----
    h2 = rng.uniform(0.1, 0.7, T)
    pcausal = np.exp(rng.uniform(np.log(0.002), np.log(0.2), T))
    func_enrich = rng.uniform(1.0, 8.0, T)      # per-SNP h2 enrichment of 'functional' blocks
    rg = rng.uniform(-0.8, 0.9, a.n_pairs)
    re = rng.uniform(-0.3, 0.5, a.n_pairs)
    for p in range(a.n_pairs):                  # paired traits share their causal SNPs
        pcausal[2 * p + 1] = pcausal[2 * p]
        func_enrich[2 * p + 1] = func_enrich[2 * p]

    bed = open(a.out + '.bed', 'wb')
    bed.write(bytes([0x6c, 0x1b, 0x01]))
    npad = (n + 3) // 4 * 4
    shifts = np.array([1, 4, 16, 64], dtype=np.uint8)
    info_rows, bim_rows = [], []
    gv = {}                                       # component name -> n x T genetic values
    wsum = np.zeros(T)
    for chrom in chroms:
        bim, codes = read_bed_codes(a.bfile_chr + str(chrom))
        dos = DOS[codes]
        p = dos.mean(axis=1) / 2.0
        sel = np.nonzero((np.minimum(p, 1 - p) >= a.min_maf) & (rng.random(len(p)) < keep_frac))[0]
        codes, bimc = codes[sel], bim.iloc[sel].reset_index(drop=True)
        m = len(sel)
        cm = bimc['CM'].values
        seg = np.floor((cm - cm.min()) / a.seg_cm).astype(np.int64)
        seg = np.unique(seg, return_inverse=True)[1]
        nseg = seg.max() + 1
        # donors per (individual, segment)
        donors = np.empty((n, nseg), dtype=np.int16)
        for i0 in range(0, n, 4096):
            u = rng.random((min(n, i0 + 4096) - i0, nseg))
            donors[i0:i0 + u.shape[0]] = (u[:, :, None] > cdf[i0:i0 + u.shape[0], None, :]).sum(axis=2)
        donors = np.minimum(donors, nd - 1)
        # genotype codes, SNP-major: m x n
        G = np.empty((m, npad), dtype=np.uint8)
        G[:, n:] = 0
        dseg = donors.T                            # nseg x n
        for j0 in range(0, m, 2000):
            j1 = min(m, j0 + 2000)
            G[j0:j1, :n] = np.take_along_axis(codes[j0:j1], dseg[seg[j0:j1]].astype(np.int64), axis=1)
        bed.write((G.reshape(m, npad // 4, 4) * shifts).sum(axis=2, dtype=np.uint8).tobytes())
        dosn = DOS[G[:, :n]]
        f = dosn.mean(axis=1, dtype=np.float64) / 2.0
        maf = np.minimum(f, 1 - f)
        ok = maf > 0
        # annotations
        func = ((bimc['BP'].values // 20000) * 2654435761 % 5 == 0)       # ~20% of 20-kb blocks
        mbin = np.digitize(maf, [0.05, 0.2])                               # 0,1,2
        ld = mbin * 2 + func.astype(int)                                   # 0..5
        # effects: var of standardised effect ~ [2p(1-p)]^(1+alpha) x enrichment
        sd = np.sqrt(np.maximum(2 * f * (1 - f), 1e-12))
        base = np.power(sd ** 2, 1 + a.alpha)
        beta = np.zeros((m, T), dtype=np.float32)
        for pr in range(a.n_pairs):
            t1, t2 = 2 * pr, 2 * pr + 1
            causal = (rng.random(m) < pcausal[t1]) & ok
            wj = base * np.where(func, func_enrich[t1], 1.0) * causal / pcausal[t1]
            e1 = rng.normal(size=m)
            e2 = rg[pr] * e1 + np.sqrt(1 - rg[pr] ** 2) * rng.normal(size=m)
            beta[:, t1] = e1 * np.sqrt(wj)
            beta[:, t2] = e2 * np.sqrt(wj)
            wsum[t1] += wj.sum()
            wsum[t2] += wj.sum()
        # genetic values by component (standardised genotypes)
        names = ['chr%d' % chrom] + ['ld%d' % (k + 1) for k in range(6)]
        for nm in names:
            gv.setdefault(nm, np.zeros((n, T), dtype=np.float64))
        for j0 in range(0, m, 4000):
            j1 = min(m, j0 + 4000)
            X = (dosn[j0:j1].astype(np.float32) - (2 * f[j0:j1, None]).astype(np.float32)) / \
                sd[j0:j1, None].astype(np.float32)
            X[~ok[j0:j1]] = 0
            gv['chr%d' % chrom] += X.T @ beta[j0:j1]
            for k in range(6):
                msk = ld[j0:j1] == k
                if msk.any():
                    gv['ld%d' % (k + 1)] += X[msk].T @ beta[j0:j1][msk]
        for j in range(m):
            info_rows.append((bimc['SNP'].values[j], chrom, ld[j] + 1))
        bim_rows.append(bimc)
        print('chr%d: %d SNPs, %d segments (%.0fs)' % (chrom, m, nseg, time.time() - t0), flush=True)
        del G, dosn
    bed.close()
    pd.concat(bim_rows).to_csv(a.out + '.bim', sep='\t', header=False, index=False)
    ids = ['id%06d' % (i + 1) for i in range(n)]
    pd.DataFrame({0: ids, 1: ids, 2: 0, 3: 0, 4: 0, 5: -9}).to_csv(a.out + '.fam', sep=' ', header=False, index=False)
    # SNP info file (MPH format): one column per component, 1 = member, empty otherwise
    cols = ['chr%d' % c for c in chroms] + ['g%d' % (k + 1) for k in range(10)] + \
        ['h%d' % (k + 1) for k in range(4)] + ['ld%d' % (k + 1) for k in range(6)]
    with open(a.out + '.snp_info.csv', 'w') as fo:
        fo.write('snp,' + ','.join(cols) + ',all\n')
        for snp, chrom, ldk in info_rows:
            on = ('chr%d' % chrom, 'g%d' % ((chrom - 1) % 10 + 1), 'h%d' % ((chrom - 1) % 4 + 1),
                  'ld%d' % ldk)
            fo.write(snp + ',' + ','.join('1' if c in on else '' for c in cols) + ',1\n')

    # ---- phenotypes ----
    sex = rng.integers(0, 2, n).astype(float)
    age = np.round(rng.uniform(40, 70, n), 1)
    pcs = np.column_stack([anc + 0.3 * rng.normal(size=n)] + [rng.normal(size=n) for _ in range(4)])
    C = np.column_stack([np.ones(n), sex, (age - 55) / 10, ((age - 55) / 10) ** 2, pcs])
    cnames = ['intercept', 'sex', 'age', 'age2'] + ['pc%d' % (k + 1) for k in range(5)]
    scale = np.sqrt(h2 / wsum)                   # sum of effect variances -> h2
    for nm in gv:
        gv[nm] *= scale
    g = sum(gv['chr%d' % c] for c in chroms)     # n x T total genetic values
    for k in range(10):                          # pooled chromosome groups
        members = [gv['chr%d' % c] for c in chroms if (c - 1) % 10 == k]
        if members:
            gv['g%d' % (k + 1)] = sum(members)
    for k in range(4):
        members = [gv['chr%d' % c] for c in chroms if (c - 1) % 4 == k]
        if members:
            gv['h%d' % (k + 1)] = sum(members)
    gv['all'] = g
    phen = {'IID': ids}
    truth = []
    for t in range(T):
        pr = t // 2
        bcov = rng.normal(0, 0.15, C.shape[1])
        bcov[0] = rng.normal(0, 1)
        strat = 0.2 * anc                         # environment correlated with ancestry
        if t % 2 == 0:
            e_shared = rng.normal(size=n)
            e = e_shared
        else:
            e = re[pr] * e_shared + np.sqrt(1 - re[pr] ** 2) * rng.normal(size=n)
        ve = max(1.0 - np.var(g[:, t]), 0.05)
        y = g[:, t] + C @ bcov + strat + np.sqrt(ve) * e
        sdy = rng.choice([1.0, 5.0, 20.0])        # arbitrary measurement units
        phen['q%d' % (t + 1)] = np.round(y * sdy, 5)
        # binary: liability threshold
        prev = rng.choice([0.5, 0.2, 0.05])
        liab = g[:, t] + 0.5 * (C[:, 1:] @ bcov[1:]) + np.sqrt(ve) * e
        phen['b%d' % (t + 1)] = (liab > np.quantile(liab, 1 - prev)).astype(int)
        # survival: Weibull PH, log-hazard = covariates + genetic value (frailty)
        shape = rng.uniform(0.8, 2.0)
        eta = 0.5 * (C[:, 1:] @ bcov[1:]) + g[:, t] * np.sqrt(rng.uniform(0.5, 2.0))
        tt = (-np.log(rng.random(n)) / np.exp(eta)) ** (1 / shape)
        cens = rng.uniform(0, np.quantile(tt, rng.uniform(0.4, 0.95)) * 2, n)
        phen['t%d' % (t + 1)] = np.round(np.minimum(tt, cens), 6)
        phen['e%d' % (t + 1)] = (tt <= cens).astype(int)
        row = dict(trait=t + 1, h2_target=h2[t], p_causal=pcausal[t], func_enrichment=func_enrich[t],
                   pair_rg=rg[pr], pair_re=re[pr], var_g=np.var(g[:, t]), var_e=ve, unit_sd=sdy,
                   prevalence=prev, weibull_shape=shape, frailty_var=np.var(eta - 0.5 * (C[:, 1:] @ bcov[1:])),
                   event_rate=phen['e%d' % (t + 1)].mean())
        for nm in gv:
            row['varg_' + nm] = np.var(gv[nm][:, t])
        if t % 2 == 1:
            row['realised_rg'] = np.corrcoef(g[:, t - 1], g[:, t])[0, 1]
        truth.append(row)
    ph = pd.DataFrame(phen)
    # realistic missingness: 3% of each quantitative trait missing (left empty, as MPH requires)
    for t in range(T):
        ph.loc[rng.random(n) < 0.03, 'q%d' % (t + 1)] = np.nan
    ph.to_csv(a.out + '.phen.csv', index=False)
    cv = pd.DataFrame(C, columns=cnames)
    cv.insert(0, 'IID', ids)
    cv.to_csv(a.out + '.covar.csv', index=False)
    pd.DataFrame(truth).to_csv(a.out + '.truth.tsv', sep='\t', index=False)
    np.savez(a.out + '.gv.npz', **{k: v.astype(np.float32) for k, v in gv.items()})
    print('done: n=%d, traits=%d, %.0fs' % (n, T, time.time() - t0))


if __name__ == '__main__':
    main()
