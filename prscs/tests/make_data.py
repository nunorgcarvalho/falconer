"""Small synthetic inputs in PRS-CS's formats (LD panel, .bim, summary statistics)."""
import os

import numpy as np

COMP = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}


def make_panel(out_dir, chroms=(21, 22), sizes=((1, 37, 150, 5, 64), (90, 2, 210)), n_ref=120, seed=1,
               tag='1kg'):
    """Reference panel: correlated genotypes (haplotype-copying), one hdf5 file per chromosome.
    Blocks larger than n_ref are rank-deficient, as in the 1000 Genomes panel."""
    import h5py
    rs = np.random.RandomState(seed)
    os.makedirs(out_dir, exist_ok=True)
    info = []
    snp_id = 0
    for c, blk_sizes in zip(chroms, sizes):
        bp = 1000
        with h5py.File(os.path.join(out_dir, 'ldblk_%s_chr%d.hdf5' % (tag, c)), 'w') as h:
            for k, m in enumerate(blk_sizes):
                # mosaic of 8 founder haplotypes with switches every ~12 SNPs
                founders = (rs.random_sample((8, m)) < rs.uniform(0.1, 0.9, m)).astype(float)
                G = np.zeros((n_ref, m))
                for hap in range(2):
                    src = rs.randint(0, 8, n_ref)
                    for j in range(m):
                        sw = rs.random_sample(n_ref) < 1.0 / 12
                        src = np.where(sw, rs.randint(0, 8, n_ref), src)
                        G[:, j] += founders[src, j]
                G += (rs.random_sample(G.shape) < 0.02)              # a little noise, no monomorphic SNP
                G[0, :] = 0.0
                G[1, :] = 2.0
                X = G - G.mean(axis=0)
                X /= np.sqrt((X ** 2).sum(axis=0))
                R = X.T @ X
                names = []
                for j in range(m):
                    snp_id += 1
                    bp += int(rs.randint(50, 5000))
                    a1, a2 = [('A', 'G'), ('C', 'T'), ('A', 'C'), ('G', 'T'), ('A', 'T'), ('C', 'G')][rs.randint(0, 6)]
                    if rs.random_sample() < 0.5:
                        a1, a2 = a2, a1
                    frq = float(np.clip(G[:, j].mean() / 2.0, 0.01, 0.99))
                    names.append('rs%d' % snp_id)
                    info.append((c, 'rs%d' % snp_id, bp, a1, a2, frq))
                g = h.create_group('blk_%d' % (k + 1))
                g.create_dataset('ldblk', data=R)
                g.create_dataset('snplist', data=np.array([x.encode() for x in names]))
    with open(os.path.join(out_dir, 'snpinfo_%s_hm3' % tag), 'w') as f:
        f.write('CHR\tSNP\tBP\tA1\tA2\tMAF\n')
        for t in info:
            f.write('%d\t%s\t%d\t%s\t%s\t%.6g\n' % t)
    return info


def make_bim(prefix, info, seed=2):
    """Target .bim: most reference SNPs, some with swapped / complemented alleles, a few extra."""
    rs = np.random.RandomState(seed)
    with open(prefix + '.bim', 'w') as f:
        for c, snp, bp, a1, a2, _ in info:
            u = rs.random_sample()
            if u < 0.05:
                continue
            if u < 0.25:
                a1, a2 = a2, a1
            elif u < 0.35:
                a1, a2 = COMP[a1], COMP[a2]
            elif u < 0.45:
                a1, a2 = COMP[a2], COMP[a1]
            elif u < 0.47:
                a2 = 'ACGT'.replace(a1, '')[rs.randint(0, 3)]       # a different variant
            f.write('%d\t%s\t0\t%d\t%s\t%s\n' % (c, snp, bp, a1, a2))
        f.write('20\trs_other\t0\t5\tA\tG\n')


def make_sumstats(path, info, n_gwas, h2=0.3, p_causal=0.05, fmt='BETA_SE', seed=3, ld=None):
    """Summary statistics with a sparse architecture (marginal effects through the panel's LD when
    `ld` = {chrom: [R blocks]} is given), in one of PRS-CS's three layouts."""
    from scipy import stats
    rs = np.random.RandomState(seed)
    m = len(info)
    b = np.where(rs.random_sample(m) < p_causal, rs.standard_normal(m), 0.0)
    b *= np.sqrt(h2 / max((b ** 2).sum(), 1e-12))
    marg = b + rs.standard_normal(m) / np.sqrt(n_gwas)
    if ld is not None:
        off = 0
        for R in ld:
            k = R.shape[0]
            w, V = np.linalg.eigh(R)
            w = np.clip(w, 0, None)
            marg[off:off + k] = R @ b[off:off + k] + (V * np.sqrt(w)) @ rs.standard_normal(k) / np.sqrt(n_gwas)
            off += k
    with open(path, 'w') as f:
        f.write({'BETA_SE': 'SNP\tA1\tA2\tBETA\tSE\n', 'BETA_P': 'SNP\tA1\tA2\tBETA\tP\n',
                 'OR_P': 'SNP\tA1\tA2\tOR\tP\n', 'OR_SE': 'snp\ta1\ta2\tor\tse\n'}[fmt])
        for j, (c, snp, bp, a1, a2, frq) in enumerate(info):
            u = rs.random_sample()
            if u < 0.04:
                continue
            sd = 1.0 / np.sqrt(2 * frq * (1 - frq))
            se = sd / np.sqrt(n_gwas)
            beta = marg[j] * sd
            if u < 0.30:
                a1, a2, beta = a2, a1, -beta
            elif u < 0.40:
                a1, a2 = COMP[a1], COMP[a2]
            elif u < 0.43:
                a1, a2 = 'AT', a2                                    # indel-like alleles: dropped
            pval = 2 * stats.norm.sf(abs(beta / se))
            if fmt == 'BETA_SE':
                f.write('%s\t%s\t%s\t%.6f\t%.6e\n' % (snp, a1, a2, beta, se))
            elif fmt == 'BETA_P':
                f.write('%s\t%s\t%s\t%.6f\t%.6e\n' % (snp, a1, a2, beta, pval))
            elif fmt == 'OR_P':
                f.write('%s\t%s\t%s\t%.6f\t%.6e\n' % (snp, a1, a2, np.exp(beta), pval))
            else:
                f.write('%s\t%s\t%s\t%.6f\t%.6e\n' % (snp, a1, a2, np.exp(beta), se))
            if u > 0.99:                                             # duplicated id: last row wins
                f.write('%s\t%s\t%s\t%.6f\t%.6e\n' % (snp, a1, a2, 0.5 * beta if 'BETA' in fmt else 1.01, se if 'SE' in fmt else 0.5))
        f.write('rs_absent\tA\tG\t0.01\t0.5\n')
