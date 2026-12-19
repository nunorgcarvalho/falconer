"""
Input parsing with the semantics of PRS-CS's parse_genet.py, restructured so that every
file is read once per run instead of once (snpinfo, bim) or twice (summary statistics) per
chromosome, and so that the work is proportional to the number of SNPs (PRS-CS tests
`snp in list` for every SNP of every LD block, which is quadratic in the chromosome size).

The rules reproduced, in PRS-CS's order:

* summary-statistic rows are used only if A1 and A2 are single letters in ATGC;
* a SNP is kept if its (id, A1, A2) in the target .bim matches the reference and the summary
  statistics in any of the four orientations (as is, swapped, strand-complemented,
  complemented and swapped); strand-ambiguous SNPs are not treated specially;
* columns are positional (SNP A1 A2 BETA|OR SE|P), the header only selects the conversion;
  standardised effect = BETA/SE/sqrt(N), or sign(BETA)*|ndtri(P/2)|/sqrt(N), sign flipped when
  the summary-statistic alleles are swapped relative to the .bim; the last matching row of a
  duplicated id wins;
* SNPs are returned in reference (snpinfo) order with the .bim's alleles, the reference
  frequency (1 - MAF when the alleles are swapped) and FLP = -1 for swapped alleles.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import special

# the suite's shared core (falconer) lives next to the tool directories
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from falconer import sumstats as gss  # noqa: E402

POLICY = gss.PRSCS


def ref_tag(ref_dir):
    """'1kg' or 'ukbb', decided as in PRS-CS from the base name of --ref_dir."""
    base = os.path.basename(ref_dir.rstrip('/'))      # PRS-CS fails on a trailing '/'
    if '1kg' in base:
        return '1kg'
    if 'ukbb' in base:
        return 'ukbb'
    raise ValueError("--ref_dir: the directory name must contain '1kg' or 'ukbb' (PRS-CS uses it "
                     "to choose the file names): %s" % ref_dir)


class Reference(object):
    """snpinfo_<tag>_hm3, split by chromosome."""

    def __init__(self, ref_dir, chroms=None):
        self.ref_dir = ref_dir.rstrip('/')
        self.tag = ref_tag(ref_dir)
        self.file = self.ref_dir + '/snpinfo_%s_hm3' % self.tag
        self.chr = {}
        want = None if chroms is None else set(int(c) for c in chroms)
        skip = set()
        with open(self.file) as ff:
            next(ff)
            for line in ff:
                ll = line.split(None, 1)
                if ll[0] in skip:
                    continue
                if want is not None and ll[0] not in self.chr and int(ll[0]) not in want:
                    skip.add(ll[0])
                    continue
                ll = line.split()
                d = self.chr.get(ll[0])
                if d is None:
                    d = self.chr[ll[0]] = {'SNP': [], 'BP': [], 'A1': [], 'A2': [], 'MAF': []}
                d['SNP'].append(ll[1])
                d['BP'].append(ll[2])
                d['A1'].append(ll[3])
                d['A2'].append(ll[4])
                d['MAF'].append(ll[5])
        # PRS-CS compares int(CHR): '01' and '1' are the same chromosome
        merged = {}
        for key in self.chr:
            c = int(key)
            if c in merged:
                for f in merged[c]:
                    merged[c][f].extend(self.chr[key][f])
            else:
                merged[c] = self.chr[key]
        self.chr = merged

    def get(self, chrom):
        d = self.chr.get(chrom, {'SNP': [], 'BP': [], 'A1': [], 'A2': [], 'MAF': []})
        if d and d['BP'] and not isinstance(d['BP'][0], int):
            d['BP'] = [int(x) for x in d['BP']]
            d['MAF'] = [float(x) for x in d['MAF']]
        return d

    def hdf5(self, chrom):
        return self.ref_dir + '/ldblk_%s_chr%d.hdf5' % (self.tag, chrom)


class Bim(object):
    """(SNP, A1, A2) of the target .bim per chromosome."""

    def __init__(self, bim_prefix, chroms=None):
        self.file = bim_prefix + '.bim'
        self.chr = {}
        want = None if chroms is None else set(int(c) for c in chroms)
        known = {}
        with open(self.file) as ff:
            for line in ff:
                ll = line.split(None, 1)
                c = known.get(ll[0])
                if c is None:
                    c = known[ll[0]] = int(ll[0])
                if want is not None and c not in want:
                    continue
                ll = line.split()
                d = self.chr.get(c)
                if d is None:
                    d = self.chr[c] = []
                d.append((ll[1], ll[4], ll[5]))

    def get(self, chrom):
        return self.chr.get(chrom, [])


class Sumstats(object):
    """One summary-statistics file, read once.  Columns are positional (SNP A1 A2 BETA|OR
    SE|P); the two numeric columns are kept as strings and converted only for the rows that
    match a SNP of the chromosome being analysed."""

    def __init__(self, sst_file, keep_ids=None):
        self.file = sst_file
        df = pd.read_csv(sst_file, sep=r'\s+', header=0, dtype=str, keep_default_na=False, na_filter=False)
        self.header = [str(c).upper() for c in df.columns]
        ncol = df.shape[1]
        a1 = df.iloc[:, 1].to_numpy(dtype=object) if ncol > 1 else np.empty(0, dtype=object)
        a2 = df.iloc[:, 2].to_numpy(dtype=object) if ncol > 2 else np.empty(0, dtype=object)
        c1, c2 = POLICY.encode(a1), POLICY.encode(a2)
        ok = gss.is_acgt(c1, c2)                    # PRS-CS: A1 and A2 single letters in ATGC
        self.n_read = int(ok.sum())                 # PRS-CS's "SNPs read"
        snp = df.iloc[:, 0].to_numpy(dtype=object)
        if keep_ids is not None:
            ok &= pd.Index(snp).isin(list(keep_ids)) if not isinstance(keep_ids, pd.Index) else \
                keep_ids.get_indexer(snp) >= 0
        self.snp = snp[ok]
        self.a1, self.a2 = c1[ok], c2[ok]
        self.c4 = df.iloc[:, 3].to_numpy(dtype=object)[ok] if ncol > 3 else None
        self.c5 = df.iloc[:, 4].to_numpy(dtype=object)[ok] if ncol > 4 else None
        h = self.header
        self.eff = 'BETA' if 'BETA' in h else 'OR' if 'OR' in h else None
        self.unc = 'SE' if 'SE' in h else 'P' if 'P' in h else None


def _unique(ids, what):
    idx = pd.Index(ids)
    if not idx.is_unique:
        raise ValueError('SNP id %s occurs more than once in the %s (PRS-CS would misalign its arrays '
                         'here)' % (idx[idx.duplicated()][0], what))
    return idx


def std_effect(beta, unc, kind, n):
    """PRS-CS's standardized marginal effect from BETA (log OR for an odds ratio) and its SE
    (kind 'SE') or P value (kind 'P'), for GWAS sample size n:
    BETA/SE/sqrt(n), or sign(BETA)*|ndtri(P/2)|/sqrt(n) with P floored at 1e-323."""
    n_sqrt = np.sqrt(n)
    if kind == 'SE':
        return beta / unc / n_sqrt
    # norm.ppf(p/2) == special.ndtri(p/2) (loc 0, scale 1); max(p, 1e-323) as in PRS-CS
    pv = np.where(unc < 1e-323, 1e-323, unc)
    return np.sign(beta) * np.abs(special.ndtri(pv / 2.0)) / n_sqrt


def parse_sumstats(ref, vld, sst, n_subj, chrom):
    """-> sst_dict (CHR, SNP, BP, A1, A2, MAF, BETA, FLP) for one chromosome, as PRS-CS's
    parse_genet.parse_sumstats(parse_ref(...), parse_bim(...), sst_file, n_subj).

    The allele comparisons are the suite's shared implementation (falconer.sumstats) with the
    PRS-CS policy: a SNP is used when the target .bim alleles match the reference and a
    summary-statistics row in any of the four orientations (strand-ambiguous SNPs are not
    treated specially); the effect changes sign when the summary-statistic alleles are
    swapped relative to the .bim (unless they also match unswapped); the last matching row
    of a duplicated id wins."""
    ref_dict = ref.get(chrom)
    rsnp = np.array(ref_dict['SNP'], dtype=object)
    ra1 = np.array(ref_dict['A1'], dtype=object)
    ra2 = np.array(ref_dict['A2'], dtype=object)
    r1, r2 = POLICY.encode(ra1), POLICY.encode(ra2)
    ridx = _unique(rsnp, 'reference')
    bim = vld.get(chrom)
    bsnp = np.array([t[0] for t in bim], dtype=object)
    ba1 = np.array([t[1] for t in bim], dtype=object)
    ba2 = np.array([t[2] for t in bim], dtype=object)
    bi = _unique(bsnp, 'target .bim').get_indexer(rsnp)
    has_b = bi >= 0
    bj = np.where(has_b, bi, 0)
    if len(bsnp):
        b1 = np.where(has_b, POLICY.encode(ba1)[bj], gss.OTHER)
        b2 = np.where(has_b, POLICY.encode(ba2)[bj], gss.OTHER)
    else:
        b1 = b2 = np.full(len(rsnp), gss.OTHER)
    rb = gss.Relation(r1, r2, b1, b2)                 # reference alleles relative to the .bim
    ok_ref = has_b & gss.is_acgt(b1, b2) & rb.any

    # summary-statistic rows of this chromosome's SNPs, relative to the .bim alleles
    si = ridx.get_indexer(sst.snp)
    rows = np.nonzero(si >= 0)[0]
    k = si[rows]
    keep, flip = POLICY.align(sst.a1[rows], sst.a2[rows], b1[k], b2[k])
    hit = keep & ok_ref[k]
    rows, k, flip = rows[hit], k[hit], flip[hit]
    src = np.full(len(rsnp), -1, dtype=np.int64)      # last matching row of every SNP
    src[k] = rows
    sgn_of = np.ones(len(rsnp))
    sgn_of[k] = np.where(flip, -1.0, 1.0)
    use = np.nonzero(src >= 0)[0]
    if len(use) and (sst.eff is None or sst.unc is None):
        raise ValueError('%s: the header must name BETA or OR, and SE or P' % sst.file)

    beta = np.array([float(x) for x in sst.c4[src[use]]], dtype=np.float64) if len(use) else np.zeros(0)
    if sst.eff == 'OR':
        beta = np.array([np.log(x) for x in beta], dtype=np.float64)
    unc = np.array([float(x) for x in sst.c5[src[use]]], dtype=np.float64) if len(use) else np.zeros(0)
    eff = std_effect(beta, unc, sst.unc, n_subj)
    eff = eff * sgn_of[use] if len(use) else eff

    # output in reference order with the .bim's alleles; the reference frequency and FLP
    # follow from how the reference alleles relate to them.  The test order is the one used
    # for the summary statistics above (unswapped, on either strand, before swapped): PRS-CS
    # tests the reference swapped before complemented, so for a strand-ambiguous SNP (A/T,
    # C/G) listed swapped in the .bim it flipped the LD but not BETA.
    swapped = rb.swapped[use] & ~rb.unswapped[use]
    maf = np.array(ref_dict['MAF'], dtype=np.float64)[use]
    bp = np.array(ref_dict['BP'])[use]
    out = {'CHR': [chrom] * len(use), 'SNP': rsnp[use].tolist(), 'BP': bp.tolist(),
           'A1': ba1[bj[use]].tolist() if len(use) else [], 'A2': ba2[bj[use]].tolist() if len(use) else [],
           'MAF': np.where(swapped, 1 - maf, maf).tolist(), 'BETA': list(eff),
           'FLP': np.where(swapped, -1, 1).tolist()}
    out['n_comm'] = len(use)
    out['n_wanted'] = int(ok_ref.sum())      # reference SNPs that are in the target .bim
    return out
