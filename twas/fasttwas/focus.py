"""
FOCUS / MA-FOCUS fine-mapping of TWAS signals (mancusolab/ma-focus, `focus finemap`),
single- and multi-ancestry, with the same model, defaults and output table.

Where the time goes in pyfocus, and what is done instead:

  * weights live in a sqlite database queried with chunked `IN (...)` statements for
    every region                      -> the weight table is loaded once into arrays
                                         (from the sqlite db, or straight from a FUSION
                                         panel) and a region is an index lookup;
  * per-gene pandas merges            -> integer indexing against the reference panel;
  * reference genotypes through dask  -> packed .bed decoded for the region's SNPs only;
  * the posterior over causal gene sets enumerates all subsets of up to `max_genes`
    genes in Python, with an SVD per subset
                                      -> the same enumeration, in the same order, in C
                                         with a k x k Cholesky per subset.

`--finemap susie` replaces the enumeration by the suite's SuSiE (falconer.susie) on the
gene-level z-scores and predicted-expression correlations: see susie_pips().

The output-assembly helpers (create_output, add_credible_set, rearrange_columns) follow
pyfocus/finemap.py so that the table has the same columns in the same order.
"""
import logging
import math
import os
import re
import sqlite3
import warnings
from itertools import chain, combinations

import numpy as np
import pandas as pd
import scipy.linalg as lin
import scipy.stats as stats

from . import kernel, plinkio
from falconer import sumstats as gss

log = logging.getLogger('fasttwas.focus')
_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
_LOC = {"37:EUR": "grch37.eur.loci.bed", "37:AFR": "grch37.afr.loci.bed", "37:EAS": "grch37.eas.loci.bed",
        "37:EUR-AFR": "grch37.eur.afr.loci.bed", "37:EUR-EAS": "grch37.eur.eas.loci.bed",
        "37:EUR-EAS-AFR": "grch37.eur.eas.afr.loci.bed", "38:EUR": "grch38.eur.loci.bed",
        "38:AFR": "grch38.afr.loci.bed", "38:EAS": "grch38.eas.loci.bed",
        "38:EUR-AFR": "grch38.eur.afr.loci.bed", "38:EUR-EAS": "grch38.eur.eas.loci.bed",
        "38:EUR-EAS-AFR": "grch38.eur.eas.afr.loci.bed"}
_GENCODE = {"gencode37": "gencode_map_v37.tsv", "gencode38": "gencode_map_v38.tsv"}


# ----------------------------------------------------------------------------------
# alleles (case-sensitive A/C/G/T, as pyfocus/data/alleles.py)
# ----------------------------------------------------------------------------------
# (the suite's shared allele algebra, falconer.sumstats, with the FOCUS policy)
def acode(arr):
    """A,C,G,T -> 0..3; anything else (including missing) -> 4"""
    return gss.FOCUS.encode(arr)


valid_snp = gss.valid_snp


def match_alleles(g1, g2, r1, r2):
    return gss.FOCUS.align(g1, g2, r1, r2)[0]


def flip_alleles(g1, g2, r1, r2):
    keep, flip = gss.FOCUS.align(g1, g2, r1, r2)
    return keep & flip


# ----------------------------------------------------------------------------------
# weights
# ----------------------------------------------------------------------------------
def select_focus_model(g):
    """The model `focus import ... fusion` keeps for a FUSION gene:
    -> (method, weights, cv R2, cv P, mask of stored SNPs) or None."""
    if g is None or g.cv is None or 'rsq' not in g.cv_rows or 'pval' not in g.cv_rows:
        return None
    W = g.W
    with np.errstate(invalid='ignore'):
        keepm = ~np.isnan(np.std(W, axis=0))
    methods = [m for m, k in zip(g.models, keepm) if k]
    W = W[:, keepm]
    vals = g.cv[:, keepm]
    ri, pi = g.cv_rows.index('rsq'), g.cv_rows.index('pval')
    method, r2idx, top1, pval, r2 = None, 0, -1, 1.0, -100.0
    idx = -1
    for idx, v in enumerate(vals[ri]):
        if methods[idx] == 'top1':
            top1 = idx
            continue
        if v > r2:
            r2, method, r2idx, pval = v, methods[idx], idx, vals[pi, idx]
    if method is None:
        if top1 < 0:
            return None
        # the p-value of top1 itself (FOCUS read it at the stale loop index)
        r2, method, r2idx, pval = vals[ri][top1], 'top1', top1, vals[pi, top1]
    w = W[:, r2idx]
    if method == 'top1' and len(w):
        # a FUSION top1 column holds the marginal Z-scores of every SNP: the model is the lead
        # SNP alone
        k = int(np.argmax(np.where(np.isnan(w), 0.0, w) ** 2))
        w = np.where(np.arange(len(w)) == k, w, 0.0)
    keep = ~np.isclose(w, 0)
    return method, w, float(r2), float(pval), keep


class Weights(object):
    """All SNP weights of a population in arrays.
    w_*   : per stored weight (snp name code, alleles, effect, model row)
    models: DataFrame, one row per model, with the columns FOCUS reports
    attrs : DataFrame (model_id x attribute)"""

    @classmethod
    def from_sqlite(cls, path, chrom=None):
        if not os.path.isfile(path):
            raise ValueError("Cannot find database at %s." % path)
        con = sqlite3.connect('file:%s?mode=ro' % path, uri=True)
        if chrom is None:
            w = pd.read_sql('SELECT snp, effect_allele, alt_allele, effect, model_id FROM weight ORDER BY id', con)
        else:   # only the weights on the chromosome being fine-mapped
            w = pd.read_sql('SELECT snp, effect_allele, alt_allele, effect, model_id FROM weight '
                            'WHERE chrom = ? ORDER BY id', con, params=(str(chrom),))
        m = pd.read_sql(
            'SELECT model.id AS model_id, model.inference, mf.ens_gene_id, mf.ens_tx_id, mf.mol_name, '
            'mf.type, mf.chrom, mf.tx_start, mf.tx_stop, rp.tissue, rp.ref_name '
            'FROM model JOIN molecularfeature mf ON mf.id = model.mol_id '
            'JOIN refpanel rp ON rp.id = model.ref_id ORDER BY model.id', con)
        a = pd.read_sql('SELECT model_id, attr_name, value FROM modelattribute', con)
        con.close()
        return cls(w, m, a)

    @classmethod
    def from_panel(cls, panel, name='', tissue='', chroms=None, id_map=None):
        """A FUSION panel used directly (same model selection as `focus import`)."""
        snp, ea, aa, eff, mid, mrows, arows = [], [], [], [], [], [], []
        k = 0
        for i in range(panel.n_genes):
            row = panel.pos.iloc[i]
            if chroms is not None and str(row['CHR']) not in chroms:
                continue
            g = panel.gene(i)
            sel = select_focus_model(g)
            if sel is None:
                continue
            method, w, r2, pval, keep = sel
            # model ids: running number as `focus import`; with several panels (ancestries) a
            # number per gene ID shared by the panels, so that genes are matched by ID
            k = k + 1 if id_map is None else id_map[row['ID']]
            snp.append(g.snp[keep]); ea.append(g.a1[keep]); aa.append(g.a2[keep]); eff.append(w[keep])
            mid.append(np.full(int(keep.sum()), k, dtype=np.int64))
            mrows.append((k, method, row['ID'], None, row['ID'], None, str(row['CHR']),
                          int(float(row['P0'])), int(float(row['P1'])), tissue, name))
            arows += [(k, 'cv.R2', r2), (k, 'cv.R2.pval', pval)]
        cat = lambda x, dt: np.concatenate(x) if x else np.zeros(0, dtype=dt)  # noqa: E731
        w = pd.DataFrame({'snp': cat(snp, object), 'effect_allele': cat(ea, object),
                          'alt_allele': cat(aa, object), 'effect': cat(eff, float), 'model_id': cat(mid, np.int64)})
        m = pd.DataFrame(mrows, columns=['model_id', 'inference', 'ens_gene_id', 'ens_tx_id', 'mol_name', 'type',
                                         'chrom', 'tx_start', 'tx_stop', 'tissue', 'ref_name'])
        a = pd.DataFrame(arows, columns=['model_id', 'attr_name', 'value'])
        return cls(w, m, a)

    def __init__(self, w, m, a):
        self.models = m.reset_index(drop=True)
        self.attrs = pd.pivot(a, index='model_id', columns='attr_name', values='value') if len(a) else \
            pd.DataFrame(index=pd.Index([], name='model_id'))
        self.snp_names, inv = np.unique(w['snp'].to_numpy().astype(str), return_inverse=True)
        self.snp_index = pd.Index(self.snp_names)
        self.w_snp = inv.astype(np.int64)
        self.w_a1 = acode(w['effect_allele'].to_numpy())
        self.w_a2 = acode(w['alt_allele'].to_numpy())
        self.w_eff = w['effect'].to_numpy(dtype=np.float64)
        mrow = pd.Index(self.models['model_id'].to_numpy()).get_indexer(w['model_id'].to_numpy())
        self.w_model = mrow
        # weight rows grouped by SNP (for "all weights at these SNPs") in table order
        order = np.argsort(self.w_snp, kind='stable')
        self.by_snp = order
        self.snp_ptr = np.concatenate(([0], np.cumsum(np.bincount(self.w_snp, minlength=len(self.snp_names)))))

    def rows_at(self, snp_codes):
        """weight rows whose SNP is one of snp_codes (ascending row order)"""
        if len(snp_codes) == 0:
            return np.zeros(0, dtype=np.int64)
        parts = [self.by_snp[self.snp_ptr[c]:self.snp_ptr[c + 1]] for c in snp_codes]
        return np.sort(np.concatenate(parts))


def _is_panel(path):
    return path.endswith('.npz') or path.endswith('.pos')


def load_weights(path, weights_dir='', name='', tissue='', chrom=None, id_map=None):
    if _is_panel(path):
        from .panel import Panel
        return Weights.from_panel(Panel(path, weights_dir), name=name, tissue=tissue,
                                  chroms=None if chrom is None else {str(chrom)}, id_map=id_map)
    return Weights.from_sqlite(path, chrom)


def panel_id_map(paths, weights_dir=''):
    """One model number per gene ID over several FUSION panels (multi-ancestry input).
    pyfocus pairs the models of two databases by (gene, model id, tissue, panel name); for
    panels used directly, the gene ID is the natural key."""
    from .panel import Panel
    ids = set()
    for p_ in paths:
        ids.update(Panel(p_, weights_dir).pos['ID'].tolist())
    return {g: k + 1 for k, g in enumerate(sorted(ids))}


# ----------------------------------------------------------------------------------
# GWAS / reference / regions
# ----------------------------------------------------------------------------------
class Gwas(object):
    def __init__(self, path):
        try:
            df = pd.read_csv(path, sep=r'\s+', dtype={'CHR': str, 'SNP': str, 'A1': str, 'A2': str})
        except Exception as e:
            raise Exception("Parsing GWAS failed for population at %s." % path + str(e))
        for c in ('CHR', 'SNP', 'BP', 'A1', 'A2', 'Z'):
            if c not in df:
                raise ValueError("%s-column not found in summary statistics at %s." % (c, path))
        if 'P' not in df:
            df['P'] = stats.chi2.sf(df['Z'].to_numpy() ** 2, 1)
        self.chr = df['CHR'].to_numpy()
        self.snp = df['SNP'].to_numpy()
        self.bp = df['BP'].to_numpy()
        self.a1 = acode(df['A1'].to_numpy())
        self.a2 = acode(df['A2'].to_numpy())
        self.a_na = (df['A1'].isna() | df['A2'].isna()).to_numpy()
        self.z = df['Z'].to_numpy(dtype=np.float64)
        self.p = df['P'].to_numpy(dtype=np.float64)
        self._by_chr = {}

    def __len__(self):
        return len(self.snp)

    def region(self, chrom, start, stop):
        """rows on chrom with start <= BP <= stop"""
        if chrom not in self._by_chr:
            self._by_chr[chrom] = np.nonzero(self.chr == chrom)[0]
        r = self._by_chr[chrom]
        b = self.bp[r]
        return r[(b >= start) & (b <= stop)]


class Ref(object):
    """Reference panel: one PLINK fileset, or one per chromosome (PREFIX<chr>.bed, as the
    FUSION LDREF is distributed; a glob pattern also works).  FOCUS' reference allele is
    the second allele of the .bim file (pandas-plink's a1)."""

    def __init__(self, prefix, chrom=None):
        import glob
        if os.path.exists(prefix + '.bed'):
            files = [prefix]
        else:
            pat = prefix if '*' in prefix else prefix + '*'
            files = sorted(f[:-4] for f in glob.glob(pat + '.bed'))
            if chrom is not None:
                want = [f for f in files if f.endswith('.' + str(chrom)) or f.endswith('chr' + str(chrom))]
                files = want or files
        if not files:
            raise ValueError("No reference SNP data for population at %s." % prefix)
        self.parts = []
        for f in files:
            bed = plinkio.Bed(f)
            bim = bed.bim
            self.parts.append(dict(bed=bed, chr=bim['CHR'].to_numpy(), snp=bim['SNP'].to_numpy(),
                                   pos=bim['BP'].to_numpy(), a1=acode(bim['A2'].to_numpy()),
                                   a0=acode(bim['A1'].to_numpy())))
        self.n = self.parts[0]['bed'].n
        self._by_chr = {}

    def region(self, chrom, start, stop):
        """(part, rows): SNPs of the region with valid (unambiguous) alleles, first
        occurrence of each SNP id"""
        if chrom not in self._by_chr:
            hit = None
            for pt in self.parts:
                r = np.nonzero(pt['chr'] == chrom)[0]
                if len(r):
                    hit = (pt, r)
                    break
            self._by_chr[chrom] = hit
        hit = self._by_chr[chrom]
        if hit is None:
            return None, np.zeros(0, dtype=np.int64)
        pt, r = hit
        p = pt['pos'][r]
        r = r[(p >= start) & (p <= stop)]
        r = r[valid_snp(pt['a1'][r], pt['a0'][r])]
        if len(r):
            r = r[~pd.Series(pt['snp'][r]).duplicated(keep='first').to_numpy()]
        return pt, r


def read_locations(spec):
    path = os.path.join(_DATA, 'ld_blocks', _LOC[spec]) if spec in _LOC else spec
    try:
        df = pd.read_csv(path, sep=r'\s+', dtype={'chrom': str, 'start': int, 'stop': int})
    except Exception as e:
        raise Exception("Parsing LD blocks failed:" + str(e))
    for c in ('chrom', 'start', 'stop'):
        if c not in df:
            raise ValueError("%s-column not found in regions." % c)
    return df[['chrom', 'start', 'stop']]


class Gencode(object):
    def __init__(self, spec):
        path = os.path.join(_DATA, 'gencode', _GENCODE[spec]) if spec in _GENCODE else spec
        df = pd.read_csv(path, sep='\t', dtype={'chrom': str, 'start': int, 'stop': int, 'gene_name': str})
        self.df = df[['chrom', 'start', 'stop', 'gene_name']]
        self._by = {c: d for c, d in self.df.groupby('chrom')}

    def prior(self, chrom, start, stop):
        d = self._by.get(chrom)
        if d is None:
            raise ValueError("No gencode information found on chromosome %s" % chrom)
        ov = (np.minimum(d['stop'].to_numpy(), stop) - np.maximum(d['start'].to_numpy(), start)) > 0
        k = int(ov.sum())
        if k == 0:
            return 0.001, 0
        return 1.0 / len(np.unique(d['gene_name'].to_numpy()[ov].astype(str))), k


def parse_pos(pos, option):
    m = re.match("^(([0-9]*[.])?[0-9]+)(mb|kb)?$", str(pos), flags=re.IGNORECASE)
    if not m:
        raise ValueError("Option %s %s is an invalid genomic position" % (option, pos))
    v = float(m.group(1))
    mod = (m.group(3) or '').upper()
    return v * (1e6 if mod == 'MB' else 1e3 if mod == 'KB' else 1)


# ----------------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------------
def _logaddexp(x, y):
    return float(np.logaddexp(x, y))


def bayes_factor(z, idx, wcor, prior_chisq, prb):
    idx = np.array(idx)
    m, nc = len(z), len(idx)
    c = prior_chisq / nc
    R = wcor[idx].T[idx].T
    zz = z[idx]
    if nc > 1:
        U, E, _ = lin.svd(R)
        sc = (zz.T.dot(U)) ** 2
    else:
        E, sc = R, zz ** 2
    bf = 0.5 * -np.sum(np.log(1 + c * E)) + 0.5 * np.sum((c / (1 + c * E)) * sc)
    return bf, nc * np.log(prb) + (m - nc) * np.log(1 - prb)


def pips_python(zs, wcors, prior_chisqs, prior_prob, max_genes):
    """Reference implementation (the loop of pyfocus.calculate_pips): posterior inclusion
    probabilities for each population and, with several populations, the joint model."""
    n_pop = len(zs)
    m = len(zs[0])
    k = min(m, max_genes)
    n_an = 1 if n_pop == 1 else n_pop + 1
    pips = np.zeros((n_an, m))
    null = np.zeros(n_an)
    for a in range(n_an):
        pt = np.zeros(m)
        nul = m * np.log(1 - prior_prob)
        marginal = nul
        for subset in chain.from_iterable(combinations(range(m), n) for n in range(1, k + 1)):
            if a == n_an - 1 and a > 0:
                local = 0.0
                for j in range(n_pop):
                    bf, pr = bayes_factor(zs[j], subset, wcors[j], prior_chisqs[j], prior_prob)
                    local += bf + pr if j == 0 else bf
            else:
                bf, pr = bayes_factor(zs[a], subset, wcors[a], prior_chisqs[a], prior_prob)
                local = bf + pr
            marginal = np.logaddexp(local, marginal)
            for i in subset:
                pt[i] = local if pt[i] == 0 else np.logaddexp(pt[i], local)
        pips[a] = np.exp(pt - marginal)
        null[a] = np.exp(nul - marginal)
    return pips, null


def compute_pips(zs, wcors, prior_chisqs, prior_prob, max_genes):
    lib = kernel.load()
    n_pop, m = len(zs), len(zs[0])
    if lib is None or not hasattr(lib, 'ft_focus_pips'):
        return pips_python(zs, wcors, prior_chisqs, prior_prob, max_genes)
    Z = np.ascontiguousarray(np.stack(zs), dtype=np.float64)
    R = np.ascontiguousarray(np.stack(wcors), dtype=np.float64)
    pc = np.ascontiguousarray(prior_chisqs, dtype=np.float64)
    n_an = 1 if n_pop == 1 else n_pop + 1
    pips = np.zeros((n_an, m))
    null = np.zeros(n_an)
    rc = lib.ft_focus_pips(m, n_pop, kernel.ptr(R), kernel.ptr(Z), kernel.ptr(pc), float(prior_prob),
                           int(min(m, max_genes)), kernel.ptr(pips), kernel.ptr(null))
    if rc != 0:
        return pips_python(zs, wcors, prior_chisqs, prior_prob, max_genes)
    return pips, null


def susie_pips(z, wcor, prior_prob, L=10, coverage=0.9, min_abs_corr=0.5, prior='gene', prior_variance=None,
               check_null=0.0):
    """Posterior inclusion probabilities of the genes of a region by SuSiE instead of by
    enumerating causal gene sets (`--finemap susie`).

    The model is the same - TWAS z-scores z ~ N(R lambda, R), R the correlation of the
    predicted expression of the genes, lambda sparse - but the posterior is SuSiE's
    variational approximation with up to L causal genes, so the cost is linear in the
    number of genes instead of growing as (genes choose max_genes).
    Each of the L effects chooses one gene, or none.  prior = 'gene': a gene is causal with
    prior probability prior_prob overall, as in FOCUS (prior_prob / L per effect, the rest
    of each effect's mass on "none"); prior = 'effect': prior_prob per effect.
    prior_variance: the variance of a causal gene's effect on the z scale; None = estimated
    for each effect (SuSiE's default).

    Returns (pips, posterior probability that no gene is causal, credible-set label per
    gene: 'L1', 'L2', ... or None)."""
    from falconer import susie as S
    m = len(z)
    L = min(L, m)
    R = np.ascontiguousarray((wcor + wcor.T) / 2.0)
    per_effect = prior_prob / L if prior == 'gene' else prior_prob
    w0 = min(max(1.0 - m * per_effect, 0.0), 1.0 - 1e-12)
    kw = dict(estimate_prior_variance=False, prior_variance=prior_variance) if prior_variance is not None else {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fit = S.susie_rss(np.asarray(z, dtype=np.float64), R, L=L, null_weight=w0, coverage=coverage,
                          min_abs_corr=min_abs_corr, max_iter=500, check_symmetric=False,
                          check_null_threshold=check_null, **kw)
    active = np.flatnonzero(fit.V > 1e-9)
    if fit.null_index >= 0:
        null = float(np.prod(fit.alpha[active, fit.null_index]))
    else:
        null = 0.0 if len(active) else 1.0
    labels = np.array([None] * m, dtype=object)
    for k in range(len(fit.sets) - 1, -1, -1):
        labels[fit.sets.cs[k]] = 'L%d' % (fit.sets.cs_index[k] + 1)
    return fit.pip, null, labels


def get_resid(zscores, swld, wcor):
    m, p = swld.shape
    intercept = swld.dot(np.ones(p))
    wcor_inv, rank = lin.pinvh(wcor, return_rank=True)
    numer = intercept.T @ wcor_inv @ zscores
    denom = intercept.T @ wcor_inv @ intercept
    alpha = numer / denom
    resid = zscores - intercept * alpha
    s2 = (resid @ wcor_inv @ resid) / (rank - 1) if rank > 1 else resid @ wcor_inv @ resid
    inter_z = alpha / np.sqrt(s2 / denom)
    return resid, inter_z


# ----------------------------------------------------------------------------------
# one population in one region
# ----------------------------------------------------------------------------------
_OVERLAP = [0, 0]      # reference SNPs with weights in the fine-mapped regions: with a GWAS statistic / all


def align_data(gw, ref, wt, chrom, start, stop, grows, min_r2pred=0.7, max_impute=0.5, ridge=0.1):
    """-> None, or dict(z GWAS, wmat, meta (DataFrame), LD pieces) for the region."""
    pt, rr = ref.region(chrom, start, stop)
    if len(rr) == 0:
        return 'noref'
    rsnp = pt['snp'][rr]
    # GWAS rows of the region, matched to the reference SNPs (reference order)
    gi = pd.Index(gw.snp[grows])
    if not gi.is_unique:
        keepfirst = ~gi.duplicated(keep='first')
        grows = grows[keepfirst]
        gi = pd.Index(gw.snp[grows])
    k = gi.get_indexer(rsnp)
    has = k >= 0
    if not has.any():
        log.warning("No overlap between LD reference and GWAS. Skipping.")
        return None
    g = grows[np.maximum(k, 0)]
    g1 = np.where(has, gw.a1[g], 4)
    g2 = np.where(has, gw.a2[g], 4)
    ana = (~has) | gw.a_na[g]                   # no GWAS alleles for this reference SNP
    ok = ana | match_alleles(g1, g2, pt['a1'][rr], pt['a0'][rr])
    rr, rsnp, has, g, g1, g2, ana = rr[ok], rsnp[ok], has[ok], g[ok], g1[ok], g2[ok], ana[ok]
    z = np.where(has, gw.z[g], np.nan)
    fl = (~ana) & flip_alleles(g1, g2, pt['a1'][rr], pt['a0'][rr])
    z[fl] = -z[fl]
    r1, r0 = pt['a1'][rr], pt['a0'][rr]

    # weights at the region's GWAS SNPs, model by model
    codes = wt.snp_index.get_indexer(gw.snp[grows])
    wrows = wt.rows_at(np.unique(codes[codes >= 0]))
    if len(wrows) == 0:
        return 'noweights'
    ref_of_code = np.full(len(wt.snp_names), -1, dtype=np.int64)
    kk = wt.snp_index.get_indexer(rsnp)
    ref_of_code[kk[kk >= 0]] = np.nonzero(kk >= 0)[0]
    _OVERLAP[0] += int(((kk >= 0) & has & ~np.isnan(z)).sum())
    _OVERLAP[1] += int((kk >= 0).sum())
    mrow = wt.w_model[wrows]
    md = wt.models
    order = np.argsort(mrow, kind='stable')
    wrows, mrow = wrows[order], mrow[order]
    bounds = np.concatenate(([0], np.nonzero(np.diff(mrow))[0] + 1, [len(mrow)]))
    cand = []
    for b in range(len(bounds) - 1):
        rows = wrows[bounds[b]:bounds[b + 1]]
        mi = int(mrow[bounds[b]])
        pos_ref = ref_of_code[wt.w_snp[rows]]
        inr = pos_ref >= 0
        rows, pos_ref = rows[inr], pos_ref[inr]
        if len(rows) == 0:
            continue
        o = np.argsort(pos_ref, kind='stable')
        rows, pos_ref = rows[o], pos_ref[o]
        if np.isnan(z[pos_ref]).sum() / len(rows) > max_impute:
            continue
        mt = match_alleles(wt.w_a1[rows], wt.w_a2[rows], r1[pos_ref], r0[pos_ref])
        rows, pos_ref = rows[mt], pos_ref[mt]
        eff = wt.w_eff[rows].copy()
        f = flip_alleles(wt.w_a1[rows], wt.w_a2[rows], r1[pos_ref], r0[pos_ref])
        eff[f] = -eff[f]
        if len(eff) > 0 and np.all(np.isclose(eff, 0)):
            continue
        if np.all(np.isnan(eff)):
            continue
        cand.append((mi, pos_ref, eff, int(wrows[bounds[b]])))
    if not cand:
        log.warning("No weights overlapped GWAS data. Skipping.")
        return None
    # pyfocus iterates models grouped (sorted) by (gene id, tissue, inference, ref name)
    keyf = lambda c: tuple('' if v is None else str(v) for v in (  # noqa: E731
        md['ens_gene_id'].iat[c[0]], md['tissue'].iat[c[0]], md['inference'].iat[c[0]], md['ref_name'].iat[c[0]]))
    cand.sort(key=keyf)
    used = np.zeros(len(rr), dtype=bool)
    for _, pos_ref, _, _ in cand:
        used[pos_ref] = True
    sel = np.nonzero(used)[0]
    newpos = np.full(len(rr), -1, dtype=np.int64)
    newpos[sel] = np.arange(len(sel))
    p = len(sel)
    zz = z[sel]
    wmat = np.full((p, len(cand)), np.nan)
    for j, (_, pos_ref, eff, _) in enumerate(cand):
        wmat[newpos[pos_ref], j] = eff
    # SNPs the GWAS file does not list are never part of a model (as in pyfocus).  SNPs it
    # lists with a missing statistic are not imputed here (pyfocus does, with ImpG-Summary
    # inside the region): imputation is a pre-processing step of this suite (`falconer impute`).
    # They are left out of the region like the unlisted ones.
    miss = np.isnan(zz)
    keepm = np.ones(len(cand), dtype=bool)
    if miss.any():
        nw = (~np.isnan(wmat)).sum(axis=0)
        nmiss = (~np.isnan(wmat[miss])).sum(axis=0)
        log.warning("%d of %d GWAS statistics are missing at the reference SNPs of this region; the models are used "
                    "without those SNPs. Impute the summary statistics first (falconer impute) for full power."
                    % (int(miss.sum()), len(zz)))
        keepm = (nmiss <= max_impute * np.maximum(nw, 1)) & (nw - nmiss > 0)
        sel, zz, wmat = sel[~miss], zz[~miss], wmat[~miss]
        p = len(sel)
    X = pt['bed'].standardized(rr[sel], zero_mono=True)            # p x n
    n = ref.n
    cand = [c for c, kq in zip(cand, keepm) if kq]
    wmat = np.where(np.isnan(wmat[:, keepm]), 0.0, wmat[:, keepm])
    mrows = [c[0] for c in cand]
    meta = md.iloc[mrows][["ens_gene_id", "ens_tx_id", "mol_name", "tissue", "ref_name", "type", "chrom",
                           "tx_start", "tx_stop", "inference", "model_id"]].reset_index(drop=True)
    ranks = np.argsort(meta["tx_start"].values, kind="stable")
    wmat = wmat.T[ranks].T
    meta = meta.iloc[ranks].reset_index(drop=True)
    region = "%s:%d-%s:%d" % (pt['chr'][rr[0]], int(pt['pos'][rr[0]]), pt['chr'][rr[-1]], int(pt['pos'][rr[-1]]))
    return dict(z=zz, wmat=wmat, meta=meta, X=X, n=n, ridge=ridge, region=region)


def _wld(d, W):
    """W' LD W with LD = X X'/(n-1) + ridge I, without forming LD."""
    XW = d['X'].T @ W                      # n x k
    return (XW.T @ XW) / (d['n'] - 1) + d['ridge'] * (W.T @ W)


# ----------------------------------------------------------------------------------
# output assembly (as pyfocus/finemap.py)
# ----------------------------------------------------------------------------------
def create_output(meta_data, attr, null_res, region, by_tissue=True):
    n_pop = len(meta_data)
    # with --tissue the populations' models are matched without the tissue (as in fine_map)
    join_col = ["ens_gene_id", "tissue", "model_id"] if by_tissue else ["ens_gene_id", "model_id"]
    pick_col = ["ens_gene_id", "tissue", "model_id", "inference", "cv.R2", "cv.R2.pval", "inter_z", "twas_z", "pips"]
    df = None
    for i in range(n_pop):
        df_tmp = pd.merge(meta_data[i], attr[i], left_on="model_id", right_index=True)
        if i != 0:
            df_tmp = df_tmp[[c for c in pick_col if by_tissue or c != "tissue"]]
        df_tmp = df_tmp.rename(columns={"cv.R2": "cv.R2_pop%d" % (i + 1), "cv.R2.pval": "cv.R2.pval_pop%d" % (i + 1),
                                        "inference": "inference_pop%d" % (i + 1), "twas_z": "twas_z_pop%d" % (i + 1),
                                        "inter_z": "inter_z_pop%d" % (i + 1), "pips": "pips_pop%d" % (i + 1)})
        df_tmp["ldregion_pop%d" % (i + 1)] = region[i]
        if i == 0:
            df = df_tmp
        elif len(df) == len(df_tmp):
            df = pd.merge(df, df_tmp, how="left", on=join_col)
        else:
            raise ValueError("Cannot column binds output due to different rows for populations.")
    df = df.sort_values(by="tx_start")
    idxs = np.where(df.columns.str.contains("chrom"))[0]
    if len(idxs) > 1:
        df = df.iloc[:, [j for j, c in enumerate(df.columns) if j != idxs[0]]]
    df.columns.values[np.where(df.columns.str.contains("chrom"))] = "chrom"
    df.pop("model_id")
    null_dict = {c: None for c in df.columns}
    null_dict["ens_gene_id"] = "NULL.MODEL"
    null_dict["mol_name"] = "NULL"
    null_dict["type"] = "NULL"
    null_dict["chrom"] = df["chrom"].values[0]
    for i in range(n_pop):
        null_dict["twas_z_pop%d" % (i + 1)] = 0
        null_dict["pips_pop%d" % (i + 1)] = null_res[i]
        null_dict["ldregion_pop%d" % (i + 1)] = region[i]
        if i == (n_pop - 1) and i > 0:
            null_dict["pips_me"] = null_res[i + 1]
    # pyfocus appends the null row as a DataFrame of Python objects, which turns every
    # column that is None in that row into dtype=object (printed unrounded by to_csv)
    for c in df.columns:
        if null_dict[c] is None and df[c].dtype != object:
            df[c] = df[c].astype(object)
    out = df.astype(object)
    out.loc[len(out)] = [null_dict[c] for c in df.columns]
    for c in df.columns:
        if null_dict[c] is not None and not isinstance(null_dict[c], str):
            out[c] = pd.to_numeric(out[c])
    return out.reset_index(drop=True)


def add_credible_set(df, credible_set=0.9):
    n_pips = np.sum(df.columns.str.contains("pips"))
    for i in range(n_pips):
        if i == (n_pips - 1) and i > 0:
            name_pip, name_set = "pips_me", "in_cred_set_me"
        else:
            name_pip, name_set = "pips_pop%d" % (i + 1), "in_cred_set_pop%d" % (i + 1)
        df = df.sort_values(by=[name_pip], ascending=False)
        psum = np.sum(df[name_pip].values)
        csum = np.cumsum(df[name_pip].values / psum)
        in_cred_set = np.zeros(len(csum), dtype=int)
        for idx, npip in enumerate(csum):
            in_cred_set[idx] = True
            if npip >= credible_set:
                break
        df[name_set] = in_cred_set
    return df


def rearrange_columns(df, prior_prob, trait):
    n_pop = np.sum(df.columns.str.contains("pips"))
    n_pop = 1 if n_pop == 1 else n_pop - 1
    df["block_genes"] = 1 / prior_prob
    df["trait"] = trait
    for i in range(n_pop):
        tmp = df.columns.str.contains("pop%d" % (i + 1))
        df = df[df.columns.values[~tmp].tolist() + df.columns.values[tmp].tolist()]
    for i in range(n_pop):
        for nm in ("twas_z_pop%d", "pips_pop%d", "in_cred_set_pop%d"):
            col = df.pop(nm % (i + 1))
            df.insert(len(df.columns), nm % (i + 1), col)
    if n_pop > 1:
        for nm in ("pips_me", "in_cred_set_me"):
            col = df.pop(nm)
            df.insert(len(df.columns), nm, col)
    return df


# ----------------------------------------------------------------------------------
# fine-mapping of one region
# ----------------------------------------------------------------------------------
def fine_map(gws, refs, wts, chrom, start, stop, grows, block, opt, prior_prob):
    n_pop = len(gws)
    data = []
    for i in range(n_pop):
        d = align_data(gws[i], refs[i], wts[i], chrom, start, stop, grows[i], ridge=opt.ridge_term,
                       max_impute=opt.max_impute, min_r2pred=opt.min_r2pred)
        if d is None or isinstance(d, str):
            return d
        data.append(d)
    ident = ["ens_gene_id", "model_id", "ref_name"] if opt.tissue is not None else \
        ["ens_gene_id", "model_id", "tissue", "ref_name"]
    gene_set = data[0]['meta'][ident]
    for i in range(1, n_pop):
        gene_set = pd.merge(gene_set, data[i]['meta'][ident], how="inner")
    if len(gene_set) == 0:
        log.warning("No common genes found at region %s. Skipping." % block)
        return None
    gene_set = gene_set.reset_index(names="idx")
    metas, zs, wcors, pcs = [], [], [], []
    for i in range(n_pop):
        d = data[i]
        df_tmp = pd.merge(d['meta'], gene_set, how="left", on=ident)
        idx = np.where(~np.isnan(df_tmp.idx.values))[0]
        # every population in the order of the shared gene set, so that the models are paired
        # by identity (positional pairing after a per-population sort mixed up tied tx_start)
        idx = idx[np.argsort(df_tmp.idx.values[idx], kind="stable")]
        W = d['wmat'][:, idx]
        meta = d['meta'].iloc[idx, :].copy()
        wcov = _wld(d, W)
        se = np.sqrt(np.diag(wcov))
        tz = (W.T @ d['z']) / se
        meta["twas_z"] = tz
        scale = np.diag(1 / np.sqrt(np.diag(wcov)))
        wcor = scale @ wcov @ scale
        z_use = tz
        if opt.intercept:
            Xs = d['X']
            swld = scale @ ((W.T @ Xs) @ Xs.T / (d['n'] - 1) + d['ridge'] * W.T)
            z_use, inter_z = get_resid(tz, swld, wcor)
            meta["twas_z"] = z_use
            meta["inter_z"] = inter_z
        else:
            meta["inter_z"] = None
        sol = lin.lstsq(wcor, tz)[0]
        pcs.append(float(np.dot(tz, sol)))
        metas.append(meta)
        zs.append(np.asarray(z_use, dtype=np.float64))
        wcors.append(wcor)
    if getattr(opt, 'finemap', 'focus') == 'susie':
        pip, nul, labels = susie_pips(zs[0], wcors[0], prior_prob, opt.susie_L, opt.credible_level)
        pips, null = pip[None, :], [nul]
        metas[0]["susie_cs_pop1"] = labels
    else:
        pips, null = compute_pips(zs, wcors, pcs, prior_prob, opt.max_genes)
    for i in range(n_pop):
        metas[i]["pips"] = pips[i]
    if n_pop > 1:
        metas[0]["pips_me"] = pips[n_pop]
    attr = [wts[i].attrs.reindex(metas[i].model_id.values).loc[
        lambda a: ~a.index.duplicated(keep='first')] for i in range(n_pop)]
    df = create_output(metas, attr, list(null), [d['region'].replace(" ", "") for d in data],
                       by_tissue=opt.tissue is None)
    df.insert(0, "block", block)
    df = add_credible_set(df, credible_set=opt.credible_level)
    return rearrange_columns(df, prior_prob, opt.trait)


def tissue_prioritized(wt, tissue, strict, metric="cv.R2"):
    """Keep one model per gene: the relevant tissue first, then the best `metric`
    (pyfocus get_tissue_prioritized_genes); returns a Weights restricted to those models."""
    md = wt.models
    keep, score, ttype = {}, {}, {}
    order = sorted(range(len(md)), key=lambda r: tuple('' if v is None else str(v) for v in (
        md['ens_gene_id'].iat[r], md['tissue'].iat[r], md['inference'].iat[r], md['ref_name'].iat[r])))
    # strict: the exact tissue name only; otherwise a case-insensitive substring match
    hit = (lambda t: tissue == t) if strict else \
        (lambda t: bool(re.match(".*" + tissue + ".*", t, flags=re.IGNORECASE)))  # noqa
    for r in order:
        eid, mt = md['ens_gene_id'].iat[r], md['tissue'].iat[r]
        mid = md['model_id'].iat[r]
        if metric not in wt.attrs.columns or mid not in wt.attrs.index:
            continue
        v = wt.attrs.at[mid, metric]
        if pd.isna(v):
            continue
        if eid not in keep:
            keep[eid], score[eid], ttype[eid] = r, v, mt
            continue
        if hit(mt):
            if hit(ttype[eid]):
                if v > score[eid]:
                    keep[eid], score[eid], ttype[eid] = r, v, mt
            else:
                keep[eid], score[eid], ttype[eid] = r, v, mt
        else:
            if hit(ttype[eid]):
                continue
            if v > score[eid]:
                keep[eid], score[eid], ttype[eid] = r, v, mt
    return set(keep.values())


def run(opt, out_log=print):
    _OVERLAP[0] = _OVERLAP[1] = 0
    logging.basicConfig(format='[%(asctime)s - %(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    log.setLevel(logging.DEBUG if opt.verbose else (logging.WARNING if opt.quiet else logging.INFO))
    chrom = None if opt.chr is None else str(opt.chr)
    start_bp = None if opt.start is None else parse_pos(opt.start, "--start")
    stop_bp = None if opt.stop is None else parse_pos(opt.stop, "--stop")
    paths, rpaths, wpaths = opt.gwas.split(":"), opt.ref.split(":"), opt.weights.split(":")
    n_pop = len(paths)
    if len(rpaths) != n_pop:
        raise Exception("The number of LD refernece panel is different from the number of GWAS data.")
    if len(wpaths) != n_pop:
        raise Exception("The number of weight database is different from the number of GWAS data.")
    log.info("Detecting %d populations for fine-mapping." % n_pop)
    if getattr(opt, 'finemap', 'focus') == 'susie' and n_pop > 1:
        raise Exception("--finemap susie fits one population; use the default (--finemap focus) for MA-FOCUS.")
    gws = [Gwas(p_) for p_ in paths]
    refs = [Ref(p_, chrom) for p_ in rpaths]
    wdir = getattr(opt, 'weights_dir', '')
    id_map = panel_id_map(wpaths, wdir) if n_pop > 1 and all(_is_panel(p_) for p_ in wpaths) else None
    wts = [load_weights(p_, wdir, chrom=chrom, id_map=id_map) for p_ in wpaths]
    allowed = None
    if opt.tissue is not None:
        allowed = [tissue_prioritized(w, opt.tissue, opt.strict_tissue) for w in wts]
        for w, al in zip(wts, allowed):
            keep = np.isin(w.w_model, list(al))
            w.w_eff = np.where(keep, w.w_eff, np.nan)
            w._allowed = al
    loc = read_locations(opt.locations)
    if chrom is not None:
        loc = loc[loc['chrom'] == chrom]
        if len(loc) == 0:
            raise ValueError("No independent blocks found on chromosome %s" % chrom)
        s0 = loc['start'].min() if start_bp is None else start_bp
        s1 = loc['stop'].max() if stop_bp is None else stop_bp
        loc = loc[(np.minimum(loc['stop'], s1) - np.maximum(loc['start'], s0)) > 0]
    try:
        pp = float(opt.prior_prob)
        if not (0 < pp < 1):
            raise ValueError
        gencode = None
    except ValueError:
        gencode, pp = Gencode(opt.prior_prob), None
    frames = []
    for chrom_r, start, stop in loc.itertuples(index=False, name=None):
        block = "%s:%d-%s:%d" % (chrom_r, int(start), chrom_r, int(stop))
        if gencode is not None:
            prior_prob, ng = gencode.prior(chrom_r, start, stop)
            if ng == 0:
                log.warning("No genes found on chromosome %s between %s and %s. Skipping." % (chrom_r, start, stop))
                continue
        else:
            prior_prob = pp
        grows, ct, skip = [], 0, False
        for i in range(n_pop):
            r = gws[i].region(chrom_r, start, stop)
            if len(r) == 0:
                skip = True
                break
            if np.nanmin(gws[i].p[r]) >= opt.p_threshold:
                ct += 1
            grows.append(r)
        if skip or ct == n_pop or (ct != 0 and bool(opt.all_gwas_sig)):
            continue
        try:
            res = fine_map(gws, refs, wts, chrom_r, start, stop, grows, block, opt, prior_prob)
        except Exception as err:      # pyfocus stops the whole run here; skip the region instead
            log.error("region %s: %s" % (block, err))
            continue
        if res is None or isinstance(res, str):
            continue
        frames.append(res)
        log.info("Completed fine-mapping at region %s." % block)
    # models are used with the SNPs the GWAS reports (as in pyfocus); nothing is imputed
    note = gss.overlap_note(_OVERLAP[0], _OVERLAP[1], '', 'reference SNPs with weights in the fine-mapped regions', 0.95)
    if note:
        log.warning(note[len('WARNING: '):])
    with open("%s.focus.tsv" % opt.output, "w") as f:
        for k, df in enumerate(frames):
            df.to_csv(f, sep="\t", header=(k == 0), index=False, na_rep="NA", float_format="%.3g")
    return frames
