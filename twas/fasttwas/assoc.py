"""
TWAS association test (FUSION.assoc_test.R), for one or many GWAS at once.

Same statistic, model selection, allele handling and output table as FUSION, with one
difference: GWAS Z-scores that are missing at a gene's SNPs are not imputed here.  FUSION
imputes them gene by gene from the gene's own SNPs; in this suite imputation is a
pre-processing step done once per GWAS with all nearby SNPs (`falconer impute`).  A gene
with missing Z-scores is tested with the SNPs the GWAS reports (the predictor restricted to
them), genes missing more than --max_impute of their weight SNPs are skipped, and a warning
recommends imputing when more than 5% of the weight SNPs of a GWAS are missing.
What changes otherwise is how the work is organised:

  * the weight panel is read once from a packed file (panel.py), not one compressed R
    file per gene;
  * the reference genotypes stay 2-bit packed; only a gene's SNPs are decoded;
  * the variance of the predicted expression, w' LD w, is computed as |X w|^2 / (n-1)
    -- O(n p) -- instead of forming the p x p LD matrix;
  * everything that does not depend on the GWAS (SNP matching, allele flips, decoded
    and standardised genotypes, X w) is shared by all traits: a trait costs one dot
    product per gene.
"""
import math
import os

import numpy as np
import pandas as pd
import scipy.linalg as sla

from . import plinkio, rformat
from falconer import coloc as gcoloc
from falconer import sumstats as gss
from .panel import Panel

# Allele coding, FUSION's allele.qc rule and the summary-statistics reader are the suite's
# shared implementation (falconer.sumstats); these names are kept for the callers.
CODER = gss.CODER


def allele_qc(a1, a2, ref1, ref2):
    """FUSION's allele.qc on allele codes: keep = both alleles in ACGT and not strand
    ambiguous; flip = alleles swapped relative to the reference (allowing a strand flip)."""
    return gss.FUSION.align(a1, a2, ref1, ref2)


def read_sumstats(path, extra=()):
    """GWAS summary statistics with SNP, A1, A2, Z columns (white-space separated)."""
    return gss.read(path, required=('SNP', 'A1', 'A2', 'Z'), optional=extra, strings=('SNP', 'A1', 'A2'))


def pnorm2(z):
    """2 * pnorm(|z|, lower.tail=FALSE)"""
    return math.erfc(abs(z) / math.sqrt(2.0))


def _rchar_number(v):
    """as.character() of a .pos coordinate as R would print it after read.table."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f == int(f) and abs(f) < 2 ** 31 and 'e' not in str(v).lower() and '.' not in str(v):
        return str(int(f))
    return rformat.format_num(f, 15)


class RefIndex(object):
    """SNP names of all reference chromosomes in one index (built once)."""

    def __init__(self, refs):
        self.offset, names, o = {}, [], 0
        for chrom, ref in refs.items():
            self.offset[chrom] = (o, o + len(ref.snp))
            names.append(ref.snp)
            o += len(ref.snp)
        names = np.concatenate(names) if names else np.zeros(0, dtype=object)
        self.uniq = pd.Index(pd.unique(names))
        self.uid = self.uniq.get_indexer(names)      # reference row -> unique name id


class SumStats(object):
    """A GWAS file reduced, at read time, to arrays aligned to the reference SNPs (Z,
    allele codes; NaN / -1 where a SNP is absent): no per-GWAS string index is kept, and
    a file costs ~20 bytes per reference SNP in memory."""

    def __init__(self, path, rindex, want_beta=False):
        ss = read_sumstats(path, ('BETA', 'SE') if want_beta else ())
        k = rindex.uniq.get_indexer(ss['SNP'].to_numpy())
        rows = np.nonzero(k >= 0)[0][::-1]             # reversed: first occurrence wins (R's match)
        nu = len(rindex.uniq)
        src = np.full(nu, -1, dtype=np.int64)
        src[k[rows]] = rows
        src = src[rindex.uid]                          # file row of each reference SNP (-1: absent)
        self.missing = src < 0
        s0 = np.where(self.missing, 0, src)
        # alleles as codes into a per-file table of distinct strings (resolved to global
        # allele codes by finish(), in the parent process when files are read in parallel)
        c1, u1 = pd.factorize(ss['A1'].to_numpy(), use_na_sentinel=False)
        c2, u2 = pd.factorize(ss['A2'].to_numpy(), use_na_sentinel=False)
        self._al = (c1[s0].astype(np.int32), u1, c2[s0].astype(np.int32), u2)
        self.Z = np.where(self.missing, np.nan, ss['Z'].to_numpy(dtype=np.float64)[s0])
        self.has_beta_se = 'BETA' in ss.columns and 'SE' in ss.columns
        if self.has_beta_se:
            self.BETA = np.where(self.missing, np.nan, ss['BETA'].to_numpy(dtype=np.float64)[s0])
            self.SE = np.where(self.missing, np.nan, ss['SE'].to_numpy(dtype=np.float64)[s0])
        self.rindex = None

    def finish(self, rindex):
        c1, u1, c2, u2 = self._al
        self.a1 = np.where(self.missing, -1, CODER.encode(u1)[c1]).astype(np.int32)
        self.a2 = np.where(self.missing, -1, CODER.encode(u2)[c2]).astype(np.int32)
        self._al = None
        self.rindex = rindex
        return self

    def align(self, chrom, ref):
        return Trait(self, chrom, ref)


class RefChr(object):
    """Reference panel of one chromosome: packed genotypes + allele codes."""

    def __init__(self, prefix):
        self.bed = plinkio.Bed(prefix)
        bim = self.bed.bim
        self.snp = bim['SNP'].to_numpy()
        self.a1 = CODER.encode(bim['A1'].to_numpy())
        self.a2 = CODER.encode(bim['A2'].to_numpy())
        self.pos = bim['BP'].to_numpy()
        self.n = self.bed.n

    def rows_of(self, names_index):
        """reference row of each name in a pd.Index (first occurrence; -1 if absent)"""
        out = np.full(len(names_index), -1, dtype=np.int64)
        k = names_index.get_indexer(self.snp)
        ok = np.nonzero(k >= 0)[0][::-1]          # reversed: the first occurrence wins
        out[k[ok]] = ok
        return out


class Trait(object):
    """One GWAS on one reference chromosome (as FUSION prepares it before its gene loop):
    Z flipped to the reference alleles, NaN where the SNP is absent; `keep` marks the
    reference SNPs that survive FUSION's strand-ambiguity filter for this GWAS."""

    def __init__(self, ss, chrom, ref):
        lo, hi = ss.rindex.offset[chrom]
        missing = ss.missing[lo:hi]
        a1 = np.where(missing, ref.a1, ss.a1[lo:hi])
        a2 = np.where(missing, ref.a2, ss.a2[lo:hi])
        z = ss.Z[lo:hi].copy()
        keep, flip = allele_qc(a1, a2, ref.a1, ref.a2)
        z[flip] = -z[flip]
        self.keep, self.Z = keep, z
        self.has_beta_se = ss.has_beta_se
        if ss.has_beta_se:
            b = ss.BETA[lo:hi].copy()
            b[flip] = -b[flip]
            self.BETA, self.SE = b, ss.SE[lo:hi]


def _which_max_sq(v):
    """which.max(v^2) -> index or None (NA entries ignored, first maximum wins)."""
    s = np.asarray(v, dtype=np.float64) ** 2
    if len(s) == 0 or np.all(np.isnan(s)):
        return None
    return int(np.nanargmax(s))


def _empty_table(N, has_panel):
    t = dict(PANEL=[None] * N, FILE=[''] * N, ID=[''] * N, CHR=[0.0] * N, P0=[''] * N, P1=[''] * N,
             HSQ=[0.0] * N, **{'BEST.GWAS.ID': [''] * N, 'BEST.GWAS.Z': [0.0] * N,
                               'EQTL.ID': [''] * N, 'EQTL.R2': [0.0] * N, 'EQTL.Z': [0.0] * N,
                               'EQTL.GWAS.Z': [0.0] * N},
             NSNP=[0.0] * N, NWGT=[0.0] * N, MODEL=[''] * N,
             **{'MODELCV.R2': [''] * N, 'MODELCV.PV': [''] * N, 'TWAS.Z': [0.0] * N, 'TWAS.P': [0.0] * N})
    return t


def _write(path, tbl, rows, digits=3):
    sub = {k: [v[i] for i in rows] for k, v in tbl.items()}
    cols = {}
    for k, v in sub.items():
        if k in ('PANEL', 'FILE', 'ID', 'P0', 'P1', 'BEST.GWAS.ID', 'EQTL.ID', 'MODEL', 'MODELCV.R2',
                 'MODELCV.PV') or k.startswith('COLOC.SUSIE'):
            cols[k] = ['NA' if x is None else str(x) for x in v]
        else:
            cols[k] = rformat.format_real(v, digits)
    rformat.write_table(path, cols, list(tbl.keys()))


def assoc_chr(panel, sel, ref, traits, opt, log, wdir_prefix):
    """TWAS for the genes `sel` (rows of panel.pos on one chromosome) x all traits.
    Returns one output table (dict of columns) per trait and the number of skipped genes."""
    pos = panel.pos
    T = len(traits)
    N = len(sel)
    has_panel = 'PANEL' in pos.columns
    tables = [_empty_table(N, has_panel) for _ in range(T)]
    perm = opt.perm and opt.perm > 0
    if perm:
        for t in tables:
            t['PERM.PV'], t['PERM.N'], t['PERM.ANL_PV'] = [0.0] * N, [0.0] * N, [0.0] * N
        permz = 1.959963984540054 if opt.perm_minp == 0.05 else -_qnorm(opt.perm_minp / 2)
        rng = np.random.default_rng(opt.seed)
    coloc_on = getattr(opt, 'coloc_P', None) is not None
    if coloc_on:
        for t in tables:
            for h in range(5):
                t['COLOC.PP%d' % h] = [None] * N
    panel_n = getattr(opt, 'panel_n', None)
    fail_ctr = [0] * T
    bed = ref.bed
    bsnp, ba1, ba2 = ref.snp, ref.a1, ref.a2
    n = ref.n
    # reference row of every SNP name of the panel (first occurrence, as R's match)
    if panel.packed:
        name_to_bim = ref.rows_of(panel.snp_index)
    keepmat = np.stack([tr.keep for tr in traits], axis=1) if T else np.zeros((len(bsnp), 0), bool)
    Zmat = np.stack([tr.Z for tr in traits], axis=1) if T else np.zeros((len(bsnp), 0))
    same_keep = bool((keepmat == keepmat[:, :1]).all())
    def gene_job(w):
        """Everything for gene w: -> (messages, #failed per trait, hsq of the weight file,
        {trait: {column: value}})."""
        gi = sel[w]
        out_msgs = []
        glog = out_msgs.append
        fails = [0] * T
        ovl = [[0, 0] for _ in range(T)]         # weight SNPs, and those without a GWAS Z-score
        rows_out = {}
        hsq_w = None
        row = pos.iloc[gi]
        wgt_file = wdir_prefix + '/' + row['WGT']
        g = panel.gene(gi)
        if g is None:
            raise IOError('could not read ' + wgt_file)
        if g.has_hsq:
            hsq_w = g.hsq
        W0 = np.where(np.isnan(g.W), 0.0, g.W)
        if panel.packed:
            idx_all = name_to_bim[g.snp_idx]
        else:
            idx_all = ref.rows_of(pd.Index(g.snp))
        cv, cv_cols = g.cv, g.cv_cols
        row_rsq = [k for k, r in enumerate(g.cv_rows) if 'rsq' in r]
        row_pval = [k for k, r in enumerate(g.cv_rows) if 'pval' in r]
        # groups of traits that see the same SNPs of this gene
        if same_keep or T == 1:
            keygroups = [(keepmat[np.maximum(idx_all, 0), 0] & (idx_all >= 0), list(range(T)))]
        else:
            d = {}
            km = keepmat[np.maximum(idx_all, 0)] & (idx_all >= 0)[:, None]
            for t in range(T):
                d.setdefault(km[:, t].tobytes(), (km[:, t], []))[1].append(t)
            keygroups = list(d.values())
        for mkeep, tgroup in keygroups:
            idx = idx_all[mkeep]
            snp_ids = g.snp[mkeep]
            rown = g.rown[mkeep]
            Wm = W0[mkeep].copy()
            p = len(idx)
            # flip weights to the reference alleles
            _, flip = allele_qc(g.a1c[mkeep], g.a2c[mkeep], ba1[idx], ba2[idx])
            Wm[flip] = -Wm[flip]
            fail0 = False
            msgs = []
            # best model
            if opt.force_model is not None:
                mb = [k for k, c in enumerate(g.models) if c == opt.force_model]
                if len(mb) == 0:
                    msgs.append('WARNING : --force_model %s does not exist for %s' % (
                        opt.force_model, ' '.join(map(str, row.values))))
                    fail0 = True
                    mod_best = None
                else:
                    mod_best = mb[0]
            else:
                if cv is None or cv.shape[1] == 0 or len(row_pval) == 0:
                    mod_best = None if (cv is None or cv.shape[1] == 0) else 0
                else:
                    with np.errstate(invalid='ignore'):
                        pv = cv[row_pval]
                        best = np.where(np.all(np.isnan(pv), axis=0), np.inf, np.nanmin(
                            np.where(np.isnan(pv), np.inf, pv), axis=0))
                    mod_best = int(np.argmin(best))
            if mod_best is None and not fail0:
                glog('WARNING :  %s  did not have a predictive model ... skipping entirely' %
                     ' '.join(map(str, row.values)))
                for t in tgroup:
                    fails[t] += 1
                continue
            if mod_best is not None and np.sum(Wm[:, mod_best] != 0) == 0:
                msgs.append('WARNING :  %s had %d overlapping SNPs, but none with non-zero expression '
                            'weights, try more SNPS or a different model' % (
                                ' '.join(map(str, row.values)), p))
                fail0 = True
            model_name = cv_cols[mod_best] if (mod_best is not None and mod_best < len(cv_cols)) else None
            eq = [k for k, c in enumerate(g.models) if c == 'top1']
            # the eQTL Z-scores for COLOC, kept before the top1 column is zeroed below (FUSION
            # reads the zeroed column, so its COLOC saw a single SNP whenever top1 was chosen)
            ez_full = Wm[:, eq[0]].copy() if eq else None
            if mod_best is not None and model_name is not None and model_name[:4] == 'top1' and p > 0:
                k = int(np.argmax(Wm[:, mod_best] ** 2))
                keepv = Wm[k, mod_best]
                Wm[:, mod_best] = 0.0
                Wm[k, mod_best] = keepv
            cvr2 = cvpv = None
            if mod_best is not None and cv is not None:
                cvr2 = ','.join(rformat.format_real(cv[row_rsq, mod_best], 2, trim=True))
                cvpv = ','.join(rformat.format_real(cv[row_pval, mod_best], 2, trim=True))
            topeqtl = _which_max_sq(Wm[:, eq[0]]) if eq else None
            X = xw = None
            r2w = None
            if p > 0 and not fail0:
                X = bed.standardized(idx, zero_mono=True)                 # p x n, rows = SNPs
                xw = Wm[:, mod_best] @ X
                r2w = float(xw @ xw) / (n - 1)
            Zg = Zmat[idx][:, tgroup]                     # p x |group|
            miss = np.isnan(Zg)
            # traits with the same missing SNPs share the restricted predictor
            pat = {}
            for c, t in enumerate(tgroup):
                pat.setdefault(miss[:, c].tobytes(), []).append(c)
            for key, cols in pat.items():
                cm = miss[:, cols[0]]
                fail = fail0
                pmsgs = list(msgs)
                Zc = Zg[:, cols].copy()
                nsnp = 0.0
                wuse = r2w_use = None
                if p == 0:
                    pmsgs.append('WARNING :  %s  had no overlapping SNPs' % ' '.join(map(str, row.values)))
                    fail = True
                    nsnp = None
                elif not fail:
                    nsnp = float(p)
                    wuse = Wm[:, mod_best]
                    nzw = wuse != 0
                    for c in cols:
                        ovl[tgroup[c]][0] += int(nzw.sum())
                    if cm.any():
                        nmiss = int((cm & nzw).sum())
                        if (~cm).sum() == 0:
                            pmsgs.append('WARNING :  %s had no overlapping GWAS Z-scores, skipping this gene' %
                                         ' '.join(map(str, row.values)))
                            fail = True
                        elif nmiss > opt.max_impute * max(int(nzw.sum()), 1):
                            pmsgs.append('WARNING :  %s had %d / %d weight SNPs without a GWAS Z-score, skipping '
                                         'this gene.' % (' '.join(map(str, row.values)), nmiss, int(nzw.sum())))
                            fail = True
                        elif nmiss:
                            # Nothing is imputed here (falconer impute does that, once, for the
                            # whole file): the statistic is that of the predictor restricted to
                            # the SNPs the GWAS reports, w_o' z_o / sqrt(w_o' LD_oo w_o).
                            for c in cols:
                                ovl[tgroup[c]][1] += nmiss
                            wuse = np.where(cm, 0.0, wuse)
                            xwo = wuse @ X
                            r2w_use = float(xwo @ xwo) / (n - 1)
                twas = None
                if not fail:
                    r2u = r2w_use if (cm.any() and r2w_use is not None) else r2w
                    if r2u > 0:
                        twas = (wuse @ np.where(cm[:, None], 0.0, Zc)) / math.sqrt(r2u)
                    else:
                        fail = True
                        pmsgs.append('WARNING :  %s  had zero predictive accuracy, try a different model.' %
                                     ' '.join(map(str, row.values)))
                for m_ in pmsgs:
                    glog(m_)
                for j, c in enumerate(cols):
                    t = tgroup[c]
                    tb = rows_out.setdefault(t, _Row())
                    z = Zc[:, j]
                    if perm and not fail and twas[j] ** 2 > permz ** 2:
                        pv, pn, anl = _perm_test(wuse, np.where(np.isnan(z), 0.0, z), X, n, twas[j], opt.perm, rng,
                                                 obs=~cm)
                        tb['PERM.PV'][w], tb['PERM.N'][w], tb['PERM.ANL_PV'][w] = pv, float(pn), anl
                    if has_panel:
                        tb['PANEL'][w] = row['PANEL']
                    tb['FILE'][w] = wgt_file
                    tb['CHR'][w] = _num(row['CHR'])
                    tb['P0'][w] = _rchar_number(row['P0'])
                    tb['P1'][w] = _rchar_number(row['P1'])
                    tb['ID'][w] = row['ID']
                    tb['MODEL'][w] = model_name
                    if cvr2 is not None:
                        tb['MODELCV.R2'][w] = cvr2
                        tb['MODELCV.PV'][w] = cvpv
                    tb['NSNP'][w] = nsnp
                    if fail or not eq or topeqtl is None:
                        tb['EQTL.ID'][w] = None
                        tb['EQTL.R2'][w] = tb['EQTL.Z'][w] = tb['EQTL.GWAS.Z'][w] = None
                    else:
                        tb['EQTL.ID'][w] = rown[topeqtl]
                        tb['EQTL.R2'][w] = _nn(cv[0, eq[0]]) if cv is not None and eq[0] < cv.shape[1] else None
                        tb['EQTL.Z'][w] = _nn(Wm[topeqtl, eq[0]])
                        tb['EQTL.GWAS.Z'][w] = _nn(z[topeqtl])
                    topgwas = _which_max_sq(z)
                    if not fail and topgwas is not None:
                        tb['BEST.GWAS.ID'][w] = snp_ids[topgwas]
                        tb['BEST.GWAS.Z'][w] = float(z[topgwas])
                    else:
                        tb['BEST.GWAS.ID'][w] = None
                        tb['BEST.GWAS.Z'][w] = None
                    if not fail:
                        tb['NWGT'][w] = float(np.sum(Wm[:, mod_best] != 0))
                        tb['TWAS.Z'][w] = float(twas[j])
                        tb['TWAS.P'][w] = pnorm2(float(twas[j]))
                    else:
                        tb['TWAS.Z'][w] = None
                        tb['TWAS.P'][w] = None
                        fails[t] += 1
                    if coloc_on and not fail and eq and pnorm2(float(twas[j])) < opt.coloc_P:
                        # COLOC of the eQTL (the weight file's marginal Z-scores) and the GWAS
                        # signal over the gene's SNPs (falconer.coloc)
                        n_e = _num(row['N']) if 'N' in pos.columns else None
                        if n_e is None or not n_e >= 1:
                            n_e = panel_n.get(row['PANEL']) if (panel_n and has_panel) else None
                        if n_e is None or not n_e >= 1:
                            n_e = float(g.ntot) if getattr(g, 'ntot', None) is not None else None
                        if n_e is None or not n_e >= 1:
                            glog('WARNING : %s missing N.tot in weight file, skipping COLOC.' %
                                 ' '.join(map(str, row.values)))
                        else:
                            ez = ez_full
                            tr = traits[t]
                            if tr.has_beta_se:
                                gb, gv = tr.BETA[idx], tr.SE[idx] ** 2
                            else:
                                gb, gv = z / math.sqrt(opt.GWASN), np.full(p, 1.0 / opt.GWASN)
                            _, pp = gcoloc.abf(ez / math.sqrt(n_e), np.full(p, 1.0 / n_e), gb, gv)
                            if pp is not None and np.all(np.isfinite(pp)):
                                for h in range(5):
                                    tb['COLOC.PP%d' % h][w] = round(float(pp[h]), 3)
        return out_msgs, fails, hsq_w, {t: {k: dict.__getitem__(r, k) for k in r}
                                        for t, r in rows_out.items()}, ovl

    nproc = max(1, getattr(opt, 'threads', 1) or 1)
    results = _map_genes(gene_job, N, nproc if not perm else 1)
    # A weight file without `hsq`: FUSION prints the value left over from the previous file
    # (its exists("hsq") test sees the old variable).  That is reproduced only with
    # FASTTWAS_FUSION_COMPAT=1; by default such a gene gets NA.
    carry = bool(os.environ.get('FASTTWAS_FUSION_COMPAT'))
    hsq_last = None
    overlap = np.zeros((T, 2))
    for w, (msgs_w, fails_w, hsq_w, rows_w, ovl_w) in enumerate(results):
        overlap += np.asarray(ovl_w, dtype=float).reshape(T, 2)
        for m_ in msgs_w:
            log(m_)
        if hsq_w is not None or not carry:
            hsq_last = hsq_w
        for t, r in rows_w.items():
            tb = tables[t]
            for col, v in r.items():
                tb[col][w] = v
            if hsq_last is not None:
                tb['HSQ'][w] = hsq_last
        for t in range(T):
            fail_ctr[t] += fails_w[t]
    return tables, fail_ctr, overlap


class _Row(dict):
    """row['COL'][w] = value  stores value under 'COL' (lets the per-gene code be written
    as if it filled the output table directly)."""

    def __getitem__(self, col):
        return _Cell(self, col)


class _Cell(object):
    __slots__ = ('row', 'col')

    def __init__(self, row, col):
        self.row, self.col = row, col

    def __setitem__(self, w, v):
        dict.__setitem__(self.row, self.col, v)


_JOB = None


def _run_chunk(ws):
    return [_JOB(w) for w in ws]


def _pmap(job, N, nproc):
    """[job(0), ..., job(N-1)], one task per item, in forked workers when nproc > 1."""
    global _JOB
    if nproc <= 1 or N < 2:
        return [job(k) for k in range(N)]
    import multiprocessing as mp
    try:
        ctx = mp.get_context('fork')
    except ValueError:
        return [job(k) for k in range(N)]
    _JOB = job
    try:
        with ctx.Pool(min(nproc, N)) as pool:
            out = pool.map(_run_chunk, [[k] for k in range(N)], chunksize=1)
    finally:
        _JOB = None
    return [r[0] for r in out]


def _map_genes(job, N, nproc):
    """job(0..N-1) in order.  Genes are independent, so with nproc > 1 they are spread over
    forked worker processes (the read-only panel / genotypes / Z-scores are shared
    copy-on-write, nothing is pickled on the way in)."""
    global _JOB
    if nproc <= 1 or N < 2 * nproc:
        return [job(w) for w in range(N)]
    import multiprocessing as mp
    try:
        ctx = mp.get_context('fork')
    except ValueError:
        return [job(w) for w in range(N)]
    _JOB = job
    step = max(1, min(64, N // (4 * nproc)))
    chunks = [range(a, min(N, a + step)) for a in range(0, N, step)]
    try:
        with ctx.Pool(nproc) as pool:
            out = pool.map(_run_chunk, chunks)
    finally:
        _JOB = None
    return [r for ch in out for r in ch]


def _nn(v):
    v = float(v)
    return None if math.isnan(v) else v


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _qnorm(p):
    from scipy.special import ndtri
    return float(ndtri(p))


def _perm_test(w, z, X, n, twas, nperm, rng, batch=256, obs=None):
    """FUSION's adaptive permutation test: permute the weights over SNPs, stop once more
    than 10 permuted statistics exceed the observed one.  (Permutations are random in
    FUSION too; the procedure is the same, the random stream is NumPy's.)  obs: the SNPs
    with a GWAS Z-score; the weights are permuted among those only (permuting onto missing
    SNPs, whose z is 0, shrank the null and made PERM.PV anti-conservative)."""
    obs2 = twas ** 2
    stats = []
    done = 0
    oi = np.arange(len(w)) if obs is None else np.flatnonzero(obs)
    while done < nperm:
        b = min(batch, nperm - done)
        P = np.zeros((len(w), b))
        for k in range(b):
            P[oi, k] = rng.permutation(w[oi])
        XP = X.T @ P
        r2 = np.einsum('ij,ij->j', XP, XP) / (n - 1)
        with np.errstate(divide='ignore', invalid='ignore'):
            s = (z @ P) / np.sqrt(r2)
        stats.append(s)
        done += b
        allv = np.concatenate(stats)
        exc = np.cumsum(allv ** 2 > obs2)
        hit = np.nonzero(exc > 10)[0]
        if len(hit):
            i = hit[0] + 1
            return float(exc[i - 1] + 1) / (i + 1), i + 1, None
    allv = np.concatenate(stats)
    pv = float(np.sum(allv ** 2 > obs2)) / nperm
    sd = float(np.nanstd(allv, ddof=1))
    anl = pnorm2(twas / sd) if sd > 0 else None
    return pv, nperm, anl


def write_tables(tbl, out, log):
    """Main table + .MHC table, as FUSION."""
    N = len(tbl['ID'])

    def f(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return float('nan')
    mhc = [(tbl['CHR'][i] == 6) and f(tbl['P0'][i]) > 26e6 and f(tbl['P1'][i]) < 34e6 for i in range(N)]
    if any(mhc):
        log('Results in the MHC are written to %s.MHC , evaluate with caution due to complex LD structure' % out)
        _write(out + '.MHC', tbl, [i for i in range(N) if mhc[i]])
    _write(out, tbl, [i for i in range(N) if not mhc[i]])


def run(opt, log=print):
    """One chromosome (as FUSION) or several, one GWAS or several."""
    sums = opt.sumstats.split(',')
    outs = opt.out.split(',')
    if len(outs) != len(sums):
        raise ValueError('--out needs one path per --sumstats file')
    import time
    T_ = {}
    t0 = time.time()

    def tick(name):
        nonlocal t0
        T_[name] = T_.get(name, 0.0) + time.time() - t0
        t0 = time.time()
    panel = Panel(opt.weights, opt.weights_dir)
    pos = panel.pos
    tick('load panel')
    chroms = [c for c in str(opt.chr).split(',')] if opt.chr is not None else \
        list(dict.fromkeys(pos['CHR'].tolist()))
    multi_chr = len(chroms) > 1 or opt.chr is None
    chroms = [c for c in chroms if (pos['CHR'] == str(c)).any()]
    refs = {str(c): RefChr(opt.ref_ld_chr + str(c)) for c in chroms}
    rindex = RefIndex(refs)
    tick('load reference')
    nproc = max(1, getattr(opt, 'threads', 1) or 1)
    coloc_on = getattr(opt, 'coloc_P', None) is not None
    stats = [st.finish(rindex) for st in _pmap(lambda k: SumStats(sums[k], rindex, want_beta=coloc_on),
                                               len(sums), nproc)]
    tick('read sumstats')
    opt.panel_n = None
    if coloc_on:
        gwasn = getattr(opt, 'GWASN', None)
        if not all(st.has_beta_se for st in stats) and (gwasn is None or gwasn < 1):
            raise SystemExit('ERROR : GWAS BETA/SE columns or --GWASN flag required for COLOC analysis')
        if getattr(opt, 'PANELN', None):
            pn = pd.read_csv(opt.PANELN, sep='\t')
            opt.panel_n = dict(zip(pn['PANEL'].astype(str), pn['N'].astype(float)))
    overlap_tot = np.zeros((len(sums), 2))
    for chrom in chroms:
        sel = np.nonzero((pos['CHR'] == str(chrom)).to_numpy())[0]
        ref = refs[str(chrom)]
        traits = [st.align(str(chrom), ref) for st in stats]
        tick('align sumstats')
        tables, fails, ovl = assoc_chr(panel, sel, ref, traits, opt, log, opt.weights_dir)
        overlap_tot += ovl
        tick('genes')
        def wr(t):
            out = outs[t].replace('{chr}', str(chrom)) if '{chr}' in outs[t] else (
                outs[t] + '.' + str(chrom) + '.dat' if multi_chr else outs[t])
            msgs = []
            write_tables(tables[t], out, msgs.append)
            return msgs
        for t, msgs in enumerate(_pmap(wr, len(tables), nproc)):
            for m_ in msgs:
                log(m_)
            log('Analysis completed.')
            log('NOTE: %d / %d genes were skipped' % (fails[t], len(sel)))
            if len(sel) and fails[t] / len(sel) > 0.1:
                log('If a large number of genes were skipped, verify that your GWAS Z-scores, expression '
                    'weights, and LDREF data use the same SNPs (or nearly)')
        tick('write output')
    for t in range(len(sums)):
        tot, mis = overlap_tot[t]
        note = gss.overlap_note(int(tot - mis), int(tot), sums[t], 'weight SNPs of the tested genes', 0.95)
        if note:
            log(note + ' Genes with missing SNPs were tested with their remaining SNPs only, which lowers power.')
    if os.environ.get('FASTTWAS_TIMING'):
        log('Timing (s): ' + ', '.join('%s=%.2f' % kv for kv in T_.items()))
