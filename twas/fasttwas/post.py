"""
Joint / conditional TWAS analysis (FUSION.post_process.R, without plots and reports):

  * step-wise selection of jointly significant features on a chromosome and joint /
    conditional estimates             (.joint_included.dat, .joint_dropped.dat)
  * per-locus selection and GWAS association conditioned on the selected features
    (printed summary; .loc_<i>.cond with --save_loci)
  * the omnibus test across reference panels of the same gene (--omnibus)

Same formulas and selection rules as FUSION.  Reference genotypes stay packed: only the
SNPs of the tested features (and of each locus) are decoded.
"""
import math
import os

import numpy as np
import pandas as pd
from scipy.stats import chi2

from . import rformat
from .assoc import CODER, RefChr, allele_qc, pnorm2, read_sumstats
from .panel import Panel, _load_gene


def _qnorm_upper(p):
    from scipy.special import ndtri
    return -float(ndtri(p))


def _read_twas(path):
    df = pd.read_csv(path, sep=r'\s+', dtype=str, keep_default_na=False, na_values=[])
    if 'TWAS.P' not in df.columns:
        raise ValueError('ERROR: --input does not contain TWAS.P column header')
    for c in ('TWAS.Z', 'TWAS.P', 'P0', 'P1'):
        df[c] = pd.to_numeric(df[c].replace('NA', np.nan), errors='coerce')
    return df


class _Weights(object):
    """Weights of a FILE entry of a TWAS table: from a packed panel if given, else the .RDat."""

    def __init__(self, panel_path, weights_dir):
        self.panel = Panel(panel_path, weights_dir) if panel_path else None
        self.by_wgt = None
        if self.panel is not None:
            self.by_wgt = {w: i for i, w in enumerate(self.panel.pos['WGT'])}

    def get(self, path):
        if self.panel is not None and self.panel.packed:
            for key in (path, os.path.basename(path)):
                if key in self.by_wgt:
                    return self.panel.gene(self.by_wgt[key])
            parts = path.replace('//', '/').split('/')
            for k in range(1, len(parts)):
                key = '/'.join(parts[k:])
                if key in self.by_wgt:
                    return self.panel.gene(self.by_wgt[key])
        d = _load_gene(path)

        class G(object):
            pass
        g = G()
        g.snp = np.array(d['snp'], dtype=object)
        g.pos = d['pos']
        g.W, g.models = d['W'], d['models']
        g.a1c, g.a2c = CODER.encode(np.array(d['a1'], dtype=object)), CODER.encode(np.array(d['a2'], dtype=object))
        return g


def _predicted(ref, wts, wl, model_col, name_of):
    """Predicted expression in the reference for every feature of wl: (n x G) matrix (as
    FUSION: weights of the model named in MODEL, flipped to the reference alleles, applied
    to standardised genotypes), plus the mask of reference SNPs used by any feature."""
    n = ref.n
    G = len(wl)
    ge = np.full((n, G), np.nan)
    used = np.zeros(len(ref.snp), dtype=bool)
    rows_index = pd.Index(ref.snp)
    first = ~pd.Series(ref.snp).duplicated(keep='first').to_numpy()
    lut = pd.Series(np.nonzero(first)[0], index=ref.snp[first])
    for i in range(G):
        g = wts.get(wl['FILE'].iloc[i])
        W = np.where(np.isnan(g.W), 0.0, g.W)
        idx = lut.reindex(g.snp).to_numpy()
        keep = ~np.isnan(idx)
        idx = idx[keep].astype(np.int64)
        W = W[keep]
        used[idx] = True
        _, flip = allele_qc(g.a1c[keep], g.a2c[keep], ref.a1[idx], ref.a2[idx])
        W[flip] = -W[flip]
        want = name_of(i)
        mod = [k for k, c in enumerate(g.models) if c == want]
        if not mod:
            continue
        w = W[:, mod[0]]
        if want[:4] == 'top1' and len(w):
            # the top1 column holds the marginal eQTL Z-scores: the model is the lead SNP alone
            # (as assoc does)
            k = int(np.argmax(w ** 2))
            w = np.where(np.arange(len(w)) == k, w, 0.0)
        X = ref.bed.standardized(idx, zero_mono=True)          # p x n
        ge[:, i] = w @ X
    return ge, used


def _scale_cols(a):
    mu = a.mean(axis=0)
    c = a - mu
    with np.errstate(invalid='ignore', divide='ignore'):
        return c / np.sqrt((c * c).sum(axis=0) / (a.shape[0] - 1))


def _cor(a):
    s = _scale_cols(a)
    return (s.T @ s) / (a.shape[0] - 1)


class NA(object):
    """marks R's NA (as opposed to NaN) in a numeric column"""


def _fmt_write(path, cols, digits=2, na=None):
    """write.table(format(data.frame, digits), quote=F, row.names=F, sep='\\t').
    na: {column: boolean mask of entries that are NA in R}; other NaN print as NaN."""
    out = {}
    for k, v in cols.items():
        if isinstance(v, np.ndarray) and v.dtype.kind in 'iu':
            out[k] = rformat.format_int(v.tolist())
            continue
        v = list(v)
        if len(v) and isinstance(v[0], str):
            out[k] = v
        else:
            msk = None if na is None else na.get(k)
            out[k] = rformat.format_real([None if (x is None or (msk is not None and msk[i])) else float(x)
                                          for i, x in enumerate(v)], digits)
    rformat.write_table(path, out, list(cols.keys()))


def _select(z, ld, zthresh, max_r2, cand, max_cz_increase=None, log=None, files=None, verbose=0):
    """FUSION's step-wise selection.  cand: features eligible (bool).  With
    max_cz_increase (the chromosome-wide pass) features whose conditional statistic grows
    by more than that over the marginal one are dropped as unstable.  -> keep mask"""
    G = len(z)
    cond = np.where(cand, z, 0.0)
    keep = np.zeros(G, dtype=bool)
    drop = np.zeros(G, dtype=bool)
    if not np.any(cond ** 2 > zthresh ** 2):
        return None
    while np.any(cond ** 2 > zthresh ** 2):
        k = int(np.argmax(cond ** 2))
        keep[k] = True
        if verbose > 1 and log:
            log('%s added to model with conditional Z-score of %s' % (files[k], rformat.format_num(cond[k], 3)))
        dinv = np.linalg.inv(ld[np.ix_(keep, keep)])
        zk = z[keep]
        it = range(G) if max_cz_increase is not None else np.nonzero(cond != 0)[0]
        for i in it:
            if keep[i] or drop[i]:
                cond[i] = 0.0
            elif np.max(ld[i, keep] ** 2) > max_r2:
                cond[i] = 0.0
            else:
                l = ld[i, keep]
                b = z[i] - l @ (dinv @ zk)
                v = 1.0 - l @ dinv @ l
                cond[i] = 0.0 if v < 0 else b / math.sqrt(v)
        if max_cz_increase is not None:
            unstable = cond ** 2 > z ** 2 + max_cz_increase ** 2
            if unstable.any():
                drop[unstable] = True
                cond[unstable] = 0.0
    return keep & ~drop


_CACHE = {}


def _cached(key, make):
    if key not in _CACHE:
        _CACHE[key] = make()
    return _CACHE[key]


def run_chr(opt, log, chrom, input_path, sumstats_path, out):
    wl = _read_twas(input_path)
    wl = wl[(wl['CHR'].astype(str) == str(chrom)) & (wl['TWAS.P'] < opt.minp_input) & wl['TWAS.P'].notna()]
    wl = wl.reset_index(drop=True)
    ref = RefChr(opt.ref_ld_chr + str(chrom))
    n = ref.n
    wts = _cached(('w', getattr(opt, 'weights', None)),
                  lambda: _Weights(getattr(opt, 'weights', None), getattr(opt, 'weights_dir', '')))

    if opt.omnibus:
        return _omnibus(opt, log, wl, ref, wts, out)

    ge, used = _predicted(ref, wts, wl, 'MODEL', lambda i: wl['MODEL'].iloc[i])
    ge = _scale_cols(ge)
    ld = (ge.T @ ge) / (n - 1)
    z = wl['TWAS.Z'].to_numpy(dtype=np.float64)
    G = len(wl)
    if opt.zthresh:
        zthresh = opt.zthresh
    else:
        zthresh = _qnorm_upper(0.05 / G / 2) if G else float('inf')
    if opt.verbose > 1:
        log('%d weights considered, a weight must have Z^2 > %s to be retained in the model' % (
            G, rformat.format_num(zthresh ** 2, 3)))
    ld = np.where(ld ** 2 < opt.min_r2, 0.0, ld)
    files = wl['FILE'].tolist()

    keep = _select(z, ld, zthresh, opt.max_r2, np.ones(G, dtype=bool), opt.max_cz_increase, log, files,
                   opt.verbose)
    if keep is None:
        if opt.verbose > 0:
            log('WARNING: no models had an absolute marginal association statistic higher than %s. Skipping' %
                rformat.format_num(zthresh, 3))
    else:
        dinv = np.linalg.inv(ld[np.ix_(keep, keep)])
        jb = dinv @ z[keep]
        jse = np.sqrt(np.diag(dinv))
        jz = jb / jse
        _fmt_write(out + '.joint_included.dat', {
            'FILE': [files[i] for i in np.nonzero(keep)[0]], 'ID': wl['ID'][keep].tolist(),
            'TWAS.Z': z[keep], 'TWAS.P': wl['TWAS.P'].to_numpy()[keep], 'JOINT.BETA': jb,
            'JOINT.BETA.SE': jse, 'JOINT.Z': jz, 'JOINT.P': [pnorm2(v) for v in jz]})
        nk = ~keep
        L = ld[np.ix_(nk, keep)]
        cb = z[nk] - L @ (dinv @ z[keep])
        cv = 1.0 - np.einsum('ij,jk,ik->i', L, dinv, L)
        neg = cv < 0                                # FUSION sets these variances to NA
        cv = np.where(neg, np.nan, cv)
        cse = np.sqrt(cv)
        cz = cb / cse
        _fmt_write(out + '.joint_dropped.dat', {
            'FILE': [files[i] for i in np.nonzero(nk)[0]], 'ID': wl['ID'][nk].tolist(),
            'TWAS.Z': z[nk], 'TWAS.P': wl['TWAS.P'].to_numpy()[nk], 'COND.BETA': cb,
            'COND.BETA.SE': cse, 'COND.Z': cz,
            'COND.P': [float('nan') if math.isnan(v) else pnorm2(v) for v in cz]},
            na={'COND.BETA.SE': neg, 'COND.Z': neg, 'COND.P': neg})

    # ---- conditional GWAS per locus ----
    def load_ss():
        ss = read_sumstats(sumstats_path)
        ss = ss[~ss['SNP'].duplicated(keep='first')]
        return (pd.Index(ss['SNP'].to_numpy()), CODER.encode(ss['A1'].to_numpy()),
                CODER.encode(ss['A2'].to_numpy()), ss['Z'].to_numpy(dtype=np.float64))
    sidx, sa1, sa2, sz = _cached(('ss', sumstats_path), load_ss)
    m = sidx.get_indexer(ref.snp)
    missing = m < 0
    mm = np.where(missing, 0, m)
    a1 = np.where(missing, ref.a1, sa1[mm])
    a2 = np.where(missing, ref.a2, sa2[mm])
    Z = np.where(missing, np.nan, sz[mm])
    _, flip = allele_qc(a1, a2, ref.a1, ref.a2)
    Z[flip] = -Z[flip]

    # contiguous runs of reference SNPs used by any feature -> loci, +/- locus_win
    if not used.any():
        return
    d = np.diff(np.concatenate(([0], used.astype(np.int8), [0])))
    starts = np.nonzero(d == 1)[0]
    ends = np.nonzero(d == -1)[0] - 1
    bp = ref.pos
    ls = bp[starts] - opt.locus_win
    le = bp[ends] + opt.locus_win
    if opt.verbose > 0:
        log('%d strictly non-overlapping loci' % len(ls))
    cs, ce = [ls[0]], [le[0]]
    for i in range(1, len(ls)):
        if ls[i] < ce[-1]:
            ce[-1] = max(ce[-1], le[i])
        else:
            cs.append(ls[i])
            ce.append(le[i])
    if opt.verbose > 0:
        log('consolidated to %d non-overlapping loci with %d bp buffer' % (len(cs), int(opt.locus_win)))
    P0, P1 = wl['P0'].to_numpy(dtype=np.float64), wl['P1'].to_numpy(dtype=np.float64)
    for i in range(len(cs)):
        cand = (P0 < ce[i]) & (P1 > cs[i])
        jk = _select(z, ld, zthresh, opt.max_r2, cand)
        if jk is None:
            if opt.verbose > 0:
                log('WARNING: no models in CLUMP %d had an absolute marginal association statistic higher '
                    'than %s. Skipping' % (i + 1, rformat.format_num(zthresh, 3)))
            continue
        dinv = np.linalg.inv(ld[np.ix_(jk, jk)])
        cur = np.nonzero((bp > cs[i]) & (bp < ce[i]))[0]
        snp_z = Z[cur]
        X = ref.bed.standardized(cur, zero_mono=True)                      # p_loc x n
        sgl = (X @ ge[:, jk]) / (n - 1)                    # SNP x selected-feature correlation
        cb = snp_z - sgl @ (dinv @ z[jk])
        with np.errstate(invalid='ignore'):
            cse = np.sqrt(1.0 - np.einsum('ij,jk,ik->i', sgl, dinv, sgl))
            auto = np.nanmax(sgl ** 2, axis=1) > opt.max_r2
        cb[auto] = 0.0
        cse[auto] = 1.0
        with np.errstate(invalid='ignore', divide='ignore'):
            cz = cb / cse
        pv = np.array([float('nan') if math.isnan(v) else pnorm2(v) for v in snp_z])
        pvc = np.array([float('nan') if math.isnan(v) else pnorm2(v) for v in cz])
        if opt.save_loci:
            zna = np.isnan(snp_z)                   # SNP absent from the GWAS: NA (not NaN)
            _fmt_write('%s.loc_%d.cond' % (out, i + 1), {
                'SNP': ref.snp[cur].tolist(), 'POS': np.asarray(bp[cur], dtype=np.int64), 'GWAS.Z': snp_z, 'GWAS.P': pv,
                'GWAS_cond.Z': cz, 'GWAS_cond.P': pvc},
                na={'GWAS.Z': zna, 'GWAS.P': zna, 'GWAS_cond.Z': zna & ~auto, 'GWAS_cond.P': zna & ~auto})
        f3 = lambda v: rformat.format_num(float(v), 3)  # noqa: E731
        sq = snp_z ** 2
        top = int(np.nanargmax(sq)) if not np.all(np.isnan(sq)) else 0
        log('locus %d best GWAS Chisq\t%s' % (i + 1, f3(np.nanmax(sq))))
        log('locus %d best GWAS Chisq conditioned\t%s' % (i + 1, f3(cz[top] ** 2)))
        log('locus %d best conditioned Chisq\t%s' % (i + 1, f3(np.nanmax(cz ** 2))))


def _omnibus(opt, log, wl, ref, wts, out):
    """Omnibus test for genes (ID) with several models (FILE), as FUSION --omnibus."""
    ids = wl['ID']
    dup = list(dict.fromkeys(ids[ids.duplicated()].tolist()))
    corr_lines = ['GENE\tREF1\tREF2\tCORR']
    pv_lines = ['GENE\tNUM.REF\tMIN.TWAS.P\tNUM.REF.PRUNED\tOMNIBUS.P']
    for gname in dup:
        cur = np.nonzero((ids == gname).to_numpy())[0]
        sub = wl.iloc[cur].reset_index(drop=True)
        M = len(cur)
        if opt.omnibus_corr is not None and opt.omnibus_corr != 'best':
            name_of = lambda i: opt.omnibus_corr  # noqa: E731
        else:
            name_of = lambda i: sub['MODEL'].iloc[i]  # noqa: E731
        ge, _ = _predicted(ref, wts, sub, 'MODEL', name_of)
        ok = ~np.isnan(ge).all(axis=0)
        ge, sub = ge[:, ok], sub[ok].reset_index(drop=True)
        names = [os.path.basename(os.path.dirname(f)) for f in sub['FILE']]
        if ge.shape[1] <= 1:
            continue
        c = _cor(ge)
        zz = sub['TWAS.Z'].to_numpy(dtype=np.float64)

        def pairs(idx):
            rows = []
            for b in range(len(idx)):
                for a in range(b):
                    rows.append((names[idx[a]], names[idx[b]], c[idx[a], idx[b]]))
            vals = rformat.format_real([r[2] for r in rows], 3)
            return ['%s\t%s\t%s\t%s' % (gname, r[0], r[1], v) for r, v in zip(rows, vals)]
        if opt.omnibus_corr is not None:
            corr_lines += pairs(list(range(len(names))))
            continue
        pruned = np.zeros(len(zz), dtype=bool)
        for i in np.argsort(-zz ** 2, kind='stable'):
            if not pruned[i]:
                pruned[c[i] ** 2 > opt.max_r2] = True
                pruned[i] = False
        k = np.nonzero(~pruned)[0]
        if len(k) > 1:
            stat = zz[k] @ np.linalg.solve(c[np.ix_(k, k)], zz[k])
            pv = float(chi2.sf(stat, len(k)))
            corr_lines += pairs(list(k))
            pv_lines.append('\t'.join([gname, str(M), rformat.format_num(float(sub['TWAS.P'].min()), 3),
                                       str(len(k)), rformat.format_num(pv, 3), '']))
    with open(out + '.CORR.dat', 'w') as f:
        f.write('\n'.join(corr_lines) + '\n')
    if opt.omnibus_corr is None:
        with open(out + '.omnibus.pv', 'w') as f:
            f.write('\n'.join(pv_lines) + '\n')


def run(opt, log=print):
    inputs = opt.input.split(',')
    sums = opt.sumstats.split(',') if opt.sumstats else [None] * len(inputs)
    outs = opt.out.split(',')
    chroms = str(opt.chr).split(',')
    if not (len(inputs) == len(sums) == len(outs)):
        raise ValueError('--input, --sumstats and --out need the same number of entries')
    for inp, ss, out in zip(inputs, sums, outs):
        for c in chroms:
            f = lambda s: s.replace('{chr}', c)  # noqa: E731
            # several chromosomes without a {chr} placeholder: one output prefix per chromosome
            o = f(out) if ('{chr}' in out or len(chroms) == 1) else '%s.%s' % (out, c)
            run_chr(opt, log, c, f(inp), f(ss) if ss else None, o)
