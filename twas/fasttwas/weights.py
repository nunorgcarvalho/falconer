"""TWAS expression weights: heritability gate, top1 / lasso / elastic net / BLUP / BSLMM and
cross-validation for any number of genes in one process (the job of
FUSION.compute_weights.R with plink, GCTA, GEMMA and glmnet).

All models of a gene are fitted by one engine (unified.py) from shared pieces: the cis
genotypes are decoded and standardised once per window, one kinship and its
eigen-decomposition serve the REML gate (falconer.reml), BLUP and BSLMM, and one
coordinate-descent solver (falconer.penreg) fits the lasso and the elastic net.  The same
REML and solver are used across the suite; MESC builds its expression scores from the
weight panels written here.

Phenotypes that share a cis window and the same individuals (isoforms, splice junctions,
several conditions) share every phenotype-independent computation.  Outputs are FUSION's
formats (.wgt.RDat, .pos) plus the packed panel (.npz).
"""
import math
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd
from scipy import special

from . import kernel, plinkio, rdata, rrng
from falconer import penreg, reml

NA = rdata.NA_REAL if hasattr(rdata, 'NA_REAL') else float('nan')
MODELS = ('blup', 'lasso', 'top1', 'enet', 'bslmm')


class SkipGene(Exception):
    pass


# ----------------------------------------------------------------------------------
# small emulations of R / plink number handling
# ----------------------------------------------------------------------------------
def r15(v):
    """a double after R's write.table (15 significant digits) and re-parsing"""
    return np.array([float('%.15g' % x) for x in np.asarray(v, dtype=float)])


def r_scale(v):
    """R's scale() of a vector (sums accumulate in long double, as R's do)"""
    v = np.asarray(v, dtype=float)
    c = v - float(np.sum(v, dtype=np.longdouble) / len(v))
    return c / math.sqrt(float(np.sum(c * c, dtype=np.longdouble)) / (len(v) - 1))


def rank_normalize(x):
    """qnorm((rank(x, ties = "average") - 0.5) / n)"""
    x = np.asarray(x, dtype=float)
    n = len(x)
    order = np.argsort(x, kind='stable')
    xs = x[order]
    r = np.empty(n)
    start = np.concatenate(([0], np.nonzero(xs[1:] != xs[:-1])[0] + 1, [n]))
    for a, b in zip(start[:-1], start[1:]):
        r[order[a:b]] = 0.5 * (a + 1 + b)
    return special.ndtri((r - 0.5) / n)


def cut_folds(n, k):
    """cut(seq(1, n), breaks = k, labels = FALSE)"""
    x = np.arange(1, n + 1, dtype=float)
    nb = k + 1
    lo, hi = 1.0, float(n)
    dx = hi - lo
    if dx == 0:
        return np.ones(n, dtype=np.int64)
    by = (hi - lo) / (nb - 1)
    br = np.array([lo + i * by for i in range(nb)])
    br[-1] = hi
    br[0] = lo - dx / 1000.0
    br[-1] = hi + dx / 1000.0
    # .bincode(right = TRUE): interval i holds breaks[i] < x <= breaks[i + 1]
    return np.searchsorted(br, x, side='left').astype(np.int64)


def lm_stats(y, x):
    """adjusted R2 and slope P-value of summary(lm(y ~ x)); (NA, NA) if x is constant"""
    n = len(y)
    xc = x - x.mean()
    sxx = float(xc @ xc)
    if not np.isfinite(sxx) or sxx == 0 or math.sqrt(sxx / (n - 1)) == 0:
        return NA, NA
    yc = y - y.mean()
    b = float(xc @ yc) / sxx
    res = yc - b * xc
    rss = float(res @ res)
    mss = b * b * sxx
    r2 = mss / (mss + rss)
    adj = 1.0 - (1.0 - r2) * ((n - 1.0) / (n - 2.0))
    se = math.sqrt(rss / (n - 2.0) / sxx)
    t = b / se if se > 0 else float('inf') * (1 if b >= 0 else -1)
    p = 2.0 * float(special.stdtr(n - 2.0, -abs(t)))
    return adj, p


# ----------------------------------------------------------------------------------
# cross-validation folds (depend only on N, the number of folds and whether enet runs)
# ----------------------------------------------------------------------------------
_FOLD_CACHE = {}


def fold_plan(n, crossval, with_enet):
    key = (n, crossval, with_enet)
    if key in _FOLD_CACHE:
        return _FOLD_CACHE[key]
    rng = rrng.RRandom(1)
    plan = dict(perm=None, folds=None, enet_fold=[], enet_full=None)
    if crossval > 1:
        plan['perm'] = rng.sample(n) - 1                    # cv.sample, 0-based
        plan['folds'] = cut_folds(n, int(crossval))
        for i in range(1, int(crossval) + 1):
            ntr = int((plan['folds'] != i).sum())
            plan['enet_fold'].append(rng.sample_vec(np.resize(np.arange(1, 6), ntr)) if with_enet else None)
    if with_enet:
        plan['enet_full'] = rng.sample_vec(np.resize(np.arange(1, 6), n))
    _FOLD_CACHE[key] = plan
    return plan


# ----------------------------------------------------------------------------------
# heritability: plink --make-grm-bin + gcta_nr_robust --reml
# ----------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------
# enet: cv.glmnet(x, y, alpha = 0.5, nfolds = 5, intercept = T, standardize = F)
# ----------------------------------------------------------------------------------
def glmnet_path(X, rows, y, alpha=0.5, **kw):
    """elastic-net / lasso path of the shared solver (falconer.penreg.path)"""
    try:
        return penreg.path(X, rows, y, alpha, **kw)
    except penreg.PenRegError as e:
        raise SkipGene(str(e))


_POOL = None


def set_threads(n):
    """the path fits and MCMC chains of one gene run in a thread pool: the C kernels release
    the GIL."""
    global _POOL
    if n and n > 1:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(int(n))
    else:
        _POOL = None


# ----------------------------------------------------------------------------------
# lasso: plink --lasso h2
# ----------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------
# blup: GEMMA -bslmm 2  (ridge regression with the REML variance ratio)
# ----------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------
# bslmm: GEMMA -bslmm 1  (Bayesian sparse linear mixed model, MCMC)
# ----------------------------------------------------------------------------------
BSLMM_STEPS = (100000, 1000000, 1000)      # GEMMA's burn-in and sampling steps; FUSION's -rpace


# ----------------------------------------------------------------------------------
# one cis window (genotypes of a set of individuals), shared by its phenotypes
# ----------------------------------------------------------------------------------
def _a1_major(G, founder):
    """SNPs whose A1 allele is the more common one among founders: plink (without
    --keep-allele-order) swaps A1/A2 of these whenever it writes a fileset."""
    Gf = G if founder is None or founder.all() else G[:, founder]
    n2 = (Gf == 2).sum(axis=1)
    n0 = (Gf == 0).sum(axis=1)
    return n2 > n0                      # 2*n2 + n1 > 2*n0 + n1


class Window(object):
    def __init__(self, bed, cols, rows, covar=None, resid=False, tag=0):
        """bed: plinkio.Bed; cols: SNP indices; rows: individuals (indices into the .fam,
        in .fam order); covar: matched covariate matrix (for --resid).

        FUSION works on the fileset `plink --make-bed --keep` writes, in which plink has
        made A1 the minor allele of the kept individuals; self.flip marks the SNPs whose
        alleles are swapped relative to the input .bim (genotypes are counted accordingly)."""
        self.cols = np.asarray(cols, dtype=np.int64)
        self.rows = np.asarray(rows, dtype=np.int64)
        self.n = len(self.rows)
        self.p = len(self.cols)
        fam = bed.fam.iloc[self.rows]
        self.founder = ((fam['PID'].astype(str).values == '0') & (fam['MID'].astype(str).values == '0'))
        G = bed.standardized(self.cols, self.rows, mode=-1)        # p x n, -1 missing
        self.flip = _a1_major(G, self.founder)
        fl = self.flip.astype(np.uint8)
        if self.flip.any():
            G = bed.standardized(self.cols, self.rows, mode=-1, flip=fl)
        X = bed.standardized(self.cols, self.rows, mode=2, zero_mono=True, flip=fl)
        self.n_mono = int((~(X != 0).any(axis=1)).sum())
        if covar is not None and resid:
            C = np.column_stack([np.ones(self.n), covar])
            X = X - (X @ C) @ np.linalg.solve(C.T @ C, C.T)
            X = X - X.mean(axis=1, keepdims=True)
            sd = np.sqrt((X * X).sum(axis=1) / (self.n - 1))
            with np.errstate(divide='ignore', invalid='ignore'):
                X = X / sd[:, None]
            X[~np.isfinite(X).all(axis=1)] = 0.0
        self.X = np.ascontiguousarray(X)
        self.tag = int(tag)

    def bim(self, bim):
        """the .bim of the fileset plink writes for this window (alleles swapped where
        flipped)"""
        b = bim.copy()
        a1, a2 = b['A1'].values.copy(), b['A2'].values.copy()
        b['A1'] = np.where(self.flip, a2, a1)
        b['A2'] = np.where(self.flip, a1, a2)
        return b


# ----------------------------------------------------------------------------------
# one phenotype
# ----------------------------------------------------------------------------------
def fit_gene(win, pheno, opt, gene_id='gene', covar=None, covar_gcta=None, pheno_gcta=None,
             bim=None, fam=None, log=None):
    """Heritability gate and all requested prediction models for one phenotype on window
    `win` (the unified engine, unified.py).

    pheno:      phenotype of win.rows (after --rn, before covariates)
    covar:      matched covariates (n x c) or None
    pheno_gcta: phenotype used for the heritability estimate (covariates enter as fixed effects)
    Returns dict(W, models, cv, hsq, hsq_pv, ntot) or raises SkipGene.
    """
    from . import unified
    say = log or (lambda *a: None)
    models = list(opt.models)
    n = win.n
    y_file = np.asarray(pheno, dtype=float)
    if covar is not None:
        C = np.column_stack([np.ones(n), covar])
        coef, _, _, _ = np.linalg.lstsq(C, y_file, rcond=None)
        res = y_file - C @ coef
        tss = float(((y_file - y_file.mean()) ** 2).sum())
        say('%s variance in phenotype explained by covariates' % rdata_num(1.0 - float(res @ res) / tss))
        y_model = r_scale(res)
    else:
        y_model = y_file
    # --- heritability (falconer.reml on the window's kinship)
    if opt.hsq_set is None:
        A, eig = unified.kinship(win)
        yg = np.asarray(pheno_gcta if pheno_gcta is not None else y_file, dtype=float)
        try:
            h = reml.reml(A, yg, covar_gcta if covar is not None else None, eig=eig)
        except reml.RemlError as e:
            raise SkipGene('REML failed (%s), skipping gene' % e)
        hsq = np.array([h['hsq'], h['hsq_se']])
        hsq_pv = h['pval']
        say('Heritability (se): %s %s LRT P-value: %s' % (rdata_num(hsq[0]), rdata_num(hsq[1]), rdata_num(hsq_pv)))
        if hsq[0] < 0 or hsq_pv > opt.hsq_p:
            e = SkipGene('heritability %s; LRT P-value %s : skipping gene' % (rdata_num(hsq[0]), rdata_num(hsq_pv)))
            e.hsq, e.hsq_pv = hsq, hsq_pv
            raise e
    else:
        hsq = np.array([float(opt.hsq_set)])
        hsq_pv = NA
    if win.n_mono:
        say('WARNING : %d SNPs could not be scaled and were zeroed out, make sure all SNPs are polymorphic'
            % win.n_mono)
    y = r_scale(np.asarray(y_model, dtype=float))
    t0 = time.time()
    W, cv = unified.fit(win, y, models, hsq, opt, pool=_POOL)
    if os.environ.get('FASTTWAS_TIMING'):
        sys.stderr.write('timing %s: unified=%.3f\n' % (gene_id, time.time() - t0))
    return dict(W=W, models=models, cv=cv, has_cv=opt.crossval > 1, hsq=hsq, hsq_pv=hsq_pv, ntot=n)


def rdata_num(x):
    return '%.7g' % x if x == x else 'NA'


# ----------------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------------
def _bim_frame(bim):
    chrs = bim['CHR'].astype(str).values
    try:
        v1 = np.array([int(c) for c in chrs], dtype=np.int32)
    except ValueError:
        v1 = np.array(chrs, dtype=object)
    cols = dict(V1=v1, V2=np.array(bim['SNP'].astype(str).values, dtype=object),
                V3=np.asarray(bim['CM'].values, dtype=np.float64),
                V4=np.asarray(bim['BP'].values, dtype=np.int32),
                V5=np.array(bim['A1'].astype(str).values, dtype=object),
                V6=np.array(bim['A2'].astype(str).values, dtype=object))
    return rdata.RFrame(cols)


def write_rdat(path, res, bim):
    """save(wgt.matrix, snps, cv.performance, hsq, hsq.pv, N.tot, file = OUT.wgt.RDat)"""
    from collections import OrderedDict
    snp = [str(s) for s in bim['SNP'].values]
    obj = OrderedDict()
    obj['wgt.matrix'] = rdata.matrix(res['W'], snp, res['models'])
    obj['snps'] = _bim_frame(bim)
    if res.get('has_cv', True):
        obj['cv.performance'] = rdata.matrix(res['cv'], ['rsq', 'pval'], res['models'])
    else:                       # FUSION leaves the logical matrix(NA, 2, M) untouched
        obj['cv.performance'] = rdata.matrix(np.full(res['cv'].shape, rdata.NA_INT, dtype=np.int32),
                                             ['rsq', 'pval'], res['models'], logical=True)
    obj['hsq'] = np.asarray(res['hsq'], dtype=np.float64)
    hp = res['hsq_pv']
    obj['hsq.pv'] = rdata.RLogicalNA() if hp != hp else np.array([hp], dtype=np.float64)
    obj['N.tot'] = np.array([res['ntot']], dtype=np.int32)
    rdata.save(path, obj)


def gene_record(res, bim):
    """the in-memory form panel.pack_genes() takes (same as panel._load_gene)"""
    return dict(W=res['W'], models=list(res['models']), rown=[str(s) for s in bim['SNP'].values],
                chr=[str(c) for c in bim['CHR'].values], snp=[str(s) for s in bim['SNP'].values],
                pos=np.asarray(bim['BP'].values, dtype=np.int64),
                a1=[str(a) for a in bim['A1'].values], a2=[str(a) for a in bim['A2'].values],
                hsq=np.asarray(res['hsq'], dtype=np.float64), hsq_pv=float(res['hsq_pv']),
                ntot=float(res['ntot']), cv=res['cv'], cv_rows=['rsq', 'pval'], cv_cols=list(res['models']))


# ----------------------------------------------------------------------------------
# drivers
# ----------------------------------------------------------------------------------
def _snp_tag(bim):
    """a number identifying a window's SNP set (seeds the lasso Monte-Carlo draw)"""
    return zlib.crc32('\n'.join(str(x) for x in bim['SNP'].values).encode())


def _ids(df):
    return (df.iloc[:, 0].astype(str) + ' ' + df.iloc[:, 1].astype(str)).values


def _read_covar(path):
    cov = pd.read_csv(path, sep=r'\s+', dtype=str)
    vals = cov.iloc[:, 2:].astype(float).values
    return _ids(cov), vals


def _first_match(keys, table_keys):
    """R's match(keys, table_keys): index of the first occurrence, -1 if absent"""
    first = {}
    for i, k in enumerate(table_keys):
        if k not in first:
            first[k] = i
    return np.array([first.get(k, -1) for k in keys], dtype=np.int64)


def _prepare(fam_ids, pheno_ids, pheno_vals, covar_ids, covar_vals, opt, from_fam):
    """FUSION's sample matching.  Returns (rows into the .fam, phenotype (after --rn),
    phenotype as GCTA reads it, covariates) for the individuals analysed."""
    rows = np.arange(len(fam_ids))
    if pheno_ids is not None:
        m = _first_match(fam_ids, pheno_ids)
        keepm = m >= 0
        rows = rows[keepm]
        y = np.asarray(pheno_vals, dtype=float)[m[keepm]]
    else:
        y = np.asarray(pheno_vals, dtype=float)
    ok = np.isfinite(y) & (y != -9)
    if not ok.all():
        rows, y = rows[ok], y[ok]
    y_gcta = y.copy()
    if opt.rn:
        y = rank_normalize(y)
        y_gcta = r15(y)
    elif from_fam:
        y_gcta = r15(y)
    C = None
    if covar_ids is not None:
        m = _first_match(np.asarray(fam_ids)[rows], covar_ids)
        keepm = m >= 0
        rows, y, y_gcta = rows[keepm], y[keepm], y_gcta[keepm]
        C = covar_vals[m[keepm]]
    return rows, y, y_gcta, C


class _Opt(object):
    pass


def _norm_opt(opt):
    o = _Opt()
    models = []
    for m in str(getattr(opt, 'models', 'blup,lasso,top1,enet')).split(',') + ['top1']:
        if m and m not in models:
            models.append(m)
    for m in models:
        if m not in MODELS:
            raise SystemExit('ERROR: --models flag included invalid models')
    o.models = models
    o.hsq_p = float(getattr(opt, 'hsq_p', 0.01))
    hs = getattr(opt, 'hsq_set', None)
    o.hsq_set = None if hs is None else float(hs)
    o.crossval = float(getattr(opt, 'crossval', 5))
    o.rn = bool(getattr(opt, 'rn', False))
    o.resid = bool(getattr(opt, 'resid', False))
    o.save_hsq = bool(getattr(opt, 'save_hsq', False))
    o.verbose = int(getattr(opt, 'verbose', 1))
    o.seed = int(getattr(opt, 'seed', 1) or 0)
    ll = getattr(opt, 'lasso_lambda', None)
    o.lasso_lambda = None if ll is None else float(ll)
    bs = getattr(opt, 'bslmm_steps', None)
    o.bslmm_steps = tuple(int(v) for v in str(bs).split(',')) if bs else None
    return o


def run_single(opt, log=print):
    """FUSION-style call: --bfile (cis genotypes of one gene) [--pheno] [--covar] --out"""
    o = _norm_opt(opt)
    set_threads(int(getattr(opt, 'threads', 1) or 1))
    bed = plinkio.Bed(opt.bfile)
    fam_ids = _ids(bed.fam)
    if opt.pheno:
        ph = pd.read_csv(opt.pheno, sep=r'\s+', header=None, dtype=str)
        pheno_ids, pheno_vals = _ids(ph), pd.to_numeric(ph.iloc[:, 2], errors='coerce').values
    else:
        pheno_ids, pheno_vals = None, pd.to_numeric(bed.fam['PHENO'], errors='coerce').values
    cid, cval = _read_covar(opt.covar) if opt.covar else (None, None)
    if cid is not None and o.verbose >= 1:
        log('Loaded %d covariates' % cval.shape[1])
    rows, y, y_gcta, C = _prepare(fam_ids, pheno_ids, pheno_vals, cid, cval, o, from_fam=not opt.pheno)
    win = Window(bed, np.arange(bed.m), rows, C, o.resid, _snp_tag(bed.bim))
    say = log if o.verbose >= 1 else None
    try:
        wbim = win.bim(bed.bim)
        res = fit_gene(win, y, o, os.path.basename(opt.out), C, C, y_gcta, wbim,
                       bed.fam.iloc[rows], log=say)
    except SkipGene as e:
        if o.save_hsq and hasattr(e, 'hsq'):
            with open(opt.out + '.hsq', 'w') as f:
                f.write('%s %s %s %s \n' % (opt.out, rdata_num(e.hsq[0]), rdata_num(e.hsq[1]), rdata_num(e.hsq_pv)))
        sys.stderr.write('%s : %s\n' % (opt.out, e))
        return None
    if o.save_hsq and o.hsq_set is None:
        with open(opt.out + '.hsq', 'w') as f:
            f.write('%s %s %s %s \n' % (opt.out, rdata_num(res['hsq'][0]), rdata_num(res['hsq'][1]),
                                        rdata_num(res['hsq_pv'])))
    if o.verbose >= 1 and res['has_cv']:
        log('\t'.join([''] + res['models']))
        for r, name in enumerate(('rsq', 'pval')):
            log('\t'.join([name] + [rdata_num(v) for v in res['cv'][r]]))
    write_rdat(opt.out + '.wgt.RDat', res, wbim)
    return res


def _batch_group(args):
    (bed, cols, rows, C, o, items, out_dir, write_files) = args
    out = []
    t0 = time.time()
    win = None
    bim = bed.bim.iloc[cols]
    for gid, y, y_gcta, meta in items:
        rec = dict(id=gid, meta=meta, status='ok', msg='', hsq=NA, hsq_se=NA, hsq_pv=NA, n=len(rows), nsnp=len(cols))
        try:
            if len(cols) == 0:
                raise SkipGene('no SNPs in the window')
            if win is None:
                win = Window(bed, cols, rows, C, o.resid, _snp_tag(bim))
                bim = win.bim(bim)
            res = fit_gene(win, y, o, gid, C, C, y_gcta, bim, bed.fam.iloc[rows])
            rec['hsq'], rec['hsq_pv'] = float(res['hsq'][0]), float(res['hsq_pv'])
            rec['hsq_se'] = float(res['hsq'][1]) if len(res['hsq']) > 1 else NA
            if write_files:
                write_rdat(os.path.join(out_dir, gid + '.wgt.RDat'), res, bim)
            rec['gene'] = gene_record(res, bim)
            rec['cv'] = res['cv']
            rec['models'] = res['models']
        except SkipGene as e:
            rec['status'] = 'skipped'
            rec['msg'] = str(e)
            if hasattr(e, 'hsq'):
                rec['hsq'], rec['hsq_se'], rec['hsq_pv'] = float(e.hsq[0]), float(e.hsq[1]), float(e.hsq_pv)
        out.append(rec)
    return out, time.time() - t0


def run_batch(opt, log=print):
    """Many phenotypes in one process: --bfile (whole chromosome/genome, {chr} allowed),
    --expr (BED-like matrix: #chr start end id <one column per individual>), --window."""
    from . import panel as panel_mod
    o = _norm_opt(opt)
    t0 = time.time()
    if getattr(opt, 'expr_table', None) is not None:      # (samples, rows) from a caller, e.g. fastmesc
        samples, rows_txt = opt.expr_table
    else:
        op = gzip_open(opt.expr)
        header = op.readline().rstrip('\n').split('\t')
        if len(header) < 5:
            raise SystemExit('ERROR: --expr needs columns: #chr start end id sample1 ...')
        samples = header[4:]
        rows_txt = [l.rstrip('\n').split('\t') for l in op if l.strip()]
        op.close()
    extract = getattr(opt, 'extract', None)               # SNPs allowed in the windows
    if isinstance(extract, str):
        extract = pd.read_csv(extract, header=None, sep=r'\s+', dtype=str)[0].values
    if extract is not None:
        extract = pd.Index(np.asarray(extract).astype(str))
    cid, cval = _read_covar(opt.covar) if opt.covar else (None, None)
    out_dir = opt.out
    write_files = not getattr(opt, 'no_rdat', False)
    if write_files:
        os.makedirs(out_dir, exist_ok=True)
    by_chr = {}
    for r in rows_txt:
        by_chr.setdefault(r[0].replace('chr', ''), []).append(r)
    window = int(opt.window)
    nthreads = max(1, int(getattr(opt, 'threads', 1) or 1))
    share = not os.environ.get('FASTTWAS_NO_SHARE')   # (benchmarking switch)
    groups = {}
    order_of = {}
    for chrom, genes in by_chr.items():
        prefix = opt.bfile.replace('{chr}', chrom)
        bed = plinkio.Bed(prefix, mmap=True)
        on_chr = bed.bim['CHR'].astype(str).str.replace('chr', '').values == chrom
        if extract is not None:
            on_chr &= extract.get_indexer(bed.bim['SNP'].astype(str).values) >= 0
        bp = bed.bim['BP'].values
        chr_idx = np.nonzero(on_chr)[0]
        order = chr_idx[np.argsort(bp[chr_idx], kind='stable')]
        bps = bp[order]
        fam_iid = bed.fam['IID'].astype(str).values
        fam_ids = _ids(bed.fam)
        col_of = {s: i for i, s in enumerate(samples)}
        has = np.array([s in col_of for s in fam_iid])
        base_rows = np.nonzero(has)[0]
        take = np.array([col_of[s] for s in fam_iid[base_rows]], dtype=np.int64)
        for r in genes:
            vals = pd.to_numeric(pd.Series(r[4:]), errors='coerce').values[take]
            ok = np.isfinite(vals)
            rows = base_rows[ok]
            y = vals[ok]
            y_gcta = y.copy()
            if o.rn:
                y = rank_normalize(y)
                y_gcta = r15(y)
            C = None
            if cid is not None:
                m = _first_match(fam_ids[rows], cid)
                km = m >= 0
                rows, y, y_gcta = rows[km], y[km], y_gcta[km]
                C = cval[m[km]]
            start, end = int(r[1]), int(r[2])
            lo, hi = np.searchsorted(bps, [start - window, end + window + 1])
            cols = np.sort(order[lo:hi])
            key = (chrom, lo, hi, rows.tobytes()) if share else (chrom, lo, hi, rows.tobytes(), len(groups))
            if key not in groups:
                groups[key] = [bed, cols, rows, C, o, [], out_dir, write_files]
            groups[key][5].append((r[3], y, y_gcta, (chrom, start, end, max(start - window, 0), end + window)))
            order_of[r[3]] = len(order_of)
    tasks = [tuple(g) for g in groups.values()]
    # one pool for all windows of all chromosomes, most expensive windows first
    tasks.sort(key=lambda t: -(len(t[1]) * len(t[2]) * len(t[5])))
    if nthreads > 1 and len(tasks) > 1:
        outs = _fork_map(_batch_group, tasks, nthreads)
    else:
        outs = [_batch_group(t) for t in tasks]
    results = []
    cpu = 0.0
    for recs, dt in outs:
        cpu += dt
        results.extend(recs)
    results.sort(key=lambda r: order_of[r['id']])
    # summary tables
    pre = out_dir.rstrip('/')
    name = os.path.basename(pre)
    with open(pre + '.hsq.tsv', 'w') as f:
        f.write('ID\tCHR\tP0\tP1\tNSNP\tN\tHSQ\tHSQ.SE\tHSQ.PV\tSTATUS\tNOTE\n')
        for r in results:
            c, s, e, p0, p1 = r['meta']
            f.write('\t'.join([r['id'], c, str(p0), str(p1), str(r['nsnp']), str(r['n']), rdata_num(r['hsq']),
                               rdata_num(r['hsq_se']), rdata_num(r['hsq_pv']), r['status'], r['msg']]) + '\n')
    ok = [r for r in results if r['status'] == 'ok']
    pos = pd.DataFrame(dict(PANEL=name, WGT=[os.path.join(name, r['id'] + '.wgt.RDat') for r in ok],
                            ID=[r['id'] for r in ok], CHR=[r['meta'][0] for r in ok],
                            P0=[str(r['meta'][1]) for r in ok], P1=[str(r['meta'][2]) for r in ok],
                            N=[str(r['n']) for r in ok]))
    pos.to_csv(pre + '.pos', sep='\t', index=False)
    if ok and not getattr(opt, 'no_pack', False):
        panel_mod.pack_genes(pos.astype(str), [r['gene'] for r in ok], pre + '.npz', log=lambda *a: None)
    log('%d phenotypes: %d with weights, %d skipped; %.1fs wall, %.1fs in model fitting' % (
        len(results), len(ok), len(results) - len(ok), time.time() - t0, cpu))
    return results


def gzip_open(path):
    import gzip
    return gzip.open(path, 'rt') if path.endswith('.gz') else open(path)


def _fork_map(fn, tasks, nproc):
    """map over forked workers (copy-on-write access to the genotypes; no GIL)"""
    import multiprocessing as mp
    ctx = mp.get_context('fork')
    global _TASKS, _FN
    _TASKS, _FN = tasks, fn
    with ctx.Pool(min(nproc, len(tasks))) as pool:
        return pool.map(_call, range(len(tasks)), chunksize=1)


def _call(i):
    return _FN(_TASKS[i])


def run(opt, log=print):
    if getattr(opt, 'expr', None):
        return run_batch(opt, log)
    return run_single(opt, log)
