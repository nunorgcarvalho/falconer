"""
Weight panels.

FUSION keeps one R file per gene (<panel>/<gene>.wgt.RDat) plus a .pos table; a TWAS
re-reads thousands of small compressed R files per chromosome.  `convert` packs a
panel ONCE into a single uncompressed .npz (all genes' SNPs, alleles, weights of every
model, cross-validation statistics, heritability) that loads in a fraction of a second;
`Panel` gives per-gene access.  Nothing is dropped or rounded: every number of the
.RDat files is stored as the same float64.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import rdata

FORMAT = 1


def read_pos(path):
    return pd.read_csv(path, sep=r'\s+', dtype=str, keep_default_na=False, na_values=[])


def _num(a):
    """R numeric / integer / logical values as float64, NA -> NaN"""
    arr = np.asarray(a)
    if arr.dtype.kind in 'iub':
        f = arr.astype(np.float64)
        f[arr == rdata.NA_INT] = np.nan
        return f
    return np.asarray(arr, dtype=np.float64)


def _load_gene(wgt_file):
    d = rdata.load(wgt_file)
    wm = d['wgt.matrix']
    snps = d['snps']
    cols = list(snps.values())
    cv = d.get('cv.performance')
    out = dict(
        W=_num(wm).reshape(wm.shape[0], -1),
        models=[str(x) for x in wm.colnames],
        rown=[str(x) for x in wm.rownames] if wm.rownames is not None else None,
        chr=[str(x) for x in cols[0]], snp=[str(x) for x in cols[1]],
        pos=np.asarray(cols[3], dtype=np.int64),
        a1=[str(x) for x in cols[4]], a2=[str(x) for x in cols[5]],
        hsq=_num(d['hsq']).ravel() if d.get('hsq') is not None else np.array([np.nan]),
        hsq_pv=float(_num(d['hsq.pv']).ravel()[0]) if d.get('hsq.pv') is not None and
        len(np.asarray(d['hsq.pv']).ravel()) else np.nan,
        ntot=float(_num(d['N.tot']).ravel()[0]) if d.get('N.tot') is not None else np.nan)
    if cv is not None:
        out['cv'] = _num(cv).reshape(cv.shape[0], -1)
        out['cv_rows'] = [str(x) for x in cv.rownames]
        out['cv_cols'] = [str(x) for x in cv.colnames]
    return out


def convert(pos_file, weights_dir, out, nthreads=8, log=print):
    """Pack a FUSION panel (.pos + .wgt.RDat files) into `out` (.npz)."""
    pos = read_pos(pos_file)
    files = [os.path.join(weights_dir, w) for w in pos['WGT']]

    def work(f):
        try:
            return _load_gene(f)
        except Exception as e:  # noqa
            return e

    with ThreadPoolExecutor(max(1, nthreads)) as ex:
        genes = list(ex.map(work, files))
    bad = [f for f, g in zip(files, genes) if isinstance(g, Exception)]
    for f, g in zip(files, genes):
        if isinstance(g, Exception):
            log('WARNING: could not read %s (%s)' % (f, g))
    ok = np.array([not isinstance(g, Exception) for g in genes])
    G = len(genes)
    empty = dict(W=np.zeros((0, 0)), models=[], rown=None, chr=[], snp=[], pos=np.zeros(0, np.int64),
                 a1=[], a2=[], hsq=np.array([np.nan]), hsq_pv=np.nan, ntot=np.nan)
    genes = [empty if isinstance(g, Exception) else g for g in genes]
    out = pack_genes(pos, genes, out, ok=ok, log=lambda *a: None)
    log('Packed %d genes (%d unreadable), %d SNP-weights rows into %s' % (
        int(ok.sum()), len(bad), int(sum(len(g['snp']) for g in genes)), out))
    return out


def pack_genes(pos, genes, out, ok=None, log=print):
    """Write a packed panel from in-memory gene records (dicts as made by _load_gene);
    pos: the .pos table (DataFrame of strings), one row per gene."""
    G = len(genes)
    if ok is None:
        ok = np.ones(G, dtype=bool)

    def uniq(lists):
        names = sorted({x for ls in lists for x in ls})
        idx = {x: i for i, x in enumerate(names)}
        return names, idx

    snp_names, snp_idx = uniq([g['snp'] for g in genes] + [g['rown'] or [] for g in genes])
    al_names, al_idx = uniq([g['a1'] for g in genes] + [g['a2'] for g in genes])
    chr_names, chr_idx = uniq([g['chr'] for g in genes])
    model_names, model_idx = uniq([g['models'] for g in genes] + [g.get('cv_cols', []) for g in genes])
    cvrow_names, cvrow_idx = uniq([g.get('cv_rows', []) for g in genes])
    p = np.array([len(g['snp']) for g in genes], dtype=np.int64)
    sptr = np.concatenate(([0], np.cumsum(p)))
    nm = np.array([len(g['models']) for g in genes], dtype=np.int64)
    wptr = np.concatenate(([0], np.cumsum(p * nm)))
    mptr = np.concatenate(([0], np.cumsum(nm)))
    cshape = np.array([g['cv'].shape if 'cv' in g else (0, 0) for g in genes], dtype=np.int64).reshape(G, 2)
    cptr = np.concatenate(([0], np.cumsum(cshape[:, 0] * cshape[:, 1])))
    crptr = np.concatenate(([0], np.cumsum(cshape[:, 0])))
    ccptr = np.concatenate(([0], np.cumsum(cshape[:, 1])))
    cat = lambda key, dt: np.array([x for g in genes for x in g[key]], dtype=dt)  # noqa: E731
    arrays = dict(
        format=np.array(FORMAT), ok=ok,
        pos_columns=np.array(list(pos.columns)),
        pos_table=np.array(pos.values, dtype=str),
        snp_names=np.array(snp_names), allele_names=np.array(al_names), chr_names=np.array(chr_names),
        model_names=np.array(model_names), cvrow_names=np.array(cvrow_names),
        sptr=sptr, wptr=wptr, mptr=mptr, cptr=cptr, crptr=crptr, ccptr=ccptr, cshape=cshape,
        snp=np.array([snp_idx[x] for g in genes for x in g['snp']], dtype=np.int32),
        rown=np.array([snp_idx[x] for g in genes for x in (g['rown'] if g['rown'] is not None else g['snp'])],
                      dtype=np.int32),
        chr=np.array([chr_idx[x] for g in genes for x in g['chr']], dtype=np.int16),
        pos=np.concatenate([g['pos'] for g in genes]) if G else np.zeros(0, np.int64),
        a1=np.array([al_idx[x] for g in genes for x in g['a1']], dtype=np.int32),
        a2=np.array([al_idx[x] for g in genes for x in g['a2']], dtype=np.int32),
        W=np.concatenate([g['W'].ravel(order='F') for g in genes]) if G else np.zeros(0),
        models=np.array([model_idx[x] for g in genes for x in g['models']], dtype=np.int16),
        cv=np.concatenate([g['cv'].ravel(order='F') if 'cv' in g else np.zeros(0) for g in genes]) if G else np.zeros(0),
        cv_rows=np.array([cvrow_idx[x] for g in genes for x in g.get('cv_rows', [])], dtype=np.int16),
        cv_cols=np.array([model_idx[x] for g in genes for x in g.get('cv_cols', [])], dtype=np.int16),
        hsq=np.array([g['hsq'][0] if len(g['hsq']) else np.nan for g in genes]),
        hsq_se=np.array([g['hsq'][1] if len(g['hsq']) > 1 else np.nan for g in genes]),
        has_hsq=np.array([bool(o) and 'hsq' in g for g, o in zip(genes, ok)]),
        hsq_pv=np.array([g['hsq_pv'] for g in genes]),
        ntot=np.array([g['ntot'] for g in genes]))
    if not out.endswith('.npz'):
        out += '.npz'
    np.savez(out, **arrays)
    log('Packed %d genes, %d SNP-weights rows, %d distinct SNPs into %s' % (
        int(ok.sum()), int(sptr[-1]), len(snp_names), out))
    return out


class Gene(object):
    __slots__ = ('snp', 'rown', 'chr', 'pos', 'a1', 'a2', 'a1c', 'a2c', 'W', 'models', 'cv',
                 'cv_rows', 'cv_cols', 'hsq', 'hsq_se', 'hsq_pv', 'ntot', 'has_hsq', 'snp_idx')


class Panel(object):
    """A packed panel (or, transparently, an unconverted .pos + directory of .RDat)."""

    def __init__(self, path, weights_dir=None):
        self.packed = path.endswith('.npz')
        self.weights_dir = weights_dir
        if self.packed:
            z = np.load(path, allow_pickle=False)
            self.z = {k: z[k] for k in z.files}
            self.pos = pd.DataFrame(self.z['pos_table'], columns=[str(c) for c in self.z['pos_columns']])
            self.snp_names = self.z['snp_names'].astype(object)
            self.allele_names = self.z['allele_names'].astype(object)
            self.chr_names = self.z['chr_names'].astype(object)
            self.model_names = [str(x) for x in self.z['model_names']]
            self.cvrow_names = [str(x) for x in self.z['cvrow_names']]
            self.snp_index = pd.Index(self.snp_names)
            from .assoc import CODER
            self._acode = CODER.encode(self.allele_names)   # allele name -> allele code
        else:
            self.pos = read_pos(path)
        self.n_genes = len(self.pos)

    def gene(self, i):
        """Gene i (row of the .pos table) -> Gene, or None if its file was unreadable."""
        g = Gene()
        if not self.packed:
            d = _load_gene(os.path.join(self.weights_dir, self.pos['WGT'].iloc[i]))
            g.snp = np.array(d['snp'], dtype=object)
            g.rown = g.snp if d['rown'] is None else np.array(d['rown'], dtype=object)
            g.chr = np.array(d['chr'], dtype=object)
            g.pos, g.W, g.models = d['pos'], d['W'], d['models']
            g.a1, g.a2 = np.array(d['a1'], dtype=object), np.array(d['a2'], dtype=object)
            g.cv, g.cv_rows, g.cv_cols = d.get('cv'), d.get('cv_rows', []), d.get('cv_cols', [])
            g.hsq = d['hsq'][0] if len(d['hsq']) else np.nan
            g.hsq_se = d['hsq'][1] if len(d['hsq']) > 1 else np.nan
            g.has_hsq = True
            g.hsq_pv, g.ntot = d['hsq_pv'], d['ntot']
            g.snp_idx = None
            from .assoc import CODER
            g.a1c, g.a2c = CODER.encode(g.a1), CODER.encode(g.a2)
            return g
        z = self.z
        if not z['ok'][i]:
            return None
        a, b = z['sptr'][i], z['sptr'][i + 1]
        g.snp_idx = z['snp'][a:b]
        g.snp = self.snp_names[g.snp_idx]
        g.rown = self.snp_names[z['rown'][a:b]]
        g.chr = self.chr_names[z['chr'][a:b]]
        g.pos = z['pos'][a:b]
        g.a1 = self.allele_names[z['a1'][a:b]]
        g.a2 = self.allele_names[z['a2'][a:b]]
        g.a1c = self._acode[z['a1'][a:b]]
        g.a2c = self._acode[z['a2'][a:b]]
        g.models = [self.model_names[k] for k in z['models'][z['mptr'][i]:z['mptr'][i + 1]]]
        g.W = z['W'][z['wptr'][i]:z['wptr'][i + 1]].reshape((b - a, len(g.models)), order='F').copy()
        r, c = z['cshape'][i]
        g.cv = z['cv'][z['cptr'][i]:z['cptr'][i + 1]].reshape((r, c), order='F') if r * c else None
        g.cv_rows = [self.cvrow_names[k] for k in z['cv_rows'][z['crptr'][i]:z['crptr'][i + 1]]]
        g.cv_cols = [self.model_names[k] for k in z['cv_cols'][z['ccptr'][i]:z['ccptr'][i + 1]]]
        g.hsq, g.hsq_se, g.hsq_pv, g.ntot = z['hsq'][i], z['hsq_se'][i], z['hsq_pv'][i], z['ntot'][i]
        g.has_hsq = bool(z['has_hsq'][i])
        return g
