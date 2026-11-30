"""
Reading reference LD Scores / summary statistics and running the regressions
(ldsc.py --h2, --rg, --h2-cts), with the same merging rules, filters and log output
as LDSC.

What is different from LDSC:
  * reference files (22 chromosomes x several LD Score / annot files) are parsed in
    parallel and, with --cache-dir, kept as binary arrays for later runs;
  * the reference is aligned once; a trait is a vector of positions into it, so
    "merging" a trait is one hash lookup of its SNP ids instead of two DataFrame joins,
    and no per-trait copy of the LD Score matrix is made;
  * the SNP-annotation overlap matrix needed by --overlap-annot is computed once and
    cached (it does not depend on the trait);
  * any number of traits (--h2 a,b,c / --rg-all-pairs / many --h2-cts cell types) run
    against one in-memory reference, in parallel.
"""
import copy
import glob
import hashlib
import itertools as it
import json
import os
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import fastio
from . import kernel
from . import regressions as reg
from .util import TIMER
from falconer import sumstats as _gss

_N_CHR = 22
# allele strings -> codes 0..3 (A, C, G, T), 4 = anything else; LDSC's allele rule (both SNPs
# valid and matching in one of the four orientations; sign flipped when swapped) comes from
# the suite's shared implementation as lookup tables indexed by the base-5 number of the
# four alleles.
_ACODE = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
_LETTERS = 'ACGT'
_MATCH_TAB, _FLIP_TAB = _gss.lookup_tables(_gss.LDSC)


def _encode_alleles(col):
    return col.map(_ACODE).fillna(4).to_numpy().astype(np.int8)


# --------------------------------------------------------------------------
# file helpers (same conventions as ldscore/parse.py)
# --------------------------------------------------------------------------
def _splitp(fstr):
    return [os.path.expanduser(os.path.expandvars(x)) for x in fstr.split(',')]


def sub_chr(s, chrom):
    if '@' not in s:
        s += '@'
    return s.replace('@', str(chrom))


def get_present_chrs(fh, num):
    return [chrom for chrom in range(1, num) if glob.glob(sub_chr(fh, chrom) + '.*')]


def which_compression(fh):
    if os.access(fh + '.bz2', 4):
        return '.bz2', 'bz2'
    elif os.access(fh + '.gz', 4):
        return '.gz', 'gzip'
    elif os.access(fh, 4):
        return '', None
    raise IOError('Could not open {F}[./gz/bz2]'.format(F=fh))


def get_compression(fh):
    if fh.endswith('gz'):
        return 'gzip'
    if fh.endswith('bz2'):
        return 'bz2'
    return None


def read_csv(fh, **kwargs):
    return pd.read_csv(fh, sep=r'\s+', na_values='.', **kwargs)


def _pmap(func, items, nthreads):
    items = list(items)
    if nthreads <= 1 or len(items) <= 1:
        return [func(x) for x in items]
    with ThreadPoolExecutor(min(nthreads, len(items))) as ex:
        return list(ex.map(func, items))


_WORK = None


def _tramp(i):
    out = _WORK(i)
    return out, dict(TIMER.t)


def _child_init():
    # OpenMP must not start a team in a forked child (see fl_serial in _kernel.c)
    lib = kernel.load()
    if lib is not None:
        lib.fl_serial(1)


def _pmap_fork(func, n_items, nprocs):
    '''[func(0), ..., func(n_items-1)] computed by forked worker processes.

    Workers inherit the parent's memory (the reference LD Score matrix, parsed traits)
    copy-on-write, so nothing large is copied or pickled, and -- unlike threads -- the
    Python-level parts of the work run in parallel too.  Falls back to a plain loop
    where fork is unavailable.'''
    global _WORK
    if nprocs <= 1 or n_items <= 1 or not hasattr(os, 'fork'):
        return [func(i) for i in range(n_items)]
    import multiprocessing as mp
    _WORK = func
    saved = dict(TIMER.t)
    TIMER.t.clear()
    try:
        with mp.get_context('fork').Pool(min(nprocs, n_items), initializer=_child_init) as pool:
            res = pool.map(_tramp, range(n_items), chunksize=1)
    finally:
        _WORK = None
        TIMER.t.clear()
        TIMER.t.update(saved)
    # per-stage CPU time summed over workers (each worker reports its cumulative clock)
    last = {}
    for _, t in res:
        for k, v in t.items():
            last[k] = max(last.get(k, 0.0), v)
    out = [r[0] for r in res]
    for k, v in last.items():  # cumulative clock of the busiest worker
        TIMER.add(k + ' [per worker]', v)
    return out


def _nthreads(args):
    return max(1, getattr(args, 'n_threads', 1) or 1)


# --------------------------------------------------------------------------
# binary cache of parsed reference files
# --------------------------------------------------------------------------
def _cache_key(kind, files, extra=''):
    h = hashlib.sha1()
    h.update(kind.encode())
    h.update(extra.encode())
    for f in files:
        st = os.stat(f)
        h.update(('|%s|%d|%d' % (os.path.abspath(f), st.st_size, st.st_mtime_ns)).encode())
    return h.hexdigest()[:20]


def _cache_load(cache_dir, key):
    if not cache_dir:
        return None
    path = os.path.join(cache_dir, key + '.npz')
    if not os.path.exists(path):
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except Exception:
        return None


def _cache_save(cache_dir, key, **arrays):
    if not cache_dir:
        return
    try:
        os.makedirs(cache_dir, exist_ok=True)
        tmp = os.path.join(cache_dir, '%s.%d.tmp.npz' % (key, os.getpid()))
        np.savez(tmp, **arrays)
        os.replace(tmp, os.path.join(cache_dir, key + '.npz'))
    except OSError:
        pass


# --------------------------------------------------------------------------
# LD Score files
# --------------------------------------------------------------------------
def _ldscore_files(fh, num):
    '''The files ldscore(fh, num) reads, in order.'''
    suffix = '.l2.ldscore'
    if num is not None:
        chrs = get_present_chrs(fh, num + 1)
        s, _ = which_compression(sub_chr(fh, chrs[0]) + suffix)
        return [sub_chr(fh, i) + suffix + s for i in chrs]
    s, _ = which_compression(fh + suffix)
    return [fh + suffix + s]


def _l2_pandas(fh):
    x = read_csv(fh, header=0, compression=get_compression(fh))
    if 'MAF' in x.columns and 'CM' in x.columns:  # backwards compatibility w/ v<1.0.0
        x = x.drop(['MAF', 'CM'], axis=1)
    cols = [c for c in x.columns if c not in ('CHR', 'BP', 'SNP')]
    return (x['SNP'].to_numpy(), x['CHR'].to_numpy(), x['BP'].to_numpy(), cols,
            x[cols].to_numpy(dtype=np.float64))


def _ldscore_fast(files, nthreads):
    '''All files of one fileset parsed in parallel, each straight into its slice of the
    final matrix.  None if any file needs the general reader.'''
    if not fastio.available():
        return None
    scans = _pmap(lambda f: fastio.Scan(f), files, nthreads)
    names = scans[0].names
    if any((not sc.ok) or sc.names != names for sc in scans):
        return None
    if not all(c in names for c in ('SNP', 'CHR', 'BP')):
        return None
    skip = ('MAF', 'CM') if ('MAF' in names and 'CM' in names) else ()  # as LDSC (v<1.0.0)
    kinds = [2 if c == 'SNP' else 3 if c in ('CHR', 'BP') else 0 if c in skip else 1 for c in names]
    cols = [c for c, k in zip(names, kinds) if k == 1]
    aux_names = [c for c, k in zip(names, kinds) if k == 3]
    offs = np.concatenate(([0], np.cumsum([sc.nrows for sc in scans])))
    vals = np.empty((offs[-1], len(cols)), dtype=np.float64)
    aux = np.empty((offs[-1], 2), dtype=np.float64)

    def work(k):
        ok, _, strings = scans[k].parse(kinds, vals[offs[k]:offs[k + 1]], aux[offs[k]:offs[k + 1]])
        scans[k].buf = scans[k].cbuf = None
        return strings[0] if ok else None

    snps = _pmap(work, range(len(scans)), nthreads)
    if any(v is None for v in snps):
        return None
    snp = np.concatenate(snps) if len(snps) > 1 else snps[0]
    return snp, aux[:, aux_names.index('CHR')], aux[:, aux_names.index('BP')], cols, vals


def _ldscore(fh, num, nthreads):
    '''One LD Score fileset -> (SNP ids, column names, values), sorted by (CHR, BP),
    first occurrence of each SNP kept (as LDSC does).'''
    files = _ldscore_files(fh, num)
    fast = _ldscore_fast(files, nthreads)
    if fast is not None:
        snp, chrom, bp, cols, vals = fast
    else:
        parts = _pmap(_l2_pandas, files, nthreads)
        cols = parts[0][3]
        for p_ in parts:
            if p_[3] != cols:
                raise ValueError('LD Score files of one fileset must have identical columns.')
        snp = np.concatenate([p_[0] for p_ in parts])
        chrom = np.concatenate([p_[1] for p_ in parts])
        bp = np.concatenate([p_[2] for p_ in parts])
        vals = np.concatenate([p_[4] for p_ in parts]) if len(parts) > 1 else parts[0][4]
        del parts
    order = np.lexsort((bp, chrom))  # stable, like sort_values(['CHR', 'BP'])
    if not np.array_equal(order, np.arange(len(order))):
        snp, vals = snp[order], vals[order]
    dup = pd.Series(snp).duplicated().to_numpy()
    if dup.any():
        snp, vals = snp[~dup], vals[~dup]
    return snp, cols, np.ascontiguousarray(vals, dtype=np.float64)


_LD_MEMO = {}


def ldscore_fromlist(flist, num, nthreads=1, cache_dir=None):
    '''Sideways concatenation of LD Score filesets -> (snp, colnames, X).'''
    memo = (tuple(flist), num)
    if memo not in _LD_MEMO:  # e.g. the same fileset given as --ref-ld-chr and --w-ld-chr
        _LD_MEMO.clear()
        _LD_MEMO[memo] = _ldscore_fromlist(flist, num, nthreads, cache_dir)
    return _LD_MEMO[memo]


def _ldscore_fromlist(flist, num, nthreads, cache_dir):
    files = [f for fh in flist for f in _ldscore_files(fh, num)]
    key = _cache_key('ldscore', files, json.dumps([flist, num]))
    c = _cache_load(cache_dir, key)
    if c is not None:
        return c['snp'].astype(object), [str(v) for v in c['cols']], c['X']
    snp0, names, blocks = None, [], []
    for i, fh in enumerate(flist):
        snp, cols, vals = _ldscore(fh, num, nthreads)
        if i == 0:
            snp0 = snp
        elif len(snp) != len(snp0) or not (snp == snp0).all():
            raise ValueError('LD Scores for concatenation must have identical SNP columns.')
        names += [c + '_' + str(i) for c in cols]
        blocks.append(vals)
    X = blocks[0] if len(blocks) == 1 else np.ascontiguousarray(np.hstack(blocks))
    _cache_save(cache_dir, key, snp=snp0.astype(str), cols=np.array(names), X=X)
    return snp0, names, X


def M_read(fh, num=None, common=False):
    parsefunc = lambda y: [float(z) for z in open(y, 'r').readline().split()]  # noqa: E731
    suffix = '.l2.M'
    if common:
        suffix += '_5_50'
    if num is not None:
        x = np.sum([parsefunc(sub_chr(fh, i) + suffix) for i in get_present_chrs(fh, num + 1)], axis=0)
    else:
        x = parsefunc(fh + suffix)
    return np.array(x).reshape((1, len(x)))


def M_fromlist(flist, num=None, common=False):
    return np.hstack([M_read(fh, num, common) for fh in flist])


# --------------------------------------------------------------------------
# annot overlap matrix (for --overlap-annot)
# --------------------------------------------------------------------------
def _frq_values(frq):
    if fastio.available():
        sc = fastio.Scan(frq)
        col = 'MAF' if 'MAF' in sc.names else 'FRQ'
        if sc.ok and col in sc.names:
            ok, _, _ = sc.parse([1 if c == col else 0 for c in sc.names])
            if ok:
                return sc.values[:, 0]
    df_frq = read_csv(frq, header=0, compression=get_compression(frq))
    if 'MAF' in df_frq.columns:
        df_frq.rename(columns={'MAF': 'FRQ'}, inplace=True)
    return df_frq['FRQ'].to_numpy()


_ANNOT_ID_COLS = ('SNP', 'CHR', 'BP', 'CM')


def _annot_gram(args_tuple):
    '''annot' annot for one chromosome (rows restricted to 0.05 < FRQ < 0.95 if a frq file
    is given).  The annot text is reduced to the Gram matrix in a streaming fashion: a few
    thousand rows are parsed into a reused buffer and added to the sum, so the full
    (SNPs x annotations) matrix never exists in memory.'''
    files, frq = args_tuple
    keep = None
    if frq is not None:
        f_ = _frq_values(frq)
        keep = (.95 > f_) & (f_ > 0.05)
    if fastio.available():
        scans = [fastio.Scan(f) for f in files]
        if all(sc.ok for sc in scans) and len({sc.nrows for sc in scans}) == 1 and \
                (keep is None or len(keep) == scans[0].nrows):
            if len(scans) == 1:
                sc = scans[0]
                res = sc.gram([0 if c in _ANNOT_ID_COLS else 1 for c in sc.names], keep)
                if res is not None:
                    return res[0], (res[1] if keep is None else int(keep.sum()))
            try:
                its = [sc.batches([0 if c in _ANNOT_ID_COLS else 1 for c in sc.names])
                       for sc in scans]
                G, r0 = None, 0
                for blocks in zip(*its):
                    sub = blocks[0] if len(blocks) == 1 else np.hstack(blocks)
                    if keep is not None:
                        sub = sub[keep[r0:r0 + len(blocks[0])]]
                    r0 += len(blocks[0])
                    sub = np.ascontiguousarray(sub)
                    g = np.dot(sub.T, sub)
                    G = g if G is None else G + g
                return G, (scans[0].nrows if keep is None else int(keep.sum()))
            except ValueError:
                pass
    mats = []
    for f in files:
        df = read_csv(f, header=0, compression=get_compression(f)).drop(
            list(_ANNOT_ID_COLS), axis=1, errors='ignore').astype(float)
        if keep is not None:
            df = df[keep]
        mats.append(df.to_numpy())
    A = np.ascontiguousarray(mats[0] if len(mats) == 1 else np.hstack(mats))
    return np.dot(A.T, A), len(mats[0])


def annot_overlap(fh_list, num=None, frqfile=None, nthreads=1, cache_dir=None):
    '''Overlap matrix annot' annot and the number of (common) SNPs.  Trait independent.'''
    suf = []
    if num is not None:
        chrs = get_present_chrs(fh_list[0], num + 1)
        for fh in fh_list:
            suf.append('.annot' + which_compression(sub_chr(fh, chrs[0]) + '.annot')[0])
        frq_suffix = None
        if frqfile is not None:
            frq_suffix = '.frq' + which_compression(sub_chr(frqfile, 1) + '.frq')[0]
        jobs = [([sub_chr(fh, c) + suf[i] for i, fh in enumerate(fh_list)],
                 sub_chr(frqfile, c) + frq_suffix if frqfile is not None else None) for c in chrs]
    else:
        for fh in fh_list:
            suf.append('.annot' + which_compression(fh + '.annot')[0])
        frq = None
        if frqfile is not None:
            frq = frqfile + '.frq' + which_compression(frqfile + '.frq')[0]
        jobs = [([fh + suf[i] for i, fh in enumerate(fh_list)], frq)]
    files = [f for j in jobs for f in j[0]] + [j[1] for j in jobs if j[1] is not None]
    key = _cache_key('overlap', files)
    c = _cache_load(cache_dir, key)
    if c is not None:
        return c['overlap'], int(c['M_tot'])
    res = _pmap(_annot_gram, jobs, min(nthreads, 8))
    x = sum(r[0] for r in res)
    M_tot = sum(r[1] for r in res)
    _cache_save(cache_dir, key, overlap=x, M_tot=np.array(M_tot))
    return x, M_tot


# --------------------------------------------------------------------------
# the reference: LD Scores, weights, M -- loaded once, shared by all traits
# --------------------------------------------------------------------------
def novar_columns(X):
    '''Boolean mask of the LD Score columns of X with zero variance (LDSC drops them, with
    their M); an error when every column has zero variance.'''
    n_annot = X.shape[1]
    # only a constant column can have zero variance
    const = X.min(axis=0) == X.max(axis=0) if len(X) else np.zeros(n_annot, dtype=bool)
    ii = np.zeros(n_annot, dtype=bool)
    for k in np.nonzero(const)[0]:
        ii[k] = pd.Series(X[:, k]).var() == 0
    if ii.all():
        raise ValueError('All LD Scores have zero variance.')
    return ii


class Reference(object):

    def __init__(self, args, log):
        nthreads = _nthreads(args)
        self.lines = []  # log lines, replayed into every per-trait log

        def say(msg):
            self.lines.append(msg)

        # reference panel LD Scores
        if args.ref_ld:
            say('Reading reference panel LD Score from {F} ... (ldscore_fromlist)'.format(F=args.ref_ld))
            with TIMER('read ref LD'):
                snp, names, X = ldscore_fromlist(_splitp(args.ref_ld), None, nthreads, args.cache_dir)
        else:
            f = sub_chr(args.ref_ld_chr, '[1-22]')
            say('Reading reference panel LD Score from {F} ... (ldscore_fromlist)'.format(F=f))
            with TIMER('read ref LD'):
                snp, names, X = ldscore_fromlist(_splitp(args.ref_ld_chr), _N_CHR, nthreads,
                                                 args.cache_dir)
        say('Read reference panel LD Scores for {N} SNPs.'.format(N=len(snp)))
        n_annot = len(names)
        # M
        if args.M:
            try:
                M_annot = [float(x) for x in _splitp(args.M)]
            except ValueError as e:
                raise ValueError('Could not cast --M to float: ' + str(e.args))
        elif args.ref_ld:
            M_annot = M_fromlist(_splitp(args.ref_ld), common=(not args.not_M_5_50))
        else:
            M_annot = M_fromlist(_splitp(args.ref_ld_chr), _N_CHR, common=(not args.not_M_5_50))
        try:
            M_annot = np.array(M_annot).reshape((1, n_annot))
        except ValueError as e:
            raise ValueError('# terms in --M must match # of LD Scores in --ref-ld.\n' + str(e.args))
        ii = novar_columns(X)
        say('Removing partitioned LD Scores with zero variance.')
        if ii.any():
            X = np.ascontiguousarray(X[:, ~ii])
            M_annot = M_annot[:, ~ii]
            names = [c for c, drop in zip(names, ii) if not drop]
        self.novar_cols = ii
        # regression weights
        if (args.w_ld and ',' in args.w_ld) or (args.w_ld_chr and ',' in args.w_ld_chr):
            raise ValueError('--w-ld must point to a single fileset (no commas allowed).')
        if args.w_ld:
            say('Reading regression weight LD Score from {F} ... (ldscore_fromlist)'.format(F=args.w_ld))
            with TIMER('read weights'):
                wsnp, wnames, W = ldscore_fromlist(_splitp(args.w_ld), None, nthreads, args.cache_dir)
        else:
            f = sub_chr(args.w_ld_chr, '[1-22]')
            say('Reading regression weight LD Score from {F} ... (ldscore_fromlist)'.format(F=f))
            with TIMER('read weights'):
                wsnp, wnames, W = ldscore_fromlist(_splitp(args.w_ld_chr), _N_CHR, nthreads,
                                                   args.cache_dir)
        if len(wnames) != 1:
            raise ValueError('--w-ld may only have one LD Score column.')
        say('Read regression weight LD Scores for {N} SNPs.'.format(N=len(wsnp)))

        t0 = __import__('time').time()
        self.snp = snp
        self.index = pd.Index(snp)
        self._map = None
        lib = kernel.load()
        if lib is not None and not os.environ.get('FASTLDSC_NO_HASHJOIN'):
            try:
                keys = np.ascontiguousarray(np.array(snp, dtype=str).astype('S'))
                self._keys = keys
                self._map = lib.fl_snpmap_new(kernel.ptr(keys), len(keys), keys.dtype.itemsize)
            except (UnicodeEncodeError, ValueError):
                self._map = None
        self.X = X
        self.cnames = names
        self.M_annot = M_annot
        self.n_annot = X.shape[1]
        # weights aligned to the reference rows (NaN-free; has_w marks presence)
        wpos = pd.Index(wsnp).get_indexer(snp)
        self.has_w = wpos >= 0
        self.w = np.where(self.has_w, W[np.maximum(wpos, 0), 0], np.nan)
        self.x_tot = np.sum(X, axis=1)
        self._overlap = None
        TIMER.add('index reference', __import__('time').time() - t0)

    def overlap(self, args, log):
        if self._overlap is None:
            nthreads = _nthreads(args)
            with TIMER('annot overlap matrix'):
                if args.ref_ld is not None:
                    self._overlap_line = 'Reading annot matrix from {F} ... (annot)'.format(F=args.ref_ld)
                    self._overlap = annot_overlap(_splitp(args.ref_ld), None, args.frqfile, nthreads,
                                                  args.cache_dir)
                else:
                    f = sub_chr(args.ref_ld_chr, '[1-22]')
                    self._overlap_line = 'Reading annot matrix from {F} ... (annot)'.format(F=f)
                    self._overlap = annot_overlap(_splitp(args.ref_ld_chr), _N_CHR, args.frqfile_chr,
                                                  nthreads, args.cache_dir)
        log.log(self._overlap_line)
        return self._overlap


# --------------------------------------------------------------------------
# summary statistics
# --------------------------------------------------------------------------
_NA_STRINGS = [b'', b'.', b'NA', b'nan', b'NaN', b'N/A', b'n/a', b'NULL', b'null', b'#N/A',
               b'#N/A N/A', b'#NA', b'-1.#IND', b'-1.#QNAN', b'-NaN', b'-nan', b'1.#IND',
               b'1.#QNAN', b'<NA>', b'None']


def _read_sumstats(fh, alleles, raw_snp=False):
    '''.sumstats[.gz] -> dict(SNP=object array, Z, N, [A1, A2 = allele codes], na=bool mask of
    rows with any missing value), with exactly the values and missing-value rules of
    pd.read_csv(usecols=..., dtype=..., na_values='.').'''
    usecols = ['SNP', 'Z', 'N'] + (['A1', 'A2'] if alleles else [])
    if fastio.available():
        sc = fastio.Scan(fh)
        if sc.ok and all(c in sc.names for c in usecols):
            kinds = [0] * len(sc.names)
            for c in usecols:
                kinds[sc.names.index(c)] = 1 if c in ('Z', 'N') else 2
            scols = [c for c in sc.names if c in ('SNP', 'A1', 'A2')]
            ok, _, strings = sc.parse(kinds, as_bytes=True, raw=(scols.index('SNP'),) if raw_snp else ())
            if ok:
                num = [c for c in sc.names if c in ('Z', 'N')]
                strs = dict(zip(scols, strings))
                out = {c: np.ascontiguousarray(sc.values[:, num.index(c)]) for c in ('Z', 'N')}
                na = np.isnan(out['Z']) | np.isnan(out['N']) | (sc.strna[:sc.nrows] != 0)
                for c, v in strs.items():
                    if c == 'SNP':
                        if v is None:   # ids stay in the text buffer; joined by byte hashing
                            j = scols.index('SNP')
                            out['tok'] = (sc.cbuf, sc.soff[:, j:], sc.slen[:, j:], sc.soff.shape[1], sc)
                        else:
                            out['SNP'] = v.astype('U').astype(object)
                    else:
                        code = np.full(len(v), 4, dtype=np.int8)
                        for letter, k in _ACODE.items():
                            code[v == letter.encode()] = k
                        out[c] = code
                out['na'] = na
                return out
    dtype_dict = {'SNP': str, 'Z': float, 'N': float, 'A1': str, 'A2': str}
    try:
        x = read_csv(fh, usecols=usecols, dtype=dtype_dict, compression=get_compression(fh))
    except (AttributeError, ValueError) as e:
        raise ValueError('Improperly formatted sumstats file: ' + str(e.args))
    out = {'SNP': x['SNP'].to_numpy(), 'Z': x['Z'].to_numpy(), 'N': x['N'].to_numpy(),
           'na': x.isnull().any(axis=1).to_numpy()}
    if alleles:
        out['A1'], out['A2'] = _encode_alleles(x['A1']), _encode_alleles(x['A2'])
    return out




class Trait(object):
    '''A .sumstats file aligned to the reference.

    Each view is (pos, Z, N, a1, a2, na): pos[k] is the reference row of the k-th SNP
    (ascending = reference order), Z/N the aligned values, a1/a2 allele codes (if read).
    The two views LDSC uses are both available: "primary" (rows with any missing value
    dropped before duplicate ids are removed: --h2 and the first --rg trait) and
    "secondary" (duplicates removed first; rows with missing values, flagged in `na`, are
    dropped after merging with the first trait).
    '''

    def __init__(self, fh, ref, alleles):
        with TIMER('read sumstats'):
            self.fh = fh
            self.alleles = alleles
            lib = kernel.load()
            x = _read_sumstats(fh, alleles, raw_snp=ref._map is not None)
            na = x['na']
            n = len(na)
            any_na = bool(na.any())
            if 'tok' in x:
                # join on SNP id by hashing the raw bytes of the ids (no Python strings)
                cbuf, off, ln, stride, _keep = x['tok']
                ptr = kernel.ptr
                idx = np.empty(n, dtype=np.int64)
                lib.fl_snpmap_lookup(ref._map, ptr(cbuf), ptr(off), ptr(ln), stride, n, ptr(idx))
                dup_all = np.zeros(max(n, 1), dtype=np.uint8)
                nd = lib.fl_str_dups(ptr(cbuf), ptr(off), ptr(ln), stride, n, None, ptr(dup_all))
                if nd < 0:
                    raise MemoryError
                dup_all = dup_all[:n].astype(bool)
                dup_p = dup_all
                if any_na and nd > 0:
                    d2 = np.zeros(max(n, 1), dtype=np.uint8)
                    lib.fl_str_dups(ptr(cbuf), ptr(off), ptr(ln), stride, n, ptr(na.view(np.uint8)), ptr(d2))
                    dup_p = d2[:n].astype(bool)
                del x['tok']
            else:
                snp = x['SNP']
                idx = ref.index.get_indexer(snp)        # reference row of every line (-1: absent)
                dup_all = pd.Series(snp).duplicated().to_numpy()
                if any_na and dup_all.any():
                    dup_p = np.zeros(n, dtype=bool)
                    dup_p[~na] = pd.Series(snp[~na]).duplicated().to_numpy()
                else:
                    dup_p = dup_all
            # primary view: drop rows with missing values, then keep the first occurrence
            self.n_read_primary = n - int(na.sum())
            self.n_dedup_primary = self.n_read_primary - int((dup_p & ~na).sum())
            self.primary = self._view(x, idx, ~na & ~dup_p, False)
            # secondary view: first occurrence of each SNP; missing rows flagged
            self.n_read_secondary = n
            self.n_dedup_secondary = n - int(dup_all.sum())
            self.secondary = self._view(x, idx, ~dup_all, True) if any_na else self.primary

    def _view(self, x, idx, use, with_na):
        keep = np.nonzero(use & (idx >= 0))[0]
        pos = idx[keep]
        if len(pos) > 1 and not (pos[1:] > pos[:-1]).all():   # file not in reference order
            o = np.argsort(pos, kind='stable')
            keep, pos = keep[o], pos[o]
        a1 = x['A1'][keep] if self.alleles else None
        a2 = x['A2'][keep] if self.alleles else None
        return (np.ascontiguousarray(pos), x['Z'][keep], x['N'][keep], a1, a2,
                x['na'][keep] if with_na else None)


def _log_read(log, t, primary=True):
    log.log('Reading summary statistics from {S} ...'.format(S=t.fh))
    n_read = t.n_read_primary if primary else t.n_read_secondary
    n_dedup = t.n_dedup_primary if primary else t.n_dedup_secondary
    log.log('Read summary statistics for {N} SNPs.'.format(N=n_read))
    if n_read > n_dedup:
        log.log('Dropped {M} SNPs with duplicated rs numbers.'.format(M=n_read - n_dedup))


def _merge_ref(log, ref, t):
    '''Rows of the reference used for trait t (primary view) after the two LDSC merges.'''
    pos, Z, N, a1, a2, _ = t.primary
    for line in ref.lines:
        log.log(line)
    msg = 'After merging with {F}, {N} SNPs remain.'
    if len(pos) == 0:
        raise ValueError(msg.format(N=0, F='reference panel LD'))
    log.log(msg.format(N=len(pos), F='reference panel LD'))
    k = ref.has_w[pos]
    if not k.all():
        pos, Z, N = pos[k], Z[k], N[k]
        if a1 is not None:
            a1, a2 = a1[k], a2[k]
    if len(pos) == 0:
        raise ValueError(msg.format(N=0, F='regression SNP LD'))
    log.log(msg.format(N=len(pos), F='regression SNP LD'))
    note = _gss.overlap_note(len(pos), int(ref.has_w.sum()), os.path.basename(str(t.fh)), 'regression SNPs')
    if note:
        log.log(note)
    return pos, Z, N, a1, a2


def _fast1d(ref):
    '''Single LD Score column and the C kernel available: use the single-pass regressions.'''
    return ref.n_annot == 1 and kernel.load() is not None and not os.environ.get('FASTLDSC_NO_FAST1D')


def _warn_length(log, n):
    if n < 200000:
        log.log('WARNING: number of SNPs less than 200k; this is almost always bad.')


def _rows_or_none(ref, pos):
    '''None when the trait uses every reference row (lets the regression slice, not gather).'''
    return None if len(pos) == ref.X.shape[0] else pos


def _check_ld_condnum(args, log, ref, pos):
    '''As LDSC does for --rg: condition number of the LD Score matrix of the merged SNPs.'''
    if ref.n_annot == 1:
        return  # a single column has condition number 1
    cond_num = int(np.linalg.cond(ref.X[pos]))
    if cond_num > 100000:
        if args.invert_anyway:
            log.log("WARNING: LD Score matrix condition number is {C}. ".format(C=cond_num) +
                    "Inverting anyway because the --invert-anyway flag is set.")
        else:
            raise ValueError("WARNING: LD Score matrix condition number is {C}. ".format(C=cond_num) +
                             "Remove collinear LD Scores. ")


# --------------------------------------------------------------------------
# --h2
# --------------------------------------------------------------------------
def _auto(x):
    '''A command-line value, where None means "the default rule", as fit_h2 / fit_rg take it.'''
    return 'auto' if x is None else x


def fit_h2(ref, pos, Z, N, n_blocks=200, intercept=None, two_step='auto', chisq_max='auto',
           log=None):
    '''The h2 regression of one trait on the reference rows `pos` (strictly ascending; Z, N
    aligned to them), with LDSC's defaults: what `ldsc.py --h2` does after merging.

    two_step / chisq_max: a number, None (off), or 'auto', the rule of the command line
    when the flag is not given: one LD Score column with a free intercept -> two-step
    estimator with cutoff 30; several columns -> no two-step, the original weights, and
    SNPs with chi^2 >= max(0.001 * max N, 80) removed.  The jackknife uses min(n_blocks,
    number of SNPs) blocks of consecutive SNPs, counted before the chi^2 filter.
    Logs to `log` (an object with .log(msg)) the lines the command line prints.  Returns
    the regressions.Hsq object.'''
    log = log if log is not None else _Quiet()
    n_snp = len(pos)
    n_blocks = min(n_snp, n_blocks)
    n_annot = ref.n_annot
    old_weights = False
    if n_annot == 1:
        if two_step == 'auto':
            two_step = 30 if intercept is None else None
        if chisq_max == 'auto':
            chisq_max = None
    else:
        old_weights = True
        if two_step == 'auto':
            two_step = None
        if chisq_max == 'auto':
            chisq_max = max(0.001 * N.max(), 80)
    chisq = Z ** 2
    if chisq_max is not None:
        ii = chisq < chisq_max
        log.log('Removed {M} SNPs with chi^2 > {C} ({N} SNPs remain)'.format(
            C=chisq_max, N=np.sum(ii), M=n_snp - np.sum(ii)))
        if not ii.all():
            pos, N, chisq, Z = pos[ii], N[ii], chisq[ii], Z[ii]
    if two_step is not None:
        log.log('Using two-step estimator with cutoff at {M}.'.format(M=two_step))
    with TIMER('regression'):
        if _fast1d(ref):
            hsqhat = reg.Hsq.fast(np.ascontiguousarray(Z), np.ascontiguousarray(N), ref.x_tot, ref.w,
                                  np.ascontiguousarray(pos), ref.M_annot, n_blocks=n_blocks,
                                  intercept=intercept, twostep=two_step)
        else:
            hsqhat = reg.Hsq(chisq, ref.X, _rows_or_none(ref, pos), ref.w[pos], N, ref.M_annot,
                             n_blocks=n_blocks, intercept=intercept, twostep=two_step,
                             old_weights=old_weights, x_tot=ref.x_tot[pos])
    # the settings used, for callers that report them (falconer.ldsc)
    hsqhat.n_snp, hsqhat.two_step, hsqhat.chisq_max = len(pos), two_step, chisq_max
    return hsqhat


def _h2_one(args, log, ref, t, out):
    '''One trait: exactly what `ldsc.py --h2 trait --out out` logs and writes.'''
    _log_read(log, t)
    pos, Z, N, _, _ = _merge_ref(log, ref, t)
    _warn_length(log, len(pos))
    hsqhat = fit_h2(ref, pos, Z, N, args.n_blocks, args.intercept_h2, _auto(args.two_step),
                    _auto(args.chisq_max), log)
    if args.print_cov:
        log.log('Printing covariance matrix of the estimates to {F}.'.format(F=out + '.cov'))
        np.savetxt(out + '.cov', hsqhat.coef_cov)
    if args.print_delete_vals:
        log.log('Printing block jackknife delete values to {F}.'.format(F=out + '.delete'))
        np.savetxt(out + '.delete', hsqhat.tot_delete_values)
        log.log('Printing partitioned block jackknife delete values to {F}.'.format(
            F=out + '.part_delete'))
        np.savetxt(out + '.part_delete', hsqhat.part_delete_values)
    log.log(hsqhat.summary(ref.cnames, P=args.samp_prev, K=args.pop_prev, overlap=args.overlap_annot))
    if args.overlap_annot:
        overlap_matrix, M_tot = ref.overlap(args, log)
        df_results = hsqhat._overlap_output(ref.cnames, overlap_matrix, ref.M_annot, M_tot,
                                            args.print_coefficients)
        df_results.to_csv(out + '.results', sep="\t", index=False)
        log.log('Results printed to ' + out + '.results')
    return hsqhat


def _trait_list(arg):
    '''comma-separated paths, or @file with one path per line.'''
    if arg.startswith('@'):
        return [ln.strip() for ln in open(os.path.expanduser(arg[1:])) if ln.strip()]
    return _splitp(arg)


def _tags(paths):
    '''Short unique names for output files.'''
    tags = []
    for p in paths:
        b = os.path.basename(p)
        for suf in ('.gz', '.bz2', '.sumstats', '.txt'):
            if b.endswith(suf):
                b = b[:-len(suf)]
        tags.append(b)
    if len(set(tags)) != len(tags):
        tags = ['%s.%d' % (t, i + 1) for i, t in enumerate(tags)]
    return tags


def estimate_h2(args, log):
    '''--h2 for one trait (as LDSC) or for many traits against one in-memory reference.'''
    args = copy.deepcopy(args)
    if args.intercept_h2 is not None:
        args.intercept_h2 = float(args.intercept_h2)
    if args.no_intercept:
        args.intercept_h2 = 1
    paths = _trait_list(args.h2)
    ref = Reference(args, log)
    if len(paths) == 1:
        if args.samp_prev is not None and args.pop_prev is not None:
            args.samp_prev, args.pop_prev = float(args.samp_prev), float(args.pop_prev)
        t = Trait(paths[0], ref, alleles=False)
        return _h2_one(args, log, ref, t, args.out)

    # ---- many traits ----
    from .util import Logger
    nthreads = _nthreads(args)
    tags = _tags(paths)
    if args.overlap_annot:
        ref.overlap(args, _Quiet())  # compute (or load) once, before the workers start
    prev = None
    if args.samp_prev is not None and args.pop_prev is not None:
        sp = [float(v) for v in str(args.samp_prev).split(',')]
        pp = [float(v) for v in str(args.pop_prev).split(',')]
        if len(sp) == 1:
            sp, pp = sp * len(paths), pp * len(paths)
        prev = list(zip(sp, pp))
    log.log('Running {N} traits against one reference ({T} processes).'.format(N=len(paths), T=nthreads))

    def work(k):
        out = args.out + '.' + tags[k]
        tlog = Logger(out, quiet=True)
        a = copy.copy(args)
        if prev is not None:
            a.samp_prev, a.pop_prev = prev[k]
        else:
            a.samp_prev = a.pop_prev = None
        try:
            t = Trait(paths[k], ref, alleles=False)
            h = _h2_one(a, tlog, ref, t, out)
            c = 1
            if prev is not None:
                c = reg.h2_obs_to_liab(1, prev[k][0], prev[k][1])
            r = dict(trait=tags[k], file=paths[k], h2=c * h.tot, h2_se=c * h.tot_se,
                     lambda_gc=h.lambda_gc, mean_chisq=h.mean_chisq,
                     intercept=h.intercept, intercept_se=h.intercept_se)
            if not h.constrain_intercept:
                r['ratio'], r['ratio_se'] = h.ratio, h.ratio_se
            return r, None
        except Exception:
            tlog.log(traceback.format_exc())
            return dict(trait=tags[k], file=paths[k]), traceback.format_exc()
        finally:
            tlog.close()

    res = _pmap_fork(work, len(paths), nthreads)
    for k, (r, err) in enumerate(res):
        if err is not None:
            log.log('ERROR for {F}:\n{E}'.format(F=paths[k], E=err))
    df = pd.DataFrame([r for r, _ in res])
    df.to_csv(args.out + '.h2_summary.tsv', sep='\t', index=False, na_rep='NA')
    log.log('Per-trait logs/results: {O}.<trait>.log[/.results]; summary table: {O}.h2_summary.tsv'.format(
        O=args.out))
    return df


class _Quiet(object):
    def log(self, *a, **k):
        pass


# --------------------------------------------------------------------------
# --h2-cts
# --------------------------------------------------------------------------
def cell_type_specific(args, log):
    args = copy.deepcopy(args)
    if args.intercept_h2 is not None:
        args.intercept_h2 = float(args.intercept_h2)
    if args.no_intercept:
        args.intercept_h2 = 1
    nthreads = _nthreads(args)
    ref = Reference(args, log)
    t = Trait(args.h2_cts, ref, alleles=False)
    _log_read(log, t)
    pos, Z, N, _, _ = _merge_ref(log, ref, t)
    _warn_length(log, len(pos))
    n_snp = len(pos)
    n_blocks = min(n_snp, args.n_blocks)
    if args.chisq_max is None:
        chisq_max = max(0.001 * N.max(), 80)
    else:
        chisq_max = args.chisq_max
    ii = Z ** 2 < chisq_max
    log.log('Removed {M} SNPs with chi^2 > {C} ({N} SNPs remain)'.format(
        C=chisq_max, N=np.sum(ii), M=n_snp - np.sum(ii)))
    pos, Z, N = pos[ii], Z[ii], N[ii]
    chisq = Z ** 2
    w = ref.w[pos]
    keep_snps = ref.snp[pos]
    rows = _rows_or_none(ref, pos)
    base_tot = ref.x_tot[pos]
    cts = [x.split() for x in open(args.ref_ld_chr_cts).readlines()]

    def work(k):
        name, ct_ld_chr = cts[k]
        lines = ['Reading cts reference panel LD Score from {F} ... (ldscore_fromlist)'.format(
            F=sub_chr(ct_ld_chr, '[1-22]')), 'Performing regression.']
        csnp, _, C = ldscore_fromlist(_splitp(ct_ld_chr), _N_CHR, 1, args.cache_dir)
        ci = pd.Index(csnp).get_indexer(keep_snps)
        if (ci < 0).any():
            raise ValueError('Missing some LD scores from cts files. Are you sure all SNPs in '
                             'ref-ld-chr are also in ref-ld-chr-cts')
        ref_ld_cts = C[ci]
        if np.any(np.isnan(ref_ld_cts)):
            raise ValueError('Missing some LD scores from cts files. Are you sure all SNPs in '
                             'ref-ld-chr are also in ref-ld-chr-cts')
        M_cts = M_fromlist(_splitp(ct_ld_chr), _N_CHR, common=(not args.not_M_5_50))
        M_annot = np.hstack([M_cts, ref.M_annot])
        hsqhat = reg.Hsq(chisq, ref.X, rows, w, N, M_annot, n_blocks=n_blocks,
                         intercept=args.intercept_h2, twostep=None, old_weights=True,
                         extra=ref_ld_cts, x_tot=np.sum(ref_ld_cts, axis=1) + base_tot)
        from scipy import stats
        out = []
        coef, coef_se = hsqhat.coef[0], hsqhat.coef_se[0]
        out.append((name, coef, coef_se, stats.norm.sf(coef / coef_se)))
        if args.print_all_cts:
            for i in range(1, len(ct_ld_chr.split(','))):
                coef, coef_se = hsqhat.coef[i], hsqhat.coef_se[i]
                out.append((name + '_' + str(i), coef, coef_se, stats.norm.sf(coef / coef_se)))
        return lines, out

    results_data = []
    for lines, out in _pmap_fork(work, len(cts), nthreads):
        for ln in lines:
            log.log(ln)
        results_data += out
    df_results = pd.DataFrame(data=results_data, columns=['Name', 'Coefficient',
                                                           'Coefficient_std_error',
                                                           'Coefficient_P_value'])
    df_results.sort_values(by='Coefficient_P_value', inplace=True)
    df_results.to_csv(args.out + '.cell_type_results.txt', sep='\t', index=False)
    log.log('Results printed to ' + args.out + '.cell_type_results.txt')


# --------------------------------------------------------------------------
# --rg
# --------------------------------------------------------------------------
def _split_or_none(x, n):
    if x is not None:
        return list(map(float, x.replace('N', '-').split(',')))
    return [None for _ in range(n)]


def _check_arg_len(x, n):
    x, m = x
    if len(x) != n:
        raise ValueError('{M} must have the same number of arguments as --rg/--h2.'.format(M=m))


def _incompatible(code):
    '''LDSC aligns Z2 with a lookup over ALL merged SNPs, so a single SNP whose alleles do
    not match (or are strand ambiguous / not A,C,G,T) is an error for the pair -- it is
    never silently dropped.  Same here.'''
    letters = 'ACGT?'
    al = ''.join(letters[(code // 5 ** k) % 5] for k in (3, 2, 1, 0))
    msg = 'Incompatible alleles in .sumstats files: %s. ' % al
    msg += 'Did you forget to use --merge-alleles with munge_sumstats.py?'
    raise KeyError(msg)


def _pair_data(args, log, ref, first, t2):
    '''Merge the (reference-merged) first trait with a second trait, as LDSC's
    _read_other_sumstats: inner join on SNP, drop missing, allele check and alignment.'''
    pos1, Z1, N1, a1, a2 = first
    pos2, Z2, N2, b1, b2, na2 = t2.secondary
    _log_read(log, t2, primary=False)
    msg = 'After merging with summary statistics, {N} SNPs remain.'
    lib = kernel.load()
    if lib is not None:
        # one linear merge of the two (reference-ordered) traits in C
        m_max = min(len(pos1), len(pos2))
        opos = np.empty(m_max, dtype=np.int64)
        oZ1, oN1, oZ2, oN2 = (np.empty(m_max) for _ in range(4))
        cnt = np.zeros(4, dtype=np.int64)
        check = 0 if args.no_check_alleles else 1
        ptr = kernel.ptr
        m = lib.fl_pair_merge(ptr(pos1), len(pos1), ptr(Z1), ptr(N1), ptr(a1), ptr(a2),
                              ptr(pos2), len(pos2), ptr(Z2), ptr(N2), ptr(b1), ptr(b2),
                              ptr(None if na2 is None else na2.view(np.uint8)),
                              ptr(_MATCH_TAB.view(np.uint8)), ptr(_FLIP_TAB.view(np.uint8)), check,
                              ptr(opos), ptr(oZ1), ptr(oN1), ptr(oZ2), ptr(oN2), ptr(cnt))
        if cnt[0] == 0:
            raise ValueError(msg.format(N=0))
        log.log(msg.format(N=int(cnt[0])))
        if check:
            if m == 0:
                raise ValueError('{N} SNPs with valid alleles.'.format(N=0))
            log.log('{N} SNPs with valid alleles.'.format(N=int(m)))
            if cnt[3] >= 0:
                _incompatible(int(cnt[3]))
        pos, Z1, N1, Z2, N2 = opos[:m], oZ1[:m], oN1[:m], oZ2[:m], oN2[:m]
        _check_ld_condnum(args, log, ref, pos)
        _warn_length(log, len(pos))
        return pos, Z1, N1, Z2, N2
    # both position arrays are ascending reference rows -> intersect by merge
    i1 = np.searchsorted(pos2, pos1)
    i1c = np.minimum(i1, max(len(pos2) - 1, 0))
    hit = (pos2[i1c] == pos1) if len(pos2) else np.zeros(len(pos1), dtype=bool)
    if not hit.any():
        raise ValueError(msg.format(N=0))
    log.log(msg.format(N=int(hit.sum())))
    k1 = np.nonzero(hit)[0]
    k2 = i1c[k1]
    if na2 is not None:
        ok = ~na2[k2]
        k1, k2 = k1[ok], k2[ok]
    pos = pos1[k1]
    Z1, N1, Z2, N2 = Z1[k1], N1[k1], Z2[k2], N2[k2]
    if not args.no_check_alleles:
        code = ((a1[k1].astype(np.int32) * 5 + a2[k1]) * 5 + b1[k2]) * 5 + b2[k2]
        ii = _MATCH_TAB[code]
        if ii.sum() == 0:
            raise ValueError('{N} SNPs with valid alleles.'.format(N=0))
        log.log('{N} SNPs with valid alleles.'.format(N=int(ii.sum())))
        if not ii.all():
            _incompatible(int(code[np.argmin(ii)]))
        pos, Z1, N1, Z2, N2, code = pos[ii], Z1[ii], N1[ii], Z2[ii], N2[ii], code[ii]
        Z2 = Z2 * np.where(_FLIP_TAB[code], -1.0, 1.0)
    _check_ld_condnum(args, log, ref, pos)
    _warn_length(log, len(pos))
    return pos, Z1, N1, Z2, N2


def _rg_pair(args, ref, data, intercepts, hsq_cache=None, keys=None, want_lambda=True):
    pos, Z1, N1, Z2, N2 = data
    return fit_rg(ref, pos, Z1, N1, Z2, N2, intercepts, args.n_blocks, args.two_step,
                  args.chisq_max, hsq_cache, keys, want_lambda)


def fit_rg(ref, pos, Z1, N1, Z2, N2, intercepts=(None, None, None), n_blocks=200, two_step=None,
           chisq_max=None, hsq_cache=None, keys=None, want_lambda=True):
    '''The rg regressions of one pair of traits on the reference rows `pos` (strictly
    ascending; Z2 already sign-aligned to trait 1): what `ldsc.py --rg` does after merging.

    intercepts: (h2 intercept of trait 1, of trait 2, gencov intercept), None = free.
    two_step / chisq_max: None = off, as the command line's defaults for --rg (unlike
    --h2, --rg uses the two-step estimator only when --two-step is given).  chisq_max
    drops SNPs with z1^2 z2^2 >= chisq_max^2 before n_blocks = min(n_blocks, number of
    SNPs) is set.  hsq_cache (a dict) with keys (one hashable per trait) reuses a trait's
    h2 fit across pairs on the same SNPs.  Returns the regressions.RG object.'''
    if chisq_max is not None:
        ii = Z1 ** 2 * Z2 ** 2 < chisq_max ** 2
        pos, Z1, N1, Z2, N2 = pos[ii], Z1[ii], N1[ii], Z2[ii], N2[ii]
    n_snp = len(pos)
    n_blocks = min(n_blocks, n_snp)
    fast = _fast1d(ref)
    if fast:
        pos, Z1, N1, Z2, N2 = (np.ascontiguousarray(v) for v in (pos, Z1, N1, Z2, N2))

        def hsq(Z, N, icpt):
            return reg.Hsq.fast(Z, N, ref.x_tot, ref.w, pos, ref.M_annot, n_blocks, icpt, two_step,
                                want_lambda)
    else:
        rows = _rows_or_none(ref, pos)
        w = ref.w[pos]
        x_tot = ref.x_tot[pos]

        def hsq(Z, N, icpt):
            return reg.Hsq(np.square(Z), ref.X, rows, w, N, ref.M_annot, n_blocks=n_blocks,
                           intercept=icpt, twostep=two_step, x_tot=x_tot)
    h1 = h2 = None
    if hsq_cache is not None:
        # a trait's own h2 regression depends only on the trait and on the SNP set; when
        # several pairs share both (all traits on one SNP list), it is computed once
        sig = hashlib.sha1(pos.tobytes()).digest() + repr((n_blocks, two_step)).encode()
        k1 = (keys[0], sig, intercepts[0])
        k2 = (keys[1], sig, intercepts[1])
        h1 = hsq_cache.get(k1)
        h2 = hsq_cache.get(k2)
        if h1 is None:
            h1 = hsq_cache[k1] = hsq(Z1, N1, intercepts[0])
        if h2 is None:
            h2 = hsq_cache[k2] = hsq(Z2, N2, intercepts[1])
    if fast:
        rghat = reg.RG.fast(Z1, Z2, N1, N2, ref.x_tot, ref.w, pos, ref.M_annot,
                            intercept_hsq1=intercepts[0], intercept_hsq2=intercepts[1],
                            intercept_gencov=intercepts[2], n_blocks=n_blocks,
                            twostep=two_step, hsq1=h1, hsq2=h2, want_lambda=want_lambda)
    else:
        rghat = reg.RG(Z1, Z2, ref.X, rows, w, N1, N2, ref.M_annot, intercept_hsq1=intercepts[0],
                       intercept_hsq2=intercepts[1], intercept_gencov=intercepts[2],
                       n_blocks=n_blocks, twostep=two_step, hsq1=h1, hsq2=h2, x_tot=x_tot)
    rghat.n_snp = n_snp
    return rghat


def _print_gencor(args, log, rghat, ref_ld_cnames, i, n_pheno, print_hsq1, P, K):
    l = lambda x: x + ''.join(['-' for i in range(len(x.replace('\n', '')))])  # noqa: E731,E741
    if print_hsq1:
        log.log(l('\nHeritability of phenotype 1\n'))
        log.log(rghat.hsq1.summary(ref_ld_cnames, P=P[0], K=K[0]))
    log.log(l('\nHeritability of phenotype {I}/{N}\n'.format(I=i + 2, N=n_pheno)))
    log.log(rghat.hsq2.summary(ref_ld_cnames, P=P[1], K=K[1]))
    log.log(l('\nGenetic Covariance\n'))
    log.log(rghat.gencov.summary(ref_ld_cnames, P=P, K=K))
    log.log(l('\nGenetic Correlation\n'))
    log.log(rghat.summary() + '\n')


def _rg_table_frame(p1s, p2s, RG, samp_prev2, pop_prev2):
    t = lambda attr: lambda obj: getattr(obj, attr, 'NA')  # noqa: E731
    x = pd.DataFrame()
    x['p1'] = p1s
    x['p2'] = p2s
    x['rg'] = list(map(t('rg_ratio'), RG))
    x['se'] = list(map(t('rg_se'), RG))
    x['z'] = list(map(t('z'), RG))
    x['p'] = list(map(t('p'), RG))
    hsq2 = list(map(t('hsq2'), RG))
    if samp_prev2 is not None and pop_prev2 is not None and \
            all((i is not None for i in samp_prev2)) and all((i is not None for i in pop_prev2)):
        c = [reg.h2_obs_to_liab(1, a, b) for a, b in zip(samp_prev2, pop_prev2)]
        x['h2_liab'] = [a * b for a, b in zip(c, map(t('tot'), hsq2))]
        x['h2_liab_se'] = [a * b for a, b in zip(c, map(t('tot_se'), hsq2))]
    else:
        x['h2_obs'] = list(map(t('tot'), hsq2))
        x['h2_obs_se'] = list(map(t('tot_se'), hsq2))
    x['h2_int'] = list(map(t('intercept'), hsq2))
    x['h2_int_se'] = list(map(t('intercept_se'), hsq2))
    gc = list(map(t('gencov'), RG))
    x['gcov_int'] = list(map(t('intercept'), gc))
    x['gcov_int_se'] = list(map(t('intercept_se'), gc))
    return x


def estimate_rg(args, log):
    '''--rg: first trait against the others (as LDSC), or every pair with --rg-all-pairs.'''
    args = copy.deepcopy(args)
    rg_paths = _trait_list(args.rg)
    rg_files = [x.split('/')[-1] for x in rg_paths]
    if len(rg_paths) < 2:
        raise ValueError('Must specify at least two phenotypes for rg estimation.')
    n_pheno = len(rg_paths)
    f = lambda x: _split_or_none(x, n_pheno)  # noqa: E731
    args.intercept_h2, args.intercept_gencov, args.samp_prev, args.pop_prev = list(map(f, (
        args.intercept_h2, args.intercept_gencov, args.samp_prev, args.pop_prev)))
    list(map(lambda x: _check_arg_len(x, n_pheno), ((args.intercept_h2, '--intercept-h2'),
                                                    (args.intercept_gencov, '--intercept-gencov'),
                                                    (args.samp_prev, '--samp-prev'),
                                                    (args.pop_prev, '--pop-prev'))))
    if args.no_intercept:
        args.intercept_h2 = [1 for _ in range(n_pheno)]
        args.intercept_gencov = [0 for _ in range(n_pheno)]
    nthreads = _nthreads(args)
    ref = Reference(args, log)
    # NB (as in LDSC): args.intercept_h2 is a list here, so the two-step estimator is only
    # used for --rg when --two-step is given explicitly.
    if ref.n_annot == 1 and args.two_step is None and args.intercept_h2 is None:
        args.two_step = 30

    if args.rg_all_pairs:
        return _rg_all_pairs(args, log, ref, rg_paths, nthreads)

    out_prefix = args.out + rg_files[0]
    t1 = Trait(rg_paths[0], ref, alleles=True)
    _log_read(log, t1)
    first = _merge_ref(log, ref, t1)
    rest = rg_paths[1:]
    others = _pmap_fork(lambda k: _try(lambda: Trait(rest[k], ref, alleles=True)), len(rest), nthreads)
    RG = []
    if args.two_step is not None:
        log.log('Using two-step estimator with cutoff at {M}.'.format(M=args.two_step))
    for i, p2 in enumerate(rg_paths[1:n_pheno]):
        log.log('Computing rg for phenotype {I}/{N}'.format(I=i + 2, N=len(rg_paths)))
        try:
            if isinstance(others[i], Exception):
                raise others[i]
            data = _pair_data(args, log, ref, first, others[i])
            intercepts = [args.intercept_h2[0], args.intercept_h2[i + 1], args.intercept_gencov[i + 1]]
            rghat = _rg_pair(args, ref, data, intercepts)
            RG.append(rghat)
            P = [args.samp_prev[0], args.samp_prev[i + 1]]
            K = [args.pop_prev[0], args.pop_prev[i + 1]]
            _print_gencor(args, log, rghat, ref.cnames, i, len(rg_paths), i == 0, P, K)
            out_prefix_loop = out_prefix + '_' + rg_files[i + 1]
            if args.print_cov:
                _print_rg_cov(rghat, out_prefix_loop, log)
            if args.print_delete_vals:
                _print_rg_delete_values(rghat, out_prefix_loop, log)
        except Exception:
            msg = 'ERROR computing rg for phenotype {I}/{N}, from file {F}.'
            log.log(msg.format(I=i + 2, N=len(rg_paths), F=rg_paths[i + 1]))
            log.log(traceback.format_exc() + '\n')
            if len(RG) <= i:
                RG.append(None)
    x = _rg_table_frame([rg_paths[0]] * (n_pheno - 1), rg_paths[1:], RG,
                        args.samp_prev[1:], args.pop_prev[1:])
    log.log('\nSummary of Genetic Correlation Results\n' + x.to_string(header=True, index=False) + '\n')
    return RG


def _try(f):
    try:
        return f()
    except Exception as e:  # noqa
        return e


def _rg_all_pairs(args, log, ref, paths, nthreads):
    '''Every pair of traits.  Each file is parsed once; a pair is then a few vector
    operations on aligned arrays.  Pair (i, j), i < j, gives what
    `ldsc.py --rg trait_i,trait_j` gives.'''
    n = len(paths)
    tags = _tags(paths)
    log.log('Reading {N} summary statistics files ...'.format(N=n))
    traits = _pmap_fork(lambda k: _try(lambda: Trait(paths[k], ref, alleles=True)), n, nthreads)
    firsts = []
    quiet = _Quiet()
    for k, t in enumerate(traits):
        if isinstance(t, Exception):
            log.log('ERROR reading {F}: {E}'.format(F=paths[k], E=t))
            firsts.append(None)
        else:
            firsts.append(_try(lambda: _merge_ref(quiet, ref, t)))
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    log.log('Computing rg for {P} pairs of {N} traits ({T} processes).'.format(
        P=len(pairs), N=n, T=nthreads))
    cache = {}
    from types import SimpleNamespace as NS

    def slim(h):
        return NS(tot=h.tot, tot_se=h.tot_se, intercept=h.intercept, intercept_se=h.intercept_se)

    def work(k):
        i, j = pairs[k]
        try:
            if firsts[i] is None or isinstance(firsts[i], Exception) or isinstance(traits[j], Exception):
                raise ValueError('summary statistics could not be read')
            data = _pair_data(args, quiet, ref, firsts[i], traits[j])
            intercepts = [args.intercept_h2[i], args.intercept_h2[j], args.intercept_gencov[j]]
            with TIMER('regression'):
                r = _rg_pair(args, ref, data, intercepts, hsq_cache=cache, keys=(i, j),
                             want_lambda=False)
            g = r.gencov
            return NS(rg_ratio=r.rg_ratio, rg_se=r.rg_se, z=r.z, p=r.p, hsq1=slim(r.hsq1),
                      hsq2=slim(r.hsq2), n_snp=len(data[0]),
                      gencov=NS(tot=g.tot, tot_se=g.tot_se, intercept=g.intercept,
                                intercept_se=g.intercept_se))
        except Exception:
            return traceback.format_exc()

    RG = _pmap_fork(work, len(pairs), nthreads)
    for (i, j), r in zip(pairs, RG):
        if isinstance(r, str):
            log.log('ERROR computing rg for {A} / {B}:\n{E}'.format(A=paths[i], B=paths[j], E=r))
    ok = [None if isinstance(r, str) else r for r in RG]
    sp = [args.samp_prev[j] for _, j in pairs]
    pp = [args.pop_prev[j] for _, j in pairs]
    x = _rg_table_frame([paths[i] for i, _ in pairs], [paths[j] for _, j in pairs], ok, sp, pp)
    x.insert(0, 'trait2', [tags[j] for _, j in pairs])
    x.insert(0, 'trait1', [tags[i] for i, _ in pairs])
    t = lambda attr: lambda obj: getattr(obj, attr, 'NA')  # noqa: E731
    x['h2_p1'] = list(map(t('tot'), map(t('hsq1'), ok)))
    x['h2_p1_se'] = list(map(t('tot_se'), map(t('hsq1'), ok)))
    x['gcov'] = list(map(t('tot'), map(t('gencov'), ok)))
    x['gcov_se'] = list(map(t('tot_se'), map(t('gencov'), ok)))
    x['n_snp'] = list(map(t('n_snp'), ok))
    x.to_csv(args.out + '.rg.tsv', sep='\t', index=False, na_rep='NA')
    # matrices
    rgm = pd.DataFrame(np.eye(n), index=tags, columns=tags)
    sem = pd.DataFrame(np.zeros((n, n)), index=tags, columns=tags)
    for (i, j), r in zip(pairs, ok):
        v = getattr(r, 'rg_ratio', np.nan)
        e = getattr(r, 'rg_se', np.nan)
        v = np.nan if isinstance(v, str) else v
        e = np.nan if isinstance(e, str) else e
        rgm.iloc[i, j] = rgm.iloc[j, i] = v
        sem.iloc[i, j] = sem.iloc[j, i] = e
    rgm.to_csv(args.out + '.rg_matrix.tsv', sep='\t', na_rep='NA')
    sem.to_csv(args.out + '.rg_se_matrix.tsv', sep='\t', na_rep='NA')
    log.log('Results: {O}.rg.tsv (one row per pair), {O}.rg_matrix.tsv, {O}.rg_se_matrix.tsv'.format(
        O=args.out))
    return ok


def _print_rg_delete_values(rg, fh, log):
    for part, name in ((rg.hsq1, '.hsq1.delete'), (rg.hsq2, '.hsq2.delete'), (rg.gencov, '.gencov.delete')):
        log.log('Printing block jackknife delete values to {F}.'.format(F=fh + name))
        np.savetxt(fh + name, part.tot_delete_values)


def _print_rg_cov(rghat, fh, log):
    for part, name in ((rghat.hsq1, '.hsq1.cov'), (rghat.hsq2, '.hsq2.cov'), (rghat.gencov, '.gencov.cov')):
        log.log('Printing covariance matrix of the estimates to {F}.'.format(F=fh + name))
        np.savetxt(fh + name, part.coef_cov)
