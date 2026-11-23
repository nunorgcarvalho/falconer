"""
Fast reading of whitespace-delimited reference tables (LD Score, annot, frq files).

The C parser uses pandas' own number conversion algorithm, so values are bit-identical
to what LDSC gets from pandas, several times faster, in parallel, and written directly
into caller-provided arrays (no intermediate DataFrame, no concatenation copies).
Whenever a file contains something the fast path does not handle (text in a numeric
column, ragged rows, ...) the functions return None and the caller uses pandas.
"""
import bz2
import gzip
import os

import numpy as np

from . import kernel


try:  # optional faster inflate (pip install isal / zlib-ng); results are identical
    from isal import igzip as _fastgz
except ImportError:
    try:
        from zlib_ng import gzip_ng as _fastgz
    except ImportError:
        _fastgz = gzip


def read_bytes(path):
    with open(path, 'rb') as f:
        raw = f.read()
    if path.endswith('.gz'):
        return _fastgz.decompress(raw)
    if path.endswith('.bz2'):
        return bz2.decompress(raw)
    return raw


def available():
    return kernel.load() is not None and not os.environ.get('FASTLDSC_NO_FASTIO')


class Scan(object):
    '''A decompressed table: header names and number of data rows.'''

    def __init__(self, path, nthreads=1, buf=None):
        self.path = path
        self.buf = read_bytes(path) if buf is None else buf
        nl = self.buf.find(b'\n')
        self.names = self.buf[:max(nl, 0)].decode('ascii', 'replace').split()
        self.cbuf = np.frombuffer(self.buf, dtype=np.uint8)
        self.ok = nl >= 0 and len(self.names) > 0 and len(set(self.names)) == len(self.names)
        self.nrows = 0
        if self.ok:
            self.nrows = kernel.load().fl_table_rows(kernel.ptr(self.cbuf), len(self.buf),
                                                     int(nthreads)) - 1

    def parse(self, kinds, values=None, aux=None, nthreads=1, as_bytes=False, raw=()):
        """kinds: per column 0 skip / 1 numeric -> values / 2 string / 3 numeric -> aux.
        values, aux: preallocated C-contiguous float64 (nrows, n) arrays (or None).
        Returns (ok, is_int flags of the `values` columns, list of string arrays)."""
        lib = kernel.load()
        kind = np.asarray(kinds, dtype=np.int8)
        nnum, naux, nstr = int((kind == 1).sum()), int((kind == 3).sum()), int((kind == 2).sum())
        n = self.nrows
        if values is None:
            values = np.empty((n, nnum), dtype=np.float64)
        if aux is None:
            aux = np.empty((n, naux), dtype=np.float64)
        assert values.shape == (n, nnum) and aux.shape == (n, naux)
        assert values.flags.c_contiguous and aux.flags.c_contiguous
        soff = np.empty((n, max(nstr, 1)), dtype=np.int64)
        slen = np.empty((n, max(nstr, 1)), dtype=np.int32)
        isfloat = np.zeros(max(nnum, 1), dtype=np.uint8)
        self.strna = np.zeros(max(n, 1), dtype=np.uint8)  # rows with a missing / NA string field
        rc = lib.fl_table_parse(kernel.ptr(self.cbuf), len(self.buf), 1, n, len(kind),
                                kernel.ptr(kind), kernel.ptr(values), nnum, kernel.ptr(aux), naux,
                                kernel.ptr(soff), kernel.ptr(slen), nstr, kernel.ptr(isfloat),
                                kernel.ptr(self.strna), int(nthreads))
        if rc != 0:
            return False, None, None
        strings = []
        self.soff, self.slen = soff, slen   # token positions of the string columns
        for j in range(nstr):
            if j in raw:                     # caller works on the raw tokens (soff / slen)
                strings.append(None)
                continue
            width = max(int(slen[:, j].max()) if n else 1, 1)
            out = np.zeros((n, width), dtype=np.uint8)
            lib.fl_copy_strings(kernel.ptr(self.cbuf), kernel.ptr(soff[:, j:]),
                                kernel.ptr(slen[:, j:]), n, soff.shape[1], width, kernel.ptr(out))
            sb = out.view('S%d' % width).ravel()
            strings.append(sb if as_bytes else sb.astype('U').astype(object))
        self.values, self.aux = values, aux
        return True, [not bool(f) for f in isfloat[:nnum]], strings

    def gram(self, kinds, keep=None):
        """X'X of the numeric (kind 1) columns over the rows with keep != 0, computed while
        scanning the text.  Returns (G, n_rows) or None if the fast path does not apply."""
        lib = kernel.load()
        kind = np.asarray(kinds, dtype=np.int8)
        p = int((kind == 1).sum())
        G = np.zeros((p, p), dtype=np.float64)
        nrows = np.zeros(1, dtype=np.int64)
        k8 = None if keep is None else np.ascontiguousarray(keep, dtype=np.uint8)
        rc = lib.fl_annot_gram(kernel.ptr(self.cbuf), len(self.buf), 1, len(kind), kernel.ptr(kind),
                               p, kernel.ptr(k8), 0 if k8 is None else len(k8), kernel.ptr(G),
                               kernel.ptr(nrows))
        if rc != 0:
            return None
        return G, int(nrows[0])

    def batches(self, kinds, rows_per_batch=8192):
        """Yield the numeric columns (kind 1) of successive groups of rows_per_batch rows,
        parsed into one reused buffer: lets a caller reduce a huge table (e.g. to X'X)
        without ever holding it in memory."""
        lib = kernel.load()
        kind = np.asarray(kinds, dtype=np.int8)
        nnum = int((kind == 1).sum())
        buf, n = self.buf, len(self.buf)
        pos = buf.find(b'\n') + 1
        out = np.empty((rows_per_batch, nnum), dtype=np.float64)
        dummy_i = np.empty((1, 1), dtype=np.int64)
        dummy_l = np.empty((1, 1), dtype=np.int32)
        dummy_a = np.empty((1, 1), dtype=np.float64)
        isfloat = np.zeros(max(nnum, 1), dtype=np.uint8)
        base = self.cbuf.ctypes.data
        done = 0
        while done < self.nrows:
            rows = min(rows_per_batch, self.nrows - done)
            end = pos + lib.fl_table_advance(base + pos, n - pos, rows)
            rc = lib.fl_table_parse(base + pos, end - pos, 0, rows, len(kind), kernel.ptr(kind),
                                    kernel.ptr(out), nnum, kernel.ptr(dummy_a), 0,
                                    kernel.ptr(dummy_i), kernel.ptr(dummy_l), 0,
                                    kernel.ptr(isfloat), None, 1)
            if rc != 0:
                raise ValueError('fast parser failed on %s' % self.path)
            yield out[:rows]
            pos = end
            done += rows


def read_table(path, string_cols=(), skip_cols=(), skip_first=0, nthreads=1, buf=None):
    """Parse a table with a header line.  Columns named in string_cols are returned as
    strings; those in skip_cols, and the first `skip_first` columns unless named in
    string_cols, are ignored; all others must be numeric.
    Returns a Scan with .num_names, .values, .is_int (dict), .strings (dict), or None."""
    if not available():
        return None
    sc = Scan(path, nthreads, buf)
    if not sc.ok or sc.nrows < 0:
        return None
    kinds, num_names, str_names = [], [], []
    for k, c in enumerate(sc.names):
        if c in string_cols:
            kinds.append(2)
            str_names.append(c)
        elif c in skip_cols or k < skip_first:
            kinds.append(0)
        else:
            kinds.append(1)
            num_names.append(c)
    ok, is_int, strings = sc.parse(kinds, nthreads=nthreads)
    if not ok:
        return None
    sc.num_names = num_names
    sc.is_int = dict(zip(num_names, is_int))
    sc.strings = dict(zip(str_names, strings))
    return sc
