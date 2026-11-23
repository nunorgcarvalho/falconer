"""
Minimal reader/writer for R's save()/load() files (.RDat/.RData, XDR serialization),
enough for FUSION weight files: numeric/integer/logical/character vectors, matrices
with dimnames, lists and data.frames (factors become strings).  No R needed.

load(path) -> dict  name -> value
    numeric / integer / logical vector  -> np.ndarray (with .dim reshaping for matrices)
    character vector                    -> np.ndarray of object (None = NA)
    list / data.frame                   -> RList (ordered dict of columns/elements)
    attributes (names, dim, dimnames, class, ...) are available as value.attrs when the
    value is an RArray / RList.
"""
import bz2
import gzip
import io
import lzma
import struct

import numpy as np

NA_INT = -2147483648
NA_REAL = struct.unpack('>d', bytes.fromhex('7ff00000000007a2'))[0]   # R's NA_real_ (a NaN with payload 1954)


class RArray(np.ndarray):
    """ndarray carrying R attributes (dimnames, names, class, levels ...)."""

    def __new__(cls, a, attrs=None):
        obj = np.asarray(a).view(cls)
        obj.attrs = attrs or {}
        return obj

    def __array_finalize__(self, obj):
        self.attrs = getattr(obj, 'attrs', {})

    @property
    def rownames(self):
        dn = self.attrs.get('dimnames')
        return None if dn is None else dn[0]

    @property
    def colnames(self):
        dn = self.attrs.get('dimnames')
        return None if dn is None else dn[1]


class RList(dict):
    """R list / data.frame: an ordered dict (unnamed elements get keys 0, 1, ...)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.attrs = {}

    def column(self, i):
        return list(self.values())[i]


class _Reader(object):
    def __init__(self, buf):
        self.b = buf
        self.p = 0
        self.refs = []

    def i32(self):
        v = struct.unpack_from('>i', self.b, self.p)[0]
        self.p += 4
        return v

    def raw(self, n):
        v = self.b[self.p:self.p + n]
        self.p += n
        return v

    def length(self):
        n = self.i32()
        if n == -1:
            hi, lo = self.i32(), self.i32()
            n = (hi << 32) + lo
        return n

    def item(self):
        flags = self.i32()
        t = flags & 0xFF
        has_attr = bool(flags & (1 << 9))
        has_tag = bool(flags & (1 << 10))
        if t == 254 or t == 253 or t == 242 or t == 241 or t == 251 or t == 252:
            return None  # NULL / global env / empty env / base env / missing / unbound
        if t == 255:  # reference
            idx = flags >> 8
            if idx == 0:
                idx = self.i32()
            return self.refs[idx - 1]
        if t == 1:  # symbol
            name = self.item()
            self.refs.append(name)
            return name
        if t == 9:  # CHARSXP
            n = self.i32()
            if n == -1:
                return None
            return self.raw(n).decode('utf-8', 'replace')
        if t in (2, 6, 5, 239, 240):  # pairlist-like (LISTSXP, LANGSXP, PROMSXP, ATTRLIST...)
            out = []
            while True:
                attr = self.item() if has_attr else None
                tag = self.item() if has_tag else None
                car = self.item()
                out.append((tag, car, attr))
                flags = self.i32()
                t2 = flags & 0xFF
                if t2 in (2, 239):
                    has_attr = bool(flags & (1 << 9))
                    has_tag = bool(flags & (1 << 10))
                    continue
                if t2 == 254:
                    break
                # dotted pair with a non-list cdr: rewind and read it as an item
                self.p -= 4
                out.append((None, self.item(), None))
                break
            return out
        if t == 4:  # environment
            self.i32()
            env = {}
            self.refs.append(env)
            self.item(); self.item(); self.item(); self.item()
            return env
        if t in (249, 250, 247):  # namespace / package / persistent
            self.i32()
            n = self.i32()
            v = [self.item() for _ in range(n)]
            self.refs.append(v)
            return v
        if t == 238:  # ALTREP
            info = self.item()
            state = self.item()
            attr = self.item()
            return self._altrep(info, state, attr)
        if t == 10 or t == 13:
            n = self.length()
            v = np.frombuffer(self.b, dtype='>i4', count=n, offset=self.p).astype(np.int32)
            self.p += 4 * n
        elif t == 14:
            n = self.length()
            v = np.frombuffer(self.b, dtype='>f8', count=n, offset=self.p).astype(np.float64)
            self.p += 8 * n
        elif t == 16:
            n = self.length()
            v = np.empty(n, dtype=object)
            for k in range(n):
                v[k] = self.item()
        elif t == 19 or t == 20:
            n = self.length()
            v = [self.item() for _ in range(n)]
        elif t == 24:
            n = self.length()
            v = self.raw(n)
        elif t == 15:
            n = self.length()
            v = np.frombuffer(self.b, dtype='>c16', count=n, offset=self.p).astype(np.complex128)
            self.p += 16 * n
        else:
            raise ValueError('unsupported R type %d in serialization' % t)
        attrs = _attr_dict(self.item()) if has_attr else {}
        return _finish(v, attrs, t)

    def _altrep(self, info, state, attr):
        cls = info[0][1] if info else None
        attrs = _attr_dict(attr) if attr else {}
        if cls == 'compact_intseq':
            n, start, inc = int(state[0]), int(state[1]), int(state[2])
            return _finish(np.arange(start, start + n * inc, inc, dtype=np.int32), attrs, 13)
        if cls == 'compact_realseq':
            n, start, inc = int(state[0]), state[1], state[2]
            return _finish(start + inc * np.arange(n, dtype=np.float64), attrs, 14)
        if cls == 'deferred_string':
            arg = state[0][1]
            v = np.array([None if _isna(x) else _num_str(x) for x in np.asarray(arg)], dtype=object)
            return _finish(v, attrs, 16)
        if cls in ('wrap_real', 'wrap_integer', 'wrap_string', 'wrap_logical', 'wrap_list'):
            v = state[0]
            if isinstance(v, (RArray, RList)) and attrs:
                v.attrs.update(attrs)
            return v
        raise ValueError('unsupported ALTREP class %r' % cls)


def _isna(x):
    return x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)) or x == NA_INT


def _num_str(x):
    if isinstance(x, (float, np.floating)):
        return ('%.15g' % x)
    return str(int(x))


def _attr_dict(pl):
    d = {}
    for tag, car, _ in pl or []:
        d[tag] = car
    return d


def _finish(v, attrs, t):
    if t == 19 or t == 20:
        names = attrs.get('names')
        out = RList()
        for k, e in enumerate(v):
            key = names[k] if names is not None and names[k] not in (None, '') else k
            if key in out:
                key = (key, k)
            out[key] = e
        out.attrs = attrs
        return out
    if isinstance(v, np.ndarray):
        if 'levels' in attrs and v.dtype == np.int32:  # factor -> strings
            lev = np.asarray(attrs['levels'], dtype=object)
            s = np.empty(len(v), dtype=object)
            ok = v != NA_INT
            s[ok] = lev[v[ok] - 1]
            s[~ok] = None
            v = s
        dim = attrs.get('dim')
        if dim is not None and len(dim) >= 2:
            v = v.reshape(tuple(int(x) for x in dim), order='F')
        return RArray(v, attrs)
    return v


def _decompress(raw):
    if raw[:2] == b'\x1f\x8b':
        return gzip.decompress(raw)
    if raw[:3] == b'BZh':
        return bz2.decompress(raw)
    if raw[:6] == b'\xfd7zXZ\x00':
        return lzma.decompress(raw)
    return raw


def load(path):
    """Read an R save() file -> dict of objects."""
    with open(path, 'rb') as f:
        buf = _decompress(f.read())
    if buf[:5] not in (b'RDX2\n', b'RDX3\n'):
        raise ValueError('%s: not an R data file (XDR format)' % path)
    r = _Reader(buf)
    r.p = 5
    fmt = r.raw(2)
    if fmt != b'X\n':
        raise ValueError('%s: only XDR serialization is supported' % path)
    version = r.i32()
    r.i32(); r.i32()
    if version == 3:
        n = r.i32()
        r.raw(n)
    top = r.item()
    return {tag: car for tag, car, _ in top}


# ----------------------------------------------------------------------------------
# writer (serialization version 2, readable by every R >= 2.3)
# ----------------------------------------------------------------------------------
class _Writer(object):
    def __init__(self):
        self.o = io.BytesIO()

    def i32(self, v):
        self.o.write(struct.pack('>i', v))

    def chars(self, s):
        if s is None:
            self.i32(9)
            self.i32(-1)
        else:
            b = s.encode('utf-8')
            self.i32(9 | ((1 << 15) if any(c > 127 for c in b) else (1 << 18)))  # UTF8 / ASCII
            self.i32(len(b))
            self.o.write(b)

    def sym(self, name):
        self.i32(1)
        self.chars(name)

    def attrs(self, d):
        for k, v in d.items():
            self.i32(2 | (1 << 10))  # LISTSXP with tag
            self.sym(k)
            self.value(v)
        self.i32(254)

    def value(self, v, attrs=None):
        attrs = dict(attrs or {})
        if isinstance(v, RFrame):
            attrs.update({'names': np.array(list(v.columns), dtype=object),
                          'row.names': np.array([NA_INT, -v.nrow], dtype=np.int32),
                          'class': np.array(['data.frame'], dtype=object)})
            self.i32(19 | (1 << 9) | (1 << 8))
            self.i32(len(v.columns))
            for c in v.columns.values():
                self.value(c)
            self.attrs(attrs)
            return
        if isinstance(v, RLogicalNA):
            self.i32(10)
            self.i32(1)
            self.i32(NA_INT)
            return
        v = np.asarray(v)
        if v.ndim == 2:
            attrs = dict({'dim': np.array(v.shape, dtype=np.int32)}, **attrs)
            v = v.ravel(order='F')
        flag = (1 << 9) if attrs else 0
        if v.dtype.kind == 'f':
            self.i32(14 | flag)
            self.i32(len(v))
            self.o.write(v.astype('>f8').tobytes())
        elif v.dtype.kind in 'iu':
            self.i32(13 | flag)
            self.i32(len(v))
            self.o.write(v.astype('>i4').tobytes())
        elif v.dtype.kind == 'b':
            self.i32(10 | flag)
            self.i32(len(v))
            self.o.write(v.astype('>i4').tobytes())
        else:
            self.i32(16 | flag)
            self.i32(len(v))
            for s in v:
                self.chars(None if s is None else str(s))
        if attrs:
            self.attrs(attrs)


class RFrame(object):
    """A data.frame to be written: ordered dict of equal-length columns."""

    def __init__(self, columns):
        self.columns = columns
        self.nrow = len(next(iter(columns.values()))) if columns else 0


def matrix(a, rownames=None, colnames=None, logical=False):
    """(array, attrs) for a matrix with dimnames, for save().  logical: an R logical
    matrix (int32 values, NA_INT for NA)."""
    dn = RDimnames(rownames, colnames)
    attrs = {'dimnames': dn}
    if logical:
        attrs['logical'] = True
    return (np.asarray(a), attrs)


class RLogicalNA(object):
    """a length-1 logical NA (what R's plain `NA` is)"""


class RDimnames(object):
    def __init__(self, rows, cols):
        self.rows, self.cols = rows, cols


def save(path, objects, compress=True):
    """Write an R save() file.  objects: ordered dict name -> array | (array, attrs) | RFrame."""
    w = _Writer()
    w.o.write(b'RDX2\nX\n')
    w.i32(2)
    w.i32(0x00040501)  # written by R 4.5.1
    w.i32(0x00020300)  # readable from R 2.3.0
    for name, v in objects.items():
        w.i32(2 | (1 << 10))
        w.sym(name)
        if isinstance(v, tuple):
            arr, attrs = v
            dn = attrs.get('dimnames')
            if isinstance(dn, RDimnames):
                arr = np.asarray(arr)
                # dim must precede dimnames: write by hand
                flat = arr.ravel(order='F')
                code = 10 if attrs.get('logical') else (14 if flat.dtype.kind == 'f' else 13)
                w.i32(code | (1 << 9))
                w.i32(len(flat))
                w.o.write(flat.astype('>f8' if code == 14 else '>i4').tobytes())
                w.i32(2 | (1 << 10)); w.sym('dim'); w.value(np.array(arr.shape, dtype=np.int32))
                w.i32(2 | (1 << 10)); w.sym('dimnames')
                w.i32(19); w.i32(2)
                for names in (dn.rows, dn.cols):
                    if names is None:
                        w.i32(254)
                    else:
                        w.value(np.array(list(names), dtype=object))
                w.i32(254)
            else:
                w.value(arr, attrs)
        else:
            w.value(v)
    w.i32(254)
    data = w.o.getvalue()
    with open(path, 'wb') as f:
        f.write(gzip.compress(data, compresslevel=6) if compress else data)
