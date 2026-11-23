"""
Emulation of R's number formatting, so that tables written here are byte-identical to
the ones FUSION writes with  write.table(format(df, digits=k), quote=F, sep='\\t').

format() of a numeric vector uses ONE format for the whole vector: fixed notation with
as many decimals as the element that needs the most to show `digits` significant
digits, or scientific notation if that is narrower; entries are right-justified to a
common width.  This is a port of formatReal()/scientific() from R's src/main/format.c.
"""
import math

import numpy as np

_KP_MAX = 22


def _scientific(x, digits):
    """-> (neg, kpower, nsig, roundingwidens) for a finite x, as R's scientific()."""
    if x == 0.0:
        return 0, 0, 1, False
    neg = 1 if x < 0 else 0
    r = -x if x < 0 else x
    # R works in long double here; np.longdouble gives the same 80-bit arithmetic on x86
    kp = int(math.floor(math.log10(r))) - digits + 1
    r_prec = np.longdouble(r)
    if abs(kp) < 10:
        if kp > 0:
            r_prec = r_prec / np.longdouble(10 ** kp)
        elif kp < 0:
            r_prec = r_prec * np.longdouble(10 ** (-kp))
    else:
        r_prec = r_prec / np.power(np.longdouble(10.0), np.longdouble(kp))
    if r_prec < np.longdouble(10 ** (digits - 1)):
        r_prec = r_prec * np.longdouble(10.0)
        kp -= 1
    alpha = float(np.rint(r_prec))
    nsig = digits
    for _ in range(digits):
        alpha /= 10.0
        if alpha == math.floor(alpha):
            nsig -= 1
        else:
            break
    if nsig == 0 and digits > 0:
        nsig = 1
        kp += 1
    kpower = kp + digits - 1
    # scientific notation may round up to the next power of ten where fixed notation
    # would not (9996 with 3 digits is 1e+04 but stays 9996 in fixed notation)
    roundingwidens = False
    if 0 < kpower <= _KP_MAX and r < 10.0 ** kpower:
        rgt = min(max(digits - kpower, 0), _KP_MAX)
        roundingwidens = r < 10.0 ** kpower - 0.5 / 10.0 ** rgt
    return neg, kpower, nsig, roundingwidens


def _scientific_vec(x, digits):
    """Vectorised _scientific for an array of finite, non-zero doubles."""
    LD = np.longdouble
    r = np.abs(x)
    neg = x < 0
    kp = np.floor(np.log10(r)).astype(np.int64) - digits + 1
    r_prec = r.astype(LD)
    small = np.abs(kp) < 10
    p10 = np.power(LD(10.0), np.abs(kp).astype(LD))
    exact = np.array([LD(10 ** k) for k in range(10)], dtype=LD)
    p10[small] = exact[np.abs(kp[small])]
    r_prec = np.where(kp > 0, r_prec / p10, np.where(kp < 0, np.where(small, r_prec * p10, r_prec / np.power(
        LD(10.0), kp.astype(LD))), r_prec))
    lt = r_prec < LD(10 ** (digits - 1))
    r_prec = np.where(lt, r_prec * LD(10.0), r_prec)
    kp = kp - lt
    alpha = np.rint(r_prec).astype(np.float64)
    nsig = np.full(len(x), digits, dtype=np.int64)
    live = np.ones(len(x), dtype=bool)
    for _ in range(digits):
        alpha = alpha / 10.0
        isint = (alpha == np.floor(alpha)) & live
        nsig[isint] -= 1
        live = isint
    z = (nsig == 0) & (digits > 0)
    nsig[z] = 1
    kp = kp + z
    kpower = kp + digits - 1
    rw = np.zeros(len(x), dtype=bool)
    cand = (kpower > 0) & (kpower <= _KP_MAX)
    if cand.any():
        tenk = np.power(10.0, kpower[cand].astype(np.float64))
        rgt = np.clip(digits - kpower[cand], 0, _KP_MAX)
        rr = r[cand]
        rw[cand] = (rr < tenk) & (rr < tenk - 0.5 / np.power(10.0, rgt.astype(np.float64)))
    return neg.astype(np.int64), kpower, nsig, rw


def format_real_spec(x, digits=7, nsmall=0):
    """(width, decimals, e) for a vector, as R's formatReal(); e > 0 means scientific."""
    a = np.array([np.nan if v is None else v for v in x], dtype=np.float64)
    naflag = any(v is None for v in x)
    nanflag = any(v is not None and v != v for v in x)
    posinf = bool((a == np.inf).any())
    neginf = bool((a == -np.inf).any())
    fin = np.isfinite(a)
    w = d = e = 0
    if fin.any():
        v = a[fin]
        nz = v != 0
        neg_i = np.zeros(len(v), dtype=np.int64)
        kpower = np.zeros(len(v), dtype=np.int64)
        nsig = np.ones(len(v), dtype=np.int64)
        rw = np.zeros(len(v), dtype=bool)
        if nz.any():
            neg_i[nz], kpower[nz], nsig[nz], rw[nz] = _scientific_vec(v[nz], digits)
        left = kpower + 1 - rw
        sleft = neg_i + np.where(left <= 0, 1, left)
        right = nsig - 1 - kpower
        neg = int(neg_i.max())
        rgt, mxl, mnl = int(right.max()), int(left.max()), int(left.min())
        mxsl, mxns = int(sleft.max()), int(nsig.max())
        if mxl < 0:
            mxsl = 1 + neg
        if rgt < 0:
            rgt = 0
        wF = mxsl + rgt + (1 if rgt != 0 else 0)
        e = 2 if (mxl > 100 or mnl <= -99) else 1
        d = mxns - 1
        w = neg + (1 if d > 0 else 0) + d + 4 + e
        if wF <= w:  # scipen = 0
            e = 0
            if nsmall > rgt:
                rgt = nsmall
                wF = mxsl + rgt + (1 if rgt != 0 else 0)
            d = rgt
            w = wF
    if naflag and w < 2:
        w = 2
    if nanflag and w < 3:
        w = 3
    if posinf and w < 3:
        w = 3
    if neginf and w < 4:
        w = 4
    return w, d, e


def _encode(v, w, d, e):
    if v is None:
        return 'NA'.rjust(w)
    if math.isnan(v):
        return 'NaN'.rjust(w)
    if math.isinf(v):
        return ('Inf' if v > 0 else '-Inf').rjust(w)
    if v == 0.0:
        v = 0.0  # R prints a signed zero without the sign
    if e:
        s = '%.*e' % (d, v)      # C's %e: 2 exponent digits, 3 when needed; padded to w
    else:
        s = '%.*f' % (d, v)
    return s.rjust(w)


def format_real(x, digits=7, trim=False):
    """R's format(x, digits=digits) for a numeric vector -> list of strings."""
    x = [None if v is None else float(v) for v in x]
    w, d, e = format_real_spec(x, digits)
    out = [_encode(v, w, d, e) for v in x]
    return [s.strip() for s in out] if trim else out


def format_num(v, digits=7):
    """format(v, digits, trim=TRUE) for a single number."""
    return format_real([v], digits, trim=True)[0]


def format_int(x):
    """format() of an integer vector: right-justified to a common width."""
    s = ['NA' if v is None else str(int(v)) for v in x]
    w = max([len(t) for t in s] + [0])
    return [t.rjust(w) for t in s]


def format_table(columns, digits=3):
    """format(data.frame, digits) -> dict of string lists.  `columns` maps a name to a list
    of python values; float columns use format_real, int columns format_int, strings are
    left as they are (R >= 4 does not pad character columns), None/NaN -> 'NA'."""
    out = {}
    for name, vals in columns.items():
        vals = list(vals)
        kinds = {type(v) for v in vals if v is not None}
        if kinds <= {float, np.float64} and len(kinds) > 0 or (len(kinds) == 0 and
                                                               getattr(vals, 'numeric', False)):
            out[name] = format_real(vals, digits)
        elif kinds <= {int, np.int64, np.int32} and len(kinds) > 0:
            out[name] = format_int(vals)
        else:
            out[name] = ['NA' if v is None else str(v) for v in vals]
    return out


def write_table(path, columns, order=None):
    """write.table(df, quote=F, row.names=F, sep='\\t') of already formatted columns."""
    order = order or list(columns)
    n = len(columns[order[0]]) if order else 0
    with open(path, 'w') as f:
        f.write('\t'.join(order) + '\n')
        for i in range(n):
            f.write('\t'.join(columns[c][i] for c in order) + '\n')
