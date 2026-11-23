"""Comparison of two delimited result tables up to print rounding (after
twas/bench/compare_tables.py): text cells must be equal; numeric cells agree when they
differ by at most `ulp` units of the last printed digit (of the coarser of the two), or by
a relative difference of at most `rtol`.  Comma-joined numbers compare element-wise."""
import re

NUM = re.compile(r'^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$')


def unit(s):
    m = re.match(r'^[-+]?(\d*)\.?(\d*)(?:[eE]([-+]?\d+))?$', s)
    dec = len(m.group(2)) if m and m.group(2) else 0
    ex = int(m.group(3)) if m and m.group(3) else 0
    return 10.0 ** (ex - dec)


def read(path):
    rows = [[c.strip() for c in ln.rstrip('\n').split('\t')] for ln in open(path) if ln.strip()]
    return rows[0], rows[1:]


def compare(ref, sub, key=None, ignore=(), ulp=1.0, rtol=0.0, ties=None):
    # ties: {id column: value column} - a different id is accepted when the value printed next to it
    # is the same on both sides (the id names an arg-max, and two candidates are exactly tied)
    try:
        h1, r1 = read(ref)
        h2, r2 = read(sub)
    except OSError as e:
        return {'pass': False, 'error': 'missing ' + str(e.filename)}
    out = dict(rows_reference=len(r1), rows_submission=len(r2))
    out['columns_missing'] = [c for c in h1 if c not in h2 and c not in ignore]
    cols = [c for c in h1 if c in h2 and c not in ignore]
    if key:
        keys = [key] if isinstance(key, str) else list(key)
        if any(k not in h2 for k in keys):
            out.update(columns_missing=keys, **{'pass': False})
            return out
        k1 = {tuple(r[h1.index(k)] for k in keys): r for r in r1}
        k2 = {tuple(r[h2.index(k)] for k in keys): r for r in r2}
        out['rows_missing'], out['rows_extra'] = len(set(k1) - set(k2)), len(set(k2) - set(k1))
        pairs = [(k1[k], k2[k]) for k in k1 if k in k2]
    else:
        out['rows_missing'], out['rows_extra'] = max(len(r1) - len(r2), 0), max(len(r2) - len(r1), 0)
        pairs = list(zip(r1, r2))
    ncell = nbad = ntie = nidtie = 0
    maxrel, examples = 0.0, []
    i1, i2 = {c: h1.index(c) for c in cols}, {c: h2.index(c) for c in cols}
    for x, y in pairs:
        for c in cols:
            u, v = x[i1[c]], y[i2[c]]
            ncell += 1
            if u == v:
                continue
            if ties and c in ties and x[h1.index(ties[c])] == y[h2.index(ties[c])]:
                nidtie += 1
                continue
            us, vs = u.split(','), v.split(',')
            ok = len(us) == len(vs)
            if ok:
                for p_, q_ in zip(us, vs):
                    if p_ == q_:
                        continue
                    if NUM.match(p_) and NUM.match(q_):
                        fa, fb = float(p_), float(q_)
                        d = abs(fa - fb)
                        rel = d / max(abs(fa), abs(fb), 1e-300)
                        if d <= ulp * max(unit(p_), unit(q_)) * 1.0000001 or rel <= rtol:
                            maxrel = max(maxrel, rel)
                        else:
                            ok = False
                    else:
                        ok = False
            if ok:
                ntie += 1
            else:
                nbad += 1
                if len(examples) < 3:
                    examples.append('%s: ref=%s sub=%s (row %s)' % (c, u, v, x[i1[cols[0]]]))
    out.update(cells=ncell, cells_identical=ncell - ntie - nbad - nidtie, id_ties=nidtie, cells_within_tolerance=ntie, cells_outside_tolerance=nbad,
               max_rel_diff_within_tolerance=maxrel, examples=examples, ulp=ulp, rtol=rtol)
    out['pass'] = bool(nbad == 0 and not out['columns_missing'] and out['rows_missing'] == 0 and out['rows_extra'] == 0)
    return out
