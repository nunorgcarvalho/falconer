"""Pieces shared by the segment-tool adapters (hap-IBD, IBDkin, IBIS): id handling, the
individuals and universe tables from a PLINK fam, and canonical pair order."""
import numpy as np
import pandas as pd

from .. import schema as S
from .king import read_fam

__all__ = ['strip_fid', 'canon_ids', 'individuals_from', 'segment_table', 'map_function']


def strip_fid(ids, sep):
    """Drop a family id from ids joined as FID<sep>IID (hap-IBD with h2est's FID_IID names,
    IBDkin, IBIS's FID:IID).  The split is at the first `sep`; ids without it are unchanged.
    `sep=None` returns the ids as they are."""
    ids = np.asarray(ids, dtype=str)
    if sep is None:
        return ids
    return np.array([x.split(sep, 1)[1] if sep in x else x for x in ids.tolist()], dtype=str)


def canon_ids(id1, id2):
    """(id1, id2, swapped) with id1 <= id2 as strings; `swapped` marks the rows that moved."""
    id1, id2 = np.asarray(id1, dtype=str), np.asarray(id2, dtype=str)
    sw = id1 > id2
    return np.where(sw, id2, id1).astype(str), np.where(sw, id1, id2).astype(str), sw


def map_function(m):
    """A map given as a callable f(chrom, bp) -> cM, or a PLINK .map/.bim path."""
    from .king import _map_function
    return _map_function(m)


def segment_table(id1, hap1, id2, hap2, chrom, start_bp, end_bp, ibd_type, start_cm=None,
                  end_cm=None, p_ibd=None, **extra):
    """A `segments` table from arrays, with the pair put in canonical order (a segment's
    haplotype columns move with its ids).  `extra` columns are kept."""
    n = len(id1)
    a, b, sw = canon_ids(id1, id2)
    h1 = np.asarray(hap1, dtype=np.int64)
    h2 = np.asarray(hap2, dtype=np.int64)
    t = {'id1': a, 'hap1': np.where(sw, h2, h1), 'id2': b, 'hap2': np.where(sw, h1, h2),
         'chrom': np.asarray(chrom, dtype=str), 'start_bp': np.asarray(start_bp, dtype=np.int64),
         'end_bp': np.asarray(end_bp, dtype=np.int64),
         'ibd_type': np.asarray(ibd_type, dtype=np.int64),
         'p_ibd': np.ones(n) if p_ibd is None else np.asarray(p_ibd, dtype=np.float64)}
    if start_cm is not None:
        t['start_cm'] = np.asarray(start_cm, dtype=np.float64)
        t['end_cm'] = np.asarray(end_cm, dtype=np.float64)
    t.update(extra)
    return t


def individuals_from(fam, ids):
    """(individuals, universe, known_links) from a PLINK .fam/.psam (as `king.read` does), or
    individuals from `ids` alone (sex unknown, universe None, no links) when `fam` is None.
    `ids` are the ids found in the evidence files; any not in the fam is a SchemaError."""
    ids = set(ids)
    if fam is None:
        order = np.array(sorted(ids), dtype=str)
        return {'iid': order, 'sex': np.full(len(order), 'unknown')}, None, None
    iid, sex, fa, mo = read_fam(fam)
    if len(set(iid.tolist())) != len(iid):
        raise S.SchemaError('%s: IIDs are not unique' % fam)
    missing = ids - set(iid.tolist())
    if missing:
        raise S.SchemaError('evidence files name %d ids that are not in %s' % (len(missing), fam))
    known = set(iid.tolist())
    extra_ids, extra_sex, child, parent, role = [], [], [], [], []
    for i, f, m in zip(iid.tolist(), fa.tolist(), mo.tolist()):
        for p, r, sx in ((f, 'father', S.SEX_MALE), (m, 'mother', S.SEX_FEMALE)):
            if p:
                child.append(i), parent.append(p), role.append(r)
                if p not in known:
                    known.add(p)
                    extra_ids.append(p), extra_sex.append(sx)
    genotyped = np.r_[np.ones(len(iid), bool), np.zeros(len(extra_ids), bool)]
    individuals = {'iid': np.r_[iid, np.array(extra_ids, dtype=str)],
                   'sex': S.sex_int8_to_names(np.r_[sex, np.array(extra_sex, dtype=np.int8)]),
                   'genotyped': genotyped}
    links = None
    if child:
        links = {'child': np.array(child, dtype=str), 'parent': np.array(parent, dtype=str),
                 'role': np.array(role, dtype=str)}
    return individuals, {'iid': iid}, links
