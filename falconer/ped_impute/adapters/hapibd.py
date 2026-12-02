"""hap-IBD adapter: hap-IBD 1.0 output files to a validated `PedInput` (design section 6.2).

`read(ibd, fam=..., map=..., min_cm=..., hbd=...)` reads hap-IBD's `.ibd.gz` (one file per
chromosome, or all in one) and optionally the `.hbd.gz`.

Format pinned from real hap-IBD output on a simulated phased fileset (tests/api/data/hapibd):
gzipped, tab separated, **no header**, eight fields per segment

    sample1  hap1  sample2  hap2  chrom  start_bp  end_bp  cM

with `hap` 1 or 2 (the haplotype of that sample in the VCF's phased GT) and the length in cM
(hap-IBD prints it with 3 decimals).  `.hbd.gz` has the same fields, with both sample names the
same person.

Tables.
 - `segments`: one row per haplotype segment, `hap1`/`hap2` 0 or 1 (the file's index minus 1),
   canonical pair order (`id1 < id2`, haplotype columns move with the ids), `p_ibd` 1.
   `ibd_type` is 1: a haplotype segment is one shared haplotype pair, so by itself it is IBD1;
   two haplotype segments of one pair that overlap on both of the pair's haplotypes are IBD2,
   which the likelihood layer finds from the haplotype columns (it is not decided here).
   hap-IBD gives the length in cM but no endpoints in cM, so `start_cm` and `end_cm` are
   filled only when `map` is given; `length_cm` (the file's cM) is always kept as an extra
   column.
 - pair_summary: none.  Statistics are derived from the segments downstream, as for any
   segment source.
 - Profile 'hapibd_segments': tool 'hap-ibd', mode 'segments', `min_cm` the `min_cm` argument
   (hap-IBD's `min-output`, default 2).  hap-IBD segments are phased, so the evidence is
   haplotype level.
 - `hbd`: homozygosity-by-descent segments within a person.  They go to the `F_hbd` column of
   `individuals` (total HBD cM over `genome_cm`, which must then be given), not to `segments`.
 - Ids are the VCF sample names.  With h2est's FID_IID naming pass `fid_sep='_'` to keep the
   IID.  `fam` gives sex, the universe and documented parents as in the KING adapter.
"""
import glob as _glob
import gzip
import os

import numpy as np
import pandas as pd

from .. import schema as S
from . import _common as C

__all__ = ['read', 'read_ibd', 'read_hbd', 'IBD_COLUMNS', 'PROFILE_SEGMENTS']

IBD_COLUMNS = ('sample1', 'hap1', 'sample2', 'hap2', 'chrom', 'start_bp', 'end_bp', 'cM')
PROFILE_SEGMENTS = 'hapibd_segments'


def _paths(spec):
    if isinstance(spec, (list, tuple)):
        out = []
        for s in spec:
            out += _paths(s)
        return out
    spec = str(spec)
    hit = sorted(_glob.glob(spec)) if any(c in spec for c in '*?[') else [spec]
    if not hit or not all(os.path.exists(p) for p in hit):
        raise FileNotFoundError('no hap-IBD file matches %r' % spec)
    return hit


def _read_one(path):
    df = pd.read_csv(path, sep=r'\s+', header=None, dtype=str, keep_default_na=False,
                     compression='gzip' if str(path).endswith('.gz') else None)
    if df.shape[1] != len(IBD_COLUMNS):
        raise S.SchemaError('%s: a hap-IBD file has %d fields per row, found %d'
                            % (path, len(IBD_COLUMNS), df.shape[1]))
    df.columns = IBD_COLUMNS
    if len(df) and df['sample1'].iloc[0] == 'sample1':
        raise S.SchemaError('%s: hap-IBD files have no header line' % path)
    return df


def _frame(ibd):
    frames = [_read_one(p) for p in _paths(ibd)]
    df = pd.concat(frames, ignore_index=True)
    h = pd.to_numeric(df['hap1'], errors='coerce'), pd.to_numeric(df['hap2'], errors='coerce')
    for x in h:
        if x.isna().any() or not x.isin((1, 2)).all():
            raise S.SchemaError('hap-IBD haplotype index must be 1 or 2')
    return df


def read_ibd(ibd, *, map=None, fid_sep=None):
    """hap-IBD `.ibd(.gz)` file(s) as a `segments` table (dict of arrays).  `ibd` is a path, a
    glob, or a list of them."""
    df = _frame(ibd)
    id1 = C.strip_fid(df['sample1'], fid_sep)
    id2 = C.strip_fid(df['sample2'], fid_sep)
    n = len(df)
    start = pd.to_numeric(df['start_bp']).to_numpy(np.int64)
    end = pd.to_numeric(df['end_bp']).to_numpy(np.int64)
    cm = pd.to_numeric(df['cM']).to_numpy(np.float64)
    chrom = df['chrom'].to_numpy(str)
    sc = ec = None
    if map is not None:
        f = C.map_function(map)
        sc, ec = np.full(n, np.nan), np.full(n, np.nan)
        for ch in np.unique(chrom):
            k = chrom == ch
            sc[k], ec[k] = f(ch, start[k]), f(ch, end[k])
    return C.segment_table(
        id1, pd.to_numeric(df['hap1']).to_numpy() - 1, id2, pd.to_numeric(df['hap2']).to_numpy() - 1,
        chrom, start, end, np.ones(n, dtype=np.int64), sc, ec, length_cm=cm)


def read_hbd(hbd, *, fid_sep=None):
    """hap-IBD `.hbd(.gz)` file(s) as (iid array, total HBD cM per iid)."""
    df = _frame(hbd)
    a = C.strip_fid(df['sample1'], fid_sep)
    b = C.strip_fid(df['sample2'], fid_sep)
    if (a != b).any():
        raise S.SchemaError('an HBD file pairs each sample with itself')
    tot = pd.Series(pd.to_numeric(df['cM']).to_numpy()).groupby(a).sum()
    return tot.index.to_numpy(str), tot.to_numpy(np.float64)


def read(ibd, *, fam=None, map=None, min_cm=2.0, hbd=None, genome_cm=None, fid_sep=None):
    """Read hap-IBD output into a validated `PedInput`.

    ibd        `.ibd.gz` path, glob (one file per chromosome) or list of paths
    fam        PLINK .fam/.psam of the samples hap-IBD was run on (individuals, sex, universe,
               documented parents)
    map        genetic map for `start_cm`/`end_cm`: callable f(chrom, bp) -> cM or a PLINK
               .map/.bim path
    min_cm     hap-IBD's `min-output` (the profile threshold); default 2
    hbd, genome_cm   `.hbd.gz` path(s) and the total map length in cM, for `F_hbd`
    fid_sep    split ids FID<sep>IID and keep the IID (h2est names: '_')
    """
    seg = read_ibd(ibd, map=map, fid_sep=fid_sep)
    ids = set(seg['id1'].tolist()) | set(seg['id2'].tolist())
    f_iid = f_val = None
    if hbd is not None:
        if not genome_cm:
            raise ValueError('genome_cm (the total map length in cM) is needed with hbd')
        f_iid, tot = read_hbd(hbd, fid_sep=fid_sep)
        f_val = tot / float(genome_cm)
        ids |= set(f_iid.tolist())
    individuals, universe, links = C.individuals_from(fam, ids)
    if f_iid is not None:
        F = pd.Series(f_val, index=f_iid)
        individuals['F_hbd'] = np.array([F.get(i, 0.0) for i in individuals['iid'].tolist()])
    prof = S.EvidenceProfile(tool='hap-ibd', mode='segments', min_cm=float(min_cm),
                             map='' if map is None else (str(map) if not callable(map) else 'callable'),
                             inclusion_rule='haplotype segments of at least %g cM' % min_cm)
    return S.PedInput(individuals=individuals, profiles={PROFILE_SEGMENTS: prof}, universe=universe,
                      segments=seg, known_links=links).validate()
