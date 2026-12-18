"""IBIS adapter: IBIS 1.20 `.seg` and `.coef` files to a validated `PedInput` (design 6.2).

`read(seg=..., coef=..., fam=...)` reads either or both.

**UNVERIFIED against real IBIS output.**  IBIS is not installed here and building it was not
approved, so the formats below come from IBIS's README and its C++ source (IBIS.cc,
seg2coef.cc; github.com/williamslab/ibis), and the tests round-trip a file written in that
documented format, not a file IBIS wrote.  Confirm on a real run before trusting.

Formats.
 - `.seg` (`-gzip`: `.seg.gz`): tab separated, twelve fields, **no header line** in IBIS.cc
   (the README shows one; a header line is accepted and skipped)

       sample1 sample2 chrom phys_start_pos phys_end_pos IBD_type genetic_start_pos
       genetic_end_pos genetic_seg_length marker_count error_count error_density

   `IBD_type` is `IBD1` or `IBD2`.  Segments are unphased (haplotype columns -1).
 - `.coef` (`-printCoef`; header-less from IBIS, with a header
   `Individual1 Individual2 Kinship_Coefficient IBD2_Fraction Segment_Count Degree` from
   `seg2coef`; both accepted): `sample1 sample2 kinship_coefficient IBD2_fraction
   segment_count degree_of_relatedness`; degree -1 is unrelated.  The kinship includes IBIS's
   supplemental factor (`-a`, 0.001380 in `seg2coef`), so it is biased up by that constant;
   `supplement` subtracts it (default 0).
 - Ids print as `FID:IID` unless `-noFamID` was used; `fid_sep=':'` (the default) keeps the
   IID, `fid_sep=None` keeps the ids as printed.

Tables.  `segments` with `start_cm`/`end_cm` from IBIS's genetic columns, `p_ibd` 1,
extra columns `error_count` and `error_density` (negative for IBD1 segments that precede IBD2
segments, per the README, so not evidence).  pair_summary, profile 'ibis_coef': `kinship`,
`ibd2`, `n_seg_merged` (= the segment count) and `degree_call`.  Profiles: 'ibis_segments'
(tool 'ibis', mode 'segments', `min_cm` the `min_cm` argument, IBIS's `-min_l`) and 'ibis_coef' (mode 'coef').
"""
import gzip

import numpy as np
import pandas as pd

from ... import schema as S
from .. import _common as C

__all__ = ['read', 'read_seg', 'read_coef', 'SEG_COLUMNS', 'COEF_COLUMNS', 'PROFILE_SEGMENTS',
           'PROFILE_COEF']

SEG_COLUMNS = ('sample1', 'sample2', 'chrom', 'phys_start_pos', 'phys_end_pos', 'IBD_type',
               'genetic_start_pos', 'genetic_end_pos', 'genetic_seg_length', 'marker_count',
               'error_count', 'error_density')
COEF_COLUMNS = ('sample1', 'sample2', 'kinship_coefficient', 'IBD2_fraction', 'segment_count',
                'degree_of_relatedness')
_SEG2COEF_HEADER = ('Individual1', 'Individual2', 'Kinship_Coefficient', 'IBD2_Fraction',
                    'Segment_Count', 'Degree')
PROFILE_SEGMENTS, PROFILE_COEF = 'ibis_segments', 'ibis_coef'


def _table(path, names, header_first):
    comp = 'gzip' if str(path).endswith('.gz') else None
    df = pd.read_csv(path, sep=r'\s+', header=None, dtype=str, keep_default_na=False,
                     compression=comp)
    if len(df) and tuple(df.iloc[0]) in (names, header_first):
        df = df.iloc[1:]
    if df.shape[1] != len(names):
        raise S.SchemaError('%s: expected %d fields per row, found %d'
                            % (path, len(names), df.shape[1]))
    df.columns = names
    return df.reset_index(drop=True)


def read_seg(path, *, fid_sep=':'):
    """An IBIS `.seg(.gz)` file as a `segments` table (dict of arrays; canonical pairs)."""
    df = _table(path, SEG_COLUMNS, SEG_COLUMNS)
    ty = df['IBD_type'].map({'IBD1': 1, 'IBD2': 2})
    if ty.isna().any():
        raise S.SchemaError('%s: IBD_type must be IBD1 or IBD2' % path)
    n = len(df)
    num = lambda c: pd.to_numeric(df[c]).to_numpy(np.float64)  # noqa: E731
    return C.segment_table(
        C.strip_fid(df['sample1'], fid_sep), np.full(n, -1), C.strip_fid(df['sample2'], fid_sep),
        np.full(n, -1), df['chrom'].to_numpy(str), num('phys_start_pos').astype(np.int64),
        num('phys_end_pos').astype(np.int64), ty.to_numpy(np.int64), num('genetic_start_pos'),
        num('genetic_end_pos'), error_count=num('error_count'), error_density=num('error_density'))


def read_coef(path, *, fid_sep=':', supplement=0.0):
    """An IBIS `.coef(.gz)` file as a canonical pair frame (pandas DataFrame)."""
    df = _table(path, COEF_COLUMNS, _SEG2COEF_HEADER)
    a, b, _ = C.canon_ids(C.strip_fid(df['sample1'], fid_sep), C.strip_fid(df['sample2'], fid_sep))
    num = lambda c: pd.to_numeric(df[c]).to_numpy(np.float64)  # noqa: E731
    deg = num('degree_of_relatedness').astype(np.int64)
    return pd.DataFrame({
        'id1': a, 'id2': b, 'kinship': num('kinship_coefficient') - float(supplement),
        'ibd2': num('IBD2_fraction'), 'n_seg_merged': num('segment_count').astype(np.int64),
        'degree_call': np.where(deg < 0, '', deg.astype(str))})


def read(seg=None, coef=None, *, fam=None, min_cm=7.0, fid_sep=':', supplement=0.0):
    """Read IBIS output into a validated `PedInput` (UNVERIFIED against real IBIS output; see
    the module notes).

    seg, coef   paths of the `.seg(.gz)` and `.coef(.gz)` files (at least one)
    fam         PLINK .fam/.psam of the samples (individuals, sex, universe, parents)
    min_cm      IBIS's minimum IBD1 segment length (`-min_l`), the segments profile's `min_cm`
    fid_sep     ':' strips `FID:` from ids (IBIS default); None keeps them as printed
    supplement  constant to subtract from `.coef` kinships (IBIS's `-a` factor)
    """
    if seg is None and coef is None:
        raise ValueError('give a .seg or a .coef file')
    segments = read_seg(seg, fid_sep=fid_sep) if seg is not None else None
    ps = profiles = None
    profiles = {}
    ids = set()
    if segments is not None:
        ids |= set(segments['id1'].tolist()) | set(segments['id2'].tolist())
        profiles[PROFILE_SEGMENTS] = S.EvidenceProfile(
            tool='ibis', mode='segments', min_cm=float(min_cm), inclusion_rule='')
    if coef is not None:
        df = read_coef(coef, fid_sep=fid_sep, supplement=supplement)
        ps = {c: df[c].to_numpy() for c in df.columns}
        ps['profile'] = np.full(len(df), PROFILE_COEF)
        ids |= set(df['id1'].tolist()) | set(df['id2'].tolist())
        profiles[PROFILE_COEF] = S.EvidenceProfile(tool='ibis', mode='coef', inclusion_rule='')
    individuals, universe, links = C.individuals_from(fam, ids)
    return S.PedInput(individuals=individuals, pair_summary=ps, profiles=profiles,
                      universe=universe, segments=segments, known_links=links).validate()
