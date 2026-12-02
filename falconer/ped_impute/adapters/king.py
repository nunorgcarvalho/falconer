"""KING adapter: KING 2.3 output files to a validated `PedInput` (design section 6.2).

`read(prefix, fam=..., map=..., degree=..., log=...)` reads whichever of these exist next to
`prefix` (KING's `--prefix`, default 'king'):

    <prefix>.kin0       between-family pairs   `--kinship`, `--related`
    <prefix>.kin        within-family pairs    `--kinship`, `--related`
    <prefix>.seg        pair summaries         `--ibdseg`
    <prefix>.segments.gz  segments             `--ibdseg`

and, from the PLINK `fam` (.fam or .psam), the individuals, their sex and the documented parents.
The headers below were read from KING 2.3.2 output on a simulated fileset (tests/api/data/king);
a file whose header lacks a required column is a SchemaError rather than a guess.

Profiles (see `EvidenceProfile`).  A pair table row belongs to exactly one profile:
    'king_kin'   kinship, ibs0, hethet, n_snp                (kin/kin0 without IBD segment columns)
    'king_seg'   ibd1, ibd2, ibd0 (+ the above when the kin/kin0 comes from `--related`)
The `.seg` rows and the `--related` kin/kin0 rows of one pair are merged into one 'king_seg' row.
A pair may therefore have a 'king_kin' and a 'king_seg' row.  Segments (`.segments.gz`) go to
`PedInput.segments`, profile key 'king_segments' (listed in `profiles`, used by no pair row).

Conventions.
 - Ids are KING's IID columns; they must be unique across FIDs (the same demand KING's
   `--related` makes of `--ibdseg` outputs when families are used).  FIDs are dropped.
 - Pairs are canonical (`id1 < id2` as strings); KING's statistics are symmetric.
 - `PropIBD` is not stored: it is ibd1 / 2 + ibd2.  `ibd0` = 1 - ibd1 - ibd2.
 - `type_call` is KING's `InfType` as printed ('Dup/MZ', 'PO', 'FS', '2nd', '3rd', '4th', 'UN');
   `degree_call` is its degree as a digit string ('0' for Dup/MZ, '1' for PO and FS, ..., ''
   for UN).  When a file has no InfType (`--kinship`), `type_call` is '' and `degree_call` is
   the degree whose KING kinship range contains `kinship` (>0.3536 0, >0.1768 1, >0.0884 2,
   >0.0442 3, else ''), as KING's manual defines it.  Both are for comparison only, never evidence.
 - Segments: KING gives megabases on SNP positions; `start_bp = round(StartMB * 1e6)`.  With
   `map` (a callable `f(chrom, bp) -> cM`, or a PLINK .map/.bim path whose cM column is the
   map) `start_cm`/`end_cm` are filled.  Segments are unphased (`hap1 = hap2 = -1`), `p_ibd` 1.
 - Inclusion rule: KING lists only pairs above a kinship threshold (`--degree`, default 4 for
   `--ibdseg`/`--related`: kinship >= 0.0442 for degree 3, and so on).  The rule is read from
   `log` (the text KING printed) when given, else from `degree`, else left empty.  `--ibdseg`
   also drops pairs without a segment of 10 Mb or more; `min_mb` of the profile is the shortest
   segment KING reports (3 Mb).
 - No fam: individuals are the ids seen in the files (sex unknown) and `universe` is None, so
   an absent pair cannot be told from an untested one; pass `fam` whenever you have it.
 - Not read: chrX files (`<prefix>X.seg`), `--duplicate` output, `kingupdateparents.txt`.
"""
import gzip
import os
import re

import numpy as np
import pandas as pd

from .. import schema as S

__all__ = ['read', 'read_kin', 'read_seg', 'read_segments', 'read_fam', 'KIN0_COLUMNS',
           'KIN_COLUMNS', 'RELATED_KIN0_COLUMNS', 'RELATED_KIN_COLUMNS', 'SEG_COLUMNS',
           'SEGMENTS_COLUMNS', 'PROFILE_KIN', 'PROFILE_SEG', 'PROFILE_SEGMENTS',
           'degree_from_kinship', 'degree_from_inftype']

# Headers of KING 2.3.2 output as printed (tests/api/data/king pins them).
KIN0_COLUMNS = ('FID1', 'ID1', 'FID2', 'ID2', 'N_SNP', 'HetHet', 'IBS0', 'Kinship')
KIN_COLUMNS = ('FID', 'ID1', 'ID2', 'N_SNP', 'Z0', 'Phi', 'HetHet', 'IBS0', 'Kinship', 'Error')
RELATED_KIN0_COLUMNS = ('FID1', 'ID1', 'FID2', 'ID2', 'N_SNP', 'HetHet', 'IBS0', 'HetConc',
                        'HomIBS0', 'Kinship', 'IBD1Seg', 'IBD2Seg', 'PropIBD', 'InfType')
RELATED_KIN_COLUMNS = ('FID', 'ID1', 'ID2', 'N_SNP', 'Z0', 'Phi', 'HetHet', 'IBS0', 'HetConc',
                       'HomIBS0', 'Kinship', 'IBD1Seg', 'IBD2Seg', 'PropIBD', 'InfType', 'Error')
SEG_COLUMNS = ('FID1', 'ID1', 'FID2', 'ID2', 'IBD1Seg', 'IBD2Seg', 'PropIBD', 'InfType')
# The header has an empty field between StopSNP and N_SNP that the rows lack.
SEGMENTS_COLUMNS = ('FID1', 'ID1', 'FID2', 'ID2', 'IBDType', 'Chr', 'StartMB', 'StopMB',
                    'StartSNP', 'StopSNP', '', 'N_SNP', 'Length')

PROFILE_KIN, PROFILE_SEG, PROFILE_SEGMENTS = 'king_kin', 'king_seg', 'king_segments'

_DEGREE_OF_INFTYPE = {'Dup/MZ': '0', 'PO': '1', 'FS': '1', '2nd': '2', '3rd': '3', '4th': '4',
                      'UN': ''}
_KIN_EDGES = ((0.35355339, '0'), (0.17677670, '1'), (0.08838835, '2'), (0.04419417, '3'))
_MIN_MB = 3.0           # KING reports no IBD segment shorter than this


def degree_from_inftype(inftype):
    """Degree digit string for an `InfType` value ('' for UN or anything unknown)."""
    return _DEGREE_OF_INFTYPE.get(str(inftype), '')


def degree_from_kinship(kinship):
    """KING's manual degree for a kinship coefficient, as a digit string ('' below 4th)."""
    k = float(kinship)
    for edge, d in _KIN_EDGES:
        if k > edge:
            return d
    return ''


def _open(path):
    return gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path, 'rt')


def _header(path):
    with _open(path) as f:
        line = f.readline()
    return tuple(line.rstrip('\r\n').split())


def _read_frame(path, required, kind):
    """A KING table as strings; the header must contain `required` (extra columns are kept)."""
    head = _header(path)
    missing = [c for c in required if c not in head]
    if missing:
        raise S.SchemaError('%s: not a KING %s file (header %s lacks %s)'
                            % (path, kind, list(head), missing))
    df = pd.read_csv(path, sep=r'\s+', dtype=str, keep_default_na=False)
    return df


def _num(s):
    return pd.to_numeric(s, errors='coerce').to_numpy(dtype=np.float64)


def _canon(df, a='id1', b='id2'):
    """Swap rows so that df[a] < df[b] as strings (in place on a copy)."""
    df = df.copy()
    sw = (df[a] > df[b]).to_numpy()
    if sw.any():
        x = df.loc[sw, a].copy()
        df.loc[sw, a] = df.loc[sw, b]
        df.loc[sw, b] = x
    return df


def _with_calls(out, inftype, kinship):
    if inftype is not None:
        out['type_call'] = inftype
        out['degree_call'] = np.array([degree_from_inftype(t) for t in inftype], dtype=object)
    else:
        out['type_call'] = np.full(len(kinship), '', dtype=object)
        out['degree_call'] = np.array(
            [degree_from_kinship(k) if k == k else '' for k in kinship], dtype=object)
    return out


def _pair_frame(df):
    """Columns of one kin/kin0 file as a canonical pair_summary-style frame, and its profile."""
    id1, id2 = df['ID1'], df['ID2']      # IIDs; the FIDs are dropped
    seg = 'IBD1Seg' in df.columns
    out = pd.DataFrame({'id1': id1.to_numpy(), 'id2': id2.to_numpy(),
                        'kinship': _num(df['Kinship']),
                        'ibs0': _num(df['IBS0']), 'hethet': _num(df['HetHet']),
                        'n_snp': _num(df['N_SNP'])})
    inft = df['InfType'].to_numpy(dtype=object) if 'InfType' in df.columns else None
    if seg:
        out['ibd1'] = _num(df['IBD1Seg'])
        out['ibd2'] = _num(df['IBD2Seg'])
    _with_calls(out, inft, out['kinship'].to_numpy())
    return _canon(out), (PROFILE_SEG if seg else PROFILE_KIN)


def read_kin(path):
    """A KING .kin0 (between-family) or .kin (within-family) file (`--kinship` or `--related`)
    as (frame, profile key).  The frame has id1 < id2 and pair_summary column names."""
    head = _header(path)
    within = 'FID' in head and 'FID1' not in head
    req = ('ID1', 'ID2', 'N_SNP', 'HetHet', 'IBS0', 'Kinship') + (() if within else ('FID1', 'FID2'))
    df = _read_frame(path, req, 'kin' if within else 'kin0')
    return _pair_frame(df)


def read_seg(path):
    """A KING .seg file (`--ibdseg`) as a canonical frame (ibd1, ibd2, type_call, degree_call)."""
    df = _read_frame(path, SEG_COLUMNS, 'seg')
    out = pd.DataFrame({'id1': df['ID1'].to_numpy(), 'id2': df['ID2'].to_numpy(),
                        'ibd1': _num(df['IBD1Seg']), 'ibd2': _num(df['IBD2Seg'])})
    inft = df['InfType'].to_numpy(dtype=object)
    out['type_call'] = inft
    out['degree_call'] = np.array([degree_from_inftype(t) for t in inft], dtype=object)
    return _canon(out)


def _plink_map(path):
    """{chrom: (bp, cM)} from a PLINK .map/.bim (chrom, id, cM, bp, ...)."""
    df = pd.read_csv(path, sep=r'\s+', header=None, dtype=str, usecols=[0, 2, 3])
    df.columns = ['chrom', 'cm', 'bp']
    df['cm'] = pd.to_numeric(df['cm'])
    df['bp'] = pd.to_numeric(df['bp'])
    out = {}
    for ch, g in df.groupby('chrom'):
        g = g.sort_values('bp')
        out[str(ch)] = (g['bp'].to_numpy(float), g['cm'].to_numpy(float))
    return out


def _map_function(m):
    if callable(m):
        return m
    tab = _plink_map(m)

    def f(chrom, bp):
        if str(chrom) not in tab:
            raise S.SchemaError('map has no chromosome %r' % chrom)
        x, y = tab[str(chrom)]
        return np.interp(bp, x, y)
    return f


def read_segments(path, map=None):
    """A KING .segments.gz file as a `segments` table (dict of arrays; ids canonical)."""
    head = _header(path)
    # the header has an empty field between StopSNP and N_SNP that the rows lack, so the
    # whitespace split drops it: 12 names for 12-field rows
    need = [c for c in SEGMENTS_COLUMNS if c]
    missing = [c for c in need if c not in head]
    if missing:
        raise S.SchemaError('%s: not a KING segments file (header lacks %s)' % (path, missing))
    df = pd.read_csv(path, sep=r'\s+', dtype=str, keep_default_na=False)
    if len(df) and df.shape[1] != len(need):
        raise S.SchemaError('%s: unexpected number of columns' % path)
    df = df.rename(columns={'ID1': 'id1', 'ID2': 'id2'})
    sw = (df['id1'] > df['id2']).to_numpy()
    id1 = np.where(sw, df['id2'], df['id1']).astype(str)
    id2 = np.where(sw, df['id1'], df['id2']).astype(str)
    ty = df['IBDType'].map({'IBD1': 1, 'IBD2': 2})
    if ty.isna().any():
        raise S.SchemaError('%s: IBDType must be IBD1 or IBD2' % path)
    n = len(df)
    chrom = df['Chr'].to_numpy().astype(str)
    start = np.rint(_num(df['StartMB']) * 1e6).astype(np.int64)
    stop = np.rint(_num(df['StopMB']) * 1e6).astype(np.int64)
    t = {'id1': id1, 'hap1': np.full(n, -1, dtype=np.int64),
         'id2': id2, 'hap2': np.full(n, -1, dtype=np.int64),
         'chrom': chrom, 'start_bp': start, 'end_bp': stop,
         'ibd_type': ty.to_numpy(dtype=np.int64), 'p_ibd': np.ones(n)}
    if map is not None:
        f = _map_function(map)
        sc, ec = np.full(n, np.nan), np.full(n, np.nan)
        for ch in np.unique(chrom):
            k = chrom == ch
            sc[k] = f(ch, start[k])
            ec[k] = f(ch, stop[k])
        t['start_cm'], t['end_cm'] = sc, ec
    return t


def read_fam(path):
    """A PLINK .fam or .psam as (iid, sex int8, father, mother); parents '' when absent.

    .psam has a header line starting '#' (or 'IID' ...) naming IID and optionally SEX, PAT, MAT;
    columns not named are absent."""
    if str(path).endswith('.psam'):
        df = pd.read_csv(path, sep=r'\s+', dtype=str, keep_default_na=False)
        df.columns = [c.lstrip('#') for c in df.columns]
        if 'IID' not in df.columns:
            raise S.SchemaError('%s: no IID column' % path)
        iid = df['IID'].to_numpy().astype(str)
        sex = pd.to_numeric(df['SEX'], errors='coerce').to_numpy() if 'SEX' in df.columns \
            else np.zeros(len(df))
        fa = df['PAT'].to_numpy().astype(str) if 'PAT' in df.columns else np.full(len(df), '0')
        mo = df['MAT'].to_numpy().astype(str) if 'MAT' in df.columns else np.full(len(df), '0')
    else:
        df = pd.read_csv(path, sep=r'\s+', header=None, dtype=str, keep_default_na=False)
        if df.shape[1] < 5:
            raise S.SchemaError('%s: a .fam has six columns' % path)
        iid = df[1].to_numpy().astype(str)
        sex = pd.to_numeric(df[4], errors='coerce').to_numpy()
        fa, mo = df[2].to_numpy().astype(str), df[3].to_numpy().astype(str)
    sex = np.nan_to_num(np.asarray(sex, dtype=np.float64), nan=0.0)
    fa = np.where(np.isin(fa, ('0', 'NA', '.')), '', fa)
    mo = np.where(np.isin(mo, ('0', 'NA', '.')), '', mo)
    return iid, S.sex_from_plink(sex), fa, mo


def _inclusion_rule(degree, log):
    """'degree<=d' or 'kinship>=x' from KING's printed text, else from `degree`, else ''."""
    if log is not None:
        with open(log) as f:
            text = f.read()
        m = re.search(r'up to degree (\d)', text)
        if m:
            return 'degree<=%s' % m.group(1)
        m = re.search(r'kinship >= ([0-9.]+)', text)
        if m:
            return 'kinship>=%s' % m.group(1)
    if degree is not None:
        return 'degree<=%d' % int(degree)
    return ''


def _merge(frames):
    """Combine frames of one profile on (id1, id2): earlier frames win for shared columns."""
    out = None
    for fr in frames:
        fr = fr.set_index(['id1', 'id2'])
        if fr.index.duplicated().any():
            raise S.SchemaError('a pair is listed twice in one KING file')
        out = fr if out is None else out.combine_first(fr)
    return out.reset_index()


def read(prefix, *, fam=None, map=None, degree=None, log=None):
    """Read KING's output files next to `prefix` (see the module notes) into a validated
    `PedInput`.

    prefix   KING's `--prefix` (files <prefix>.kin0, .kin, .seg, .segments.gz); at least one
             must exist
    fam      the PLINK .fam or .psam of the genotypes KING was run on, for the individuals,
             sex, the universe and documented parents (known_links)
    map      genetic map for segment centimorgans: callable f(chrom, bp) -> cM, or a PLINK
             .map/.bim path with a cM column
    degree   the `--degree` of the run (inclusion rule 'degree<=d'), if not in `log`
    log      path of the text KING printed, from which the inclusion rule is read
    """
    prefix = str(prefix)
    paths = {k: prefix + ext for k, ext in (('kin0', '.kin0'), ('kin', '.kin'), ('seg', '.seg'),
                                            ('segments', '.segments.gz'))}
    present = {k: p for k, p in paths.items() if os.path.exists(p)}
    if not present:
        raise FileNotFoundError('no KING output files with prefix %r' % prefix)
    rule = _inclusion_rule(degree, log)

    frames = {PROFILE_KIN: [], PROFILE_SEG: []}
    for k in ('kin0', 'kin'):
        if k in present:
            fr, prof = read_kin(present[k])
            frames[prof].append(fr)
    if 'seg' in present:
        frames[PROFILE_SEG].append(read_seg(present['seg']))

    profiles = {}
    parts = []
    for key, mode in ((PROFILE_KIN, 'kinship'), (PROFILE_SEG, 'ibdseg')):
        if frames[key]:
            fr = _merge(frames[key])
            fr['profile'] = key
            parts.append(fr)
            profiles[key] = S.EvidenceProfile(
                tool='king', mode=mode, min_mb=_MIN_MB if mode == 'ibdseg' else None,
                map='', inclusion_rule=rule, library='')
    pair_summary = None
    if parts:
        df = pd.concat(parts, ignore_index=True, sort=False)
        if PROFILE_SEG in df['profile'].values:
            s = df['profile'] == PROFILE_SEG
            df.loc[s, 'ibd0'] = 1.0 - df.loc[s, 'ibd1'] - df.loc[s, 'ibd2']
            df['ibd0'] = df['ibd0'].clip(lower=0.0)
        pair_summary = {}
        for c in df.columns:
            v = df[c].to_numpy()
            pair_summary[c] = v.astype(str) if v.dtype == object else v
        if 'n_snp' in pair_summary:
            pair_summary['n_snp'] = np.nan_to_num(pair_summary['n_snp'], nan=-1).astype(np.int64)

    segments = None
    if 'segments' in present:
        segments = read_segments(present['segments'], map=map)
        profiles[PROFILE_SEGMENTS] = S.EvidenceProfile(
            tool='king', mode='segments', min_mb=_MIN_MB,
            map='' if map is None else (str(map) if not callable(map) else 'callable'),
            inclusion_rule=rule)

    ids = set()
    for t in (pair_summary, segments):
        if t is not None:
            ids |= set(t['id1'].tolist()) | set(t['id2'].tolist())
    universe, links = None, None
    if fam is not None:
        iid, sex, fa, mo = read_fam(fam)
        if len(set(iid.tolist())) != len(iid):
            raise S.SchemaError('%s: IIDs are not unique (KING pairs are keyed by IID)' % fam)
        universe = {'iid': iid}
        known = set(iid.tolist())
        extra_ids, extra_sex = [], []
        child, parent, role = [], [], []
        for i, f, m in zip(iid.tolist(), fa.tolist(), mo.tolist()):
            for p, r, sx in ((f, 'father', S.SEX_MALE), (m, 'mother', S.SEX_FEMALE)):
                if p:
                    child.append(i), parent.append(p), role.append(r)
                    if p not in known:
                        known.add(p)
                        extra_ids.append(p), extra_sex.append(sx)
        missing = ids - set(iid.tolist())
        if missing:
            raise S.SchemaError('KING files name %d ids that are not in %s' % (len(missing), fam))
        genotyped = np.r_[np.ones(len(iid), bool), np.zeros(len(extra_ids), bool)]
        individuals = {'iid': np.r_[iid, np.array(extra_ids, dtype=str)],
                       'sex': S.sex_int8_to_names(
                           np.r_[sex, np.array(extra_sex, dtype=np.int8)]),
                       'genotyped': genotyped}
        if child:
            links = {'child': np.array(child, dtype=str), 'parent': np.array(parent, dtype=str),
                     'role': np.array(role, dtype=str)}
    else:
        order = np.array(sorted(ids), dtype=str)
        individuals = {'iid': order, 'sex': np.full(len(order), 'unknown')}

    return S.PedInput(individuals=individuals, pair_summary=pair_summary, profiles=profiles,
                      universe=universe, segments=segments, known_links=links).validate()
