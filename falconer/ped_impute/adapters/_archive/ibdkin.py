"""IBDkin adapter: IBDkin 2.x `.kinship.gz` to a validated `PedInput` (design section 6.2).

`read(kinship, fam=..., cutcm=...)` reads one IBDkin kinship file.

Format pinned from real IBDkin output on hap-IBD segments of a simulated fileset
(tests/api/data/ibdkin): gzipped, tab separated, with a header line

    ID1  ID2  segnum  ibd0  ibd1  ibd2  kinship  degree

`segnum` is the number of IBD segments used, after IBDkin merges IBD1 gaps under 5 cM and IBD2
gaps under 20 cM (`--merge`); `ibd0`, `ibd1`, `ibd2` are proportions of the genome; `kinship`
is $\\phi = \\mathrm{ibd1}/4 + \\mathrm{ibd2}/2$ (checked in the tests); `degree` is one of
`0 1 2 3 >3` (the smallest $d$ with $\\phi \\ge 2^{-(d+1.5)}$, 0 = MZ).  Only pairs with at
least one long segment are listed (`--cutcm`).

Pair table, profile 'ibdkin' (tool 'ibdkin', mode 'ibd-fractions'): `ibd0`, `ibd1`, `ibd2`,
`kinship`, `n_seg_merged` (= `segnum`) and `degree_call` (IBDkin's `degree` as printed, for
comparison only).  `min_cm` of the profile is `cutcm`, the shortest IBD1 segment IBDkin used
(None if not given).  IBDkin's inputs are phased IBD segments, so a pair's `ibd2` is as good as
the caller's IBD2 detection.  Pairs are canonical (`id1 < id2`).  With `fid_sep` the ids
`FID<sep>IID` are reduced to the IID (h2est names its samples FID_IID).
"""
import gzip

import numpy as np
import pandas as pd

from ... import schema as S
from .. import _common as C

__all__ = ['read', 'read_kinship', 'KINSHIP_COLUMNS', 'PROFILE']

KINSHIP_COLUMNS = ('ID1', 'ID2', 'segnum', 'ibd0', 'ibd1', 'ibd2', 'kinship', 'degree')
PROFILE = 'ibdkin'


def read_kinship(path, *, fid_sep=None):
    """An IBDkin `.kinship(.gz)` file as a canonical pair frame (pandas DataFrame)."""
    df = pd.read_csv(path, sep=r'\s+', dtype=str, keep_default_na=False)
    if tuple(df.columns) != KINSHIP_COLUMNS:
        raise S.SchemaError('%s: not an IBDkin kinship file (header %s)' % (path, list(df.columns)))
    a, b, _ = C.canon_ids(C.strip_fid(df['ID1'], fid_sep), C.strip_fid(df['ID2'], fid_sep))
    num = lambda c: pd.to_numeric(df[c]).to_numpy(np.float64)  # noqa: E731
    return pd.DataFrame({
        'id1': a, 'id2': b, 'kinship': num('kinship'), 'ibd0': num('ibd0'), 'ibd1': num('ibd1'),
        'ibd2': num('ibd2'), 'n_seg_merged': num('segnum').astype(np.int64),
        'degree_call': df['degree'].to_numpy(str)})


def read(kinship, *, fam=None, cutcm=None, fid_sep=None):
    """Read an IBDkin kinship file into a validated `PedInput`.

    kinship   path of `<prefix>.kinship.gz`
    fam       PLINK .fam/.psam of the samples (individuals, sex, universe, documented parents)
    cutcm     the shortest IBD1 segment (cM) IBDkin used (`--cutcm`), the profile's `min_cm`
    fid_sep   split ids FID<sep>IID and keep the IID
    """
    df = read_kinship(kinship, fid_sep=fid_sep)
    ps = {c: df[c].to_numpy() for c in df.columns}
    ps['profile'] = np.full(len(df), PROFILE)
    individuals, universe, links = C.individuals_from(
        fam, set(df['id1'].tolist()) | set(df['id2'].tolist()))
    prof = S.EvidenceProfile(tool='ibdkin', mode='ibd-fractions',
                             min_cm=None if cutcm is None else float(cutcm),
                             inclusion_rule='pairs with at least one IBD segment')
    return S.PedInput(individuals=individuals, pair_summary=ps, profiles={PROFILE: prof},
                      universe=universe, known_links=links).validate()
