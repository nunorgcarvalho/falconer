"""popstatgensim segment-table adapter: a raw `ibd.segments` export to a `segments` table.

popstatgensim's `ibd.segments` writer (`popstatgensim.export`, `write_segment_table`) writes one
tab-separated table with a header,

    id1 hap1 id2 hap2 chrom start_bp end_bp start_cm end_cm ibd_type p_ibd

whose haplotype columns number the haplotypes 1 and 2 (matching hap-IBD's files; haplotype 1 is
the maternal one in that package's convention), whereas this package's `segments` schema numbers
them 0 and 1 (the hap-IBD adapter shifts by -1 too).  `level="haplotype"` exports have `ibd_type`
and `NA`; `level="state"` exports have `NA` haplotypes and `ibd_type` 1 or 2.  `read_segments`
reads either, shifts the haplotypes (NA becomes -1: unphased) and validates the result against
the schema, so a raw psgs export loads correctly; popstatgensim itself is unchanged.

The haplotype index of an exact simulated segment is the true parent of origin, which no
statistical phaser knows: use `segments.randomize_phase` on the table to make it look like
phased calls before testing phase-based evidence.
"""
import numpy as np

from .. import schema as S

__all__ = ['read_segments', 'shift_haplotypes']

_NA = ('NA', 'NaN', 'nan', '')


def shift_haplotypes(table):
    """A copy of a `segments` table whose `hap1` and `hap2` are shifted from the 1/2 numbering to
    the 0/1 one (-1 stays -1, an unphased row).  Raises `SchemaError` when a value is not in
    {-1, 1, 2}, in particular when the table is already 0/1."""
    out = dict(table)
    for c in ('hap1', 'hap2'):
        if c not in out:
            continue
        h = np.asarray(out[c], np.int64)
        if not np.isin(h, (-1, 1, 2)).all():
            raise S.SchemaError('psgs segments: %s must be 1 or 2 (NA for an unphased row); '
                                'found values outside that' % c)
        out[c] = np.where(h < 0, -1, h - 1).astype(np.int64)
    return out


def read_segments(path, *, validate=True):
    """Read a popstatgensim `ibd.segments` file (module notes) as a `segments` table (dict of
    arrays), haplotypes shifted to 0/1."""
    with S._open(path, 'r') as f:
        lines = f.read().split('\n')
    if lines and lines[-1] == '':
        lines.pop()
    if not lines:
        raise S.SchemaError('segments: empty file %s' % path)
    head = lines[0].split('\t')
    rows = [ln.split('\t') for ln in lines[1:]]
    for r in rows:
        if len(r) != len(head):
            raise S.SchemaError('segments: a row has %d fields, the header %d'
                                % (len(r), len(head)))
    spec = S._spec('segments')
    t = {}
    for j, h in enumerate(head):
        vals = [r[j] for r in rows]
        t[h] = S._parse(spec.column(h), vals, 'segments') if h in spec.names \
            else np.array(vals, dtype=str)
    t = shift_haplotypes(t)
    return S.validate_table('segments', t) if validate else t
