"""The fill rule for missing genotype calls, in one place (design section 2).

A missing call is replaced by its expected dosage mu = 2 p, **never p** (S1 check 1; the same
rule as falconer's mean imputation, D-0044).  In centered form (g - mu) that is 0, which is
how the engine decodes: a missing call contributes nothing to W (g - mu), so every linear
method fills missing calls with mu without a special case.

    expected(g, mu)        replace the missing entries (NaN or negative) of dosages g by mu
    decode_luts(src, mu, kind)
                           the per-SNP decoding tables falconer.grm._Geno.decode takes, for
                           kind 'centered' (g - mu, missing -> 0), 'raw' (g, missing -> 0),
                           'missing' (1 where missing, else 0) or 'nan' (g, missing -> NaN)

The tables follow the 2-bit code order of a .bed (00 two copies of A1, 01 missing, 10 one
copy, 11 none) for packed genotypes, and are (centre, scale, value if missing) per SNP for
dense dosages, as falconer.grm.
"""
import numpy as np

__all__ = ['expected', 'is_missing', 'decode_luts', 'KINDS']

KINDS = ('centered', 'raw', 'missing', 'nan')      # 'observed' = 1 - 'missing', in place


def is_missing(g):
    """Boolean mask of the missing calls of a dosage array (NaN or negative; falconer's
    convention for dense input)."""
    g = np.asarray(g)
    return ~(g >= 0)


def expected(g, mu):
    """Dosages g with every missing call replaced by its expected dosage mu (2 p, not p).
    mu broadcasts against g (a scalar, a per-SNP vector along the last axis, or the shape
    of g).  Returns a float64 copy."""
    g = np.array(g, dtype=np.float64)
    miss = is_missing(g)
    return np.where(miss, np.broadcast_to(np.asarray(mu, dtype=np.float64), g.shape), g)


def decode_luts(src, mu, kind='centered'):
    """Decoding tables for `src` (a falconer.grm._Geno) at SNPs with expected dosage mu (p,).

    packed input: (p, 4) float64, one entry per code; dense input: (p, 3) = (centre, scale,
    value for a missing call)."""
    if kind not in KINDS:
        raise ValueError('kind must be one of %s' % (KINDS,))
    mu = np.asarray(mu, dtype=np.float64).reshape(-1)
    p = mu.size
    centre = mu if kind == 'centered' else np.zeros(p)
    if kind == 'missing':
        miss, scale = np.ones(p), np.zeros(p)
    else:
        miss = np.full(p, np.nan) if kind == 'nan' else np.zeros(p)
        scale = np.ones(p)
    if src.packed is not None:
        lut = np.zeros((p, 4))
        if kind == 'missing':
            lut[:, 1] = 1.0
        else:
            for u, x in ((0, 2.0), (2, 1.0), (3, 0.0)):
                lut[:, u] = x - centre
            lut[:, 1] = miss
        return lut
    return np.column_stack([centre, scale, miss])
