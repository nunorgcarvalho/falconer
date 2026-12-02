"""PLINK 2 `.pgen` sink of a `fam_impute.v1` result (design 10.3; needs the optional `pgenlib`).

One sample per proband (rows of `result.individuals`, ascending genotype row), one variant per
SNP of `result.sites`.  A `.pgen` holds dosages of the ALT allele on [0, 2], so what is written
is the imputed MEAN-parent dosage, $\\hat S/2$ (the parental sum $\\hat S\\in[0,4]$ of the v1
files, halved); ALT is the counted allele A1 and REF is A2.  PLINK 2 stores a dosage in units
of 1/16384, so $\\hat S$ read back (times 2) is within $2/32768$ = 6.1e-5 of the v1 value.
Probands whose parents are not imputed at a SNP are missing there.

Files: `prefix.pgen`, `prefix.pvar` (#CHROM POS ID REF ALT) and `prefix.psam` (#FID IID).
Targets are expanded to probands block by block, so sibs sharing a target are never held twice.
"""
import numpy as np

__all__ = ['write_pgen', 'read_pgen_dosages', 'have_pgenlib']

_EXPAND_BYTES = 256 << 20


def have_pgenlib():
    try:
        import pgenlib  # noqa: F401
    except ImportError:
        return False
    return True


def _need_pgenlib():
    try:
        import pgenlib
    except ImportError as e:
        raise ImportError("the .pgen output needs the optional package pgenlib: "
                          "pip install pgenlib (or pip install 'falconer[pgen]')") from e
    return pgenlib


def write_pgen(result, prefix, bim=None, ids=None, block_snps=None):
    """Write `result` (a FamImputeResult, in memory or from `read_v1`) as `prefix`.pgen/.pvar/.psam.

    bim   DataFrame of the source .bim (CHR SNP CM BP A1 A2; all SNPs of the input), or None
          for placeholder rows
    ids   DataFrame with FID and IID, one row per genotype row; None: the row numbers
    block_snps  SNPs expanded to probands at a time (default: about 256 MB)"""
    import pandas as pd
    pgenlib = _need_pgenlib()
    from ._sink import _id_columns
    from ..geno import _placeholder_bim
    prefix = str(prefix)
    m, n = result.m, result.n
    sites = np.asarray(result.sites)
    sub = (_placeholder_bim(int(sites.max()) + 1 if sites.size else 0) if bim is None else bim).iloc[sites]
    fid, iid = _id_columns(ids, result.individuals)
    pd.DataFrame({'#FID': fid, 'IID': iid}).to_csv(prefix + '.psam', sep='\t', index=False)
    pd.DataFrame({'#CHROM': sub['CHR'].astype(str).to_numpy(), 'POS': sub['BP'].to_numpy(),
                  'ID': sub['SNP'].astype(str).to_numpy(), 'REF': sub['A2'].astype(str).to_numpy(),
                  'ALT': sub['A1'].astype(str).to_numpy()}).to_csv(prefix + '.pvar', sep='\t', index=False)
    if block_snps is None:
        block_snps = max(1, _EXPAND_BYTES // max(1, 4 * n))
    w = pgenlib.PgenWriter((prefix + '.pgen').encode(), n, m, False, 2, False, True)
    ps = result.target_par_sum                     # (t, m), lazy for memory-mapped files
    tg = np.asarray(result.target)
    for a in range(0, m, block_snps):
        b = min(m, a + block_snps)
        blk = np.asarray(ps[:, a:b], dtype=np.float32)          # (t, b - a)
        dos = np.ascontiguousarray((blk[tg] / np.float32(2.0)).T)    # (b - a, n)
        dos[np.isnan(dos)] = -9.0
        for j in range(b - a):
            w.append_dosages(dos[j])
    w.close()


def read_pgen_dosages(prefix, rows=None):
    """(m, n) float32 dosages of `prefix`.pgen (NaN where missing), all samples and variants."""
    pgenlib = _need_pgenlib()
    r = pgenlib.PgenReader((str(prefix) + '.pgen').encode())
    m, n = r.get_variant_ct(), r.get_raw_sample_ct()
    d = np.empty((m, n), dtype=np.float32)
    r.read_dosages_range(0, m, d)
    d[d < 0] = np.nan
    r.close()
    return d
