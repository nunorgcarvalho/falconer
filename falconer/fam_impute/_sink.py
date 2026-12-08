"""Sinks of the engine and the `fam_impute.v1` on-disk format (design 9.3 and 10.3).

Storage layout.  Values are stored SNP-major, an (m, t) array with one column per target, so a
block of SNPs is one contiguous write (and one contiguous read from a .bed-like reader).  The
result's `target_par_sum` is the (t, m) transpose of it, a view.

Dtypes.
  float32   NaN = not imputed
  uint16    fixed point: stored = round(value * 65534 / 4), 65535 = not imputed; values are
            clipped to [0, 4]; the error is at most 2/65534 = 3.1e-5 (below the 6e-5 of the
            format).  The result's `target_par_sum` is then a `FixedPointView`, which decodes
            on indexing, so a file is never expanded in memory.

`fam_impute.v1` fileset (prefix = the `out` argument of `impute`):

    prefix.par_sum.npy    (m, t) float32 or uint16, SNP-major, target columns
    prefix.bim            the SNPs of the rows, source .bim format (A1 = counted allele)
    prefix.probands.tsv   FID IID target mother_iid father_iid status_mother status_father
                          oriented source theta theta_perp tau2 row, then the information
                          profile (theta_perp_from tp_nuclear tp_relatives tp_deg2 tp_deg3
                          tp_deg4 mean_model mean_weight), then nu_direct and, when the run
                          computed it, theta_perp_emp (the stage-5 N_eff; one row per proband;
                          `row` is the genotype row the run used, an addition at the end;
                          mother_iid / father_iid are '0' when the parent is not genotyped)
    prefix.neff_snp.npy   (m,) structured float64 array with fields Theta, Omega_pp, Omega_pm,
                          Omega_mm, n_covered: the stage-5 N_eff sums per SNP (when computed)
    prefix.targets.tsv    target target_id n_probands
    prefix.json           the manifest: format, method, weights, mean_model, kinship, scale,
                          dtype, fixed_point_scale and missing_code (uint16 only),
                          counted_allele, n_snps, n_targets, n_probands, source_bim_sha1,
                          options

`write_v1(result, prefix)` writes the fileset of an in-memory result, `read_v1(prefix)`
reads one back as a `FamImputeResult` whose `target_par_sum` is memory-mapped.
`rdr_inputs(prefix, fam, bim)` aligns a fileset to a genotype fileset's individuals and SNPs
and returns the arguments of `falconer.grm.rdr` (`falconer grm --rdr --parental-sum`), leaving
out the probands with almost no information about their parents (`min_theta_perp`).
"""
import hashlib
import json
import os

import numpy as np

from ._result import FamImputeResult, RDR_MIN_THETA_PERP

__all__ = ['FORMAT', 'FIXED_SCALE', 'MISSING_U16', 'encode_u16', 'decode_u16', 'FixedPointView',
           'ParSumSink', 'write_v1', 'read_v1', 'bim_sha1', 'V1Sums', 'rdr_inputs']

FORMAT = 'fam_impute.v1'
FIXED_SCALE = 65534.0 / 4.0         # 16383.5
MISSING_U16 = 65535


def encode_u16(x):
    """Fixed-point uint16 of values on [0, 4] (NaN -> 65535; others clipped)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.rint(np.clip(np.nan_to_num(x, nan=0.0), 0.0, 4.0) * FIXED_SCALE).astype(np.uint16)
    out[np.isnan(x)] = MISSING_U16
    return out


def decode_u16(a):
    """float32 values of fixed-point uint16 (65535 -> NaN)."""
    a = np.asarray(a)
    out = (a.astype(np.float64) / FIXED_SCALE).astype(np.float32)
    out[a == MISSING_U16] = np.nan
    return out


class FixedPointView:
    """A read-only (t, m) float32 view of an (m, t) uint16 fixed-point array: it decodes on
    indexing (integer, slice, integer array or a tuple of them), so `result.par_sum` and the
    like never hold the whole matrix as float32."""
    dtype = np.dtype(np.float32)
    ndim = 2

    def __init__(self, stored):
        self._s = stored

    @property
    def shape(self):
        return (self._s.shape[1], self._s.shape[0])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            first, rest = idx[0], idx[1:]
            out = self[first]
            if not rest:
                return out
            return out[rest if isinstance(first, (int, np.integer)) else (slice(None),) + rest]
        if isinstance(idx, (int, np.integer)):
            return decode_u16(self._s[:, idx])
        return decode_u16(self._s[:, idx]).T

    def __array__(self, dtype=None, copy=None):
        out = decode_u16(self._s).T
        return out if dtype is None else out.astype(dtype)

    def astype(self, dtype):
        return np.asarray(self).astype(dtype)


def bim_sha1(bim):
    """SHA-1 of a .bim table's text (None when there is no table)."""
    if bim is None:
        return None
    h = hashlib.sha1()
    for row in bim[['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2']].itertuples(index=False):
        h.update(('\t'.join(str(x) for x in row) + '\n').encode())
    return h.hexdigest()


class ParSumSink:
    """The (m, t) store of a run: an in-memory array, or a .npy memmap when `path` is given.
    `write(a, block)` stores a (b, t) float32 block at SNP positions a..a+b-1."""

    def __init__(self, m, t, dtype='float32', path=None):
        if dtype not in ('float32', 'uint16'):
            raise ValueError("dtype must be 'float32' or 'uint16'")
        self.dtype = np.dtype(dtype)
        self.path = path
        shape = (int(m), int(t))
        if path is None:
            self.store = np.empty(shape, dtype=self.dtype)
        else:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.store = np.lib.format.open_memmap(path, mode='w+', dtype=self.dtype, shape=shape)

    def write(self, a, block):
        b = block.shape[0]
        self.store[a:a + b] = block if self.dtype == np.float32 else encode_u16(block)

    def close(self):
        """Flush a file store and reopen it read-only; returns the (t, m) result array."""
        if self.path is not None:
            self.store.flush()
            self.store = np.load(self.path, mmap_mode='r')
        return self.view()

    def view(self):
        """The (t, m) array of the result."""
        return FixedPointView(self.store) if self.dtype == np.uint16 else self.store.T


# ---- the fileset ---------------------------------------------------------------------------------

def _id_columns(ids, rows):
    """(FID, IID) string arrays of genotype rows from a DataFrame with FID/IID columns, or the
    row numbers when none is given."""
    if ids is None:
        s = np.array([str(r) for r in rows])
        return s, s
    return (np.asarray(ids['FID']).astype(str)[rows], np.asarray(ids['IID']).astype(str)[rows])


def write_v1(result, prefix, bim=None, ids=None, manifest=None, skip_array=False):
    """Write the fam_impute.v1 fileset of `result` (a FamImputeResult) to `prefix`.

    bim   DataFrame of the source .bim (CHR SNP CM BP A1 A2; all SNPs of the input): the rows
          of result.sites are written.  None: placeholder rows
    ids   DataFrame with FID and IID, one row per genotype row (e.g. Bed.fam); None: the row
          number for both
    manifest   extra manifest entries
    skip_array the par_sum.npy was already written by the engine's sink"""
    import pandas as pd
    from ..geno import _placeholder_bim as placeholder_bim
    prefix = str(prefix)
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    if not skip_array:
        stored = result.target_par_sum
        arr = np.asarray(stored, dtype=np.float32)
        if np.dtype(result.options.get('dtype', 'float32')) == np.uint16:
            arr = encode_u16(arr)
        np.save(prefix + '.par_sum.npy', np.ascontiguousarray(arr.T))
    full_bim = bim
    sites = result.sites
    out_bim = (placeholder_bim(sites.max() + 1 if sites.size else 0) if bim is None
               else bim).iloc[sites]
    out_bim.to_csv(prefix + '.bim', sep='\t', header=False, index=False)
    fid, iid = _id_columns(ids, result.individuals)
    rowid = np.asarray(ids['IID']).astype(str) if ids is not None else None

    def parent_iid(rows):
        if rowid is None:
            return np.where(rows >= 0, rows.astype(str), '0')
        return np.where(rows >= 0, rowid[np.maximum(rows, 0)], '0')

    oriented = (np.ones(result.n, dtype=bool) if result.oriented is None else result.oriented)
    cols = {
        'FID': fid, 'IID': iid, 'target': result.target,
        'mother_iid': parent_iid(result.mother_row), 'father_iid': parent_iid(result.father_row),
        'status_mother': result.parent_status[:, 0], 'status_father': result.parent_status[:, 1],
        'oriented': oriented.astype(int), 'source': np.where(result.source == '', 'NA',
                                                             result.source),
        'theta': result.theta[result.target], 'theta_perp': result.theta_perp[result.target],
        'tau2': result.tau2[result.target], 'row': result.individuals,
    }
    if getattr(result, 'profile', None) is not None:
        prof = result.profile.columns(result.target)
        for c in ('theta_perp_from', 'mean_model'):
            prof[c] = np.where(prof[c] == '', 'NA', prof[c])
        cols.update(prof)
    from ._neff_stage import nu_direct, NEFF_SNP_FIELDS
    cols['nu_direct'] = nu_direct(result.theta_perp[result.target])
    if getattr(result, 'theta_perp_emp', None) is not None:
        cols['theta_perp_emp'] = result.theta_perp_emp
    pd.DataFrame(cols).to_csv(prefix + '.probands.tsv', sep='\t', index=False, na_rep='NA')
    snp = getattr(result, 'neff_snp', None)
    if snp is not None:
        rec = np.zeros(result.m, dtype=[(k, '<f8') for k in NEFF_SNP_FIELDS])
        for k in NEFF_SNP_FIELDS:
            rec[k] = snp[k]
        np.save(prefix + '.neff_snp.npy', rec)
    tid = result.target_ids
    t = result.n_targets
    pd.DataFrame({
        'target': np.arange(t),
        'target_id': np.asarray(tid).astype(str) if tid is not None else ['t%d' % i for i in range(t)],
        'n_probands': np.bincount(result.target, minlength=t),
    }).to_csv(prefix + '.targets.tsv', sep='\t', index=False)
    dtype = str(np.dtype(result.options.get('dtype', 'float32')))
    man = {
        'format': FORMAT, 'method': result.method, 'weights': result.options.get('weights'),
        'mean_model': result.options.get('mean_model', {'kind': 'pop', 'n_pcs': 0}),
        'kinship': result.options.get('kinship', 'expected'), 'scale': 'par_sum_0_4',
        'dtype': dtype, 'counted_allele': 'A1', 'n_snps': int(result.m), 'n_targets': int(t),
        'n_probands': int(result.n), 'source_bim_sha1': bim_sha1(full_bim),
        # run settings that do not change the values (block size, threads) stay out, so the
        # same inputs give byte-identical filesets
        'options': {k: v for k, v in result.options.items()
                    if k not in ('mean_model', 'weights', 'kinship', 'dtype', 'block_snps',
                                 'n_threads')},
    }
    if dtype == 'uint16':
        man['fixed_point_scale'] = FIXED_SCALE
        man['missing_code'] = MISSING_U16
    man.update(manifest or {})
    with open(prefix + '.json', 'w') as f:
        json.dump(man, f, indent=1, default=_json_default)
        f.write('\n')


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def read_v1(prefix, fam=None, mmap=True):
    """Read a fam_impute.v1 fileset as a FamImputeResult.

    fam   DataFrame with FID and IID, one row per genotype row of the reader's own .fam: the
          probands are aligned to it by (FID, IID) (an error when one is missing).  None:
          the `row` column of probands.tsv is used
    mmap  memory-map par_sum.npy (default); the result's target_par_sum is then lazy

    The probands' per-parent genotype rows are recovered from `mother_iid` / `father_iid` when
    `fam` is given, else left -1."""
    import pandas as pd
    prefix = str(prefix)
    with open(prefix + '.json') as f:
        man = json.load(f)
    if man.get('format') != FORMAT:
        raise ValueError('%s.json is not a %s fileset' % (prefix, FORMAT))
    pr = pd.read_csv(prefix + '.probands.tsv', sep='\t', dtype={'FID': str, 'IID': str,
                     'mother_iid': str, 'father_iid': str}, keep_default_na=False,
                     na_values=['NA'])
    tg = pd.read_csv(prefix + '.targets.tsv', sep='\t', dtype={'target_id': str})
    bim = pd.read_csv(prefix + '.bim', sep='\t', header=None,
                      names=['CHR', 'SNP', 'CM', 'BP', 'A1', 'A2'],
                      dtype={'CHR': str, 'SNP': str, 'A1': str, 'A2': str}, keep_default_na=False)
    stored = np.load(prefix + '.par_sum.npy', mmap_mode='r' if mmap else None)
    if stored.dtype == np.uint16:
        view = FixedPointView(stored)
    else:
        view = stored.T
    n = len(pr)
    if fam is not None:
        key = {(a, b): i for i, (a, b) in enumerate(zip(np.asarray(fam['FID']).astype(str),
                                                         np.asarray(fam['IID']).astype(str)))}
        try:
            rows = np.array([key[(a, b)] for a, b in zip(pr['FID'], pr['IID'])], dtype=np.int64)
        except KeyError as e:
            raise ValueError('proband %s is not in the given fam' % (e.args[0],))
        iid = {b: i for (a, b), i in key.items()}       # IID alone, for the parents
        mrow = np.array([iid.get(x, -1) for x in pr['mother_iid']], dtype=np.int64)
        frow = np.array([iid.get(x, -1) for x in pr['father_iid']], dtype=np.int64)
        n_rows = len(fam)
    elif 'row' in pr:
        rows = pr['row'].to_numpy(dtype=np.int64)
        mrow = frow = np.full(n, -1, dtype=np.int64)
        n_rows = None
    else:
        raise ValueError('probands.tsv has no `row` column: pass fam to align by FID/IID')
    order = np.argsort(rows, kind='stable')         # the result lists probands by genotype row
    if np.any(order != np.arange(n)):
        pr, rows, mrow, frow = pr.iloc[order].reset_index(drop=True), rows[order], mrow[order], frow[order]
    sources = np.where(pr['source'].isna(), '', pr['source'].astype(str)).astype(str)
    t = int(man['n_targets'])
    tcol = pr['target'].to_numpy(dtype=np.int64)
    first = np.full(t, -1, dtype=np.int64)
    first[tcol[::-1]] = np.arange(n)[::-1]          # first proband of each target

    def perT(c):
        v = pr[c].to_numpy(dtype=np.float64)
        return np.where(first >= 0, v[np.maximum(first, 0)], np.nan)

    profile = None
    if 'mean_weight' in pr:                       # filesets written before the profile: None
        from ._profile import InfoProfile, PROFILE_COLUMNS
        pc = {}
        for c in PROFILE_COLUMNS:
            if c not in pr:
                continue
            if c in ('theta_perp_from', 'mean_model'):
                v = np.where(pr[c].isna(), '', pr[c].astype(str)).astype(str)
                pc[c] = np.where(first >= 0, v[np.maximum(first, 0)], '')
            else:
                pc[c] = perT(c)
        profile = InfoProfile.from_columns(pc, t)
    emp = pr['theta_perp_emp'].to_numpy(dtype=np.float64) if 'theta_perp_emp' in pr else None
    neff_snp = None
    if os.path.exists(prefix + '.neff_snp.npy'):
        rec = np.load(prefix + '.neff_snp.npy')
        neff_snp = {k: np.asarray(rec[k], dtype=np.float64) for k in rec.dtype.names}
    res = FamImputeResult(
        method=man['method'], individuals=rows, sites=np.arange(int(man['n_snps'])),
        target=pr['target'].to_numpy(dtype=np.int64), target_par_sum=view,
        parent_status=pr[['status_mother', 'status_father']].to_numpy(dtype=np.int8),
        mother_row=mrow, father_row=frow, source=sources,
        theta=perT('theta'), theta_perp=perT('theta_perp'), tau2=perT('tau2'),
        target_ids=tg['target_id'].to_numpy(), oriented=pr['oriented'].to_numpy(dtype=bool), n_rows=n_rows,
        profile=profile, theta_perp_emp=emp, neff_snp=neff_snp,
        options=dict(man.get('options', {}), dtype=man['dtype'], weights=man.get('weights'),
                     mean_model=man.get('mean_model'), kinship=man.get('kinship')))
    res.diagnostics = {'bim': bim, 'source_bim_sha1': man.get('source_bim_sha1')}
    return res


# ---- the RDR hookup (task FI-13) -----------------------------------------------------------------

class V1Sums:
    """The (m_used, t) SNP-major target sums of a `fam_impute.v1` fileset, restricted to the SNPs
    a reader uses and in its order, with the alleles swapped relative to the reader's .bim
    flipped to $4 - s$.  It has the interface `falconer.grm.rdr` reads for
    `parental_sum=(values_mt, target_of)`: `shape` and `block(cols)`, which gives the
    (len(cols), t) float32 block (NaN = not imputed) without reading anything else.

    stored  the fileset's (m, t) par_sum array (float32, or uint16 fixed point), memmap allowed
    site    row of `stored` of each used SNP
    flip    bool per used SNP: A1 and A2 swapped between the fileset and the reader"""

    def __init__(self, stored, site, flip):
        self.stored = stored
        self.site = np.asarray(site, dtype=np.int64)
        self.flip = np.asarray(flip, dtype=bool)
        self.shape = (len(self.site), stored.shape[1])

    def block(self, cols):
        cols = np.asarray(cols, dtype=np.int64)
        rows = self.site[cols]
        if rows.size and np.array_equal(rows, np.arange(rows[0], rows[0] + rows.size)):
            raw = np.asarray(self.stored[rows[0]:rows[0] + rows.size])
        else:
            raw = np.asarray(self.stored[rows])
        out = decode_u16(raw) if raw.dtype == np.uint16 else np.array(raw, dtype=np.float32)
        f = self.flip[cols]
        if f.any():
            out[f] = 4.0 - out[f]
        return out


def rdr_inputs(prefix, fam, bim, snp=None, mmap=True, min_theta_perp=RDR_MIN_THETA_PERP):
    """Align a `fam_impute.v1` fileset to the individuals and SNPs of a genotype fileset, as
    arguments for `falconer.grm.rdr` (design 10.3, the reader's three steps).

    prefix  the fileset
    fam     DataFrame with FID and IID, one row per genotype row (Bed.fam); the probands are
            aligned to it by (FID, IID), an error when one is missing
    bim     DataFrame of the genotype fileset's SNPs (SNP, A1, A2 columns), one row per SNP
    snp     optional bool mask over the rows of `bim`: the SNPs wanted (default all)
    min_theta_perp
            probands whose theta_perp (probands.tsv) is below this are left out of `rows`:
            their imputed parents carry almost no information beyond their own genotype
            (decision D-0065, `rdr_information`); None keeps every imputed proband

    SNPs are matched by ID.  A SNP the fileset lacks is dropped; A1 and A2 swapped gives
    $4 - s$; any other disagreement of alleles raises ValueError.

    Returns a dict with
      parental_sum  (V1Sums, target_of): the SNPs used in the order of `use`, and the (n,)
                    target column of every genotype row (-1 for rows that are not probands)
      rows          the probands RDR uses (genotype rows): imputed, and not left out
      excluded      the `rdr_information` summary without its mask: min_theta_perp,
                    n_imputed, n_kept, n_excluded, excluded_by_source, n_unknown, message;
                    and `rows`, the genotype rows left out
      use           bool mask over `bim` of the SNPs used: pass the genotypes restricted to
                    these SNPs (`np.flatnonzero(use)`) to grm.rdr
      result        the FamImputeResult read (target_par_sum memory-mapped)"""
    res = read_v1(prefix, fam=fam, mmap=mmap)
    fb = res.diagnostics['bim']
    if fb['SNP'].duplicated().any():
        raise ValueError('%s.bim: a SNP appears more than once' % prefix)
    want = np.ones(len(bim), dtype=bool) if snp is None else np.asarray(snp, dtype=bool)
    where = {k: i for i, k in enumerate(fb['SNP'])}
    site = np.array([where.get(k, -1) for k in bim['SNP']], dtype=np.int64)
    use = want & (site >= 0)
    if not use.any():
        raise ValueError('no SNP of the genotypes is in the fam_impute fileset %s' % prefix)
    a1, a2 = bim['A1'].astype(str).to_numpy(), bim['A2'].astype(str).to_numpy()
    f1, f2 = fb['A1'].to_numpy()[np.maximum(site, 0)], fb['A2'].to_numpy()[np.maximum(site, 0)]
    same = (a1 == f1) & (a2 == f2)
    swap = (a1 == f2) & (a2 == f1) & ~same
    bad = use & ~same & ~swap
    if bad.any():
        raise ValueError('%d SNP(s) have alleles in the genotypes that disagree with the '
                         'fam_impute fileset %s (first: %s)'
                         % (bad.sum(), prefix, bim['SNP'].iloc[np.flatnonzero(bad)[0]]))
    stored = np.load(str(prefix) + '.par_sum.npy', mmap_mode='r' if mmap else None)
    sums = V1Sums(stored, site[use], swap[use])
    target_of = np.full(len(fam), -1, dtype=np.int64)
    target_of[res.individuals] = res.target
    flt = res.rdr_filter(min_theta_perp)
    covered = res.source != ''
    excluded = {k: v for k, v in flt.items() if k != 'keep'}
    excluded['rows'] = res.individuals[covered & ~flt['keep']]
    return {'parental_sum': (sums, target_of), 'rows': res.individuals[flt['keep']],
            'use': use, 'result': res, 'excluded': excluded}
