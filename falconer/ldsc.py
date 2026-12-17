"""LD Score regression in memory: LD Scores from genotypes held in memory, and the h2 and
rg regressions on aligned arrays, with no files and no SNP-id or allele joins.

    from falconer import ldsc
    L = ldsc.ld_scores(G, window=1.0, coords=cm)               # G: (n, m) hard calls
    ref = ldsc.LDSCReference.from_arrays(L.l2, L.l2[:, 0], L.M_5_50)
    r = ldsc.h2(z, N, ref)                                      # z, N: (m,), same SNP order
    r.h2, r.h2_se, r.table(), r.to_dict()

Everything numerical is the command-line tool's own code (fastldsc: `ldscore.BedFile`,
`ldscore.ld_scores`, `sumstats.fit_h2`, `sumstats.fit_rg`, `regressions.Hsq` / `RG`), so on
the same inputs these functions give the numbers `falconer ldsc` gives.  What is skipped is
the file reading and the SNP-id / allele matching: the caller's arrays are aligned by
construction (row j of the summary statistics, LD Scores and weights is the same SNP).

Conventions a simulator must match (each is LDSC's, kept on purpose)
---------------------------------------------------------------------
LD Scores (`ld_scores`)
  * Counted allele: LDSC counts copies of A2 (PLINK code 11 = two copies).  Nothing here
    depends on it: r^2 and the MAF are unchanged when the counted allele is swapped.  A
    dense dosage matrix may count either allele.
  * Standardization: each SNP is mean-imputed (missing calls get the mean of the observed
    calls) and divided by its population SD (divisor n, not n - 1); r is then the
    Pearson correlation over the n individuals used, so the divisor cancels in r itself.
  * r^2 is LDSC's bias-corrected r^2 - (1 - r^2) / (n - 2), so an LD Score can be negative,
    and l2[j] includes the SNP itself (r_jj^2 = 1, i.e. 1 - 0 / (n - 2) = 1).
  * SNP filter: a SNP gets an LD Score only if its MAF (over non-missing calls of the
    individuals used) is > maf_min (default 0, so monomorphic SNPs are always dropped)
    and it is not heterozygous-or-missing in every individual.  Dropped SNPs have NaN rows
    in `l2` and False in `kept`; they take no part in anyone's LD Score.
  * Window: SNP k is in SNP j's window when |coords[k] - coords[j]| <= window.  With
    coords=None the coordinate is the SNP's index among the KEPT SNPs (as
    --ld-wind-snps), not among the input SNPs.  Coordinates must be non-decreasing; pass
    `chrom` to have each chromosome computed separately (windows never cross chromosomes),
    otherwise call once per chromosome.
  * chunk: LDSC does not use the exact window.  It walks the SNPs in chunks of `chunk`
    (default 50, --chunk-size) and pairs each chunk with ceil(w / chunk) * chunk SNPs to
    its left, where w is the window size in SNPs at the chunk's first SNP; the first
    chunks are paired with all of the first b SNPs, b rounded up to a multiple of chunk.
    So the window is in effect widened, by up to chunk - 1 SNPs, and pairs are added
    asymmetrically.  chunk=50 reproduces LDSC and the command line; chunk=1 gives the
    exact window (same speed in the C kernel).
  * M (`.l2.M`): per annotation, the column sum of the annotation over the kept SNPs
    (with no annotation, the number of kept SNPs).  M_5_50 (`.l2.M_5_50`): the same sum
    over kept SNPs with MAF > 0.05 in the LD panel.  The command line regresses with
    M_5_50 by default (--not-M-5-50 switches to M).

Regressions (`h2`, `rg`)
  * z is the signed Z score of the counted allele, N the per-SNP sample size.  For rg, z2
    must count the same allele as z1 (no allele check is made).
  * h2 is M * (slope / Nbar) where Nbar = mean(N) over the regression SNPs: the
    heritability of the M SNPs the reference's M counts.  Pass the M that matches the
    simulated architecture (for causal effects drawn on all SNPs, M = number of SNPs; the
    command line's default M_5_50 counts only common SNPs).
  * Regression SNPs: the rows selected by `rows` that have a finite z and N (both
    traits for rg), finite LD Scores in every column and a finite weight.
  * Weights: w_ld is the LD Score of each regression SNP with the other regression SNPs
    (LDSC's --w-ld); for an unpartitioned analysis this is usually the same LD Score.
    LDSC floors both ld and w_ld at 1 inside the weights.
  * Jackknife blocks: n_blocks (default 200, capped at the number of SNPs) blocks of
    consecutive regression SNPs, in ascending row order, of near-equal SNP count
    (floor(linspace(0, n, n_blocks + 1))).  Rows are sorted into reference order first,
    so give the reference in genome order (chromosome, then position) for blocks to be
    genomic segments.  The two-step estimator forms step 1's blocks over the SNPs with
    chi^2 < cutoff and maps their boundaries back.
  * Defaults that the command line sets, reproduced by two_step='auto' / chisq_max='auto':
    h2 with one LD Score column and a free intercept uses the two-step estimator with
    cutoff 30; with several columns it uses LDSC's original weights and drops SNPs with
    chi^2 >= max(0.001 * max N, 80).  rg uses the two-step estimator only when asked
    (an LDSC quirk the command line keeps), so the h2 fits inside rg() differ from h2().
  * Undefined values are NaN: the ratio when mean chi^2 <= 1, intercept SEs when the
    intercept is constrained, rg when an h2 is <= 0.

Threads: every function takes n_threads and limits BLAS and the kernel's OpenMP team to it
for the duration of the call, restoring the previous limits on exit (with threadpoolctl;
without it the limits are not applied).  Nothing sets environment variables or forks.
"""
import contextlib
import math
import time
from dataclasses import dataclass

import numpy as np

from ._tools import import_tool
from .results import Result, as_float
from .threads import blas_threads

__all__ = ['ld_scores', 'LDSCReference', 'h2', 'h2_batch', 'rg', 'rg_batch',
           'LDScoreResult', 'H2Result', 'RGResult']


def _fl(sub):
    return import_tool('fastldsc', sub)


# --------------------------------------------------------------------------
# threads
# --------------------------------------------------------------------------
@contextlib.contextmanager
def _threads(n):
    '''BLAS and the fastldsc kernel's OpenMP team limited to n threads, restored on exit.
    The kernel sets the (process-wide) OpenMP thread count itself; threadpoolctl's limit
    puts back the previous value afterwards.  n=None leaves both unchanged.'''
    _fl('kernel').load()                     # loaded first so its OpenMP runtime is visible
    with blas_threads(n):
        omp = contextlib.nullcontext()
        if n is not None:
            try:
                from threadpoolctl import threadpool_limits
                omp = threadpool_limits(limits=max(1, int(n)), user_api='openmp')
            except ImportError:
                pass
        with omp:
            yield


def _nt(n):
    return 0 if n is None else max(1, int(n))


class _Lines(object):
    '''A logger that collects the lines into a list (the `log` of fit_h2 / fit_rg).'''

    def __init__(self, out):
        self.out = out

    def log(self, msg, **_):
        self.out.extend(str(msg).split('\n'))


# --------------------------------------------------------------------------
# LD Scores
# --------------------------------------------------------------------------
@dataclass
class LDScoreResult(Result):
    """LD Scores of every input SNP (rows in the input's SNP order).

    l2: (m, k) LD Scores, NaN for SNPs the filter dropped; M, M_5_50: (k,) as in the
    .l2.M / .l2.M_5_50 files; maf: (m,) panel MAF of kept SNPs (NaN otherwise); kept: (m,)
    bool; names: the k annotation names; n_indiv: individuals used; n_snp: kept SNPs;
    window, chunk: as given; max_window_snps: the largest window, in kept SNPs (the SNP
    itself included), before the chunk rounding.

    table(): "M[<name>]", "M_5_50[<name>]", "mean_l2[<name>]" (se NaN); the annotation
    name is the `label` of each estimate, so any name is safe."""
    l2: np.ndarray
    M: np.ndarray
    M_5_50: np.ndarray
    maf: np.ndarray
    kept: np.ndarray
    names: list
    n_indiv: int
    n_snp: int
    window: float
    chunk: int
    max_window_snps: int
    _dict_exclude = ('l2', 'maf', 'kept')

    def _params(self):
        for k, nm in enumerate(self.names):
            yield 'M', nm, (), self.M[k], None
            yield 'M_5_50', nm, (), self.M_5_50[k], None
            col = self.l2[self.kept, k]
            yield 'mean_l2', nm, (), float(np.mean(col)) if len(col) else math.nan, None


def _bedfile(geno, keep, maf_min, n_threads, say, max_samples=None, seed=0):
    L = _fl('ldscore')
    if isinstance(geno, tuple):
        packed, n = geno
        m_all, n_all = np.shape(packed)[0], int(n)
    elif hasattr(geno, 'packed') and hasattr(geno, 'n'):         # falconer.geno.Bed
        packed, n_all = geno.packed, int(geno.n)
        m_all = packed.shape[0]
    else:
        packed = None
        geno = np.asarray(geno)
        if geno.ndim != 2:
            raise ValueError('geno must be an (n, m) dosage matrix, a falconer.geno.Bed, or '
                             'a (packed, n) tuple')
        n_all, m_all = geno.shape
    keep_idx = None
    if keep is not None:
        keep = np.asarray(keep)
        if keep.dtype == bool:
            if len(keep) != n_all:
                raise ValueError('a boolean keep must have one entry per individual (%d)' % n_all)
            keep_idx = np.nonzero(keep)[0]
        else:
            keep_idx = keep.astype(np.int64)
            if keep_idx.size and (keep_idx.min() < 0 or keep_idx.max() >= n_all):
                raise ValueError('keep indices out of bounds')
    kw = dict(keep_indivs=keep_idx, mafMin=maf_min, nthreads=_nt(n_threads), say=say,
              max_samples=max_samples, seed=seed)
    if packed is not None:
        return L.BedFile.from_packed(packed, n_all, **kw), m_all
    return L.BedFile.from_dosage(geno, **kw), m_all


def ld_scores(geno, window, coords=None, annot=None, chunk=50, maf_min=None, keep=None,
              n_threads=1, names=None, chrom=None, max_samples=None, seed=0):
    """LD Scores (`falconer ldsc --l2`) from genotypes in memory.

    geno: one of
      * an (n, m) matrix of hard calls 0/1/2 (int, missing -1; or float, missing NaN),
        either allele counted (see the module docstring);
      * a `falconer.geno.Bed` (e.g. `Bed.from_packed` / `Bed.from_dosage`);
      * a tuple (packed, n): (m, ceil(n/4)) uint8 in PLINK's SNP-major 2-bit layout.
    window: window half-width in the units of `coords` (cM for --ld-wind-cm, base pairs
      for --ld-wind-kb x 1000); with coords=None, in SNPs (--ld-wind-snps).
    coords: (m,) non-decreasing coordinates, or None for the kept-SNP index.  Without
      `chrom` they must be non-decreasing over all SNPs; with it, within each chromosome.
    annot: None (one LD Score), or an (m,) / (m, k) annotation matrix (or DataFrame, whose
      column names become the names) in the input's SNP order; l2[j, c] = sum over SNPs i
      in j's window of r^2_ij * annot[i, c].
    chunk: LDSC's chunk size (50 reproduces LDSC; 1 gives the exact window).
    maf_min: drop SNPs with MAF <= maf_min (--maf); None keeps all polymorphic SNPs.
    keep: individuals to use (indices or a boolean mask; --keep).
    n_threads: threads of the C kernel and BLAS (None: leave the process settings).
    names: annotation names (default: DataFrame columns, else "L2" for one unannotated
      score, else "CAT_<i>").
    chrom: None, or an (m,) array of chromosome labels.  Each chromosome is then computed
      separately, so windows never cross chromosomes and `coords` (or the kept-SNP index,
      counted within the chromosome) need only be non-decreasing within one; the SNPs of a
      chromosome need not be adjacent in the input.  l2, maf and kept are assembled in the
      input order, M and M_5_50 are summed over chromosomes, n_snp is summed,
      max_window_snps is the largest, and `messages` are those of each chromosome
      prefixed by its label.
    max_samples: optional int (>= 3; e.g. 10000).  When the cohort has more individuals
      than `max_samples`, randomly subsample `max_samples` individuals without replacement
      (using `seed`) and compute LD Scores with the exact finite-sample unbiased correction
      r^2 - (1 - r^2) / (n_ref - 2).  With `chrom=`, all chromosomes share the exact same
      subsampled individuals.
    seed: RNG seed for `max_samples` subsampling (default 0).

    Returns an LDScoreResult whose rows follow the input SNP order."""
    if chrom is None:
        return _ld_scores_one(geno, window, coords, annot, chunk, maf_min, keep, n_threads,
                              names, max_samples=max_samples, seed=seed)
    return _ld_scores_by_chrom(geno, window, coords, annot, chunk, maf_min, keep, n_threads,
                               names, chrom, max_samples=max_samples, seed=seed)


def _take_snps(geno, idx):
    '''The SNPs idx of geno, as something _bedfile accepts.'''
    if isinstance(geno, tuple):
        return np.asarray(geno[0])[idx], geno[1]
    if hasattr(geno, 'packed') and hasattr(geno, 'n'):
        return np.asarray(geno.packed)[idx], int(geno.n)
    return np.asarray(geno)[:, idx]


def _ld_scores_by_chrom(geno, window, coords, annot, chunk, maf_min, keep, n_threads, names,
                        chrom, max_samples=None, seed=0):
    chrom = np.asarray(chrom)
    if chrom.ndim != 1:
        raise ValueError('chrom must be a 1-d array with one label per SNP')
    m = len(chrom)
    if names is None and hasattr(annot, 'columns'):
        names = [str(x) for x in annot.columns]
    if annot is not None:
        annot = np.asarray(annot)
        if annot.shape[:1] != (m,):
            raise ValueError('annot must have one row per SNP (%d)' % m)
    if coords is not None:
        coords = np.asarray(coords, dtype=np.float64)
        if coords.shape != (m,):
            raise ValueError('coords must have one entry per SNP (%d)' % m)
    if isinstance(geno, tuple) or hasattr(geno, 'packed'):
        m_geno = np.shape(geno[0] if isinstance(geno, tuple) else geno.packed)[0]
    else:
        m_geno = np.shape(geno)[1] if np.ndim(geno) == 2 else -1
    if m_geno != m:
        raise ValueError('chrom must have one label per SNP of geno (%d)' % m_geno)
    labels, first = np.unique(chrom, return_index=True)
    labels = labels[np.argsort(first)]                        # order of first appearance
    t0 = time.perf_counter()
    parts = []
    for lab in labels:
        idx = np.nonzero(chrom == lab)[0]
        g = _take_snps(geno, idx)
        try:
            parts.append((idx, _ld_scores_one(
                g, window, None if coords is None else coords[idx],
                None if annot is None else annot[idx], chunk, maf_min, keep, n_threads, names,
                max_samples=max_samples, seed=seed)))
        except ValueError as e:
            raise ValueError('chromosome %s: %s' % (lab, e))
    r0 = parts[0][1]
    l2 = np.full((m, r0.l2.shape[1]), np.nan)
    maf = np.full(m, np.nan)
    kept = np.zeros(m, dtype=bool)
    msgs, timing = [], {}
    for idx, r in parts:
        l2[idx], maf[idx], kept[idx] = r.l2, r.maf, r.kept
    lab_s = [str(x) for x in labels]
    for lab, (idx, r) in zip(lab_s, parts):
        msgs.extend('chromosome %s: %s' % (lab, x) for x in r.messages)
        for k, v in r.timing.items():
            timing[k] = timing.get(k, 0.0) + v
    timing['total'] = time.perf_counter() - t0
    return LDScoreResult(
        l2=l2, M=sum(r.M for _, r in parts), M_5_50=sum(r.M_5_50 for _, r in parts),
        maf=maf, kept=kept, names=list(r0.names), n_indiv=r0.n_indiv,
        n_snp=sum(r.n_snp for _, r in parts), window=float(window), chunk=r0.chunk,
        max_window_snps=max(r.max_window_snps for _, r in parts), messages=msgs, timing=timing,
        diagnostics=dict(r0.diagnostics, n_input_snps=int(m), chromosomes=lab_s))


def _ld_scores_one(geno, window, coords=None, annot=None, chunk=50, maf_min=None, keep=None,
              n_threads=1, names=None, max_samples=None, seed=0):
    L = _fl('ldscore')
    msgs, timing = [], {}
    t0 = time.perf_counter()
    if chunk is None or int(chunk) < 1:
        raise ValueError('chunk must be a positive integer')
    chunk = int(chunk)
    with _threads(n_threads):
        bf, m_all = _bedfile(geno, keep, maf_min, n_threads, msgs.append,
                             max_samples=max_samples, seed=seed)
        kept = np.asarray(bf.kept_snps, dtype=np.int64)
        timing['genotypes'] = time.perf_counter() - t0
        t1 = time.perf_counter()
        if coords is None:
            c = np.arange(bf.m, dtype=np.float64)
        else:
            coords = np.asarray(coords, dtype=np.float64)
            if coords.shape != (m_all,):
                raise ValueError('coords must have one entry per SNP (%d)' % m_all)
            c = coords[kept]
            if not np.all(np.isfinite(c)):
                raise ValueError('coords must be finite')
            if np.any(np.diff(c) < 0):
                raise ValueError('coords must be non-decreasing (pass chrom= to compute LD '
                                 'Scores one chromosome at a time)')
        block_left = L.get_block_lefts(c, window)
        max_w = int(np.max(np.arange(bf.m) - block_left)) + 1 if bf.m else 0
        if bf.m and block_left[-1] == 0:
            msgs.append('WARNING: the window spans every SNP (whole-chromosome LD Score).')
        if names is None and hasattr(annot, 'columns'):
            names = [str(x) for x in annot.columns]
        A = None
        if annot is not None:
            A = np.asarray(annot)
            if A.ndim == 1:
                A = A[:, None]
            if A.ndim != 2 or A.shape[0] != m_all:
                raise ValueError('annot must have one row per SNP (%d)' % m_all)
            A = A[kept]
            A = np.ascontiguousarray(A, dtype=np.int64 if A.dtype.kind in 'biu' else np.float64)
            n_a = A.shape[1]
            csr = L.dense_to_csr(A, _nt(n_threads))
        else:
            n_a = 1
            csr = (np.arange(bf.m + 1, dtype=np.int64), np.zeros(bf.m, dtype=np.int32),
                   np.ones(bf.m))
        if names is None:
            names = ['L2'] if A is None else ['CAT_%d' % i for i in range(n_a)]
        names = [str(x) for x in names]
        if len(names) != n_a:
            raise ValueError('names must have one entry per annotation (%d)' % n_a)
        msgs.append('Estimating LD Score.')
        l2k = L.ld_scores(bf, block_left, chunk, csr, n_a, nthreads=_nt(n_threads))
        timing['ld_scores'] = time.perf_counter() - t1
        M, M_5_50 = L.annot_M(A, bf.maf)
    l2 = np.full((m_all, n_a), np.nan)
    l2[kept] = l2k
    maf = np.full(m_all, np.nan)
    maf[kept] = bf.maf
    mask = np.zeros(m_all, dtype=bool)
    mask[kept] = True
    return LDScoreResult(
        l2=l2, M=np.asarray(M, dtype=np.float64), M_5_50=np.asarray(M_5_50, dtype=np.float64),
        maf=maf, kept=mask, names=names, n_indiv=int(bf.n), n_snp=int(bf.m),
        window=float(window), chunk=chunk, max_window_snps=max_w, messages=msgs, timing=timing,
        diagnostics={'kernel': 'C' if _fl('kernel').load() is not None else 'numpy',
                     'n_input_snps': int(m_all),
                     'subsampled': bool(getattr(bf, 'subsampled', False)),
                     'n_indiv_full': int(getattr(bf, 'n_before_subsample', bf.n)),
                     'max_samples': getattr(bf, 'max_samples', None),
                     'seed': int(getattr(bf, 'seed', 0))})


# --------------------------------------------------------------------------
# reference
# --------------------------------------------------------------------------
class LDSCReference(object):
    """Reference LD Scores, regression weights and M for the h2 / rg regressions, the
    in-memory counterpart of what --ref-ld / --w-ld / --M load.  Build it once per panel
    and reuse it for every trait and replicate.

    Attributes (named as fastldsc.sumstats.Reference's, which the regressions read):
    X (m, k) LD Scores, w (m,) weights (NaN: none), M_annot (1, k), cnames, n_annot,
    x_tot (m,) row sums of X, has_ld / has_w (m,) masks, novar_cols (columns dropped for
    zero variance), snp (ids or None)."""

    @classmethod
    def from_arrays(cls, ld, w_ld, M, names=None, snp=None):
        """ld: (m,) or (m, k) reference LD Scores (a row with any NaN = SNP not in the
        reference); w_ld: (m,) weight LD Scores (NaN = no weight); M: (k,) SNP counts
        behind the LD Scores (an LDScoreResult's M_5_50 for the command line's default, or
        M); names: k annotation names (default "L2" / "CAT_<i>"); snp: optional SNP ids,
        kept for the caller and not used for any join.

        As the command line does, LD Score columns with zero variance are dropped,
        together with their M (listed in `novar_cols`); all-zero-variance is an error."""
        S = _fl('sumstats')
        X = np.asarray(ld, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        if X.ndim != 2:
            raise ValueError('ld must be (m,) or (m, k)')
        m, k = X.shape
        w = np.asarray(w_ld, dtype=np.float64).reshape(-1)
        if len(w) != m:
            raise ValueError('w_ld must have one entry per SNP (%d)' % m)
        M = np.asarray(M, dtype=np.float64).reshape(-1)
        if len(M) != k:
            raise ValueError('M must have one entry per LD Score column (%d)' % k)
        if names is None:
            names = ['L2'] if k == 1 else ['CAT_%d' % i for i in range(k)]
        names = [str(x) for x in names]
        if len(names) != k:
            raise ValueError('names must have one entry per LD Score column (%d)' % k)
        if snp is not None and len(snp) != m:
            raise ValueError('snp must have one entry per SNP (%d)' % m)
        self = cls.__new__(cls)
        self.has_ld = np.all(np.isfinite(X), axis=1)
        if not self.has_ld.any():
            raise ValueError('no SNP has finite LD Scores')
        ii = S.novar_columns(X[self.has_ld])
        self.lines = ['Removing partitioned LD Scores with zero variance.']
        if ii.any():
            X = X[:, ~ii]
            M = M[~ii]
            names = [c for c, drop in zip(names, ii) if not drop]
        self.novar_cols = ii
        self.X = np.ascontiguousarray(X)
        self.cnames = names
        self.M_annot = M.reshape((1, len(M)))
        self.n_annot = self.X.shape[1]
        self.has_w = np.isfinite(w)
        self.w = np.ascontiguousarray(np.where(self.has_w, w, np.nan))
        self.x_tot = np.ascontiguousarray(np.sum(self.X, axis=1))
        self.snp = None if snp is None else np.asarray(snp)
        self._map = None
        self._overlap = None
        return self

    @property
    def m(self):
        return self.X.shape[0]

    def __repr__(self):
        return 'LDSCReference(m=%d, annotations=%s, M=%s, with weights=%d)' % (
            self.m, self.cnames, self.M_annot.ravel().tolist(), int(self.has_w.sum()))


def _select(ref, rows, arrays, msgs, warn_small=True):
    '''Reference rows (ascending) used by a trait and its arrays aligned to them, dropping
    SNPs with a non-finite value, no LD Score or no weight.'''
    m = ref.m
    if rows is None:
        pos = np.arange(m, dtype=np.int64)
        order = None
    else:
        r = np.asarray(rows)
        if r.dtype == bool:
            if len(r) != m:
                raise ValueError('a boolean rows must have one entry per reference SNP (%d)' % m)
            pos, order = np.nonzero(r)[0].astype(np.int64), None
        else:
            pos = r.astype(np.int64).reshape(-1)
            if pos.size and (pos.min() < 0 or pos.max() >= m):
                raise ValueError('rows out of bounds')
            order = None
            if len(pos) > 1 and not (pos[1:] > pos[:-1]).all():
                order = np.argsort(pos, kind='stable')
                pos = pos[order]
                if (pos[1:] == pos[:-1]).any():
                    raise ValueError('rows must not repeat a SNP')
    n_rows = len(rows) if rows is not None and np.asarray(rows).dtype != bool else len(pos)
    out = []
    for a in arrays:
        a = np.asarray(a, dtype=np.float64)
        if a.ndim == 0:
            v = np.full(len(pos), float(a))
        elif a.shape == (m,):
            v = a[pos]
        elif rows is not None and a.shape == (n_rows,):
            v = a if order is None else a[order]
        else:
            raise ValueError('z / N must be scalars, (m,) = (%d,) arrays aligned to the reference, '
                             'or aligned to rows' % m)
        out.append(v)
    ok = np.ones(len(pos), dtype=bool)
    for v in out:
        ok &= np.isfinite(v)
    if not ok.all():
        msgs.append('Dropped {M} SNPs with missing values ({N} SNPs remain).'.format(
            M=int((~ok).sum()), N=int(ok.sum())))
    msg = 'After merging with {F}, {N} SNPs remain.'
    ok &= ref.has_ld[pos]
    msgs.append(msg.format(F='reference panel LD', N=int(ok.sum())))
    if not ok.any():
        raise ValueError(msg.format(F='reference panel LD', N=0))
    ok &= ref.has_w[pos]
    msgs.append(msg.format(F='regression SNP LD', N=int(ok.sum())))
    if not ok.any():
        raise ValueError(msg.format(F='regression SNP LD', N=0))
    if not ok.all():
        pos = pos[ok]
        out = [v[ok] for v in out]
    if warn_small and len(pos) < 200000:
        msgs.append('WARNING: number of SNPs less than 200k; this is almost always bad.')
    return np.ascontiguousarray(pos), [np.ascontiguousarray(v) for v in out]


def _check_blocks(n_blocks):
    if int(n_blocks) <= 1:
        raise ValueError('n_blocks must be an integer > 1.')
    return int(n_blocks)


def _summary_lines(text):
    return str(text).split('\n')


@contextlib.contextmanager
def _print_options():
    '''The NumPy print options the command line sets globally (fastldsc.util
    .set_print_options), here only for the summary text.'''
    with np.printoptions(linewidth=1000, precision=4):
        yield


# --------------------------------------------------------------------------
# h2
# --------------------------------------------------------------------------
def _flat(x):
    return np.asarray(x, dtype=np.float64).reshape(-1)


@dataclass
class H2Result(Result):
    """One h2 regression (`falconer ldsc --h2`).

    h2, h2_se: total observed-scale h2 (= sum of cat); intercept, intercept_se (the fixed
    value and NaN when constrained); ratio, ratio_se ((intercept - 1) / (mean chi^2 - 1),
    NaN when undefined or constrained); mean_chisq, lambda_gc; h2_liab, h2_liab_se (NaN
    without samp_prev / pop_prev).  Per annotation (k = len(names)): coef, coef_se (per-SNP
    h2 / N scale coefficient tau), coef_cov (k, k), cat, cat_se (h2 per annotation =
    M * coef), prop, prop_se (share of h2), enrichment (prop / M_prop), M_prop, M.
    Jackknife: delete_values (n_blocks,) of h2, part_delete_values (n_blocks, k) of coef,
    intercept_delete_values (n_blocks,) or None.  n_snp: SNPs in the regression (after the
    chi^2 filter); n_blocks; two_step (cutoff used, or None); chisq_max (used, or None);
    twostep_filtered (SNPs above the cutoff, or None).  fit: the regressions.Hsq object.

    table(): "h2", "intercept", "ratio" (free intercept only), "h2_liab" (with
    prevalences), "mean_chisq", "lambda_gc", and with k > 1 "h2[<name>]", "prop[<name>]",
    "enrichment[<name>]", "coef[<name>]" (the annotation name is the estimate's `label`, so
    an annotation called "liab" cannot be mistaken for "h2_liab")."""
    h2: float
    h2_se: float
    intercept: float
    intercept_se: float
    intercept_constrained: bool
    ratio: float
    ratio_se: float
    mean_chisq: float
    lambda_gc: float
    h2_liab: float
    h2_liab_se: float
    names: list
    M: np.ndarray
    coef: np.ndarray
    coef_se: np.ndarray
    coef_cov: np.ndarray
    cat: np.ndarray
    cat_se: np.ndarray
    prop: np.ndarray
    prop_se: np.ndarray
    enrichment: np.ndarray
    M_prop: np.ndarray
    delete_values: np.ndarray
    part_delete_values: np.ndarray
    intercept_delete_values: object
    n_snp: int
    n_blocks: int
    two_step: object
    chisq_max: object
    twostep_filtered: object
    fit: object = None
    _dict_exclude = ('delete_values', 'part_delete_values', 'intercept_delete_values', 'fit')

    def _params(self):
        yield 'h2', None, (), self.h2, self.h2_se
        yield 'intercept', None, (), self.intercept, self.intercept_se
        if not self.intercept_constrained:
            yield 'ratio', None, (), self.ratio, self.ratio_se
        if not math.isnan(self.h2_liab):
            yield 'h2_liab', None, (), self.h2_liab, self.h2_liab_se
        yield 'mean_chisq', None, (), self.mean_chisq, None
        yield 'lambda_gc', None, (), self.lambda_gc, None
        if len(self.names) > 1:
            for i, nm in enumerate(self.names):
                yield 'h2', nm, (), self.cat[i], self.cat_se[i]
                yield 'prop', nm, (), self.prop[i], self.prop_se[i]
                yield 'enrichment', nm, (), self.enrichment[i], None
                yield 'coef', nm, (), self.coef[i], self.coef_se[i]


def _h2_result(h, names, n_snp, two_step, chisq_max, P=None, K=None, messages=None,
               timing=None):
    reg = _fl('regressions')
    free = not h.constrain_intercept
    c = math.nan
    if P is not None and K is not None:
        c = reg.h2_obs_to_liab(1, P, K)
    return H2Result(
        h2=float(h.tot), h2_se=float(h.tot_se),
        intercept=as_float(h.intercept),
        intercept_se=as_float(h.intercept_se) if free else math.nan,
        intercept_constrained=not free,
        ratio=as_float(getattr(h, 'ratio', None)) if free else math.nan,
        ratio_se=as_float(getattr(h, 'ratio_se', None)) if free else math.nan,
        mean_chisq=float(h.mean_chisq), lambda_gc=as_float(h.lambda_gc),
        h2_liab=c * float(h.tot), h2_liab_se=c * float(h.tot_se),
        names=list(names), M=_flat(h.M),
        coef=_flat(h.coef), coef_se=_flat(h.coef_se), coef_cov=np.atleast_2d(h.coef_cov),
        cat=_flat(h.cat), cat_se=_flat(h.cat_se), prop=_flat(h.prop), prop_se=_flat(h.prop_se),
        enrichment=_flat(h.enrichment), M_prop=_flat(h.M_prop),
        delete_values=_flat(h.tot_delete_values), part_delete_values=np.asarray(h.part_delete_values),
        intercept_delete_values=_flat(h.intercept_delete_values) if free else None,
        n_snp=int(n_snp), n_blocks=int(h.n_blocks),
        two_step=two_step, chisq_max=chisq_max,
        twostep_filtered=None if h.twostep_filtered is None else int(h.twostep_filtered),
        fit=h, messages=list(messages or []), timing=dict(timing or {}))


def h2(z, N, ref, rows=None, *, n_blocks=200, intercept=None, two_step='auto',
       chisq_max='auto', samp_prev=None, pop_prev=None, n_threads=1, warn_small=True):
    """SNP heritability by LD Score regression (`falconer ldsc --h2`) on aligned arrays.

    z, N: Z scores and sample sizes, either (m,) arrays in the reference's SNP order, or
      aligned to `rows`; N may be a scalar.  Non-finite values drop the SNP.
    ref: an LDSCReference.
    rows: the reference rows the trait has (indices or an (m,) boolean mask); None = all.
      SNPs are used in ascending row order, which defines the jackknife blocks.
    n_blocks: jackknife blocks (--n-blocks).  intercept: None (free) or the value to fix
      it at (--intercept-h2; --no-intercept is intercept=1).
    two_step, chisq_max: a number, None (off) or 'auto' (the command line's default rule;
      see the module docstring).
    samp_prev, pop_prev: sample and population prevalence for the liability scale
      (--samp-prev / --pop-prev).
    n_threads: threads (None: leave the process settings).
    warn_small: add the command line's "number of SNPs less than 200k" warning to `messages`
      when fewer than 200k SNPs are used (default); False leaves the line out.

    Returns an H2Result (see its docstring for the fields)."""
    S = _fl('sumstats')
    n_blocks = _check_blocks(n_blocks)
    if (samp_prev is None) != (pop_prev is None):
        raise ValueError('Must set both or neither of samp_prev and pop_prev.')
    msgs = []
    t0 = time.perf_counter()
    pos, (Z, Nv) = _select(ref, rows, (z, N), msgs, warn_small)
    lines = _Lines(msgs)
    with _threads(n_threads):
        h = S.fit_h2(ref, pos, Z, Nv, n_blocks, None if intercept is None else float(intercept),
                     two_step, chisq_max, lines)
    with _print_options():
        msgs.extend(_summary_lines(h.summary(ref.cnames, P=samp_prev, K=pop_prev)))
    return _h2_result(h, ref.cnames, h.n_snp, h.two_step, h.chisq_max, samp_prev, pop_prev,
                      msgs, {'regression': time.perf_counter() - t0})


def _prepare_batch(ref, rows, Z, N):
    '''Validate rows and reference masks ONCE for a (m, T) / (n_rows, T) batch of traits.'''
    m = ref.m
    if rows is None:
        pos0 = np.arange(m, dtype=np.int64)
        order = None
        n_rows = m
    else:
        r = np.asarray(rows)
        if r.dtype == bool:
            if len(r) != m:
                raise ValueError('a boolean rows must have one entry per reference SNP (%d)' % m)
            pos0, order = np.nonzero(r)[0].astype(np.int64), None
            n_rows = len(pos0)
        else:
            pos0 = r.astype(np.int64).reshape(-1)
            if pos0.size and (pos0.min() < 0 or pos0.max() >= m):
                raise ValueError('rows out of bounds')
            order = None
            if len(pos0) > 1 and not (pos0[1:] > pos0[:-1]).all():
                order = np.argsort(pos0, kind='stable')
                pos0 = pos0[order]
                if (pos0[1:] == pos0[:-1]).any():
                    raise ValueError('rows must not repeat a SNP')
            n_rows = len(r)
    Z = np.asarray(Z, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[:, None]
    if Z.ndim != 2:
        raise ValueError('Z must be (m, T) or (n_rows, T)')
    T = Z.shape[1]
    if Z.shape[0] == m:
        Zb = Z[pos0]
    elif rows is not None and Z.shape[0] == n_rows:
        Zb = Z if order is None else Z[order]
    else:
        raise ValueError('Z must have m = %d rows (or match rows)' % m)
    Na = np.asarray(N, dtype=np.float64)
    if Na.ndim == 0:
        Nb = np.broadcast_to(Na, (len(pos0), T))
    elif Na.ndim == 1 and len(Na) == T and (len(pos0) != T or m != T):
        Nb = np.broadcast_to(Na[None, :], (len(pos0), T))
    elif Na.ndim == 1 and len(Na) == m:
        Nb = np.broadcast_to(Na[pos0, None], (len(pos0), T))
    elif Na.ndim == 1 and rows is not None and len(Na) == n_rows:
        nv = Na if order is None else Na[order]
        Nb = np.broadcast_to(nv[:, None], (len(pos0), T))
    elif Na.ndim == 2 and Na.shape[1] == T:
        if Na.shape[0] == m:
            Nb = Na[pos0]
        elif rows is not None and Na.shape[0] == n_rows:
            Nb = Na if order is None else Na[order]
        else:
            raise ValueError('N shape %s does not match Z shape %s' % (Na.shape, Z.shape))
    else:
        raise ValueError('N must be a scalar, (T,), (m,), or (m, T)')
    ref_ok = ref.has_ld[pos0] & ref.has_w[pos0]
    if not ref_ok.any():
        raise ValueError('After merging with reference panel LD and weights, 0 SNPs remain.')
    if not ref_ok.all():
        pos0 = pos0[ref_ok]
        Zb = Zb[ref_ok]
        Nb = Nb[ref_ok]
    return np.ascontiguousarray(pos0), Zb, Nb


def _per_trait_arg(val, T, name):
    if val is None or isinstance(val, (int, float, np.number)):
        return [val] * T
    seq = list(val)
    if len(seq) != T:
        raise ValueError('%s must be a scalar or have length %d' % (name, T))
    return seq


def h2_batch(Z, N, ref, rows=None, *, n_blocks=200, intercept=None, two_step='auto',
             chisq_max='auto', samp_prev=None, pop_prev=None, n_threads=1, warn_small=True):
    """Batched SNP heritability / partitioned S-LDSC for T traits sharing one LDSCReference.

    Z: (m, T) or (n_rows, T) matrix of Z scores.
    N: scalar, (T,), (m,), or (m, T) sample sizes.
    ref: an LDSCReference, validated and traversed once across all traits.
    intercept, samp_prev, pop_prev: None, scalar, or length-T sequence.

    For partitioned S-LDSC (ref.n_annot > 1 with old_weights), traits sharing the same
    retained SNP set share a single cache-blocked pass over ref.X via block_values_ref_batch.
    Returns a list of T H2Result objects, numerically identical to calling h2() per trait."""
    S = _fl('sumstats')
    reg = _fl('regressions')
    n_blocks = _check_blocks(n_blocks)
    t0 = time.perf_counter()
    pos0, Zb, Nb = _prepare_batch(ref, rows, Z, N)
    T = Zb.shape[1]
    icpts = [None if v is None else float(v) for v in _per_trait_arg(intercept, T, 'intercept')]
    sp_list = _per_trait_arg(samp_prev, T, 'samp_prev')
    pp_list = _per_trait_arg(pop_prev, T, 'pop_prev')
    for sp, pp in zip(sp_list, pp_list):
        if (sp is None) != (pp is None):
            raise ValueError('Must set both or neither of samp_prev and pop_prev.')

    results = [None] * T
    # Prepare per-trait filtered arrays and group partitioned old_weights traits sharing pos
    n_annot = ref.n_annot
    groups = {}
    fallback = []
    with _threads(n_threads):
        for t in range(T):
            zt = np.ascontiguousarray(Zb[:, t], dtype=np.float64)
            nt = np.ascontiguousarray(Nb[:, t], dtype=np.float64)
            ok = np.isfinite(zt) & np.isfinite(nt)
            pos = pos0 if ok.all() else np.ascontiguousarray(pos0[ok])
            if not ok.all():
                zt, nt = np.ascontiguousarray(zt[ok]), np.ascontiguousarray(nt[ok])
            if len(pos) == 0:
                raise ValueError('Trait %d: no finite SNPs remain after merging with reference.' % t)
            msgs = []
            if warn_small and len(pos) < 200000:
                msgs.append('WARNING: number of SNPs less than 200k; this is almost always bad.')
            nb_eff = min(len(pos), n_blocks)
            ts = two_step
            cm = chisq_max
            if n_annot > 1:
                if ts == 'auto':
                    ts = None
                if cm == 'auto':
                    cm = max(0.001 * nt.max(), 80.0)
                chisq = zt ** 2
                if cm is not None:
                    ii = chisq < cm
                    msgs.append('Removed {M} SNPs with chi^2 > {C} ({N} SNPs remain)'.format(
                        C=cm, N=int(np.sum(ii)), M=len(pos) - int(np.sum(ii))))
                    if not ii.all():
                        pos = np.ascontiguousarray(pos[ii])
                        nt = np.ascontiguousarray(nt[ii])
                        chisq = np.ascontiguousarray(chisq[ii])
                        zt = np.ascontiguousarray(zt[ii])
                if ts is None:
                    key = (pos.tobytes(), nb_eff, icpts[t] is None)
                    groups.setdefault(key, []).append((t, pos, chisq, nt, nb_eff, icpts[t], cm, msgs))
                else:
                    fallback.append((t, pos, zt, nt, icpts[t], msgs))
            else:
                fallback.append((t, pos, zt, nt, icpts[t], msgs))

        # Shared-pass batched partitioned S-LDSC for each group with identical pos & separators
        M_annot = ref.M_annot
        M_tot = float(np.sum(M_annot))
        for key, items in groups.items():
            pos = items[0][1]
            nb_eff = items[0][4]
            add_icpt = items[0][5] is None
            rows_arg = S._rows_or_none(ref, pos)
            w_pos = ref.w[pos]
            x_tot = ref.x_tot[pos]
            sep = reg.get_separators(len(pos), nb_eff)
            N_list, Nbar_list, wn_list, yp_list = [], [], [], []
            with np.errstate(divide='raise', invalid='raise'):
                for t, _, chisq, nt, _, icpt, _, _ in items:
                    tot_agg = reg.Hsq.aggregate(chisq, x_tot, nt, M_tot, icpt)
                    init_w = reg.hsq_weights(x_tot, w_pos, nt, M_tot, tot_agg,
                                             reg.Hsq.__null_intercept__ if icpt is None else icpt)
                    Nbar = np.mean(nt)
                    wn = reg._wnorm(np.sqrt(init_w))
                    yp = chisq if icpt is None else (chisq - icpt)
                    N_list.append(nt)
                    Nbar_list.append(Nbar)
                    wn_list.append(wn)
                    yp_list.append(yp)
                if len(items) > 1:
                    xty_all, xtx_all = reg.block_values_ref_batch(
                        ref.X, rows_arg, N_list, Nbar_list, wn_list, yp_list, add_icpt, sep)
                else:
                    xty0, xtx0 = reg.block_values_ref(
                        ref.X, rows_arg, None, N_list[0], Nbar_list[0], wn_list[0],
                        yp_list[0], add_icpt, sep)
                    xty_all, xtx_all = [xty0], [xtx0]
                for idx_i, (t, _, chisq, nt, _, icpt, cm, msgs) in enumerate(items):
                    h = reg.Hsq.__new__(reg.Hsq)
                    h.n_annot = n_annot
                    h.constrain_intercept = icpt is not None
                    h.intercept = icpt
                    if h.constrain_intercept:
                        h.intercept_se = 'NA'
                    h.n_blocks = nb_eff
                    h.twostep_filtered = None
                    jk = reg.jknife_from_blocks(xty_all[idx_i], xtx_all[idx_i], sep)
                    h._finish(jk, M_annot, M_tot, Nbar_list[idx_i])
                    h._summarize(chisq)
                    h.n_snp, h.two_step, h.chisq_max = len(pos), None, cm
                    with _print_options():
                        msgs.extend(_summary_lines(h.summary(ref.cnames, P=sp_list[t], K=pp_list[t])))
                    results[t] = _h2_result(h, ref.cnames, h.n_snp, h.two_step, h.chisq_max,
                                            sp_list[t], pp_list[t], msgs,
                                            {'regression': time.perf_counter() - t0})

        # Fallback (1-D fast C path or custom two_step)
        for t, pos, zt, nt, icpt, msgs in fallback:
            t1 = time.perf_counter()
            lines = _Lines(msgs)
            h = S.fit_h2(ref, pos, zt, nt, n_blocks, icpt, two_step, chisq_max, lines)
            with _print_options():
                msgs.extend(_summary_lines(h.summary(ref.cnames, P=sp_list[t], K=pp_list[t])))
            results[t] = _h2_result(h, ref.cnames, h.n_snp, h.two_step, h.chisq_max,
                                    sp_list[t], pp_list[t], msgs,
                                    {'regression': time.perf_counter() - t1})
    return results


def rg_batch(Z, N, ref, rows=None, *, pairs=None, n_blocks=200, intercepts=None,
             two_step='auto', chisq_max=None, n_threads=1, warn_small=True):
    """Batched genetic correlation across pairs of traits sharing one LDSCReference and
    one shared per-trait h2 cache.

    Z: (m, T) or (n_rows, T) matrix of sign-aligned Z scores.
    N: scalar, (T,), (m,), or (m, T) sample sizes.
    pairs: None for all pairs (i, j) with 0 <= i < j < T, or an iterable of (i, j) tuples.
    intercepts: None (all free), a 3-tuple (h2_1, h2_2, gcov) applied to every pair,
      or a list of 3-tuples (one per pair).

    Returns a list of RGResult objects (one per pair), numerically identical to rg()."""
    S = _fl('sumstats')
    n_blocks = _check_blocks(n_blocks)
    if two_step == 'auto':
        two_step = None
    if chisq_max == 'auto':
        chisq_max = None
    pos0, Zb, Nb = _prepare_batch(ref, rows, Z, N)
    T = Zb.shape[1]
    if pairs is None:
        pair_list = [(i, j) for i in range(T) for j in range(i + 1, T)]
    else:
        pair_list = [(int(i), int(j)) for i, j in pairs]
        for i, j in pair_list:
            if not (0 <= i < T and 0 <= j < T):
                raise ValueError('pair (%d, %d) out of bounds for %d traits' % (i, j, T))
    if intercepts is None:
        icpt_list = [(None, None, None)] * len(pair_list)
    elif len(intercepts) == 3 and not (len(pair_list) > 0 and isinstance(intercepts[0], (tuple, list))):
        ic = tuple(None if v is None else float(v) for v in intercepts)
        icpt_list = [ic] * len(pair_list)
    else:
        if len(intercepts) != len(pair_list):
            raise ValueError('intercepts must be a 3-tuple or match len(pairs)')
        icpt_list = [tuple(None if v is None else float(v) for v in x) for x in intercepts]

    finite = np.isfinite(Zb) & np.isfinite(Nb)
    h2_cache = {}
    out = []
    with _threads(n_threads):
        for (i, j), ic in zip(pair_list, icpt_list):
            t0 = time.perf_counter()
            ok = finite[:, i] & finite[:, j]
            if not ok.any():
                raise ValueError('Pair (%d, %d): 0 SNPs remain with finite values.' % (i, j))
            if ok.all():
                pos = pos0
                z1, n1 = np.ascontiguousarray(Zb[:, i]), np.ascontiguousarray(Nb[:, i])
                z2, n2 = np.ascontiguousarray(Zb[:, j]), np.ascontiguousarray(Nb[:, j])
            else:
                pos = np.ascontiguousarray(pos0[ok])
                z1, n1 = np.ascontiguousarray(Zb[ok, i]), np.ascontiguousarray(Nb[ok, i])
                z2, n2 = np.ascontiguousarray(Zb[ok, j]), np.ascontiguousarray(Nb[ok, j])
            msgs = []
            if warn_small and len(pos) < 200000:
                msgs.append('WARNING: number of SNPs less than 200k; this is almost always bad.')
            if two_step is not None:
                msgs.append('Using two-step estimator with cutoff at {M}.'.format(M=two_step))
            r = S.fit_rg(ref, pos, z1, n1, z2, n2, ic, n_blocks, two_step, chisq_max,
                         h2_cache, (i, j))
            n_snp = int(r.n_snp)
            nb = int(r.gencov.n_blocks)
            with _print_options():
                for title, text in (('Heritability of phenotype 1', r.hsq1.summary(ref.cnames)),
                                    ('Heritability of phenotype 2', r.hsq2.summary(ref.cnames)),
                                    ('Genetic Covariance', r.gencov.summary(ref.cnames)),
                                    ('Genetic Correlation', r.summary())):
                    msgs.extend(['', title, '-' * len(title)] + _summary_lines(text))
            g = r.gencov
            gfree = not g.constrain_intercept
            rgv = as_float(r.rg_ratio)
            out.append(RGResult(
                rg=rgv, rg_se=as_float(r.rg_se), z=as_float(r.z), p=as_float(r.p),
                out_of_bounds=bool(abs(rgv) > 1.2) if not math.isnan(rgv) else False,
                h2_out_of_bounds=bool(r._negative_hsq),
                gencov=float(g.tot), gencov_se=float(g.tot_se),
                gencov_intercept=as_float(g.intercept),
                gencov_intercept_se=as_float(g.intercept_se) if gfree else math.nan,
                gencov_intercept_constrained=not gfree, mean_z1z2=float(g.mean_z1z2),
                h2_1=_h2_result(r.hsq1, ref.cnames, n_snp, two_step, chisq_max),
                h2_2=_h2_result(r.hsq2, ref.cnames, n_snp, two_step, chisq_max),
                gencov_delete_values=_flat(g.tot_delete_values),
                n_snp=n_snp, n_blocks=nb, two_step=two_step, chisq_max=chisq_max, fit=r,
                messages=msgs, timing={'regression': time.perf_counter() - t0}))
    return out


# --------------------------------------------------------------------------
# rg
# --------------------------------------------------------------------------
@dataclass
class RGResult(Result):
    """One genetic-correlation analysis (`falconer ldsc --rg` for one pair).

    rg, rg_se, z, p: NaN when an h2 is <= 0 (h2_out_of_bounds).  out_of_bounds: |rg| > 1.2,
    the rule under which the command line prints "nan (rg out of bounds)"; here rg keeps
    its value and the flag says so.  gencov, gencov_se, gencov_intercept,
    gencov_intercept_se (the fixed value and NaN when constrained), mean_z1z2.  h2_1, h2_2:
    H2Result of each trait as fitted inside rg (same SNPs, rg's estimator settings).
    gencov_delete_values (n_blocks,).  n_snp, n_blocks, two_step, chisq_max as used.
    fit: the regressions.RG object.

    table(): "rg", "gencov", "gencov_intercept", "h2_1", "h2_1_intercept", "h2_2",
    "h2_2_intercept"."""
    rg: float
    rg_se: float
    z: float
    p: float
    out_of_bounds: bool
    h2_out_of_bounds: bool
    gencov: float
    gencov_se: float
    gencov_intercept: float
    gencov_intercept_se: float
    gencov_intercept_constrained: bool
    mean_z1z2: float
    h2_1: H2Result
    h2_2: H2Result
    gencov_delete_values: np.ndarray
    n_snp: int
    n_blocks: int
    two_step: object
    chisq_max: object
    fit: object = None
    _dict_exclude = ('gencov_delete_values', 'fit')

    def _params(self):
        yield 'rg', None, (), self.rg, self.rg_se
        yield 'gencov', None, (), self.gencov, self.gencov_se
        yield 'gencov_intercept', None, (), self.gencov_intercept, self.gencov_intercept_se
        for k, h in (('h2_1', self.h2_1), ('h2_2', self.h2_2)):
            yield k, None, (), h.h2, h.h2_se
            yield k + '_intercept', None, (), h.intercept, h.intercept_se


def rg(z1, N1, z2, N2, ref, rows=None, *, n_blocks=200, intercepts=(None, None, None),
       two_step='auto', chisq_max=None, h2_cache=None, keys=None, n_threads=1, warn_small=True):
    """Genetic correlation by LD Score regression (`falconer ldsc --rg`) on aligned arrays.

    z1, N1, z2, N2: as z, N of h2(); z2 must count the same allele as z1 (no allele
      check).  A SNP is used when all four values are finite.
    ref, rows: as for h2().
    intercepts: (h2 intercept of trait 1, of trait 2, gencov intercept); None = free.
      --no-intercept is (1, 1, 0), which is right only when the two samples do not overlap
      and nothing confounds the statistics.  The genetic covariance intercept is the
      phenotypic correlation times N_s / sqrt(N1 N2), N_s being the number of individuals
      in both samples, so 0 is right only for samples with no overlap; the two h2
      intercepts are 1 only without confounding (such as stratification or cryptic
      relatedness).  With overlapping samples leave the gencov intercept free (None) or
      fix it at that value.
    two_step: a cutoff, None, or 'auto' = None (the command line uses the two-step
      estimator for --rg only when --two-step is given).
    chisq_max: None (default) or c: drops SNPs with z1^2 z2^2 >= c^2.
    h2_cache, keys: a dict and one hashable per trait (e.g. trait indices): reuses each
      trait's h2 fit across pairs on the same SNPs and settings (--rg-all-pairs does this).
    n_threads: threads (None: leave the process settings).
    warn_small: as for h2().

    Returns an RGResult (see its docstring for the fields)."""
    S = _fl('sumstats')
    n_blocks = _check_blocks(n_blocks)
    if two_step == 'auto':
        two_step = None
    if chisq_max == 'auto':
        chisq_max = None
    intercepts = tuple(None if v is None else float(v) for v in intercepts)
    if len(intercepts) != 3:
        raise ValueError('intercepts must be (h2 intercept 1, h2 intercept 2, gencov intercept)')
    if h2_cache is not None and (keys is None or len(keys) != 2):
        raise ValueError('h2_cache needs keys: one hashable per trait')
    msgs = []
    t0 = time.perf_counter()
    pos, (Z1, Nv1, Z2, Nv2) = _select(ref, rows, (z1, N1, z2, N2), msgs, warn_small)
    if two_step is not None:
        msgs.append('Using two-step estimator with cutoff at {M}.'.format(M=two_step))
    with _threads(n_threads):
        r = S.fit_rg(ref, pos, Z1, Nv1, Z2, Nv2, intercepts, n_blocks, two_step, chisq_max,
                     h2_cache, keys)
    n_snp = int(r.n_snp)
    nb = int(r.gencov.n_blocks)
    with _print_options():
        for title, text in (('Heritability of phenotype 1', r.hsq1.summary(ref.cnames)),
                            ('Heritability of phenotype 2', r.hsq2.summary(ref.cnames)),
                            ('Genetic Covariance', r.gencov.summary(ref.cnames)),
                            ('Genetic Correlation', r.summary())):
            msgs.extend(['', title, '-' * len(title)] + _summary_lines(text))
    g = r.gencov
    gfree = not g.constrain_intercept
    rgv = as_float(r.rg_ratio)
    timing = {'regression': time.perf_counter() - t0}
    return RGResult(
        rg=rgv, rg_se=as_float(r.rg_se), z=as_float(r.z), p=as_float(r.p),
        out_of_bounds=bool(abs(rgv) > 1.2) if not math.isnan(rgv) else False,
        h2_out_of_bounds=bool(r._negative_hsq),
        gencov=float(g.tot), gencov_se=float(g.tot_se),
        gencov_intercept=as_float(g.intercept),
        gencov_intercept_se=as_float(g.intercept_se) if gfree else math.nan,
        gencov_intercept_constrained=not gfree, mean_z1z2=float(g.mean_z1z2),
        h2_1=_h2_result(r.hsq1, ref.cnames, n_snp, two_step, chisq_max),
        h2_2=_h2_result(r.hsq2, ref.cnames, n_snp, two_step, chisq_max),
        gencov_delete_values=_flat(g.tot_delete_values),
        n_snp=n_snp, n_blocks=nb, two_step=two_step, chisq_max=chisq_max, fit=r,
        messages=msgs, timing=timing)
