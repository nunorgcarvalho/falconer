"""PRS-CS (Ge et al., Nat Commun 2019) on arrays held in memory: LD blocks and marginal
effects in, posterior effect sizes out, with no files.  The numerics are fastprscs's (the
`falconer prscs` command), so for the same inputs and seed the posterior means are the
command's, which are the reference implementation's.

    from falconer import prscs
    with prscs.ld_from_blocks(blocks) as ld:               # once per LD panel
        bm = prscs.standardized_marginal(beta=bhat, se=se, n=N)
        res = prscs.fit(ld, bm, N, seed=1, maf=ref_freq)   # per trait / replicate
    score = G_target @ res.beta_per_allele

Conventions the caller (a simulator, say) must match
----------------------------------------------------
* **Marginal effects.**  PRS-CS takes the *standardized* marginal effect of every SNP,
  `beta_mrg = beta / se / sqrt(N)` (that is z / sqrt(N)), where `beta` is the GWAS
  per-allele effect (log odds ratio for a case-control trait), `se` its standard error and
  `N` the GWAS sample size; from P values, `sign(beta) * |ndtri(P/2)| / sqrt(N)`.  It is
  close to the marginal correlation of the trait with the standardized genotype, i.e. the
  per-SD effect on a phenotype of variance 1.  `standardized_marginal()` computes it.
* **Order and orientation.**  `beta_mrg[j]` pairs *by position* with row and column j of
  the LD blocks laid end to end (the SNPs of the first block in its row order, then the
  second block's, ...).  There are no SNP ids.  The sign of `beta_mrg[j]` and the signs of
  row and column j of its block must refer to the same counted allele: for a SNP whose
  allele is flipped in one of the two, negate its marginal effect or its row and column of
  the block.
* **LD blocks.**  Correlation matrices (unit diagonal) of the genotypes of a reference
  panel, one per approximately independent region; LD between blocks is ignored.  They may
  be rank-deficient (more SNPs than panel individuals): with `psd=True`, the default,
  `ld_from_blocks` applies PRS-CS's projection (R + V'SV)/2.
* **Output scale.**  `beta_std` is the posterior mean effect per standardized genotype, on
  the scale of `beta_mrg` (phenotype variance 1).  The per-allele weight is
  `beta_std / sqrt(2 f (1 - f))`, the genotype SD under Hardy-Weinberg equilibrium for allele
  frequency f in the LD reference panel (the command uses the panel's frequency; f and 1 - f
  give the same scale).  If the blocks were computed from genotypes standardized by their
  empirical SD s, use `beta_std / s` instead (`per_allele(beta_std, sd=s)`).  A score is then
  `sum_j g_ij w_j`, with g_ij the count of the allele the effects refer to; centering the
  genotypes only shifts every score by the same constant.
* **Chromosomes.**  The command fits each chromosome separately, with its own global
  shrinkage phi and residual variance sigma.  To reproduce that, pass one LD object per
  chromosome (a list); `fit` then runs one chain per (LD object, trait, phi) in one pass.  A
  single LD object holding the blocks of several chromosomes shares phi and sigma among them.
* **Random numbers.**  Each chain draws from `np.random.RandomState(seed)` (NumPy's legacy
  MT19937), like PRS-CS; every chain of a call starts from the same seed, as in the command.
  `seed=None` is not reproducible.  Results do not depend on `n_threads`, nor on the BLAS
  thread settings of the calling program.

Threads: `n_threads` is the size of the kernel's own thread pool (it runs chains and LD
blocks in parallel).  BLAS is limited to one thread while the kernel works, because PRS-CS's
numbers are only reproducible that way, and the caller's previous BLAS limits are restored
when the call returns.

The tool package is imported lazily, so `import falconer` stays light.
"""
import math
import numbers
import time
import warnings
from dataclasses import dataclass

import numpy as np

from ._tools import import_tool
from .results import Result

__all__ = ['ld_from_blocks', 'ld_from_ref', 'standardized_marginal', 'per_allele', 'fit', 'PrscsResult']


def _tool(sub):
    return import_tool('fastprscs', sub)


def _int(name, x, lo):
    if isinstance(x, bool) or not isinstance(x, numbers.Integral):
        raise ValueError('%s must be an integer, got %r' % (name, x))
    if x < lo:
        raise ValueError('%s must be >= %d, got %d' % (name, lo, x))
    return int(x)


def _positive(name, x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError('%s must be a number, got %r' % (name, x)) from None
    if not (math.isfinite(v) and v > 0):
        raise ValueError('%s must be finite and > 0, got %r' % (name, x))
    return v


def ld_from_blocks(blocks, psd=True, svd_fallback=True, n_threads=1, psd_method='eigh',
                   ld_var_keep=1.0):
    """LD blocks held in memory -> the sampler's LD object (fastprscs.mcmc.LD).

    blocks: a list of (m_b, m_b) correlation matrices (or one 2-D array for a single block),
        in the order and allele orientation of the marginal effects (see the module
        docstring).  They are copied; the caller's arrays are not modified.  Empty blocks
        are allowed and skipped.
    psd: apply PSD projection (Q_+ Lambda_+ Q_+', identical to (R + V'SV)/2 for symmetric R)
        to every block.  False uses the blocks as given.
    svd_fallback: when psd_method='svd' and LAPACK's gesdd does not converge, redo it with
        gesvd (with a RuntimeWarning); False raises LinAlgError there.
    n_threads: threads for the eigendecompositions / SVDs (the result does not depend on it).
    psd_method: 'eigh' (default; LAPACK dsyevd, retains exact positive factor B for Woodbury
        on rank-deficient blocks) or 'svd' (legacy PRS-CS dgesdd projection).
    ld_var_keep: fraction of positive eigenvalue variance retained in low-rank Woodbury
        factor B_r (default 1.0 = exact PSD; e.g. 0.995 retains 99.5% variance in B_r plus
        exact diagonal residual d_res = max(0, diag(D) - rowSums(B_r^2)) to preserve diag 1.0,
        cutting LD RAM 5-8x and accelerating full-rank panels via Woodbury).

    The object holds the blocks in memory shared with the kernel, can be reused for any
    number of traits, phi values and replicates on the same SNPs, and should be closed when
    done (`ld.close()`, or use it in a `with` block).  Attributes: `p` (number of SNPs),
    `blocks`, `sizes` (block sizes including empty ones), `ranks` (retained rank per block),
    `n_woodbury` (blocks using Woodbury), `nbytes` (retained LD memory in bytes),
    `svd_fallback_blocks`."""
    mcmc = _tool('mcmc')
    n_threads = _int('n_threads', n_threads, 1)
    if psd_method not in ('eigh', 'svd'):
        raise ValueError("psd_method must be 'eigh' or 'svd', got %r" % (psd_method,))
    ld_var_keep = _positive('ld_var_keep', ld_var_keep)
    if ld_var_keep > 1.0:
        raise ValueError('ld_var_keep must lie in (0, 1], got %r' % (ld_var_keep,))
    if ld_var_keep < 1.0 and (not psd or psd_method != 'eigh'):
        raise ValueError("ld_var_keep < 1.0 requires psd=True and psd_method='eigh'")
    if isinstance(blocks, np.ndarray) and blocks.ndim == 2:
        blocks = [blocks]
    if isinstance(blocks, (str, bytes)) or not hasattr(blocks, '__iter__'):
        raise ValueError('blocks must be a list of square matrices')
    out, pos, sizes = [], [], []
    for k, blk in enumerate(blocks):
        try:
            a = np.array(blk, dtype=np.float64, order='C', copy=True)
        except (TypeError, ValueError):
            raise ValueError('LD block %d is not a numeric matrix' % k) from None
        if a.ndim != 2 or a.shape[0] != a.shape[1]:
            raise ValueError('LD block %d is not a square matrix (shape %s)' % (k, a.shape))
        sizes.append(a.shape[0])
        if a.shape[0] == 0:
            continue
        if not np.isfinite(a).all():
            raise ValueError('LD block %d contains NaN or infinite values' % k)
        if not np.allclose(a, a.T, rtol=0.0, atol=1e-8):
            raise ValueError('LD block %d is not symmetric' % k)
        out.append(a)
        pos.append(k)
    if not out:
        raise ValueError('no LD block with any SNP')
    keep_dense = (ld_var_keep >= 1.0)
    fell, factors, dres, ranks = [], None, None, None
    if psd:
        fell_idx, factors, dres, ranks = mcmc.project_blocks(
            out, n_threads, bool(svd_fallback), method=psd_method,
            return_factors=True, return_dres=True, ld_var_keep=ld_var_keep,
            reconstruct_dense=keep_dense)
        fell = [pos[k] for k in fell_idx]
    if fell:
        warnings.warn('the SVD of LD block(s) %s did not converge with LAPACK gesdd (PRS-CS stops '
                      'there); gesvd was used instead' % ','.join(str(k) for k in sorted(fell)),
                      RuntimeWarning, stacklevel=2)
    ld = mcmc.LD(out, sizes, factors=factors, dres=dres, ranks=ranks, want_f32=True,
                 ld_var_keep=ld_var_keep, keep_dense=keep_dense)
    ld.svd_fallback_blocks = sorted(fell)
    return ld


def ld_from_ref(ref_dir, chroms, sst_dicts, *, n_threads=1, svd_fallback=True, psd_method='eigh',
                ld_var_keep=1.0):
    """Load HDF5 LD blocks ONCE per chromosome for one or many traits from a PRS-CS reference
    panel (`ref_dir`), returning a dict `{chrom: [LD, ...]}` aligned to `sst_dicts` (a list of
    `parse.parse_sumstats` dicts per chromosome, or `{chrom: [sst_dict, ...]}`).

    Traits sharing the same `(SNP, FLP)` share one in-memory `LD` object (zero duplicate HDF5
    reads or eigendecompositions); traits with differing SNP subsets still read each HDF5
    dataset from disk only once."""
    parse, mcmc = _tool('parse'), _tool('mcmc')
    n_threads = _int('n_threads', n_threads, 1)
    ld_var_keep = _positive('ld_var_keep', ld_var_keep)
    if ld_var_keep > 1.0:
        raise ValueError('ld_var_keep must lie in (0, 1], got %r' % (ld_var_keep,))
    chrom_list = [int(c) for c in chroms]
    ref = parse.Reference(ref_dir, chrom_list)
    reader = mcmc.LDReader(ref)
    out = {}
    for c in chrom_list:
        sds = sst_dicts[c] if isinstance(sst_dicts, dict) else sst_dicts
        if isinstance(sds, dict):
            sds = [sds]
        out[c] = reader.load_many(c, sds, n_threads=n_threads, svd_fallback=bool(svd_fallback),
                                  psd_method=psd_method, ld_var_keep=ld_var_keep)
    return out


def standardized_marginal(beta=None, se=None, p=None, n=None):
    """PRS-CS's standardized marginal effect: beta / se / sqrt(n), or, from P values,
    sign(beta) * |ndtri(p/2)| / sqrt(n) (P floored at 1e-323, as PRS-CS does).

    beta: per-allele GWAS effects (log odds ratios for a case-control trait), any shape;
    se or p (exactly one): same shape as beta; n: GWAS sample size, a scalar or an array
    that broadcasts against beta (for example one value per column of a (p, T) beta).
    The same arithmetic as the command's summary-statistics parser, so the values are
    bit-identical to the ones it passes to the sampler."""
    parse = _tool('parse')
    if beta is None:
        raise ValueError('beta is required')
    if (se is None) == (p is None):
        raise ValueError('give exactly one of se and p')
    if n is None:
        raise ValueError('n (the GWAS sample size) is required')
    beta = np.asarray(beta, dtype=np.float64)
    unc = np.asarray(se if p is None else p, dtype=np.float64)
    nn = np.asarray(n, dtype=np.float64)
    if unc.shape != beta.shape:
        raise ValueError('%s must have the shape of beta (%s), got %s'
                         % ('se' if p is None else 'p', beta.shape, unc.shape))
    try:
        np.broadcast_shapes(nn.shape, beta.shape)
    except ValueError:
        raise ValueError('n (shape %s) does not broadcast against beta (shape %s)'
                         % (nn.shape, beta.shape)) from None
    if not np.isfinite(beta).all():
        raise ValueError('beta contains NaN or infinite values')
    if not (np.isfinite(nn).all() and (nn > 0).all()):
        raise ValueError('n must be finite and > 0')
    if p is None:
        if not (np.isfinite(unc).all() and (unc > 0).all()):
            raise ValueError('se must be finite and > 0')
        return parse.std_effect(beta, unc, 'SE', nn if nn.ndim else float(nn))
    if not ((unc >= 0).all() and (unc <= 1).all()):
        raise ValueError('p must lie in [0, 1]')
    return parse.std_effect(beta, unc, 'P', nn if nn.ndim else float(nn))


def per_allele(beta_std, maf=None, sd=None):
    """Effects per standardized genotype -> per allele copy: beta_std / sqrt(2 maf (1 - maf))
    (the command's conversion, with the LD panel's allele frequency), or beta_std / sd for
    genotypes standardized by an empirical SD.  maf or sd: (p,) for the first axis of
    beta_std (further axes, traits or phi values, broadcast)."""
    if (maf is None) == (sd is None):
        raise ValueError('give exactly one of maf and sd')
    beta_std = np.asarray(beta_std, dtype=np.float64)
    if beta_std.ndim == 0:
        raise ValueError('beta_std must have one entry per SNP')
    v = np.asarray(maf if sd is None else sd, dtype=np.float64)
    if v.shape != beta_std.shape[:1]:
        raise ValueError('%s must have one value per SNP (%d), got shape %s'
                         % ('maf' if sd is None else 'sd', beta_std.shape[0], v.shape))
    if sd is None:
        if not ((v > 0).all() and (v < 1).all()):
            raise ValueError('maf must lie strictly between 0 and 1')
        scale = _tool('mcmc').allele_scale(v)
    else:
        if not (np.isfinite(v).all() and (v > 0).all()):
            raise ValueError('sd must be finite and > 0')
        scale = v
    return beta_std / scale.reshape(scale.shape + (1,) * (beta_std.ndim - 1))


@dataclass
class PrscsResult(Result):
    """Posterior of a PRS-CS fit (`fit`).

    Per-SNP arrays have the SNPs on the first axis (all LD objects laid end to end), then a
    trait axis if `beta_mrg` was 2-D, then a phi axis if `phi` was a list:
      beta_std         posterior mean effect per standardized genotype;
      beta_per_allele  the same per allele copy (when `maf` was given), else None;
      psi              posterior mean of the local shrinkage parameters;
      samples          posterior draws, with a last axis of draws (keep_samples=True), else None.
    Per-chain values have one axis per element of `chain_axes`, a subset of
    ('ld', 'trait', 'phi') (an 'ld' axis when `ld` was a list of LD objects), and are plain
    floats when it is empty:
      phi_est     global shrinkage parameter (posterior mean when learned, else the value given);
      sigma_est   residual variance (posterior mean, standardized phenotype).
    phi: the phi values run (None = learned); n: the GWAS sample size per trait.

    traits: the trait names (None without a trait axis); ld_names: one name per LD object
    (None for a single unnamed object).

    table() rows: param 'phi' and 'sigma' per chain, no SEs (see falconer.results).  The label
    holds the LD object's name (when `ld` was a list or ld_names was given) and, for a list of
    phi values, 'phi=<value>' ('phi=auto' when learned), joined by ','; the trait is in
    parentheses when beta_mrg was 2-D or traits was given.  For example 'phi', 'sigma(y2)',
    'phi[chr1]', 'sigma[chr1,phi=0.0001](height)'.
    diagnostics: stream, linalg, rng_exact, quad_exact, n_chains, n_kept, n_div, n_threads,
    gig_draws, gig_trials, svd_fallback_blocks.  timing: 'ld' (when blocks were given),
    'sampling', 'total' (seconds)."""
    beta_std: np.ndarray
    psi: np.ndarray
    phi_est: object
    sigma_est: object
    phi: list
    n: list
    chain_axes: tuple
    beta_per_allele: np.ndarray = None
    samples: np.ndarray = None
    traits: list = None
    ld_names: list = None

    _dict_exclude = ('beta_std', 'psi', 'beta_per_allele', 'samples')

    def _params(self):
        phi_est, sigma_est = np.asarray(self.phi_est), np.asarray(self.sigma_est)
        ld_names = self.ld_names or [None]
        for idx in np.ndindex(phi_est.shape):
            at = dict(zip(self.chain_axes, idx))
            parts = [ld_names[at.get('ld', 0)]]
            if 'phi' in at:
                ph = self.phi[at['phi']]
                parts.append('phi=' + ('auto' if ph is None else repr(float(ph))))
            parts = [str(x) for x in parts if x is not None]
            label = ','.join(parts) if parts else None
            traits = (self.traits[at.get('trait', 0)],) if self.traits else ()
            yield 'phi', label, traits, float(phi_est[idx]), None
            yield 'sigma', label, traits, float(sigma_est[idx]), None


def _as_ld_list(ld, mcmc):
    """-> (list of LD objects, has an 'ld' axis, owned by us)"""
    if isinstance(ld, mcmc.LD):
        return [ld], False, False
    if isinstance(ld, (list, tuple)) and ld and any(isinstance(x, mcmc.LD) for x in ld):
        if not all(isinstance(x, mcmc.LD) for x in ld):
            raise ValueError('ld: a list must hold either LD objects or LD blocks, not both')
        return list(ld), True, False
    return None, False, True


def fit(ld, beta_mrg, n, *, a=1.0, b=0.5, phi=None, n_iter=None, n_burnin=None, thin=5, seed=None,
        keep_samples=False, count_kept=False, linalg='fast', n_threads=1, maf=None, stream='auto',
        traits=None, ld_names=None, rao_blackwell='auto', legacy_rng=None, ld_var_keep=None,
        preset=None):
    """Run PRS-CS on aligned arrays; returns a PrscsResult.

    ld: an LD object from `ld_from_blocks` (reusable), a list of them (one chain per object:
        the command's per-chromosome fit, see the module docstring), or the blocks themselves
        (converted with ld_from_blocks(blocks, n_threads=n_threads, ld_var_keep=...) and
        released afterwards).
    beta_mrg: (p,) standardized marginal effects (`standardized_marginal`), or (p, T) for T
        traits, in the order and orientation of the LD blocks; p = total SNPs of `ld`.
    n: GWAS sample size, a scalar or one per trait.
    a, b: the Strawderman-Berger prior's parameters (PRS-CS defaults 1 and 0.5).
    phi: global shrinkage; None or 'auto' learns it from the data (PRS-CS's default), a
        number fixes it, a list runs every value (one chain per trait and value, one pass).
    n_iter, n_burnin, thin: MCMC length, burn-in and thinning (defaults 1000 / 500 / 5, or
        350 / 150 / 5 with preset='fast').
    preset: None / 'default' (1000/500 exact LD) or 'fast' (Rao-Blackwellized short-chain
        preset: n_iter=350, n_burnin=150, rao_blackwell=True, and ld_var_keep=0.995 when
        raw LD blocks are passed).
    ld_var_keep: forwarded to `ld_from_blocks` when raw LD blocks are passed (default 1.0,
        or 0.995 under preset='fast').
    seed: integer seed of every chain's RandomState (None: not reproducible).
    keep_samples: also return the posterior draws (memory p x draws per chain).
    count_kept: divide posterior means by the number of retained draws instead of PRS-CS's
        int((n_iter - n_burnin) / thin), which differs when thin does not divide both
        (required with keep_samples in that case).
    linalg: 'fast' (blocked Cholesky / Woodbury; the command's default) or 'exact' (PRS-CS's
        own LAPACK calls; requires ld_var_keep=1.0).
    n_threads: the kernel's threads (chains and blocks in parallel); results do not depend on it.
    maf: (p,) allele frequencies in the LD panel, for `beta_per_allele`.
    stream: where normal and gamma variates are drawn: 'auto', 'c' or 'numpy' (as --stream).
    traits: distinct names of the traits, the labels of table() (default 'y1', 'y2', ... when
        beta_mrg is 2-D, none when it is 1-D).
    ld_names: distinct names of the LD objects (default '1', '2', ... for a list, none for a
        single object); a single object may be named by a string.

    Raises ValueError for bad arguments and LinAlgError (a ValueError) if a block's Cholesky
    factorization fails during sampling."""
    t_all = time.time()
    mcmc, kernel = _tool('mcmc'), _tool('kernel')

    # ---- arguments ---------------------------------------------------------------------------
    if preset not in (None, 'default', 'fast'):
        raise ValueError("preset must be None, 'default', or 'fast', got %r" % (preset,))
    if preset == 'fast':
        if n_iter is None:
            n_iter = 350
        if n_burnin is None:
            n_burnin = 150
        if rao_blackwell == 'auto':
            rao_blackwell = True
        if ld_var_keep is None:
            ld_var_keep = 0.995
    else:
        if n_iter is None:
            n_iter = 1000
        if n_burnin is None:
            n_burnin = 500
        if ld_var_keep is None:
            ld_var_keep = 1.0
    a, b = _positive('a', a), _positive('b', b)
    n_iter = _int('n_iter', n_iter, 1)
    n_burnin = _int('n_burnin', n_burnin, 0)
    thin = _int('thin', thin, 1)
    n_threads = _int('n_threads', n_threads, 1)
    if n_burnin >= n_iter:
        raise ValueError('n_burnin (%d) must be smaller than n_iter (%d)' % (n_burnin, n_iter))
    n_kept = len(range((n_burnin // thin + 1) * thin, n_iter + 1, thin))
    n_pst = (n_iter - n_burnin) // thin
    if n_kept == 0:
        raise ValueError('no iteration after burn-in is kept (n_iter=%d, n_burnin=%d, thin=%d)'
                         % (n_iter, n_burnin, thin))
    if not count_kept and n_pst == 0:
        raise ValueError('int((n_iter - n_burnin) / thin) is 0, PRS-CS would divide by zero; '
                         'use count_kept=True or a longer chain')
    if keep_samples and not count_kept and n_kept != n_pst:
        raise ValueError('keep_samples: %d draws qualify but PRS-CS keeps int((n_iter - n_burnin) / thin) '
                         '= %d; use count_kept=True' % (n_kept, n_pst))
    if seed is not None:
        seed = _int('seed', seed, 0)
        if seed >= 2 ** 32:
            raise ValueError('seed must be below 2**32')
    if linalg not in ('fast', 'exact'):
        raise ValueError("linalg must be 'fast' or 'exact', got %r" % (linalg,))
    if stream not in ('auto', 'c', 'numpy'):
        raise ValueError("stream must be 'auto', 'c' or 'numpy', got %r" % (stream,))
    has_k = isinstance(phi, (list, tuple, np.ndarray))
    phis = []
    for x in (list(phi) if has_k else [phi]):
        if x is None or (isinstance(x, str) and x.lower() == 'auto'):
            phis.append(None)
        else:
            phis.append(_positive('phi', x))
    if not phis:
        raise ValueError('phi: empty list')

    groups, has_g, own = _as_ld_list(ld, mcmc)
    timing = {}
    if own:
        t0 = time.time()
        groups = [ld_from_blocks(ld, n_threads=n_threads, ld_var_keep=ld_var_keep)]
        timing['ld'] = time.time() - t0
    chains = []
    try:
        for g in groups:
            if g.blocks is None:
                raise ValueError('ld: the LD object has been closed')
        p = sum(g.p for g in groups)
        beta = np.asarray(beta_mrg, dtype=np.float64)
        if beta.ndim not in (1, 2):
            raise ValueError('beta_mrg must be (p,) or (p, T), got shape %s' % (beta.shape,))
        has_t = beta.ndim == 2
        B = beta.reshape(beta.shape[0], -1)
        if B.shape[0] != p:
            raise ValueError('beta_mrg has %d SNPs but the LD blocks have %d' % (B.shape[0], p))
        T = B.shape[1]
        if T == 0:
            raise ValueError('beta_mrg has no trait')
        if not np.isfinite(B).all():
            raise ValueError('beta_mrg contains NaN or infinite values')
        nn = np.asarray(n, dtype=np.float64)
        if nn.ndim == 0:
            ns = [float(nn)] * T
        elif nn.ndim == 1 and has_t and len(nn) == T:
            ns = [float(x) for x in nn]
        else:
            raise ValueError('n must be a scalar or have one value per trait (%d), got shape %s'
                             % (T, nn.shape))
        ns = [_positive('n', x) for x in ns]
        if traits is not None:
            traits = [traits] if isinstance(traits, str) else [str(t) for t in traits]
            if len(traits) != T or len(set(traits)) != T:
                raise ValueError('traits: %d distinct names needed, got %r' % (T, traits))
        elif has_t:
            traits = ['y%d' % (t + 1) for t in range(T)]
        if ld_names is not None:
            ld_names = [ld_names] if isinstance(ld_names, str) else [str(x) for x in ld_names]
            if len(ld_names) != len(groups) or len(set(ld_names)) != len(ld_names):
                raise ValueError('ld_names: %d distinct names needed, got %r' % (len(groups), ld_names))
        elif has_g:
            ld_names = ['%d' % (g + 1) for g in range(len(groups))]
        if maf is not None:
            maf = np.asarray(maf, dtype=np.float64)
            if maf.shape != (p,):
                raise ValueError('maf must have one value per SNP (%d), got shape %s' % (p, maf.shape))
            if not ((maf > 0).all() and (maf < 1).all()):
                raise ValueError('maf must lie strictly between 0 and 1')

        # ---- one chain per (LD object, trait, phi) ----------------------------------------------
        G, K = len(groups), len(phis)
        offs = np.concatenate([[0], np.cumsum([g.p for g in groups])]).astype(int)
        for gi, g in enumerate(groups):
            for t in range(T):
                for k, ph in enumerate(phis):
                    label = 'ld%d trait%d phi=%s' % (gi + 1, t + 1, 'auto' if ph is None else '%g' % ph)
                    chains.append(mcmc.Chain(g, B[offs[gi]:offs[gi + 1], t], ns[t], a, b, ph, n_iter,
                                             n_burnin, thin, seed, bool(keep_samples), bool(count_kept),
                                             label=label, linalg=linalg,
                                             rao_blackwell=rao_blackwell, legacy_rng=legacy_rng))
        res = mcmc.run(chains, n_threads, verbose=0, stream=stream)
        for ch in chains:
            ch.check()
        timing['sampling'] = res['seconds']

        # ---- collect ------------------------------------------------------------------------------
        n_store = chains[0].n_store
        beta_std = np.empty((p, T, K))
        psi = np.empty((p, T, K))
        samples = np.empty((p, T, K, n_store)) if keep_samples else None
        phi_est, sigma_est = np.empty((G, T, K)), np.empty((G, T, K))
        draws, trials = np.empty((G, T, K), dtype=np.int64), np.empty((G, T, K), dtype=np.int64)
        i = 0
        for gi in range(G):
            sl = slice(offs[gi], offs[gi + 1])
            for t in range(T):
                for k in range(K):
                    ch = chains[i]
                    i += 1
                    beta_std[sl, t, k] = ch.beta_est
                    psi[sl, t, k] = ch.psi_est
                    if keep_samples:
                        samples[sl, t, k, :] = ch.beta_pst[:, :n_store]
                    phi_est[gi, t, k] = ch.phi_est if ch.phi_updt else ch.phi0   # not an average of a constant
                    sigma_est[gi, t, k] = ch.sigma_est
                    draws[gi, t, k], trials[gi, t, k] = ch.info['gig_draws'], ch.info['gig_trials']
        messages = []
        st = kernel.status
        if not st.get('rng_exact', True):
            messages.append("... note: NumPy's legacy generators are compiled differently on this platform; "
                            "normal and gamma variates are drawn by NumPy (--stream=numpy) ...")
        if not st.get('quad_exact', True):
            messages.append('... note: could not bind the BLAS that np.dot uses; results can differ from '
                            'PRS-CS in the last bits ...')
        for ch in chains:
            if ch.phi_updt:
                if len(chains) > 1:
                    messages.append('... [%s] Estimated global shrinkage parameter: %1.2e ...'
                                    % (ch.label, ch.phi_est))
                else:
                    messages.append('... Estimated global shrinkage parameter: %1.2e ...' % ch.phi_est)
    finally:
        for ch in chains:
            ch.close()
        if own:
            for g in groups:
                g.close()

    # ---- shapes follow the inputs ------------------------------------------------------------------
    snp_sel = (slice(None), slice(None) if has_t else 0, slice(None) if has_k else 0)
    chain_sel = (slice(None) if has_g else 0,) + snp_sel[1:]
    chain_axes = tuple(ax for ax, on in (('ld', has_g), ('trait', has_t), ('phi', has_k)) if on)

    def per_chain(x, cast=float):
        x = x[chain_sel]
        return cast(x) if x.ndim == 0 else x

    beta_std = np.ascontiguousarray(beta_std[snp_sel])
    out = PrscsResult(
        beta_std=beta_std,
        psi=np.ascontiguousarray(psi[snp_sel]),
        phi_est=per_chain(phi_est), sigma_est=per_chain(sigma_est),
        phi=list(phis), n=ns if has_t else ns[0], chain_axes=chain_axes, traits=traits, ld_names=ld_names,
        beta_per_allele=None if maf is None else per_allele(beta_std, maf=maf),
        samples=None if samples is None else np.ascontiguousarray(samples[snp_sel]),
        messages=messages,
        diagnostics={'stream': res['stream'], 'linalg': linalg, 'rng_exact': bool(st.get('rng_exact')),
                     'quad_exact': bool(st.get('quad_exact')), 'n_chains': len(chains),
                     'n_kept': n_kept, 'n_div': n_kept if count_kept else n_pst, 'n_threads': n_threads,
                     'rao_blackwell': bool(chains[0].rao_blackwell),
                     'preset': 'default' if preset is None else preset,
                     'ld_var_keep': [float(getattr(g, 'ld_var_keep', 1.0)) for g in groups]
                     if has_g else float(getattr(groups[0], 'ld_var_keep', 1.0)),
                     'ld_nbytes': int(sum(getattr(g, 'nbytes', 0) for g in groups)),
                     'n_woodbury_blocks': sum(getattr(g, 'n_woodbury', 0) for g in groups),
                     'mean_rank': float(np.mean([r for g in groups for r in getattr(g, 'ranks', [])]))
                     if any(getattr(g, 'ranks', []) for g in groups) else math.nan,
                     'gig_draws': per_chain(draws, int), 'gig_trials': per_chain(trials, int),
                     'svd_fallback_blocks': [list(getattr(g, 'svd_fallback_blocks', [])) for g in groups]
                     if has_g else list(getattr(groups[0], 'svd_fallback_blocks', []))},
        timing=timing)
    timing['total'] = time.time() - t_all
    return out
