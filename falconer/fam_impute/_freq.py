"""Mean models of fam_impute (design section 3.3): the expected dosage mu of a genotype.

    MeanModel.pop(src, sites, rows)   in-sample frequencies over the genotyped rows, as
                                      falconer.grm.allele_freq: mu_j = 2 p_j
    MeanModel.given(freq, sites)      external frequencies of the counted allele (A1), as
                                      grm's `freq=`

Both are *uniform*: mu does not depend on the individual, so the engine decodes genotypes
centered by mu_j and a missing call (centered value 0) is filled with 2 p, never p
(falconer.fam_impute._fill).  A model that is not uniform (the PC mean, `MeanModel.pc`, in
_pcfreq.py) sets `uniform = False` and implements `apply_centered`, documented on
`MeanModel`.

Sites without a usable frequency (nobody called, or a given frequency that is NaN or outside
[0, 1]) are `invalid`: the engine returns NaN for them.  Monomorphic sites (p = 0 or 1) are
valid and impute without error.

The frequencies are of the *requested sites*, in the order of `sites`; `mu(pos)` takes
positions into that list.
"""
import numpy as np

__all__ = ['MeanModel', 'make_mean_model']


class MeanModel:
    """The expected dosage of the genotypes at the requested sites.

    kind     'pop', 'given' (or 'pc')
    freq     (m_s,) float64 frequency of the counted allele per requested site, NaN where
             undefined
    n_obs    (m_s,) calls behind each in-sample frequency, or None
    n_pcs    number of PCs (0 for the uniform models)
    uniform  True when mu is the same for every individual

    Uniform models need only `mu_block`: the engine's centered decode does the rest.  A model
    whose mean depends on the individual (the PC mean, FI-4) sets `uniform = False` and
    implements `apply_centered`, which the engine calls for every centered group of plans in
    place of the uniform product:

      apply_centered(src, stk, pos, cols, buf, nt) -> (b, t) float32
          src   the falconer.grm._Geno genotype source;  stk  the `_plan.Stacked` group
          (stk.rows, the float32 CSR stk.W, stk.scale, stk.plans: attributes a plan adds,
          such as the design rows of its targets' means, are on the plans);  pos  slice
          into the run's sites;  cols  (b,) SNP indices;  buf  a (b, len(stk.rows)) float32
          scratch block;  nt  decode threads.  It returns the stored values
          scale * (mu_T + W (g - mu)) for the block, missing calls filled with their mean.
          It must not form an (n, m) array: a block of rows x SNPs is the limit (the
          (W X) B trick of design 9.2).

    Sites whose mean is unusable are `invalid` for every model."""
    kind = 'pop'
    uniform = True
    n_pcs = 0

    def __init__(self, kind, freq, n_obs=None):
        self.kind = kind
        self.freq = np.asarray(freq, dtype=np.float64).reshape(-1)
        self.n_obs = None if n_obs is None else np.asarray(n_obs)
        ok = np.isfinite(self.freq) & (self.freq >= 0) & (self.freq <= 1)
        self.valid = ok
        self._mu = np.where(ok, 2.0 * self.freq, 0.0)

    @property
    def m(self):
        return int(self.freq.size)

    @property
    def invalid(self):
        """(m_s,) bool: sites without a usable frequency."""
        return ~self.valid

    def apply_centered(self, src, stk, pos, cols, buf, nt):
        raise NotImplementedError('%s is uniform: the engine applies it directly'
                                  % type(self).__name__)

    def mu_block(self, pos):
        """(b,) float64 expected dosage 2 p at positions `pos` (a slice or index array);
        0 at invalid sites (the engine overwrites those outputs with NaN)."""
        return self._mu[pos]

    def to_dict(self):
        """The manifest's `mean_model` entry."""
        return {'kind': self.kind, 'n_pcs': int(self.n_pcs)}

    @classmethod
    def pop(cls, src, sites, rows=None, n_threads=1):
        """In-sample frequencies over `rows` (genotype rows; None = all) of the genotype
        source `src` (a falconer.grm._Geno) at SNPs `sites`."""
        s, nobs = src.called(None if rows is None else np.ascontiguousarray(rows, np.int64),
                             np.ascontiguousarray(sites, dtype=np.int64), n_threads)
        with np.errstate(divide='ignore', invalid='ignore'):
            freq = s / (2.0 * nobs)
        return cls('pop', freq, nobs)

    @classmethod
    def pc(cls, geno, sites, fam, **options):
        """The ancestry-specific mean of the PC model (design 5.6; falconer.fam_impute.
        _pcfreq): a per-variant regression on PCs of the unrelated individuals, shrunk, with
        the latent parents' scores from the shrunk ancestry model.  `geno` is a genotype
        source in any falconer form, `fam` the FamilyGraph; options as
        `PCMeanModel.fit` (pcs, n_pcs, max_pcs, unrelated, missing, shrink, ...)."""
        from ._pcfreq import PCMeanModel
        return PCMeanModel.fit(geno, sites, fam, **options)

    @classmethod
    def given(cls, freq, sites, n_snps):
        """External frequencies, `freq` holding one entry per SNP of the genotype input
        (n_snps); the requested `sites` are picked from it."""
        f = np.asarray(freq, dtype=np.float64).reshape(-1)
        if f.size != n_snps:
            raise ValueError('freq must have one entry per SNP of geno (%d), got %d'
                             % (n_snps, f.size))
        return cls('given', f[np.asarray(sites, dtype=np.int64)])


def make_mean_model(mean, freq, src, sites, freq_rows=None, n_threads=1, *, fam=None, pcs=None,
                    options=None, log=None):
    """The MeanModel of a run: `mean` is None (-> 'given' when freq is passed, else 'pop'),
    'pop', 'given', 'pc' (the PC model, which needs `fam`, takes the given `pcs` and `options`
    of MeanModel.pc) or a MeanModel instance."""
    if isinstance(mean, MeanModel):
        if mean.m != len(sites):
            raise ValueError('the mean model has %d sites, the run %d' % (mean.m, len(sites)))
        if fam is not None and getattr(mean, 'kind', None) == 'pc':
            mean.check_graph(fam)
        return mean
    if mean is None:
        mean = 'given' if freq is not None else 'pop'
    if mean == 'pop':
        if freq is not None:
            raise ValueError("freq is given: use mean='given' (or leave mean unset)")
        return MeanModel.pop(src, sites, freq_rows, n_threads)
    if mean == 'given':
        if freq is None:
            raise ValueError("mean='given' needs freq")
        return MeanModel.given(freq, sites, src.m)
    if mean == 'pc':
        if freq is not None:
            raise ValueError("freq is given: it cannot be combined with mean='pc'")
        if fam is None:
            raise ValueError("mean='pc' needs the family graph")
        return MeanModel.pc(src, sites, fam, pcs=pcs, n_threads=n_threads, log=log,
                            **dict(options or {}))
    raise ValueError("mean must be 'pop', 'given' or a MeanModel, got %r" % (mean,))
