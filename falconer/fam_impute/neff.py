"""Effective sample size (N_eff) for family designs with imputed parents: pure functions.

No I/O and no state: every function maps arrays to numbers (numpy only).  The theory, the
derivations and the pilots are in notes/fam_impute/neff_design.md (task 014201); the reporting
choices are decision D-0084.  This module implements the note's formulas; the stages that use
them (stage-5 accumulation, family-GWAS columns, RDR) call in here.

Notation (neff_design.md section 1).  At a SNP with allele frequency f, V = 2 f (1 - f).  For a
proband, S_hat is the imputed parental sum and (h_p, h_m) the imputed paternal and maternal
genotypes, with posterior covariance P (`pcov`, reported by fam_impute in V units, P~ = P / V).
Under the Lemma (Young et al. 2022, SN Lemma 1),

    h_hat_k - mu = (g - mu_g) / 2 + D_k,   Cov(g, D_k) = 0,
    Omega~ = Var(D) / V = (I - J/4) - P~,  theta_perp = 1' Omega~ 1,   E = D_p + D_m,

so S_hat - mu_S = (g - mu_g) + E with Var(E) = theta_perp V.  theta_perp is the number every
fam_impute method reports.  Young et al.'s v (the share of parental variance the imputation
captures) is fam_impute's theta, and theta_perp = 2 theta - 1 for an outbred couple.

Conditions used throughout (the note's C1-C3):
  C1  calibration: each imputation is a conditional expectation given the data it uses;
  C2  the proband is in the conditioning set;
  C3  outbred, random-mating parents in Hardy-Weinberg equilibrium.
Results are large-sample ("exact" means exact to O(p / N), p the number of columns).  Inputs with
theta_perp < 0 (`af_*`: the imputation ignores the proband, C2 fails) are refused with a
ValueError by the direct-effect formulas; the caller leaves those probands out.  The RDR
information counts them as 0 with a RuntimeWarning (`clip_theta_perp`: a block method's realized
theta_perp can fall below 0 at ultra-rare SNPs, methods/rdr.md "SNP set").  Values in
[-THETA_PERP_TOL, 0) are rounding and count as 0 everywhere.

Unit (D-0084, choice 1): trio-equivalents.  N_eff of an estimate is the number of unrelated trios
(one phenotyped child, both parents genotyped) giving the same sampling variance:
    N_eff(delta) = 2 sigma2 / (V Var(delta_hat)),   N_eff(alpha) = sigma2 / (V Var(alpha_hat)),
    N_eff(beta)  =   sigma2 / (V Var(beta_hat)),
delta the direct effect, alpha the average non-transmitted coefficient (NTC), beta = delta +
alpha the population effect.  A trio counts 1 for each; a proband with no parental information
counts 0 for delta and alpha and 1 for beta.  Tan et al.'s unit (unrelated individuals in a
standard GWAS, sigma_y^2 / (V Var)) is also returned where asked (`to_tan`); for delta it is
about half the trio unit.

Variances are returned in sigma2 / V units (multiply by sigma2_eff / V_j for a SNP).  A target
that the design does not identify gets N_eff 0, variance inf and `estimable` False (its
information is zero); NaN is reserved for missing input.

Functions:
  per proband      nu, theta_from_theta_perp, theta_perp_from_theta, omega_from_pcov,
                   theta_perp_from_omega, closed forms (theta_perp_linear_sibship,
                   omega_linear_sibship, theta_perp_ibd_unphased, OMEGA)
  GWAS, r = 0      pooled_m1(N, Theta), pooled_m2(N, omega_sum)   (vectorized, e.g. per SNP)
  GWAS, general    neff_direct(...)  (pooled Model 1 or 2, stratified, sib differences; any
                   mix of families, sibling residual correlation r, per-family residual
                   variance), neff_sibdiff, neff_stratified_sum
  RDR              rdr_he_information, neff_rdr  (null, unrelated probands, 2 or 3 components)
  reporting        neff_table (section-6 field names), summarize (median and harmonic mean,
                   D-0084 choice 4), log_line
  units            neff_from_se, predicted_se, to_tan, from_tan, residual_inflation
  calibration      theta_perp_empirical, calibration (D-0084 choice 6: flag above 5%)
"""
import math

import numpy as np

__all__ = ['TARGETS', 'RDR_COMPONENTS', 'CALIBRATION_TOL', 'OMEGA',
           'nu', 'theta_from_theta_perp', 'theta_perp_from_theta', 'omega_from_pcov',
           'theta_perp_from_omega', 'theta_perp_linear_sibship', 'omega_linear_sibship',
           'theta_perp_ibd_unphased',
           'pooled_m1', 'pooled_m2', 'neff_direct', 'neff_sibdiff', 'neff_stratified_sum',
           'rdr_he_information', 'neff_rdr', 'clip_theta_perp', 'THETA_PERP_TOL',
           'neff_table', 'summarize', 'log_line',
           'neff_from_se', 'predicted_se', 'to_tan', 'from_tan', 'residual_inflation',
           'theta_perp_empirical', 'calibration']

TARGETS = ('delta', 'alpha', 'beta')
RDR_COMPONENTS = ('v_o', 'v_p', 'c')
CALIBRATION_TOL = 0.05      # D-0084 (6): flag methods whose empirical/reported ratio is off by more
_I2 = np.eye(2)
_J2 = np.ones((2, 2))
_RCOND = 1e-12              # relative singular-value cutoff for the pseudo-inverses
_ETOL = 1e-8                # estimability: || E E^+ c - c || below this (E E^+ is a projector)

# Omega~ (father, mother) of named configurations, sigma^2 = V units (neff_design.md 2.2 and the
# pilot's analytic values): the imputation of a proband's parents is exact under C1-C3.
OMEGA = {
    'trio': _I2 - _J2 / 4,                                    # theta_perp 1
    'duo_mother_observed': np.array([[0.25, -0.25], [-0.25, 0.75]]),   # father from phase: 1/2
    'duo_father_observed': np.array([[0.75, -0.25], [-0.25, 0.25]]),   # mother from phase: 1/2
    # full sibs, phased IBD, no parent genotyped: what the sibs share identifies the parental
    # sum but not which parent each allele came from, so Omega~ = J_2 / 8 (theta_perp 1/2)
    'sib_ibd_phased': _J2 / 8,
    # the same with each parent's alleles told apart (parent of origin known): the earlier
    # 'sib_ibd_phased' value (the GWAS pilot's), equal along P + M, differs along P - M
    'sib_ibd_phased_po': np.array([[0.5, -0.25], [-0.25, 0.5]]),        # theta_perp 1/2
    'halfsib_maternal_blup': np.array([[1 / 60, -1 / 20], [-1 / 20, 3 / 20]]),  # 1/15, rank 1
    'single': np.zeros((2, 2)),                               # proband alone: 0
}


THETA_PERP_TOL = 1e-6       # theta_perp in [-THETA_PERP_TOL, 0) is rounding and is clipped to 0
_NEG_TOL = THETA_PERP_TOL


def _check_c2(tp, what='theta_perp'):
    """Refuse theta_perp < 0 beyond rounding: C2 fails (e.g. `af_*`, theta_perp = -1, does not
    condition on the proband), so the Lemma and every formula here do not apply."""
    bad = np.isfinite(tp) & (tp < -_NEG_TOL)
    if np.any(bad):
        raise ValueError('%d entries have %s < 0: their imputation does not condition on the '
                         'proband (condition C2, e.g. af_* methods); leave those probands out'
                         % (int(bad.sum()), what))
    return np.where(np.isfinite(tp) & (tp < 0), 0.0, tp)


def clip_theta_perp(tp, what='theta_perp', warn=True):
    """theta_perp for the RDR information: values in [-THETA_PERP_TOL, 0) are rounding and
    become 0; clearly negative values also become 0 (their imputation carries no information
    about v_p beyond the proband's own genotype) with a RuntimeWarning giving their count and
    minimum.  A block method's realized theta_perp can be clearly negative: one ultra-rare SNP
    where a relatives' prior leaves a latent parent's genotype more uncertain than
    Hardy-Weinberg dominates the standardized average (methods/rdr.md, "SNP set"); an `af_*`
    method (theta_perp -1) is one too, and is better left out (`rdr_information`).  Returns
    (clipped array, number clearly negative)."""
    tp = np.asarray(tp, dtype=np.float64)
    with np.errstate(invalid='ignore'):
        neg = np.isfinite(tp) & (tp < -THETA_PERP_TOL)
        low = np.isfinite(tp) & (tp < 0)
    n = int(neg.sum())
    if n and warn:
        import warnings
        warnings.warn('%d entries have %s < 0 (min %.3g), counted as 0: a realized posterior '
                      'variance above the proband-alone one (ultra-rare SNPs under a relatives\' '
                      'prior: impute with min_maf, methods/rdr.md "SNP set") or an imputation that '
                      'ignores the proband (af_*)' % (n, what, float(tp[neg].min())),
                      RuntimeWarning, stacklevel=3)
    return np.where(low, 0.0, tp), n


def _out(x):
    """A 0-d array as a Python float; anything else unchanged."""
    x = np.asarray(x)
    return float(x) if x.ndim == 0 else x


# --------------------------------------------------------------------------
# per proband
# --------------------------------------------------------------------------
def nu(theta_perp):
    """Stand-alone per-proband N_eff for the direct effect: nu = 2 theta_perp / (1 + theta_perp)
    (= 2 - 1/v with Young et al.'s v = theta; neff_design.md 2.2).

    nu_i is Var(g_i | S_hat_i) in trio units: what one proband yields with its own NTC, i.e.
    the per-proband N_eff of a cohort made only of copies of i, or of the estimator that
    stratifies the NTC by configuration.  Exact under C1-C3 with uncorrelated residuals.
    Trio 1, one parent with the other from phase 2/3, one half sib (BLUP) 1/8, alone 0.
    Broadcasts; a scalar in gives a float out."""
    t = np.asarray(theta_perp, dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        return _out(2.0 * t / (1.0 + t))


def theta_from_theta_perp(theta_perp):
    """theta (Young et al.'s v) from theta_perp: (1 + theta_perp) / 2.  Outbred couple (C3)."""
    return _out((1.0 + np.asarray(theta_perp, dtype=np.float64)) / 2.0)


def theta_perp_from_theta(theta):
    """theta_perp from theta (Young et al.'s v): 2 theta - 1.  Outbred couple (C3)."""
    return _out(2.0 * np.asarray(theta, dtype=np.float64) - 1.0)


def omega_from_pcov(pcov):
    """Omega~ = (I - J/4) - P~ from the 2x2 posterior covariance of (h_p, h_m) in V units
    (fam_impute's `pcov` convention), shape (..., 2, 2) -> (..., 2, 2).

    Needs C1 and C2 (the Lemma: Cov(g, h_hat_k) = V/2, Var(h_hat) = Var(h) - E[P]) and C3
    (Var(h) = V, Cov(h_p, h_m) = 0).  A lone proband (P~ = [[3/4, -1/4], [-1/4, 3/4]]) gives 0,
    a trio (P = 0) gives I - J/4."""
    P = np.asarray(pcov, dtype=np.float64)
    if P.shape[-2:] != (2, 2):
        raise ValueError('pcov must have shape (..., 2, 2), got %s' % (P.shape,))
    return (_I2 - _J2 / 4) - P


def theta_perp_from_omega(omega):
    """theta_perp = 1' Omega~ 1, shape (..., 2, 2) -> (...)."""
    om = np.asarray(omega, dtype=np.float64)
    if om.shape[-2:] != (2, 2):
        raise ValueError('omega must have shape (..., 2, 2), got %s' % (om.shape,))
    return _out(om.sum(axis=(-2, -1)))


def theta_perp_linear_sibship(n):
    """theta_perp of n full sibs' parents imputed by the linear BLUP (`lin_FS`), no parents
    genotyped: (n - 1) / (n + 1).  One sib 0, two 1/3; nu = (n - 1)/n equals sib differences."""
    n = np.asarray(n, dtype=np.float64)
    return _out((n - 1.0) / (n + 1.0))


def omega_linear_sibship(n):
    """Omega~ of a linear sibship imputation: D_p = D_m, so Omega~ = (theta_perp / 4) J (rank 1:
    Model 2 identifies alpha_p + alpha_m, not each)."""
    return float(theta_perp_linear_sibship(n)) / 4.0 * _J2


def theta_perp_ibd_unphased(freq):
    """Per-SNP theta_perp of a sib pair imputed from IBD without phase (snipar; Young et al.
    2022 SN eq. 51, v = 3/4 - f(1-f)/8): 1/2 - f(1-f)/4.  Phased IBD gives 1/2."""
    f = np.asarray(freq, dtype=np.float64)
    return _out(0.5 - f * (1.0 - f) / 4.0)


# --------------------------------------------------------------------------
# GWAS: closed forms at r = 0 (vectorized)
# --------------------------------------------------------------------------
def pooled_m1(N, Theta):
    """Pooled Model 1 (y = delta g + alpha S_hat + e, one average NTC; Young et al. 2022 and
    Guan et al.'s unified estimator) with residuals uncorrelated across probands (r = 0).

    N       number of phenotyped probands (in the regression; singletons count, theta_perp 0)
    Theta   sum of their theta_perp (each sib counts its family's theta_perp)
    Broadcasts, so per-SNP arrays (Theta_j) work.  Returns a dict of floats or arrays:
      delta = 2 N Theta / (N + Theta), alpha = Theta, beta = N        (trio units)
      var_delta = 1/N + 1/Theta, var_alpha = 1/Theta, var_beta = 1/N  (sigma2 / V units)
      cov_delta_alpha = -1/Theta, estimable (Theta > 0: delta and alpha identified; where
      not, delta and alpha are 0, their variances inf and the covariance NaN)

    Assumptions: C1-C3 and r = 0.  The argument uses each proband's marginal second moments
    only, so it holds for any mix of methods and any relatedness among probands
    (neff_design.md 2.2); the error is O(p/N).  With correlated sibling residuals use
    `neff_direct(..., r=r)`."""
    N = np.asarray(N, dtype=np.float64)
    T = np.asarray(Theta, dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        est = T > 0
        delta = np.where(est, 2.0 * N * T / (N + T), 0.0)
        var_alpha = np.where(est, 1.0 / T, np.inf)
        var_beta = 1.0 / N
        out = {'N': _out(N), 'Theta': _out(T), 'delta': _out(delta), 'alpha': _out(np.where(est, T, 0.0)),
               'beta': _out(N + 0.0), 'var_delta': _out(var_beta + var_alpha), 'var_alpha': _out(var_alpha),
               'var_beta': _out(var_beta), 'cov_delta_alpha': _out(np.where(est, -var_alpha, np.nan)),
               'estimable': _out(est) if np.ndim(est) else bool(est)}
    return out


def _omega_3(om):
    """Accept (..., 2, 2) or the three numbers (..., 3) = (pp, pm, mm)."""
    om = np.asarray(om, dtype=np.float64)
    if om.shape[-2:] == (2, 2):
        return om
    if om.shape[-1:] == (3,):
        a, b, c = om[..., 0], om[..., 1], om[..., 2]
        return np.stack([np.stack([a, b], -1), np.stack([b, c], -1)], -2)
    raise ValueError('omega must have shape (..., 2, 2) or (..., 3), got %s' % (om.shape,))


def pooled_m2(N, omega_sum):
    """Pooled Model 2 (separate paternal and maternal NTCs: y = delta g + alpha_p h_p +
    alpha_m h_m + e) at r = 0, from the summed Omega~ (neff_design.md 2.3).

    N           number of phenotyped probands
    omega_sum   sum over them of Omega~_i = (I - J/4) - pcov_i, shape (..., 2, 2) or the three
                numbers (..., 3) = (pp, pm, mm) that stage 5 accumulates per SNP
    Returns, broadcast over the leading axes:
      delta = 2 / (1/N + 1/4 1' (sum Omega~)^+ 1),  alpha (the average NTC (alpha_p + alpha_m)/2)
      = 4 / (1' (sum Omega~)^+ 1), beta = N; var_* (sigma2 / V units), cov_delta_alpha, Theta
      (= 1' sum Omega~ 1) and estimable (delta and alpha identified; where not, as in
      `pooled_m1`).
    delta is identified only when 1 lies in the range of sum Omega~.  A rank-1 sum fails unless
    it is proportional to J: a linear sibship (Omega~ ∝ J) identifies delta and alpha_p +
    alpha_m; relatives through one side only (half-sib BLUP) leave delta not estimable
    (N_eff 0, estimable False).  Model 2 is never more precise for delta than Model 1 on the
    same data.  Assumptions: C1-C3, r = 0."""
    N = np.asarray(N, dtype=np.float64)
    om = _omega_3(omega_sum)
    pinv = np.linalg.pinv(om, rcond=_RCOND, hermitian=True)
    one = np.ones(2)
    proj = np.einsum('...ij,...jk,k->...i', om, pinv, one)
    est = np.abs(proj - one).sum(-1) < _ETOL
    q = np.einsum('i,...ij,j->...', one, pinv, one)
    with np.errstate(divide='ignore', invalid='ignore'):
        var_alpha = np.where(est, q / 4.0, np.inf)
        var_beta = 1.0 / N
        var_delta = var_beta + var_alpha
        delta = np.where(est, 2.0 / var_delta, 0.0)
        alpha = np.where(est, 1.0 / var_alpha, 0.0)
    return {'N': _out(N), 'Theta': _out(om.sum(axis=(-2, -1))), 'delta': _out(delta), 'alpha': _out(alpha),
            'beta': _out(N + 0.0), 'var_delta': _out(var_delta), 'var_alpha': _out(var_alpha),
            'var_beta': _out(var_beta), 'cov_delta_alpha': _out(np.where(est, -var_alpha, np.nan)),
            'estimable': _out(est) if np.ndim(est) else bool(est)}


# --------------------------------------------------------------------------
# GWAS: general (families, r, strata)
# --------------------------------------------------------------------------
def _as_rows(x, F, name, default):
    if x is None:
        return np.full(F, float(default))
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    if a.size == 1:
        return np.full(F, float(a[0]))
    if a.size != F:
        raise ValueError('%s must have one entry per family (%d), got %d' % (name, F, a.size))
    return a


def _families(theta_perp, omega, family_size, count, sigma2, model):
    """Validate and align the per-family inputs; drop rows with no imputation (NaN)."""
    om = None
    if omega is not None:
        om = _omega_3(omega).reshape(-1, 2, 2)
    if theta_perp is not None:
        tp = np.asarray(theta_perp, dtype=np.float64).reshape(-1)
        if om is not None and om.shape[0] != tp.size:
            raise ValueError('theta_perp and omega must have one entry per family')
    elif om is not None:
        tp = om.sum(axis=(1, 2))
    else:
        raise ValueError('give theta_perp or omega')
    if model == 'm2' and om is None:
        raise ValueError("model 'm2' needs omega (Omega~ = (I - J/4) - pcov, see omega_from_pcov)")
    tp = _check_c2(tp)
    F = tp.size
    n = _as_rows(family_size, F, 'family_size', 1)
    w = _as_rows(count, F, 'count', 1)
    s2 = _as_rows(sigma2, F, 'sigma2', 1)
    if np.any(n < 1) or np.any(n != np.round(n)):
        raise ValueError('family_size must be integers >= 1')
    if np.any(w < 0):
        raise ValueError('count must be >= 0')
    if np.any(~(s2 > 0)):
        raise ValueError('sigma2 must be > 0')
    ok = np.isfinite(tp) if om is None else (np.isfinite(tp) & np.isfinite(om).all(axis=(1, 2)))
    if om is not None:
        om = om[ok]
    return tp[ok], om, n[ok], w[ok], s2[ok], ok


def _check_r(r, n):
    r = float(r)
    nmax = float(n.max()) if n.size else 1.0
    lo = -1.0 / (nmax - 1.0) if nmax > 1 else -1.0
    if not (lo < r < 1.0):
        raise ValueError('r must lie in (%g, 1) for sibships of up to %d, got %g' % (lo, int(nmax), r))
    return r


def _sib_weights(n, r):
    """Exchangeable GLS weights for a sibship of n: sum of all entries and of the diagonal of
    Sigma^-1 (residual variance 1, correlation r)."""
    s_all = n / (1.0 + (n - 1.0) * r)
    s_d = n * (1.0 + (n - 2.0) * r) / ((1.0 - r) * (1.0 + (n - 1.0) * r))
    return s_all, s_d


def _family_info(tp, om, n, w, s2, r, model, own=None):
    """(F, p, p) expected GLS information per family row (V / sigma2_ref units), weighted by
    count / sigma2.  Model 1 columns (g, S_hat), Model 2 (g, h_p, h_m).

    A family is n phenotyped full sibs, residuals exchangeable with correlation r.  Its
    n - own members share one imputation of their parents: Var(g_a) = V, Cov(g_a, g_b) = V/2,
    Cov(g_a, h_hat_k) = V/2 (Lemma, C1-C2), Var(h_hat) = (Omega~ + J/4) V.  Its `own` members
    (default 0) carry their own linear fill instead, h_hat_k = g_b/2 + f per parent (a singleton's
    imputation: theta_perp 0, not shared), so x_b = L g_b with L = (1, 1) (Model 1) or
    (1, 1/2, 1/2) (Model 2).  An own member is outside the shared imputation's conditioning set,
    so Cov(h_hat_k, g_b) = Cov(h_hat_k, h_p + h_m) / 2 = ((Omega~ + J/4) 1)_k V / 2.  With
    W = Sigma^-1 = (I - c J) / (1 - r), c = r / (1 + (n - 1) r), the information is
    (sum_a Cov(x_a) - c sum_ab Cov(x_a, x_b)) / (1 - r)."""
    F = tp.size
    o = np.zeros(F) if own is None else np.asarray(own, dtype=np.float64)
    k = n - o
    c = r / (1.0 + (n - 1.0) * r)
    if model == 'm1':
        p = 2
        H = (1.0 + tp)[:, None, None]                        # Var(S_hat) / V
        L = np.array([1.0, 1.0])
        h1 = (1.0 + tp)[:, None]                             # Cov(S_hat, S) / V
    else:
        p = 3
        H = om + _J2 / 4                                     # Var(h_hat) / V
        L = np.array([1.0, 0.5, 0.5])
        h1 = H.sum(axis=2)                                   # Cov(h_hat_k, h_p + h_m) / V
    # one shared member, its own second moments (Ms) and with another shared member (Mx)
    Ms = np.zeros((F, p, p))
    Ms[:, 0, 0] = 1.0
    Ms[:, 0, 1:] = Ms[:, 1:, 0] = 1.0 if model == 'm1' else 0.5
    Ms[:, 1:, 1:] = H
    Mx = Ms.copy()
    Mx[:, 0, 0] = 0.5
    LL = np.outer(L, L)
    q = np.concatenate([np.full((F, 1), 0.5), 0.5 * h1], axis=1)   # Cov(x_a shared, g_b own)
    QL = q[:, :, None] * L[None, None, :]
    D = k[:, None, None] * Ms + o[:, None, None] * LL
    T = (k[:, None, None] * Ms + (k * (k - 1.0))[:, None, None] * Mx
         + (o + 0.5 * o * (o - 1.0))[:, None, None] * LL
         + (k * o)[:, None, None] * (QL + np.transpose(QL, (0, 2, 1))))
    E = (D - c[:, None, None] * T) / (1.0 - r)
    return E * (w / s2)[:, None, None]


def _contrast(E, Ep, c):
    """(variance, estimable) of c' theta_hat with information E (pseudo-inverse Ep)."""
    est = bool(np.abs(E @ (Ep @ c) - c).sum() < _ETOL * max(1.0, np.abs(c).sum()))
    return (float(c @ Ep @ c) if est else math.inf), est


def _schur_first(E):
    """Information for the first parameter with the rest as nuisance (pseudo-inverse for a
    rank-deficient nuisance block), clipped at 0."""
    a, b, C = E[0, 0], E[0, 1:], E[1:, 1:]
    if b.size == 0:
        return float(a)
    v = a - b @ np.linalg.pinv(C, rcond=_RCOND, hermitian=True) @ b
    return float(max(v, 0.0)) if v > _ETOL * max(abs(a), 1e-300) else 0.0


def neff_direct(theta_perp=None, *, omega=None, family_size=None, count=None, r=0.0,
                model='m1', estimator='pooled', strata=None, sigma2=None, n_own=None):
    """A-priori N_eff (trio units) of a family GWAS estimator, from the imputation's theta_perp
    (Model 1) or Omega~ (Model 2) per family (neff_design.md sections 2.2-2.5).

    Each input row is a *family*: `family_size` phenotyped full sibs sharing one imputation of
    their parents (a lone proband, a trio, ... is a family of 1).  With `count`, a row stands for
    that many identical families, so a configuration table (tier A) and a per-proband vector
    (tier B at one SNP) use the same call.

    theta_perp   (F,) theta_perp of each family's imputation (NaN rows, nothing imputed, are
                 dropped and counted in 'n_dropped'); Model 1
    omega        (F, 2, 2) or (F, 3) Omega~ = (I - J/4) - pcov per family; needed for Model 2
                 (theta_perp then defaults to 1' Omega~ 1)
    family_size  (F,) phenotyped sibs per family (default 1)
    n_own        (F,) how many of those sibs carry their own linear fill g/2 + f per parent
                 (a singleton's imputation, theta_perp 0, e.g. `uaf_pop` or fgwas' fill of
                 missing parents) instead of the family's shared imputation (default 0).  At
                 r = 0 this changes nothing; at r != 0 it matters, because the fills differ
                 between sibs (S_hat_a - S_hat_b = g_a - g_b), so such a sibship has none of the
                 within-family information on delta that a shared imputation leaves.  The
                 family's theta_perp (or Omega~) is that of its shared members; a family of own
                 members only ignores it
    count        (F,) multiplicity of each row (default 1)
    r            sibling residual correlation (exchangeable within a sibship, fitted by GLS as
                 snipar and Guan et al. do); 0 is the phenotype-free design value that headlines
                 (D-0084 choice 3); the trait's r predicts that GWAS's SEs
    model        'm1' (one average NTC, y ~ g + S_hat) or 'm2' (y ~ g + h_p + h_m)
    estimator    'pooled'     one NTC (or pair) for everybody: Young et al.'s estimator on
                              the related sample, Guan et al.'s unified estimator with
                              singletons added at theta_perp 0;
                 'stratified' one NTC per stratum (Guan's NT / robust principle): the sum over
                              strata of each stratum's Schur complement;
                 'sibdiff'    sib differences: sum (n_f - 1) / (1 - r), delta only
    strata       (F,) labels for 'stratified' (default: every row its own stratum, so a
                 per-proband vector gives sum nu_i and a configuration table gives one NTC per
                 configuration)
    sigma2       (F,) residual variance of each family relative to the reference (default 1),
                 e.g. 1 + alpha' P alpha / sigma2 for the imputation-error inflation of Young
                 et al. 2022 SN Lemma 4 (`residual_inflation`); N_eff stays in units of the
                 reference sigma2

    Returns a dict:
      estimator, model, r, N (phenotyped probands), Theta (sum of their theta_perp),
      n_families, n_dropped;
      delta, alpha, beta: N_eff in trio units (alpha is the average NTC (alpha_p + alpha_m)/2
        under Model 2; alpha and beta are NaN for 'stratified' and 'sibdiff');
      neff_per_proband = delta / N;
      var_delta, var_alpha, var_beta, cov_delta_alpha: sampling (co)variances in sigma2 / V
        units (inf where not estimable);
      estimable: dict target -> bool (a target the design does not identify has N_eff 0);
      params, cov: parameter names and their covariance (sigma2 / V units; 'pooled' only).

    Exactness: under C1-C3 the information is the expected Gram matrix of the GLS fit, exact
    to O(p/N) (pilot: 0.3% at N = 2,000).  At r = 0, pooled Model 1 reduces to `pooled_m1`
    whatever the relatedness; at r != 0 only sibships are modeled (members sharing one
    imputation, or with their own linear fill: `n_own`), and residual correlations between
    other relatives (cousins in the sample) are taken as zero (error of order that correlation
    times their share of pairs, neff_design.md 2.4).  The regression intercept(s) are left out
    (O(1/N))."""
    if model not in ('m1', 'm2'):
        raise ValueError("model must be 'm1' or 'm2'")
    if estimator not in ('pooled', 'stratified', 'sibdiff'):
        raise ValueError("estimator must be 'pooled', 'stratified' or 'sibdiff'")
    tp, om, n, w, s2, keep = _families(theta_perp, omega, family_size, count, sigma2, model)
    n_drop = int((~keep).sum())
    own = None
    if n_own is not None:
        own = _as_rows(n_own, keep.size, 'n_own', 0)[keep]
        if np.any(own < 0) or np.any(own > n) or np.any(own != np.round(own)):
            raise ValueError('n_own must be integers in [0, family_size]')
        if not own.any():
            own = None
    if strata is not None:
        strata = np.asarray(strata).reshape(-1)
        if strata.size != keep.size:
            raise ValueError('strata must have one entry per family')
        strata = strata[keep]
    r = _check_r(r, n)
    if om is not None and model == 'm2':
        tp_m = om.sum(axis=(1, 2))
    else:
        tp_m = tp
    N = float((w * n).sum())
    Theta = float((w * (n if own is None else n - own) * tp_m).sum())
    out = {'estimator': estimator, 'model': model, 'r': r, 'N': N, 'Theta': Theta,
           'n_families': float(w.sum()), 'n_dropped': n_drop}
    nan = math.nan
    if estimator == 'sibdiff':
        info = float((w * (n - 1.0) / ((1.0 - r) * s2)).sum())     # (n - 1) V/2 / (1 - r) per family
        var_d = 1.0 / (0.5 * info) if info > 0 else math.inf
        out.update(delta=info, alpha=nan, beta=nan, var_delta=var_d, var_alpha=nan, var_beta=nan,
                   cov_delta_alpha=nan, estimable={'delta': info > 0, 'alpha': False, 'beta': False},
                   params=('delta',), cov=None)
    elif estimator == 'stratified':
        E = _family_info(tp, om, n, w, s2, r, model, own)
        labels = np.arange(n.size) if strata is None else strata
        Id = 0.0
        for lab in np.unique(labels):
            Id += _schur_first(E[labels == lab].sum(0))
        var_d = 1.0 / Id if Id > 0 else math.inf
        out.update(delta=2.0 * Id, alpha=nan, beta=nan, var_delta=var_d, var_alpha=nan,
                   var_beta=nan, cov_delta_alpha=nan,
                   estimable={'delta': Id > 0, 'alpha': False, 'beta': False},
                   params=('delta',), cov=None)
    else:
        E = _family_info(tp, om, n, w, s2, r, model, own).sum(0)
        Ep = np.linalg.pinv(E, rcond=_RCOND, hermitian=True)
        if model == 'm1':
            cd, ca, cb = np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0])
            params = ('delta', 'alpha')
        else:
            cd, ca, cb = np.array([1.0, 0, 0]), np.array([0, 0.5, 0.5]), np.array([1.0, 0.5, 0.5])
            params = ('delta', 'alpha_p', 'alpha_m')
        vd, ed = _contrast(E, Ep, cd)
        va, ea = _contrast(E, Ep, ca)
        vb, eb = _contrast(E, Ep, cb)
        cda = float(cd @ Ep @ ca) if (ed and ea) else nan
        out.update(delta=2.0 / vd if ed else 0.0, alpha=1.0 / va if ea else 0.0,
                   beta=1.0 / vb if eb else 0.0, var_delta=vd, var_alpha=va, var_beta=vb,
                   cov_delta_alpha=cda, estimable={'delta': ed, 'alpha': ea, 'beta': eb},
                   params=params, cov=Ep)
    out['neff_per_proband'] = out['delta'] / N if N > 0 else nan
    return out


def neff_sibdiff(family_size, r=0.0, count=None):
    """N_eff (trio units) of the sib-difference estimator: sum_f (n_f - 1) / (1 - r)
    (neff_design.md 2.5; Young et al. 2022 SN eq. 56).  Needs no imputation; residuals
    exchangeable within sibships."""
    n = np.asarray(family_size, dtype=np.float64).reshape(-1)
    w = _as_rows(count, n.size, 'count', 1)
    r = _check_r(r, n if n.size else np.ones(1))
    return float((w * np.maximum(n - 1.0, 0.0)).sum() / (1.0 - r))


def neff_stratified_sum(theta_perp, count=None):
    """sum_i nu_i: N_eff (trio units) of the estimator with the NTC stratified per proband
    configuration, at r = 0 (neff_design.md 2.2, 2.5).  By concavity it is at most the pooled
    2 N Theta / (N + Theta); the gap is Guan et al.'s unified gain.  NaN entries are skipped."""
    t = _check_c2(np.asarray(theta_perp, dtype=np.float64).reshape(-1))
    w = _as_rows(count, t.size, 'count', 1)
    ok = np.isfinite(t)
    return float((w[ok] * nu(t[ok])).sum())


# --------------------------------------------------------------------------
# RDR
# --------------------------------------------------------------------------
# gamma = A theta, theta = (v_o, v_p, c), in the orthogonal basis o o', (o e' + e o'), e e'
_A3 = np.array([[1.0, 0.5, 1.0], [0.0, 0.5, 0.5], [0.0, 0.5, 0.0]])


def rdr_he_information(theta_perp, count=None):
    """Haseman-Elston information (per 1 / (M sigma^4)) of RDR's three off-diagonal designs for
    unrelated probands with the given theta_perp (neff_design.md 4.2):
        i1 = N (N - 1) / 2,  i2 = (N - 1) Theta,  i3 = (Theta^2 - sum theta_perp^2) / 2.
    Returns (N, Theta, (i1, i2, i3)).  NaN entries (nothing imputed) are skipped; negative
    entries count as 0 (`clip_theta_perp`: rounding silently, clearly negative ones with a
    RuntimeWarning and their count)."""
    t, _ = clip_theta_perp(np.asarray(theta_perp, dtype=np.float64).reshape(-1))
    w = _as_rows(count, t.size, 'count', 1)
    ok = np.isfinite(t)
    t, w = t[ok], w[ok]
    N = float(w.sum())
    T = float((w * t).sum())
    S2 = float((w * t * t).sum())
    return N, T, (N * (N - 1.0) / 2.0, (N - 1.0) * T, 0.5 * (T * T - S2))


def _rdr_cov(i, ncomp):
    A = _A3 if ncomp == 3 else _A3[:, :2]
    E = A.T @ np.diag(i) @ A
    return E, np.linalg.pinv(E, rcond=_RCOND, hermitian=True)


def neff_rdr(theta_perp, ncomp=3, count=None, M=None):
    """Trio-equivalent N_eff of RDR's variance components under the null (D-0084 choice 5;
    neff_design.md 4.1-4.2).

    RDR (falconer.grm.rdr normalization): Sigma = v_o R_oo + v_p R_pp + c R_op + sigma2 I, with
    R_oo = Z_o Z_o'/M, R_pp = Z_p Z_p'/(2M), R_op = (Z_o Z_p' + Z_p Z_o')/(2M).  N_eff(v) is
    the number N_e of unrelated probands with true parents giving the same Var(v_hat) at the
    same M under Sigma = sigma2 I.  Variance-component information grows as N^2, so this
    inverts N_e (N_e - 1) = kappa_v / Var: in the three-component fit N_eff(v_p) solves
    N_e (N_e - 1) = Theta^2 - sum theta_perp^2, i.e. N_eff(v_p) ~ Theta.

    theta_perp  per kept proband (after any D-0065 information rule); NaN skipped; negative
                values count as 0 (`clip_theta_perp`: a RuntimeWarning with the count when any
                is below -THETA_PERP_TOL, reported as 'n_negative')
    ncomp       3 (v_o, v_p, c) or 2 (v_o, v_p with c = 0)
    count       multiplicity per entry (configuration tables)
    M           number of SNPs: if given, 'var' is the sampling variance for a standardized
                phenotype; otherwise it is Var / (M sigma^4)
    Returns {'N', 'Theta', 'ncomp', 'info': (i1, i2, i3), 'n_negative', 'v_o': {...}, 'v_p': {...}[, 'c': {...}]}
    with per component 'neff', 'var', 'estimable'.

    Assumptions: C1-C3; unrelated probands (relative pairs among probands add sibling-regression
    information the closed form omits); null model; HE on off-diagonal pairs (REML agrees under
    the null).  Exact to second moments (no Gaussian assumption).  Under a true signal the
    variances inflate (pilot: 0-5% for v_p, up to ~50% for v_o at N/M = 0.5); predicted SEs
    then need the plug-in Sigma (Young et al. 2018 SN 3.4), while N_eff stays defined under the
    null.  PCs as fixed effects project part of E out and lower the effective Theta slightly
    (tier B handles it)."""
    if ncomp not in (2, 3):
        raise ValueError('ncomp must be 2 or 3')
    N, T, info = rdr_he_information(theta_perp, count)
    E, Ep = _rdr_cov(np.array(info), ncomp)
    _, Kp = _rdr_cov(np.array([0.5, 1.0, 0.5]), ncomp)       # trio reference at N_e (N_e - 1) = 1
    out = {'N': N, 'Theta': T, 'ncomp': ncomp, 'info': info,
           'n_negative': clip_theta_perp(np.asarray(theta_perp, dtype=np.float64).reshape(-1),
                                         warn=False)[1]}
    for k, name in enumerate(RDR_COMPONENTS[:ncomp]):
        c = np.zeros(ncomp)
        c[k] = 1.0
        var, est = _contrast(E, Ep, c)
        if est and var > 0:
            Q = Kp[k, k] / var
            neff = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * Q))
        else:
            neff = 0.0
        out[name] = {'neff': neff, 'var': var * M if (M is not None and est) else var,
                     'estimable': est}
    return out


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------
def neff_table(theta_perp=None, *, omega=None, family_size=None, count=None, r=0.0, rdr=True):
    """The cohort N_eff table of neff_design.md section 6 (plan.neff() / result.neff()), as a list
    of dicts with fields estimator, target, N, Theta, neff, neff_per_proband, r, estimable, exact.

    Estimators: 'pooled_m1' (delta, alpha, beta), 'pooled_m2' (when omega is given), 'stratified'
    (Model 1, one NTC per input row), 'sibdiff' (when some family has 2+ sibs); with rdr=True also
    'rdr_3comp' (rdr_vp, rdr_vo, rdr_c) and 'rdr_2comp' (rdr_vp, rdr_vo), always under the null
    and with r ignored.  The headline (D-0084 choice 2) is pooled_m1's alpha (= Theta at r = 0)
    with its delta.  'exact' is False for RDR rows when some family has 2+ phenotyped sibs (the
    RDR closed form assumes unrelated probands).  Inputs as in `neff_direct`."""
    rows = []

    def add(est, res, targets):
        for tg in targets:
            v = res[tg]
            rows.append({'estimator': est, 'target': tg, 'N': res['N'], 'Theta': res['Theta'],
                         'neff': v, 'neff_per_proband': v / res['N'] if res['N'] > 0 else math.nan,
                         'r': res['r'], 'estimable': res['estimable'][tg], 'exact': True})

    kw = dict(family_size=family_size, count=count, r=r)
    tp_in = theta_perp
    add('pooled_m1', neff_direct(tp_in, omega=omega, model='m1', **kw), TARGETS)
    if omega is not None:
        add('pooled_m2', neff_direct(tp_in, omega=omega, model='m2', **kw), TARGETS)
    add('stratified', neff_direct(tp_in, omega=omega, model='m1', estimator='stratified', **kw),
        ('delta',))
    tp, om, n, w, s2, _ = _families(tp_in, omega, family_size, count, None, 'm1')
    if np.any(n > 1):
        add('sibdiff', neff_direct(tp_in, omega=omega, estimator='sibdiff', **kw), ('delta',))
    if rdr:
        related = bool(np.any(n > 1))
        for nc in (3, 2):
            res = neff_rdr(tp, ncomp=nc, count=w * n)
            for comp in RDR_COMPONENTS[:nc]:
                v = res[comp]['neff']
                rows.append({'estimator': 'rdr_%dcomp' % nc, 'target': 'rdr_' + comp.replace('_', ''),
                             'N': res['N'], 'Theta': res['Theta'], 'neff': v,
                             'neff_per_proband': v / res['N'] if res['N'] > 0 else math.nan,
                             'r': 0.0, 'estimable': res[comp]['estimable'], 'exact': not related})
    return rows


def summarize(neff_snp):
    """Genome-wide summary of per-SNP N_eff (D-0084 choice 4: both reported, the median leads):
    {'median', 'harmonic_mean', 'n_snps', 'n_skipped'}.  The harmonic mean 1 / mean(1 / N_eff)
    is the exact average for variances (a SNP with N_eff 0 makes it 0); the median is Tan et
    al.'s robust summary.  Non-finite and negative entries are skipped."""
    v = np.asarray(neff_snp, dtype=np.float64).reshape(-1)
    ok = np.isfinite(v) & (v >= 0)
    x = v[ok]
    if x.size == 0:
        return {'median': math.nan, 'harmonic_mean': math.nan, 'n_snps': 0, 'n_skipped': int(v.size)}
    with np.errstate(divide='ignore'):
        hm = 0.0 if np.any(x == 0) else float(1.0 / np.mean(1.0 / x))
    return {'median': float(np.median(x)), 'harmonic_mean': hm, 'n_snps': int(x.size),
            'n_skipped': int(v.size - x.size)}


def _fmt(x):
    if x is None or not np.isfinite(x):
        return 'NA'
    return '{:,.0f}'.format(x) if abs(x) >= 10 else '{:.3g}'.format(x)


def log_line(res, pred=None):
    """One log line for a GWAS N_eff result (a `neff_direct` / `pooled_m1` dict), in the
    convention of neff_design.md section 6, e.g.
    'N_eff (trio units) direct 8,251 [pred 8,250] NTC 4,970 population 16,000; per proband 0.52'.
    `pred` (a number) adds the a-priori direct value in brackets."""
    s = 'N_eff (trio units) direct ' + _fmt(res['delta'])
    if pred is not None:
        s += ' [pred %s]' % _fmt(pred)
    if np.isfinite(res.get('alpha', math.nan)):
        s += ' NTC ' + _fmt(res['alpha'])
    if np.isfinite(res.get('beta', math.nan)):
        s += ' population ' + _fmt(res['beta'])
    N = res.get('N')
    if N:
        s += '; per proband {:.3g}'.format(res['delta'] / N)
    return s


# --------------------------------------------------------------------------
# units
# --------------------------------------------------------------------------
def _target_factor(target):
    if target == 'delta':
        return 2.0
    if target in ('alpha', 'beta'):
        return 1.0
    raise ValueError("target must be 'delta', 'alpha' or 'beta'")


def neff_from_se(se, freq, sigma2, target='delta'):
    """Realized N_eff in trio units from a fit's standard errors (tier C): 2 sigma2 / (V SE^2)
    for delta, sigma2 / (V SE^2) for alpha and beta, V = 2 f (1 - f), sigma2 the fit's residual
    variance (for GLS with a sibship component: sigma2_s + sigma2_e).  Broadcasts."""
    se = np.asarray(se, dtype=np.float64)
    f = np.asarray(freq, dtype=np.float64)
    V = 2.0 * f * (1.0 - f)
    with np.errstate(divide='ignore', invalid='ignore'):
        return _out(_target_factor(target) * np.asarray(sigma2, dtype=np.float64) / (V * se * se))


def predicted_se(neff, freq, sigma2_eff, target='delta'):
    """Predicted SE from an N_eff (neff_design.md 2.6): sqrt(2 sigma2_eff / (V N_eff)) for delta,
    sqrt(sigma2_eff / (V N_eff)) for alpha and beta.  sigma2_eff = sigma2 + alpha' P alpha
    (Young et al. 2022 SN Lemma 4; negligible for a single SNP, not for a polygenic index); use
    the N_eff at the trait's r.  Broadcasts."""
    n = np.asarray(neff, dtype=np.float64)
    f = np.asarray(freq, dtype=np.float64)
    V = 2.0 * f * (1.0 - f)
    with np.errstate(divide='ignore', invalid='ignore'):
        return _out(np.sqrt(_target_factor(target) * np.asarray(sigma2_eff, dtype=np.float64) / (V * n)))


def to_tan(neff, target='delta', sigma2_y=1.0, sigma2_eps=1.0):
    """Trio-equivalent N_eff -> Tan et al.'s unrelated-GWAS unit sigma_y^2 / (V Var):
    (1/2)(sigma2_y / sigma2_eps) N_eff for delta (a trio is worth about half an unrelated
    individual for direct effects), (sigma2_y / sigma2_eps) N_eff for alpha and beta.
    sigma2_eps is the marginal residual variance (about sigma2_y (1 - R^2_covariates))."""
    k = (sigma2_y / sigma2_eps) / _target_factor(target)
    return _out(k * np.asarray(neff, dtype=np.float64))


def from_tan(neff_tan, target='delta', sigma2_y=1.0, sigma2_eps=1.0):
    """Inverse of `to_tan`."""
    k = (sigma2_y / sigma2_eps) / _target_factor(target)
    return _out(np.asarray(neff_tan, dtype=np.float64) / k)


def residual_inflation(alpha, pcov, freq):
    """alpha' P alpha, the residual variance added by imputation error (Young et al. 2022 SN
    Lemma 4), for NTCs alpha = (alpha_p, alpha_m) (or a scalar average NTC, applied to both),
    pcov in V units (..., 2, 2) and allele frequency f: V alpha' P~ alpha.  E.g. a duo with the
    father from phase (P~_pp = 1/2): f (1 - f) alpha_p^2 (Guan et al. SN 2.1.2)."""
    a = np.asarray(alpha, dtype=np.float64)
    if a.ndim == 0:
        a = np.array([a, a])
    P = np.asarray(pcov, dtype=np.float64)
    f = np.asarray(freq, dtype=np.float64)
    return _out(2.0 * f * (1.0 - f) * np.einsum('i,...ij,j->...', a, P, a))


# --------------------------------------------------------------------------
# calibration (D-0084 choice 6)
# --------------------------------------------------------------------------
def theta_perp_empirical(g, par_sum, freq, snp_axis=-1):
    """Empirical theta_perp per proband: the mean over SNPs of ((S_hat - 4f) - (g - 2f))^2 / V
    (neff_design.md section 3).  Under C1 (calibration) its expectation is the reported
    theta_perp; a wrong prior, IBD errors or a pooled mean under structure show as a gap before
    any phenotype is used.

    g, par_sum  proband dosages and imputed parental sums of the same shape, SNPs along
                `snp_axis`; NaN entries are skipped
    freq        allele frequencies along the SNP axis (the frequencies the imputation used)
    Monomorphic SNPs (V = 0) are skipped.  Returns the per-proband means (SNP axis removed)."""
    g = np.moveaxis(np.asarray(g, dtype=np.float64), snp_axis, -1)
    s = np.moveaxis(np.asarray(par_sum, dtype=np.float64), snp_axis, -1)
    if g.shape != s.shape:
        raise ValueError('g and par_sum must have the same shape')
    f = np.asarray(freq, dtype=np.float64)
    V = 2.0 * f * (1.0 - f)
    with np.errstate(divide='ignore', invalid='ignore'):
        e2 = ((s - 4.0 * f) - (g - 2.0 * f)) ** 2 / V
    e2 = np.where(V > 0, e2, np.nan)
    with np.errstate(invalid='ignore'):
        return _out(np.nanmean(e2, axis=-1))


def calibration(theta_perp_emp, theta_perp, groups=None, tol=CALIBRATION_TOL):
    """Calibration statistic: empirical vs reported theta_perp, summed per group (method or
    configuration), flagged when the ratio is off by more than `tol` (5%, D-0084 choice 6).

    Returns {group: {'n', 'sum_emp', 'sum_reported', 'ratio', 'flag'}} ('all' when groups is
    None).  Where the reported sum is 0 (lone probands) the ratio is NaN and the flag is raised
    when the mean empirical theta_perp exceeds `tol` itself.  Pairs with a NaN on either side
    are skipped.  Interpretation: tier B (what the SE will say) follows the empirical value,
    tier A (what it should be) the reported one; a gap means bias, not information."""
    e = np.asarray(theta_perp_emp, dtype=np.float64).reshape(-1)
    t = np.asarray(theta_perp, dtype=np.float64).reshape(-1)
    if e.size != t.size:
        raise ValueError('theta_perp_emp and theta_perp must have one entry per proband')
    if groups is None:
        lab = np.full(e.size, 'all', dtype=object)
    else:
        lab = np.asarray(groups, dtype=object).reshape(-1)
    if lab.size != e.size:
        raise ValueError('groups must have one entry per proband')
    ok = np.isfinite(e) & np.isfinite(t)
    out = {}
    for g in dict.fromkeys(lab[ok].tolist()):
        m = ok & (lab == g)
        se, st, k = float(e[m].sum()), float(t[m].sum()), int(m.sum())
        if st > 0:
            ratio = se / st
            flag = bool(abs(ratio - 1.0) > tol)
        else:
            ratio = math.nan
            flag = bool(se / max(k, 1) > tol)
        out[g] = {'n': k, 'sum_emp': se, 'sum_reported': st, 'ratio': ratio, 'flag': flag}
    return out
