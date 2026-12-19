"""Imputation of GWAS summary statistics from a reference panel (Pasaniuc et al. 2014; the
estimator of ImpG-Summary, DIST, RAISS and SSimp).

Under the null the Z-scores of a region are multivariate normal with the LD matrix C as
covariance, so the Z-scores of untyped SNPs (m) given the typed ones (o) have conditional
mean and explained variance

    mu  = C_mo P z_o            R2 = Cov(z_m, mu)^2 / Var(mu)   P = (C_oo + ridge I)^+

(R2 = diag(C_mo P C_om) when there is no ridge or shrinkage)
where ^+ is a pseudo-inverse that drops the eigen-directions whose eigenvalue is below
`eigen_threshold` times the largest one (RAISS's regularisation: its defaults are ridge 0.1
and threshold 0.1).  Optionally the correlations are first shrunk towards the identity,
C <- (1 - s) C + s I, with s = 2 / sqrt(panel size) (SSimp's regularisation).

What is done differently from the published programs:

  * No LD matrix is precomputed, stored or read.  Everything is computed from the panel's
    genotypes X (rows = SNPs, standardised).  With p_o typed SNPs in a window and n panel
    individuals, the spectral decomposition of C_oo = X_o X_o' / (n - 1) is taken from
    whichever Gram matrix is smaller: p_o x p_o, or the n x n matrix X_o' X_o / (n - 1)
    (same non-zero eigenvalues; eigenvectors V = X_o U / sqrt((n - 1) s)).  Dense GWAS
    with thousands of typed SNPs per window therefore cost n^2 p_o, not p_o^3.
  * mu and R2 are written in the eigenbasis: with A = C_mo V and f_k = 1 / (s_k + ridge) on
    the kept directions,  mu = A (f * V' z_o), and Var(mu), Cov(z_m, mu) are weighted sums
    of A * A (see `_null_moments`).  The decomposition does
    not depend on the trait, so for T traits typed at the same SNPs the cost per extra trait
    is one small matrix product: V' Z_o is p_o x T and mu is p_m x T.
  * Traits typed at different SNPs are grouped by their pattern of typed SNPs in the window;
    the genotypes of the window are decoded once for all patterns.

`operator()` builds the decomposition for one set of typed SNPs, `apply()` imputes any
number of traits with it.  `dense()` is the textbook implementation used in the tests.
"""
import numpy as np
import scipy.linalg as sla


class Operator(object):
    """Imputation operator of one window and one set of typed SNPs.

    s      eigenvalues of the (shrunk) typed-typed LD matrix that are kept
    f      1 / (s + ridge) for those
    A      C_mo V           (p_m x r)
    VtX    how V' is applied to typed Z-scores: ('snp', V') or ('sample', U' / sqrt((n-1) s), X_o)
    r2     explained variance of every untyped SNP, Cov(z_m, mu)^2 / Var(mu) (clipped to [0, 1])
    var    null variance of mu (mu / sqrt(var) has unit null variance); cov  Cov(z_m, mu)
    ld     LD score of every untyped SNP with the typed ones (sum of squared correlations)
    """

    def apply(self, Zo):
        """Z-scores of the typed SNPs (p_o, or p_o x T) -> conditional means (p_m [x T])"""
        Zo = np.asarray(Zo, dtype=np.float64)
        one = Zo.ndim == 1
        Z2 = Zo[:, None] if one else Zo
        if self.kind == 'snp':
            proj = self.Vt @ Z2
        else:
            proj = self.Ut_scaled @ (self.Xo.T @ Z2)
        mu = self.A @ (self.f[:, None] * proj)
        return mu[:, 0] if one else mu


def _null_moments(op, shrink):
    """Exact null moments of mu under the panel LD (before shrinkage):  Var(mu) and
    Cov(z_m, mu) per untyped SNP, and r2 = Cov^2 / Var.

    With c = 1 - shrink the shrunk typed-typed matrix is c C_oo + shrink I, so in its eigenbasis
    the panel matrix is diagonal with (s - shrink) / c, and the panel C_mo V is A / c:
        Var(mu) = sum_k A_k^2 f_k^2 (s_k - shrink) / c,   Cov = sum_k A_k^2 f_k / c.
    (diag(C_mo P C_om) = sum A^2 f, reported before, equals both only without ridge and
    shrinkage; with them the unit-scaled Z-scores had null variance 0.97 or 1.04.)"""
    c = 1.0 - shrink
    A2 = op.A * op.A
    op.cov = (A2 @ op.f) / c
    op.var = (A2 @ (op.f * op.f * np.maximum(op.s - shrink, 0.0))) / c
    with np.errstate(invalid='ignore', divide='ignore'):
        r2 = np.where(op.var > 0, op.cov * op.cov / op.var, 0.0)
    op.r2 = np.clip(r2, 0.0, 1.0)


def shrink_value(shrink, n):
    """'2/sqrt(n)' (SSimp's default) or a number; 0 = no shrinkage"""
    if shrink is None:
        return 0.0
    if isinstance(shrink, str):
        return 2.0 / np.sqrt(n) if shrink.replace(' ', '') == '2/sqrt(n)' else float(shrink)
    return float(shrink)


def operator(Xo, Xm, ridge=0.1, eigen_threshold=0.1, shrink=0.0, w_oo=None, d_o=None):
    """Imputation operator from standardised genotypes (rows = SNPs; each row has mean 0 and
    sample variance 1 over the n panel individuals).

    Xo, Xm          typed / untyped SNPs, p_o x n and p_m x n
    ridge           added to the diagonal of the typed-typed LD matrix
    eigen_threshold eigen-directions with (eigenvalue + ridge) below this fraction of the
                    largest are dropped
    shrink          correlations are multiplied by (1 - shrink) off the diagonal
    w_oo, d_o       per-SNP sample sizes (see `varying_n`): C_oo is multiplied element-wise
                    by w_oo (unit diagonal) and the columns of C_mo by d_o.  Forces the
                    SNP-space path.
    """
    po, n = Xo.shape
    op = Operator()
    c = 1.0 - shrink
    if w_oo is not None or po <= n:
        return from_blocks((Xo @ Xo.T) / (n - 1), (Xm @ Xo.T) / (n - 1), ridge, eigen_threshold, shrink, w_oo, d_o)
    else:
        K = (Xo.T @ Xo) / (n - 1)                       # n x n: same non-zero spectrum as C_oo
        s0, U = sla.eigh(K, check_finite=False)
        pos = s0 > 1e-10 * max(s0[-1], 1e-300)
        s0, U = s0[pos], U[:, pos]
        B = Xm @ U                                      # p_m x r
        op.ld = (B * B) @ s0 / (n - 1) * (c * c)
        # shrinkage is an affine map of the spectrum on the row space of X_o; off it the
        # shrunk matrix has the eigenvalue `shrink`, which never contributes (C_mo is zero there)
        s = c * s0 + shrink
        keep = (s + ridge) >= eigen_threshold * (s[-1] + ridge)
        s, U, B, s0 = s[keep], U[:, keep], B[:, keep], s0[keep]
        op.kind = 'sample'
        op.Ut_scaled = np.ascontiguousarray((U / np.sqrt((n - 1) * s0)).T)
        op.Xo = Xo
        op.A = B * (c * np.sqrt(s0 / (n - 1)))
    op.s = s
    op.f = 1.0 / (s + ridge)
    _null_moments(op, shrink)
    return op


def from_blocks(Coo, Cmo, ridge=0.1, eigen_threshold=0.1, shrink=0.0, w_oo=None, d_o=None):
    """The operator from the typed-typed and untyped-typed blocks of the panel's correlation
    matrix (both are modified in place).  Used directly when several sets of typed SNPs in
    one window are served from one cross-product of the genotypes (see sumstats/impute.py)."""
    op = Operator()
    c = 1.0 - shrink
    if shrink:
        Coo *= c
        Cmo *= c
    if w_oo is not None:
        Coo *= w_oo
        Cmo *= d_o
    Coo[np.diag_indices_from(Coo)] = 1.0
    s, V = sla.eigh(Coo, check_finite=False, overwrite_a=True)
    keep = ((s + ridge) >= eigen_threshold * (s[-1] + ridge)) & ((s + ridge) > 0)
    s, V = s[keep], V[:, keep]
    op.kind, op.Vt = 'snp', np.ascontiguousarray(V.T)
    op.A = Cmo @ V
    op.ld = np.einsum('ij,ij->i', Cmo, Cmo)
    op.s = s
    op.f = 1.0 / (s + ridge)
    _null_moments(op, shrink)
    return op


def varying_n(N, mode):
    """Weights that account for typed SNPs measured in different numbers of individuals
    (as SSimp's --missingness).  With N_max the largest sample size, the correlation of the
    Z-scores of SNPs i and j is c_ij N_ij / sqrt(N_i N_j), where the number of shared
    individuals N_ij is min(N_i, N_j) ('dep': the smaller sample is nested in the larger)
    or N_i N_j / N_max ('ind': individuals are missing independently).  An untyped SNP is
    imputed as if measured in all N_max individuals.
    Returns (w_oo, d_o): the element-wise factor of C_oo and the column factor of C_mo."""
    N = np.asarray(N, dtype=np.float64)
    d = np.sqrt(N / N.max())
    if mode == 'ind':
        w = np.outer(d, d)
    elif mode == 'dep':
        w = np.minimum.outer(N, N) / np.sqrt(np.outer(N, N))
    else:
        raise ValueError("mode must be 'dep' or 'ind'")
    np.fill_diagonal(w, 1.0)
    return w, d


def dense(C, typed, untyped, Zo, ridge=0.1, eigen_threshold=0.1, shrink=0.0, w_oo=None, d_o=None):
    """Textbook implementation from a full correlation matrix C (tests):
    returns (mu, r2, ld score) for the untyped SNPs."""
    C = np.array(C, dtype=np.float64)
    if shrink:
        C = (1.0 - shrink) * C
        np.fill_diagonal(C, 1.0)
    Coo, Cmo = C[np.ix_(typed, typed)].copy(), C[np.ix_(untyped, typed)].copy()
    if w_oo is not None:
        Coo *= w_oo
        np.fill_diagonal(Coo, 1.0)
        Cmo *= d_o
    s, V = np.linalg.eigh(Coo + ridge * np.eye(len(typed)))
    keep = s >= eigen_threshold * s[-1]
    P = (V[:, keep] / s[keep]) @ V[:, keep].T
    mu = Cmo @ (P @ Zo)
    # null moments under the panel LD before shrinkage (weights kept)
    c = 1.0 - shrink
    Too = (Coo - shrink * np.eye(len(typed))) / c
    Tmo = Cmo / c
    var = np.einsum('ij,jk,ik->i', Cmo @ P, Too, Cmo @ P)
    cov = np.einsum('ij,ij->i', Tmo @ P, Cmo)
    r2 = np.clip(np.where(var > 0, cov * cov / np.where(var > 0, var, 1.0), 0.0), 0.0, 1.0)
    return mu, r2, np.einsum('ij,ij->i', Cmo, Cmo)
