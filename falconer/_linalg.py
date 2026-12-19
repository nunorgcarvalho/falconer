"""Small dense linear-algebra helpers shared by falconer's regression code."""
import numpy as np


def independent_columns(A, rtol=1e-10):
    """Boolean mask of the columns of A that are linearly independent of the kept columns
    before them, in column order (so a leading intercept is always kept).

    Column j is kept when the diagonal of the unpivoted QR factor, |R_jj| (the norm of
    a_j's residual on columns 0..j-1), exceeds rtol * ||a_j||.  The QR factor of a
    rank-deficient A is used only for this selection: its Q columns at kept positions do
    not span col(A) when a dependent column precedes an independent one, so callers must
    re-factor A[:, mask] (see `orthonormal_basis`)."""
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[1] == 0:
        return np.zeros(A.shape[1] if A.ndim == 2 else 0, dtype=bool)
    k = min(A.shape)
    R = np.linalg.qr(A, mode='r')
    d = np.zeros(A.shape[1])
    d[:k] = np.abs(np.diag(R))[:k]
    norms = np.linalg.norm(A, axis=0)
    return (norms > 0) & (d > rtol * norms)


def orthonormal_basis(A, rtol=1e-10):
    """Orthonormal basis of col(A) from its independent columns (`independent_columns`).
    Returns (Q (n, r), R (r, r), keep mask) with A[:, keep] = Q R."""
    A = np.asarray(A, dtype=np.float64)
    keep = independent_columns(A, rtol)
    if not keep.any():
        return np.zeros((A.shape[0], 0)), np.zeros((0, 0)), keep
    Q, R = np.linalg.qr(A[:, keep])
    return Q, R, keep
