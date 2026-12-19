"""Shared numerical and input-preparation utilities for Haseman-Elston and RDR estimators
(`he.py`, `he_stream.py`, `he_cross.py`, `he_pairs.py`, `rdr.py`, `rdr_stream.py`)."""
import numpy as np

from ._tools import import_tool

__all__ = ['make_logger', 'sd_from_cov', 'shares', 'shares_cov_delta',
           'jackknife_cov', 'jackknife_se', 'contiguous_blocks', 'resolve_blocks',
           'prep_covariates', 'prep_y_X', 'orthonormalize_covariates']


def make_logger(log=None):
    """Return (msgs, say) collecting log lines and optionally forwarding to `log`."""
    msgs = []

    def say(*a):
        line = ' '.join(str(x) for x in a)
        msgs.append(line)
        if log is not None:
            log(line)

    return msgs, say


def sd_from_cov(C):
    """Square root of the diagonal of a covariance matrix (NaN-safe)."""
    with np.errstate(invalid='ignore'):
        return np.sqrt(np.diag(C))


def shares(th):
    """(..., K + 1) variance components -> (..., K + 2): the K + 1 shares, then h2."""
    tot = th.sum(axis=-1, keepdims=True)
    return np.concatenate([th / tot, th[..., :-1].sum(axis=-1, keepdims=True) / tot], axis=-1)


def shares_cov_delta(theta, cov, shares_val=None):
    """Delta-method covariance of (shares[:K+1], h2) from variance-component covariance `cov`."""
    K = theta.shape[0] - 1
    sh = shares(theta) if shares_val is None else shares_val
    tot = theta.sum()
    J = np.zeros((K + 2, K + 1))
    J[:K + 1] = (np.eye(K + 1) - sh[:K + 1, None]) / tot
    J[K + 1] = (np.r_[np.ones(K), 0.0] - sh[K + 1]) / tot
    return J @ cov @ J.T


def jackknife_cov(Z):
    """Delete-one-block jackknife covariance matrix of (B, p) leave-one-out estimates `Z`."""
    B = Z.shape[0]
    with np.errstate(invalid='ignore'):
        D = Z - Z.mean(axis=0)
        return ((B - 1) / B) * (D.T @ D)


def jackknife_se(L, axis=0, nan_policy='propagate'):
    """Delete-one-block jackknife standard errors of leave-one-out array `L` along `axis`."""
    L = np.asarray(L, dtype=np.float64)
    B = L.shape[axis]
    with np.errstate(invalid='ignore'):
        if nan_policy == 'propagate':
            return np.sqrt((B - 1) / B * ((L - L.mean(axis=axis, keepdims=True)) ** 2).sum(axis=axis))
        ok = np.isfinite(L)
        cnt = ok.sum(axis=axis)
        mean = np.where(cnt > 0, np.where(ok, L, 0.0).sum(axis=axis) / np.maximum(cnt, 1), np.nan)
        ss = np.where(ok, (L - np.expand_dims(mean, axis)) ** 2, 0.0).sum(axis=axis)
        return np.where(cnt >= 2, np.sqrt((cnt - 1.0) / np.maximum(cnt, 1) * ss), np.nan)


def contiguous_blocks(n, n_blocks, groups=None):
    """(n,) jackknife block per individual: contiguous runs in order, or whole groups."""
    if groups is None:
        B = max(2, min(int(n_blocks), n))
        return (np.arange(n) * B // n).astype(np.int64)
    _, code = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = int(code.max()) + 1 if n else 0
    if n_groups < 2:
        raise ValueError('groups must define at least two jackknife units')
    B = max(2, min(int(n_blocks), n_groups))
    return (code * B // n_groups).astype(np.int64)


def resolve_blocks(n, groups, blocks, n_blocks):
    """Resolve jackknife block assignment: returns (block (n,), B, method).

    Given integer blocks: B is the number of distinct labels, relabeled 0..B-1; n_blocks is ignored."""
    if blocks is not None and not isinstance(blocks, str):
        blk = np.asarray(blocks)
        if blk.shape != (n,) or blk.dtype.kind not in 'iu':
            raise ValueError('blocks must be "hash", "contiguous" or one integer block per individual (%d)' % n)
        if n and blk.min() < 0:
            raise ValueError('block numbers must be non-negative')
        # B = number of distinct given labels (relabeled 0..B-1), whatever n_blocks is: empty
        # blocks (a gap in the labels, or n_blocks above the labels) would inflate the jackknife.
        uniq, blk = np.unique(blk, return_inverse=True)
        B = len(uniq)
        if B < 2:
            raise ValueError('the jackknife needs at least two blocks')
        return blk.astype(np.int64), B, 'given'
    method = blocks if blocks is not None else ('hash' if groups is not None else 'contiguous')
    if method == 'hash':
        if groups is None:
            raise ValueError("blocks='hash' places groups (families) in blocks: give groups=")
        from .relreg import assign_blocks
        B = int(n_blocks)
        return assign_blocks(groups, n_blocks=B, method='hash'), B, 'hash'
    if method == 'contiguous':
        blk = contiguous_blocks(n, n_blocks, groups)
        return blk, int(blk.max()) + 1, 'contiguous'
    raise ValueError("blocks must be 'hash', 'contiguous' or an integer array, got %r" % (blocks,))


def prep_covariates(n_all, X, add_intercept=True, covariate_names=None, require_nonempty=True):
    """Validate covariate matrix `X`, prepend intercept if requested, return (X, cnames)."""
    if X is None:
        X = np.zeros((n_all, 0))
        cnames = []
    else:
        X = np.asarray(X, dtype=np.float64)
        X = X[:, None] if X.ndim == 1 else X
        if X.shape[0] != n_all:
            raise ValueError('X must have one row per individual (%d), got %s' % (n_all, X.shape))
        cnames = list(covariate_names) if covariate_names is not None else \
            ['x%d' % (j + 1) for j in range(X.shape[1])]
        if len(cnames) != X.shape[1]:
            raise ValueError('covariate_names must name each column of X')
    if add_intercept:
        X = np.column_stack([np.ones(n_all), X])
        cnames = ['intercept'] + cnames
    if require_nonempty and X.shape[1] == 0:
        raise ValueError('no fixed effects: add_intercept=False needs covariates in X')
    return X, cnames


def prep_y_X(n_all, y, X, add_intercept, covariate_names, say):
    """Validate 1-D phenotype `y` and covariates `X`; return (keep, y, X, cnames)."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1 or y.shape[0] != n_all:
        raise ValueError('y must be (n,) with one value per individual (%d), got shape %s'
                         % (n_all, y.shape))
    X, cnames = prep_covariates(n_all, X, add_intercept, covariate_names, require_nonempty=True)
    keep = np.flatnonzero(np.isfinite(y) & np.all(np.isfinite(X), axis=1))
    if len(keep) < n_all:
        say('%d of %d individuals have the phenotype and every covariate observed' % (len(keep), n_all))
    if len(keep) < 10:
        raise ValueError('there are <10 individuals in analysis.')
    return keep, y, X, cnames


def orthonormalize_covariates(Xk, cnames, say):
    """Drop collinear columns of `Xk` and compute economic QR basis `Q`: returns (Q, cnames)."""
    from scipy.linalg import qr
    inout = import_tool('fastgreml', 'inout')
    Xk, cnames = inout.independent_columns(Xk, cnames, say)
    if Xk.shape[1]:
        Q, _ = qr(Xk, mode='economic')
    else:
        Q = np.zeros((Xk.shape[0], 0))
    return Q, list(cnames)
