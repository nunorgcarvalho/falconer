"""Distinct rows of a 2-D integer array, without ``np.unique(..., axis=0)``.

``np.unique(a, axis=0)`` views each row as one structured scalar and compares those through
numpy's Python-level field promotion, which turns any exception raised meanwhile (a signal
handler's timeout, a ``KeyboardInterrupt``, a ``MemoryError``) into a misleading ``TypeError``
("Cannot compare structured arrays unless they have a common dtype").  `unique_rows` uses a
lexicographic sort and plain element comparisons instead, so such exceptions surface as they
are.  It returns the same rows in the same (lexicographic) order as ``np.unique(a, axis=0)``.
"""

import numpy as np


def unique_rows(a, return_index=False):
    """Distinct rows of the 2-D array ``a`` in lexicographic order, and the inverse
    ``(n,) int64`` (``a == rows[inv]``); with ``return_index`` also the first occurrence of
    each distinct row, as ``(rows, first, inv)``.  A 0-column array with rows has one
    distinct (empty) row."""
    a = np.ascontiguousarray(a)
    if a.ndim != 2:
        raise ValueError(f"unique_rows expects a 2-D array, got shape {a.shape}")
    n, m = a.shape
    if n == 0:
        rows, first, inv = a[:0], np.zeros(0, np.int64), np.zeros(0, np.int64)
    elif m == 0:
        rows, first, inv = a[:1], np.zeros(1, np.int64), np.zeros(n, np.int64)
    else:
        # lexsort's last key is the primary one: column 0 first, as np.unique sorts; stable,
        # so the first row of each run is the first occurrence
        order = np.lexsort(a.T[::-1])
        s = a[order]
        new = np.empty(n, bool)
        new[0] = True
        new[1:] = (s[1:] != s[:-1]).any(axis=1)
        inv = np.empty(n, np.int64)
        inv[order] = np.cumsum(new) - 1
        rows, first = s[new], order[new].astype(np.int64)
    return (rows, first, inv) if return_index else (rows, inv)
