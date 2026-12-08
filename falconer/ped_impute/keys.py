r"""Canonical keys of pedigree hypotheses (pedImpute layer 3, J-1; joint design section 5, item 6).

`slots.Partition.canonical_key` is the same for all mirror images of a hypothesis, but it
depends on how the block's people are numbered (the partition's person $q$ is row `reps[q]`),
so two runs that list the same people in another order give different bytes.  A key that
scores can be cached and compared by (a transmission-chain run on one scoring window, a
second search of the same people) must not.  `pedigree_key` is that key:

* **stable across input order**: people are sorted by a caller-given id (the individual's id;
  by default the partition's own person index) before the slot classes are numbered, so any
  numbering of the same people gives the same key;
* **the same for mirror images**: the smallest key over the mirror images of the unoriented
  couples (all of them up to `slots.MAX_EXACT_GROUPS` groups whose swap changes the
  hypothesis, a greedy local minimum beyond, which never merges different pedigrees);
* **restrictable to a window**: with `people` (local indices) the key describes the
  pedigree restricted to those people, the identification of their slots (and so of the
  ancestors they share) and nothing outside; two hypotheses that differ only outside the
  window have the same key, and only the mirror groups that touch the window are enumerated.

A key is a hashable tuple `(depth, ids, labels)`: the ids of the people in the key in sorted
order (so keys of different people sets never collide) and the big-endian int32 bytes of the
slot classes, numbered by first appearance in that order.  Two partitions of the same depth
have equal keys iff the same people sit in the same pedigree up to mirror images.

Public names: pedigree_key, relabel_rows, image_labels.
"""
import itertools

import numpy as np

from . import slots as Sl

__all__ = ['pedigree_key', 'relabel_rows', 'image_labels']


def relabel_rows(L):
    """Each row of an (I, N) label array renumbered by first appearance (the labels of
    `slots._rgs_key`, row by row)."""
    I, N = L.shape
    C = int(L.max()) + 1
    key = (np.arange(I, dtype=np.int64)[:, None] * C + L).ravel()
    uk, first, inv = np.unique(key, return_index=True, return_inverse=True)
    row_u = uk // C
    order = np.argsort(first, kind='stable')         # row by row, by first position
    rank = np.empty(uk.size, dtype=np.int64)
    rank[order] = np.arange(uk.size)
    start = np.searchsorted(np.sort(row_u), np.arange(I))
    return (rank - start[row_u])[inv.ravel()].reshape(I, N)


def image_labels(P, flips):
    """(I, N) slot labels of the mirror images of P that swap the parents of the classes
    where flips (I, C) is True (`Partition._image`, all at once)."""
    q, Ly = P.quotient(), P._L
    I = flips.shape[0]
    m = np.where(flips, q.father[None, :], q.mother[None, :])
    f = np.where(flips, q.mother[None, :], q.father[None, :])
    C = np.empty((I, P.n, P.S), dtype=np.int64)
    C[:, :, 0] = q.node_of_row[None, :]
    rows = np.arange(I)[:, None]
    for k in Ly.inner_k:
        x = C[:, :, k]
        C[:, :, 2 * k + 1] = m[rows, x]
        C[:, :, 2 * k + 2] = f[rows, x]
    return C.reshape(I, -1)


def _masks(P, people):
    """Flip masks of the unoriented groups whose swap changes P and, when `people` is given,
    touches the slots of those people that have parent slots."""
    masks = P.mirror_groups()
    if people is None or not masks:
        return masks
    q, S = P.quotient(), P.S
    inner = [k for k in range(S) if Sl.slot_depth(k) < P.depth]
    cls = np.unique(q.cls[[p * S + k for p in people for k in inner]])
    return [mk for mk in masks if mk[cls].any()]


def pedigree_key(P, ids=None, people=None, *, exact_groups=Sl.MAX_EXACT_GROUPS):
    """The canonical key of partition P (module notes).

    ids     one id per person of P (default: the person indices 0..n-1, which is stable only
            while the people keep their numbering); distinct, compared as strings unless
            omitted
    people  local indices of the people the key describes (default all): the key of the
            pedigree restricted to them
    """
    n, S = P.n, P.S
    if ids is None:
        ids = list(range(n))
    else:
        ids = [str(x) for x in ids]
        if len(ids) != n:
            raise ValueError('%d ids for %d people' % (len(ids), n))
    if len(set(ids)) != len(ids):
        raise ValueError('ids must be distinct')
    sel = list(range(n)) if people is None else sorted({int(p) for p in people})
    if any(not 0 <= p < n for p in sel):
        raise IndexError('person out of range')
    order = np.array(sorted(sel, key=lambda p: ids[p]), dtype=np.int64)
    masks = _masks(P, None if people is None else order)
    nc = P.quotient().n_classes

    def labels(flips):
        lab = image_labels(P, flips).reshape(flips.shape[0], n, S)[:, order, :]
        return relabel_rows(lab.reshape(flips.shape[0], -1)).astype('>i4')

    if len(masks) <= exact_groups:
        if masks:
            bits = np.array(list(itertools.product((0, 1), repeat=len(masks))),
                            dtype=np.int64)
            flips = (bits @ np.array(masks, dtype=np.int64)) % 2 == 1
        else:
            flips = np.zeros((1, nc), dtype=bool)
        best = min(r.tobytes() for r in labels(flips))
    else:                                       # greedy local minimum
        flip = np.zeros(nc, dtype=bool)
        best = labels(flip[None, :])[0].tobytes()
        improved = True
        while improved:
            improved = False
            for mk in masks:
                k = labels((flip ^ mk)[None, :])[0].tobytes()
                if k < best:
                    best, flip, improved = k, flip ^ mk, True
    return (int(P.depth), tuple(ids[p] for p in order), best)
