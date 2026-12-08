r"""Pluggable genetic scorer for pedImpute layer 3 (J-1; joint design section 5, items 1, 2, 6, 9).

Layer 3 weighs the pedigrees of a block by

$$\log w(H) = \underbrace{\pi(H)}_{\text{prior}} + \underbrace{\log p(\text{ages}\mid H)}_{\text{ages}}
  + \underbrace{\textstyle\sum_{(i,j)} g_{ij}(H)}_{\text{genetic}} + \text{extra}.$$

`search.Hypothesis` keeps the four parts apart (`structure`, `ages`, `pair_terms` per pair,
`extra`; `Hypothesis.parts`), and the genetic term $g_{ij}$ is the *composite* score, the
layer-1 likelihood of the pair's summary statistics.  This module replaces it, for the pairs
an external scorer covers, by a log likelihood computed elsewhere (later, the transmission
chain's $\log Z_H$ on a fixed scoring window):

$$\log w(H) = \pi(H) + \log p(\text{ages}\mid H) + \ell_{\text{ext}}(H)
  + \sum_{(i,j) \notin C} g_{ij}(H) + \text{extra},$$

with $C$ the covered pairs.  Pairs outside $C$ keep their composite terms, the same way under
every candidate.  The default scorer is the composite one: nothing here runs unless an
`ExternalScorer` is given, and results are then unchanged.

Rules that keep the weights meaningful (joint design section 2):

* every candidate of the block is scored on the same data: the scorer must return a value for
  every kept hypothesis, or `rescore_genetic` raises (a candidate left to the composite
  score would mix two densities);
* the covered pairs are one fixed set for the block, not derived from the candidate;
* the external log likelihood is up to a constant that is the same for every candidate of
  the block, as the composite terms are (they are relative to the skeleton's).

The candidates the external scorer sees are the block's kept hypotheses.  The residual
(`BlockResult.residual`, the mass the search discarded) was measured under the composite
score; it is carried over, widened by the largest rise of a kept hypothesis (as
`multiway.rescore_block` does), and the composite residual is kept in the stats.

Names: ExternalScorer, rescore_genetic, apply_scorers.
"""
import math
from dataclasses import dataclass, replace

import numpy as np
from scipy import special

from . import search as Se

__all__ = ['ExternalScorer', 'rescore_genetic', 'apply_scorers']

COMPOSITE = 'composite'


@dataclass
class ExternalScorer:
    """A log likelihood per candidate pedigree of one block, from outside.

    loglik   callable(`search.Hypothesis`) -> float, or a mapping {key: float} with the key
             of `Hypothesis.key(people=window)` (a window key identifies the pedigree
             restricted to the scoring window: candidates that differ only outside it share
             one entry, and one external run)
    covered  the pairs whose composite terms it replaces, an iterable of (a, b) local
             indices with a < b (`BlockResult.reps` order); default: every pair among
             `window` (every pair of the block when there is no window either)
    window   local indices of the scoring window's people, or None (the whole block)
    name     reported in `BlockResult.scorer`
    """
    loglik: object
    covered: object = None
    window: tuple = None
    name: str = 'external'

    def covered_pairs(self, n):
        """The covered pairs as a frozenset of (a, b), a < b, for a block of n people."""
        if self.covered is not None:
            return frozenset((min(int(a), int(b)), max(int(a), int(b))) for a, b in self.covered)
        people = range(n) if self.window is None else sorted({int(x) for x in self.window})
        return frozenset((a, b) for i, a in enumerate(people) for b in people[i + 1:])

    def value(self, h):
        """The external log likelihood of hypothesis h; ValueError when there is none."""
        if callable(self.loglik):
            v = self.loglik(h)
        else:
            v = self.loglik.get(h.key(people=self.window))
        if v is None or not np.isfinite(v):
            raise ValueError('the external scorer %r gave no finite log likelihood for a kept '
                             'hypothesis (every candidate of a block must be scored)'
                             % self.name)
        return float(v)


def rescore_genetic(L2, res, br, scorer, *, delta=Se.DEFAULT_DELTA, temperature=1.0,
                    eps_cand=Se.DEFAULT_EPS_CAND, rows=None):
    """A `search.BlockResult` with the weights of `br`'s hypotheses recomputed with `scorer`
    (module notes); `br` itself is unchanged.  A scorer of None or 'composite' returns `br`.

    Each kept hypothesis's score becomes `Hypothesis.parts().total()` with the scorer's log
    likelihood in place of the composite terms of its covered pairs; those within `delta` of
    the new best are kept and normalized.  `rows`, `temperature` and `eps_cand` must be those
    of the search (as `multiway.rescore_block`).  The new result has `scorer` set to the
    scorer's name and stats 'external_pairs' (covered pairs), 'external_scored' (candidates
    scored) and 'composite_residual' (the search's residual); each hypothesis keeps its
    composite `evidence` and `pair_terms` beside `external` and `covered`.
    """
    if scorer is None or scorer == COMPOSITE:
        return br
    if rows is None:
        rows = Se._block_rows(L2, res).get(br.block, [])
    M = Se._Model(L2, res, br.block, rows, temperature=temperature, eps_cand=eps_cand)
    cov = scorer.covered_pairs(M.n)
    old = [h.log_score for h in br.hypotheses]
    hyps = []
    for h in br.hypotheses:
        h = replace(h, external=scorer.value(h), covered=cov)
        hyps.append(replace(h, log_score=h.parts().total()))
    new = [h.log_score for h in hyps]
    r = min(max(br.residual, 0.0), 1.0)
    if r > 0 and hyps:
        lse_old = float(special.logsumexp(old))
        lse_out = lse_old + (math.log(r) - math.log1p(-r) if r < 1 else 50.0)
        lse_out += max(n - o for n, o in zip(new, old))
    else:
        lse_out = -np.inf
    kept, lse_kept, residual = Se._split(new, lse_out, delta)
    out = []
    for i in kept:
        out.append(replace(hyps[i], p=math.exp(new[i] - lse_kept)))
    stats = dict(br.stats, external_pairs=len(cov), external_scored=len(hyps),
                 composite_residual=br.residual)
    return Se._block_result(M, out, residual, br.approximate, stats, scorer=scorer.name)


def apply_scorers(L3, scorers, *, delta=Se.DEFAULT_DELTA):
    """A copy of the `search.Layer3` `L3` with the blocks in `scorers` ({block id:
    `ExternalScorer`}) re-weighted by `rescore_genetic`, and `post` recomputed for their
    pairs.  The blocks not in `scorers` keep the composite score.  Not for a dense-driver
    result (its blocks are pieces of re-blocked layers; score those with `rescore_genetic`
    and the layer they came from)."""
    if hasattr(L3, 'method'):
        raise NotImplementedError('apply_scorers takes the result of search.infer_pedigrees; '
                                  'for the dense driver call rescore_genetic per block')
    post = L3.post.copy()
    blocks = dict(L3.blocks)
    kw = {k: L3.params[k] for k in ('temperature', 'eps_cand') if k in L3.params}
    for b, sc in scorers.items():
        nb = rescore_genetic(L3._L2, L3._res, L3.blocks[b], sc, delta=delta, **kw)
        blocks[b] = nb
        for r, p in nb.pair_post.items():
            post[r] = p
    names = {b: getattr(sc, 'name', sc) for b, sc in scorers.items()}
    return replace(L3, blocks=blocks, post=post, params=dict(L3.params, scorers=names))
