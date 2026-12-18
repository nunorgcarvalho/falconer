"""Probabilistic inputs, by channel (design sections 2.3 and 6.1: "designed for").

Some callers give probabilities rather than calls.  pedImpute's tables have one place for each
channel; this module fills them and turns them into hard calls where a consumer needs one.

channel                  table / column            meaning
sex                      individuals.p_male        P(male), e.g. from X heterozygosity
segments                 segments.p_ibd            P(the segment is real IBD)
parent of origin         side_evidence.p_maternal  P(relative connects through target's mother)
                         individuals.pofo_prob     Hofmeister's p_t (see `pofo`)
documented parents       known_links.p             weight of a documented link (default 0.99)

`with_p_male`, `with_p_ibd`, `with_link_weights` set a channel; `channels(ped_input)` reports
which channels carry non-trivial probabilities, and `hard_calls(ped_input, ...)` returns a
`PedInput` with the probabilistic channels thresholded (sex from `p_male`, segments with
`p_ibd` below a threshold dropped), for consumers that cannot use probabilities.  Missing
probabilities are NaN (sex: the hard `sex` stays as given).
"""
from dataclasses import replace

import numpy as np

from ... import schema as S

__all__ = ['with_p_male', 'with_p_ibd', 'with_link_weights', 'channels', 'hard_calls']


def _check_unit(x, what):
    x = np.asarray(x, dtype=np.float64)
    if ((x < 0) | (x > 1)).any():
        raise S.SchemaError('%s: probabilities must be in [0, 1]' % what)
    return x


def with_p_male(ped_input, p_male, threshold=0.95):
    """`PedInput` with `individuals.p_male` set from {iid: P(male)}.  `sex` is set from it only
    where it is 'unknown': male if p >= threshold, female if p <= 1 - threshold, else left
    unknown.  Known sexes are never overwritten."""
    ind = dict(ped_input.individuals)
    p = np.array([p_male.get(i, np.nan) for i in ind['iid'].tolist()])
    ok = ~np.isnan(p)
    _check_unit(p[ok], 'p_male')
    ind['p_male'] = p
    sex = np.array(ind['sex'], dtype=object)
    unk = (sex == 'unknown') & ok
    sex[unk & (p >= threshold)] = 'male'
    sex[unk & (p <= 1 - threshold)] = 'female'
    ind['sex'] = sex.astype(str)
    return replace(ped_input, individuals=ind).validate()


def with_p_ibd(ped_input, p_ibd):
    """`PedInput` with `segments.p_ibd` set (an array aligned to the segment rows)."""
    if ped_input.segments is None:
        raise S.SchemaError('no segments table')
    seg = dict(ped_input.segments)
    seg['p_ibd'] = _check_unit(p_ibd, 'p_ibd')
    if len(seg['p_ibd']) != len(seg['id1']):
        raise S.SchemaError('p_ibd: one value per segment is needed')
    return replace(ped_input, segments=seg).validate()


def with_link_weights(ped_input, p):
    """`PedInput` with `known_links.p` set: a scalar, or an array aligned to the link rows."""
    if ped_input.known_links is None:
        raise S.SchemaError('no known_links table')
    kl = dict(ped_input.known_links)
    n = len(kl['child'])
    kl['p'] = np.broadcast_to(_check_unit(p, 'known_links.p'), (n,)).copy()
    return replace(ped_input, known_links=kl).validate()


def channels(ped_input):
    """{channel name: number of non-trivial probabilities} for the channels present: 'sex'
    (p_male strictly inside (0, 1)), 'segments' (p_ibd < 1), 'side' (side_evidence rows),
    'pofo_person' (pofo_prob not NaN), 'links' (known_links.p < 1)."""
    out = {}
    ind = ped_input.individuals
    if 'p_male' in ind:
        k = int(((ind['p_male'] > 0) & (ind['p_male'] < 1)).sum())
        if k:
            out['sex'] = k
    seg = ped_input.segments
    if seg is not None and 'p_ibd' in seg:
        k = int((seg['p_ibd'] < 1).sum())
        if k:
            out['segments'] = k
    if ped_input.side_evidence is not None and len(ped_input.side_evidence['target']):
        out['side'] = len(ped_input.side_evidence['target'])
    if 'pofo_prob' in ind:
        k = int((~np.isnan(ind['pofo_prob'])).sum())
        if k:
            out['pofo_person'] = k
    kl = ped_input.known_links
    if kl is not None and 'p' in kl:
        k = int((kl['p'] < 1).sum())
        if k:
            out['links'] = k
    return out


def hard_calls(ped_input, *, sex_threshold=0.95, min_p_ibd=0.5):
    """`PedInput` with probabilistic channels as hard calls: unknown sex from `p_male` (see
    `with_p_male`), segments with `p_ibd` < `min_p_ibd` dropped and the rest set to 1."""
    out = ped_input
    ind = ped_input.individuals
    if 'p_male' in ind:
        out = with_p_male(out, {i: p for i, p in zip(ind['iid'].tolist(), ind['p_male'].tolist())
                                if p == p}, sex_threshold)
    seg = out.segments
    if seg is not None and 'p_ibd' in seg:
        keep = seg['p_ibd'] >= min_p_ibd
        new = {k: np.asarray(v)[keep] for k, v in seg.items()}
        new['p_ibd'] = np.ones(int(keep.sum()))
        out = replace(out, segments=new).validate()
    return out
