"""Parent-of-origin (PofO) evidence as `side_evidence` and `individuals.pofo_prob` (design 6.1).

PofO methods (Hofmeister et al. 2025, github.com/RJHFMSTR/PofO_inference) have no standard file
format, so this adapter takes plain tables and maps them into pedImpute's input tables.  Two
entry points.

`side_from_table(target, relative, p_maternal, method='pofo')` builds a `side_evidence` table:
the probability that `relative` connects to `target` through `target`'s mother (1 maternal,
0 paternal).  `read_side(path)` does the same from a tab-separated file with the columns
`target relative p_maternal [method]` (header required; `p_mat` is accepted for `p_maternal`).

`side_from_haplotypes(segments, hap_maternal)` derives it from phased segments and a per-
haplotype maternal probability: `hap_maternal` maps an id to $q_i$, the probability that the
person's haplotype 1 (column value 0) is the maternal one (so haplotype 2 is maternal with
$1 - q_i$).  A segment shared on the target's haplotype h says the relative lies on the
maternal side with probability $q$ (h = 0) or $1 - q$ (h = 1); the pair's value is the
cM-weighted mean over its segments (`length_cm`, else `end_cm - start_cm`, else bp length).
Each segment is oriented both ways (either member of the pair can be the target) so the table
has two rows per pair.  This is a summary, not a likelihood: segments of one pair share the
same $q$ and are not independent, so the mean is not sharpened by their number.

`person_probs(iid, p_t)` returns the `pofo_prob` column of `individuals`: Hofmeister's $p_t$
per person, in [0, 1].
"""
import numpy as np
import pandas as pd

from ... import schema as S

__all__ = ['side_from_table', 'read_side', 'side_from_haplotypes', 'person_probs', 'attach']


def side_from_table(target, relative, p_maternal, method='pofo'):
    """A validated `side_evidence` table from arrays."""
    target, relative = np.asarray(target, dtype=str), np.asarray(relative, dtype=str)
    t = {'target': target, 'relative': relative,
         'p_maternal': np.asarray(p_maternal, dtype=np.float64),
         'method': np.full(len(target), str(method))}
    if (target == relative).any():
        raise S.SchemaError('side_evidence: a person is their own relative')
    return S.validate_table('side_evidence', t)


def read_side(path, method=None):
    """A `side_evidence` table from a tab-separated file `target relative p_maternal [method]`."""
    df = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    df = df.rename(columns={'p_mat': 'p_maternal'})
    miss = [c for c in ('target', 'relative', 'p_maternal') if c not in df.columns]
    if miss:
        raise S.SchemaError('%s: missing columns %s' % (path, miss))
    meth = df['method'].to_numpy(str) if 'method' in df.columns else \
        np.full(len(df), method or 'pofo')
    t = {'target': df['target'].to_numpy(str), 'relative': df['relative'].to_numpy(str),
         'p_maternal': pd.to_numeric(df['p_maternal']).to_numpy(np.float64), 'method': meth}
    return S.validate_table('side_evidence', t)


def side_from_haplotypes(segments, hap_maternal, method='pofo_hap'):
    """`side_evidence` from phased segments and per-person haplotype maternal probabilities
    (see the module notes).  Segments without a phased haplotype on a person are skipped for
    that person as target; people without a `hap_maternal` entry are skipped."""
    seg = segments
    if 'length_cm' in seg:
        w = np.asarray(seg['length_cm'], dtype=np.float64)
    elif 'start_cm' in seg:
        w = np.asarray(seg['end_cm'], dtype=np.float64) - np.asarray(seg['start_cm'], dtype=np.float64)
    else:
        w = (np.asarray(seg['end_bp']) - np.asarray(seg['start_bp'])).astype(np.float64)
    rows = {}
    for tid, rid, h in (('id1', 'id2', 'hap1'), ('id2', 'id1', 'hap2')):
        for a, b, hh, ww in zip(seg[tid].tolist(), seg[rid].tolist(), np.asarray(seg[h]).tolist(),
                                w.tolist()):
            if hh not in (0, 1) or a not in hap_maternal:
                continue
            q = float(hap_maternal[a])
            p = q if hh == 0 else 1.0 - q
            num, den = rows.get((a, b), (0.0, 0.0))
            rows[(a, b)] = (num + ww * p, den + ww)
    keys = sorted(rows)
    return side_from_table([k[0] for k in keys], [k[1] for k in keys],
                           [rows[k][0] / rows[k][1] if rows[k][1] > 0 else 0.5 for k in keys],
                           method)


def person_probs(iid, p_t, universe=None):
    """The `pofo_prob` column aligned to `universe` (default: `iid`): p_t in [0, 1], NaN for
    people without one."""
    p = pd.Series(np.asarray(p_t, dtype=np.float64), index=np.asarray(iid, dtype=str))
    if ((p < 0) | (p > 1)).any():
        raise S.SchemaError('pofo_prob: must be in [0, 1]')
    u = p.index if universe is None else np.asarray(universe, dtype=str)
    return p.reindex(u).to_numpy(np.float64)


def attach(ped_input, side=None, pofo_prob=None):
    """A copy of a `PedInput` with `side_evidence` and/or `individuals.pofo_prob` (a dict
    iid -> p_t) set, validated."""
    from dataclasses import replace
    ind = dict(ped_input.individuals)
    if pofo_prob is not None:
        ind['pofo_prob'] = person_probs(list(pofo_prob), list(pofo_prob.values()), ind['iid'])
    out = replace(ped_input, individuals=ind,
                  side_evidence=side if side is not None else ped_input.side_evidence)
    return out.validate()
