r"""The outputs of pedImpute: pedigree sets, marginals and the hand-over to fam_impute
(design sections 6.3 and 7; task B4).

`assemble(res, L2, L3)` turns the three layers (`pairs.PairResult`, `skeleton.Layer2`,
`search.Layer3`) into a `result.PedImputeResult`:

* `pairs`: the pair marginals (`Layer3.pairs_table`).  The reported value `p` is the blended
  one, $(1 - \varepsilon) P_3 + \varepsilon P_1$ with $P_3$ the marginal over the kept
  pedigrees, $P_1$ layer 1 and $\varepsilon$ = `pairwise_weight` (default 0.5, `search.DEFAULT_PAIRWISE_WEIGHT`;
  user decision 2026-12-07), which guards against layer 3's overconfidence; the pure layer-3
  marginal stays in `p_layer3` and layer 1 in `p_pairwise`.  Layer 1 when there is no layer 3;
* `skeleton`, `blocks` (residual and approximate flag per block), `components`;
* `pedigrees` and `pedigree_weights`: for every block of at least two sampled rows, its kept
  pedigrees (most probable first) with the weights normalized over them; latent people are
  named `~<iid>.<slot>` after the lowest-sorting person of their class, and a twin partner
  appears as a sibling with the same parents;
* `latent`: for every latent person that appears in some kept pedigree, the probability that
  it exists (the weight of the pedigrees that list it);
* `moments`: the five second-moment tables of section 7.1, averaged over the same weights.
  `kinship_expected` (the only table among two genotyped rows) follows the pair marginals'
  blend: `phi` = $(1-\varepsilon)\bar\phi_{\rm layer 3} + \varepsilon\phi_{\rm layer 1}$ with
  the same $\varepsilon$ = `pairwise_weight` (a mixture's moment is the mixture of its moments;
  $\phi_{\rm layer 1}(i,j)=\sum_c P_1(c)\phi_c$ over the pair's classes), the pure values in
  `phi_layer3` and `phi_pairwise`.  The other four tables involve a latent parent (a couple)
  and have no layer-1 counterpart: they stay pedigree-only (`params['moment_pairwise_weight']` and
  `params['moment_tables_blended']` record what was done);
* `diagnostics['density']`: the cohort's density headline (`density.DensityResult.headline`),
  R3 first, the headline measure of how densely related the sample is (sparse below about 1,
  dense above about 2), with its regime; `params['pairwise_weight']` the pairwise weight used.

The moment tables
-----------------
A **couple** is a pair of parent classes of the block's *skeleton* hypothesis (`Layer2.
block_partition`): the two parent slots of one or more probands.  Every hypothesis of the block
refines the skeleton, so each couple has two parent classes in every pedigree (the same class
for both couples when they are full sibs in that pedigree, which `couple_couple` then records
as a kinship of $\tfrac12$ between the two mothers).  A genotyped parent is the class of the
parent slot; a lone row gets a couple of two latent founders.

For a hypothesis $H$ with weight $w_H$ (the kept weights, summing to one) the tables of
`result.moment_tables` are computed on $H$ with the exact pedigree kinship $\phi_H$, and
averaged: $\bar\phi=\sum_H w_H\phi_H$ entry by entry, a pair not listed by a pedigree counting
as zero.  The mass outside the kept pedigrees (`blocks.residual`) is not in the average; the
pair marginals in `pairs` do describe it by the layer-1 posterior.

*Mother and father labels.*  Within one pedigree the two parents of a couple are named by the
pedigree; across pedigrees the names have to agree (section 7.1).  Where the data fix the
sexes of a couple's parents ($\mathrm{oriented}$) the names are the sexes.  Where they do not,
the mirror images of the pedigree are equivalent, and every pedigree is aligned to the image
with the smallest slot-label key (`Partition.canonical`), which keeps the people in one
role as long as they share a parent: if two probands are half sibs through "their mother" in
one pedigree and "their father" in another, the alignment names the shared parent the mother of
the lower-indexed proband in both.  `couples.oriented` is true only where every kept pedigree
has the couple oriented.

*Positive semidefiniteness (section 7.2).*  For one pedigree the matrix of $\phi_H$ over all
parent slots and genotyped rows is a Gram matrix; the average with non-negative weights is
positive semidefinite, whatever the pairs listed.  `joint_matrix` builds that matrix from the
tables and `check_joint_psd` tests it block by block.  Blocks searched only partly are covered
as well (the weights are normalized over the kept pedigrees); a block that was not searched at
all (`max_people`, see `Layer3`) contributes its skeleton as the single pedigree and is flagged
in `components.flags` ('unsearched') and in `blocks` (`residual` 1, `approximate`).  Relatives
known only by degree (layer 4) are not tabulated yet: pairs of different blocks have kinship 0.

Public names: assemble, average_moments, joint_matrix, check_joint_psd, latent_table,
read_ped, write_ped.
"""
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import schema as S
from . import slots as Sl
from . import types as T
from .result import FamilyStructure, PedImputeResult, moment_tables

__all__ = ['assemble', 'average_moments', 'joint_matrix', 'check_joint_psd', 'latent_table',
           'read_ped', 'write_ped']

_I64 = np.int64
_MOMENT_NAMES = ('couples', 'proband_couple', 'couple_relative', 'couple_couple',
                 'kinship_expected')


# ---- the pedigree average over one block ------------------------------------------------------

def _first_order_ids(keys):
    """Ids 0, 1, ... of the distinct values of `keys` in order of first occurrence."""
    _, first, inv = np.unique(keys, return_index=True, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(first, kind='stable')
    rank = np.empty(order.size, dtype=_I64)
    rank[order] = np.arange(order.size)
    return rank[inv], first[order]


def _sum_by_key(keys, *values):
    """(unique keys, sums of each value array by key)."""
    u, inv = np.unique(keys, return_inverse=True)
    inv = inv.ravel()
    return (u,) + tuple(np.bincount(inv, weights=v, minlength=u.size) for v in values)


def average_moments(P0, hyps, row_person, *, iids=None, block=0, pedigrees=False):
    r"""The five second-moment tables of design section 7.1 for one block, averaged over its
    pedigrees (module notes).

    P0          the skeleton partition of the block; its parent classes define the couples
                (`Layer2.block_partition`)
    hyps        [(partition, weight)]: the kept pedigrees, each a partition of the same people
                as P0 refining it; the weights are normalized here
    row_person  (r,) int: the person (index into the partition) of each genotype row of the
                block, a twin group's rows sharing one person
    iids        (n_people,) ids of the partition's people (for names), needed with
                `pedigrees`
    pedigrees   also build the tables of the kept pedigrees

    Returns a dict: `tables` {name: table} with block-local couple ids 0..C-1 and block-local
    row indices (positions in `row_person`), `couple_person` (C,) the first proband person of
    each couple, `row_couple` (r,) the couple of each row, and, with `pedigrees`, `pedigrees`
    (a list of schema 'pedigrees' tables, one per hypothesis, block and pedigree number
    filled) and `latent` {name: probability}.
    """
    w = np.array([h[1] for h in hyps], dtype=float)
    if w.size == 0 or (w < 0).any() or w.sum() <= 0:
        raise ValueError('a block needs at least one pedigree with positive weight')
    w = w / w.sum()
    rp = np.asarray(row_person, dtype=_I64).ravel()
    q0 = P0.quotient()
    n0 = q0.node_of_row
    couple_of_person, first = _first_order_ids(q0.mother[n0] * q0.n_classes + q0.father[n0])
    C = first.size
    row_couple = couple_of_person[rp]
    n_rows = rp.size
    acc = {'couples': np.zeros((C, 3)), 'oriented': np.ones(C, dtype=bool)}
    cr_k, cr_v, cc_k, cc_v, ke_k, ke_v = [], [], [], [], [], []
    peds, latent = [], defaultdict(float)
    for k, ((part, _), wk) in enumerate(zip(hyps, w)):
        Q = part.canonical()
        qt = Q.quotient()
        nq = qt.node_of_row
        cm, cf = qt.mother[nq[first]], qt.father[nq[first]]
        flag = {(c.mother, c.father): c.oriented for c in Q.couples()}
        ori = np.array([flag.get((a, b), False) for a, b in zip(cm.tolist(), cf.tolist())],
                       dtype=bool)
        t = moment_tables(qt.mother, qt.father, nq[rp], cm, cf, row_couple=row_couple,
                          couple_oriented=ori, validate=False)
        acc['oriented'] &= ori
        acc['couples'] += wk * np.column_stack([t['couples']['phi_mm'], t['couples']['phi_ff'],
                                                t['couples']['phi_mf']])
        c = t['couple_relative']
        cr_k.append(c['couple_id'] * n_rows + c['genotyped_row'])
        cr_v.append((wk * c['phi_mother'], wk * c['phi_father']))
        c = t['couple_couple']
        cc_k.append(c['couple_id1'] * C + c['couple_id2'])
        cc_v.append(tuple(wk * c[x] for x in ('phi_mm', 'phi_mf', 'phi_fm', 'phi_ff')))
        c = t['kinship_expected']
        ke_k.append(c['row1'] * n_rows + c['row2'])
        ke_v.append((wk * c['phi'],))
        if pedigrees:
            if iids is None:
                raise ValueError('pedigrees needs iids')
            tab = Q.pedigree_table(iids, block=block, pedigree=k)
            peds.append(tab)
            for name, sampled in zip(tab['iid'].tolist(), tab['sampled'].tolist()):
                if not sampled:
                    latent[name] += wk

    def cat(keys, vals):
        keys = np.concatenate(keys) if keys else np.zeros(0, dtype=_I64)
        cols = [np.concatenate([v[i] for v in vals]) if vals else np.zeros(0)
                for i in range(len(vals[0]) if vals else 0)]
        return _sum_by_key(keys, *cols)

    tables = {'couples': {'couple_id': np.arange(C), 'oriented': acc['oriented'],
                          'phi_mm': acc['couples'][:, 0], 'phi_ff': acc['couples'][:, 1],
                          'phi_mf': acc['couples'][:, 2]},
              'proband_couple': {'row': np.arange(n_rows), 'couple_id': row_couple}}
    u, pm, pf = cat(cr_k, cr_v)
    tables['couple_relative'] = {'couple_id': u // n_rows, 'genotyped_row': u % n_rows,
                                 'phi_mother': pm, 'phi_father': pf}
    u, a, b, c_, d = cat(cc_k, cc_v)
    tables['couple_couple'] = {'couple_id1': u // C, 'couple_id2': u % C, 'phi_mm': a,
                               'phi_mf': b, 'phi_fm': c_, 'phi_ff': d}
    u, ph = cat(ke_k, ke_v)
    tables['kinship_expected'] = {'row1': u // n_rows, 'row2': u % n_rows, 'phi': ph}
    out = {'tables': tables, 'couple_person': first.astype(_I64), 'row_couple': row_couple}
    if pedigrees:
        out['pedigrees'] = peds
        out['latent'] = dict(latent)
    return out


#: Entries of the blended kinship below this are dropped (pairs not listed have kinship 0).
MIN_BLENDED_PHI = 1e-6


def blend_kinship(ke, res, P3, eps, n):
    r"""The layer-1 blend of the table `kinship_expected` (module notes).

    ke    the pedigree-averaged table (row1 <= row2, `phi`)
    res   `pairs.PairResult`; its classes' outbred kinships and layer-1 posterior
    P3    (m, K) the layer-3 pair marginals (`Layer3.post`), the same pairs and classes
    eps   the weight of layer 1 in [0, 1] (the pair marginals' `pairwise_weight`)
    n     number of rows

    Returns a table with `phi` = (1 - eps) phi_layer3 + eps phi_pairwise and the pure values
    in `phi_layer3` and `phi_pairwise`.  The layer-1 kinship of a listed pair is
    $\sum_c P_1(c)\,\phi_c$; a class with no kinship (NaN) counts as 0.  Entries of the
    table that layer 1 does not list keep $(1-\varepsilon)\phi_{\rm layer 3}$, and the diagonal
    is the pedigree value in all three columns (founders are unrelated; no consanguinity).
    With `eps` 0 `phi` equals `phi_layer3` exactly."""
    eps = float(eps)
    if not 0.0 <= eps <= 1.0:
        raise ValueError('the pairwise weight must be in [0, 1]')
    d = res.data
    kc = np.nan_to_num(T.kinship_array(res.codes), nan=0.0)
    phi1 = np.asarray(res.post, float) @ kc
    r1 = np.minimum(d.row1, d.row2).astype(_I64)
    r2 = np.maximum(d.row1, d.row2).astype(_I64)
    keep = r1 != r2
    r1, r2, phi1 = r1[keep], r2[keep], phi1[keep]
    k_old = ke['row1'].astype(_I64) * n + ke['row2'].astype(_I64)
    k_new = r1 * n + r2
    allk, inv = np.unique(np.concatenate([k_old, k_new]), return_inverse=True)
    ph3 = np.zeros(allk.size)
    ph1 = np.zeros(allk.size)
    ph3[inv[:k_old.size]] = ke['phi']
    ph1[inv[k_old.size:]] = phi1
    diag = (allk // n) == (allk % n)
    ph1[diag] = ph3[diag]
    phi = (1.0 - eps) * ph3 + eps * ph1
    sel = diag | (np.abs(phi) >= MIN_BLENDED_PHI) | (ph3 != 0)
    if eps == 0.0:
        sel = diag | (ph3 != 0)
    out = {'row1': allk[sel] // n, 'row2': allk[sel] % n, 'phi': phi[sel],
           'phi_layer3': ph3[sel], 'phi_pairwise': ph1[sel]}
    return S.validate_table('kinship_expected', out)


# ---- the whole cohort -------------------------------------------------------------------------

def _lone_tables(rows, offset):
    """The tables of rows that are in no relationship: each has a couple of two latent,
    unrelated founders (kinship of the founders $\tfrac12$ each, of a parent with the row
    $\tfrac14$, of the row with itself $\tfrac12$)."""
    m = rows.size
    c = offset + np.arange(m, dtype=_I64)
    return {'couples': {'couple_id': c, 'oriented': np.zeros(m, dtype=bool),
                        'phi_mm': np.full(m, .5), 'phi_ff': np.full(m, .5),
                        'phi_mf': np.zeros(m)},
            'proband_couple': {'row': rows.astype(_I64), 'couple_id': c},
            'couple_relative': {'couple_id': c, 'genotyped_row': rows.astype(_I64),
                                'phi_mother': np.full(m, .25), 'phi_father': np.full(m, .25)},
            'kinship_expected': {'row1': rows.astype(_I64), 'row2': rows.astype(_I64),
                                 'phi': np.full(m, .5)}}


def _pad_names(names):
    return np.array(names, dtype=str)


def _block_pedigree_rows(L2, b, tabs, iids):
    """Add the non-representative twin rows of block `b` to the pedigree tables `tabs`: each
    appears as a sibling of its twin, with the same parents."""
    blk = L2.blocks[b]
    extra = np.setdiff1d(blk.rows, blk.reps)
    if not extra.size:
        return tabs
    out = []
    for tab in tabs:
        pos = {n: i for i, n in enumerate(tab['iid'].tolist())}
        add = {k: [] for k in ('iid', 'father', 'mother', 'sex')}
        for r in extra.tolist():
            i = pos[str(iids[L2.rep[r]])]
            add['iid'].append(str(iids[r]))
            add['father'].append(tab['father'][i])
            add['mother'].append(tab['mother'][i])
            add['sex'].append(tab['sex'][i])
        k = len(extra)
        t = {c: np.concatenate([tab[c], np.full(k, tab[c][0])]) for c in ('block', 'pedigree')}
        for c in add:
            t[c] = np.concatenate([tab[c], _pad_names(add[c])])
        t['sampled'] = np.concatenate([tab['sampled'], np.ones(k, dtype=bool)])
        out.append(S.validate_table('pedigrees', t))
    return out


def _concat(parts, names):
    return {c: (np.concatenate([p[c] for p in parts]) if parts else np.zeros(0))
            for c in names}


_COLS = {'couples': ('couple_id', 'oriented', 'phi_mm', 'phi_ff', 'phi_mf'),
         'proband_couple': ('row', 'couple_id'),
         'couple_relative': ('couple_id', 'genotyped_row', 'phi_mother', 'phi_father'),
         'couple_couple': ('couple_id1', 'couple_id2', 'phi_mm', 'phi_mf', 'phi_fm', 'phi_ff'),
         'kinship_expected': ('row1', 'row2', 'phi')}
_SORT = {'couples': ('couple_id',), 'proband_couple': ('row',),
         'couple_relative': ('couple_id', 'genotyped_row'),
         'couple_couple': ('couple_id1', 'couple_id2'), 'kinship_expected': ('row1', 'row2')}


def _sorted_tables(parts):
    out = {}
    for name in _MOMENT_NAMES:
        t = _concat(parts[name], _COLS[name])
        o = np.lexsort(tuple(t[c] for c in reversed(_SORT[name])))
        out[name] = S.validate_table(name, {c: v[o] for c, v in t.items()})
    return out


def assemble(res, L2, L3=None, *, individuals=None, min_p=0.01, params=None, pairwise_weight=None,
             density=True):
    r"""The `PedImputeResult` of layers 1 to 3 (module notes).

    res          pairs.PairResult
    L2           skeleton.Layer2 built from `res`
    L3           search.Layer3 (None: the pairs-only phase; every block then contributes its
                 skeleton as the single pedigree and `pairs` are the layer-1 values)
    individuals  the `PedInput.individuals` table (iid, sex) of the rows (default: the ids and
                 sexes of layer 2 are unknown, so ids are the row numbers and sex -1)
    min_p        pairs with a probability below this (in both layers) are folded into the
                 'other' row
    params       a dict of the parameters used (merged with the layers' own)
    pairwise_weight  weight of layer 1, in [0, 1], in the reported pair marginals `p` and in
                 the moment table `kinship_expected` (default `search.DEFAULT_PAIRWISE_WEIGHT`, 0.5;
                 0: pedigree level only, 1: pair by pair only); recorded in `params['pairwise_weight']`
    density      add the density headline to the diagnostics (default True; taken from a
                 `dense.DenseLayer3` when it has one, else computed from layers 1 and 2)

    Needs `search.Layer3` partitions (a `Hypothesis.partition` that was not dropped).
    """
    from .search import Layer3, DEFAULT_PAIRWISE_WEIGHT
    pairwise_weight = (DEFAULT_PAIRWISE_WEIGHT if pairwise_weight is None
                       else float(pairwise_weight))
    n = L2.n
    if individuals is not None:
        iids = np.asarray(individuals['iid']).astype(str)
        sex = (S.sex_names_to_int8(individuals['sex']) if 'sex' in individuals
               else np.full(n, -1, dtype=np.int8))
    else:
        iids = np.arange(n).astype(str)
        sex = np.full(n, -1, dtype=np.int8)
    if iids.size != n:
        raise ValueError('individuals has %d rows, layer 2 %d' % (iids.size, n))
    if L3 is None:
        L3 = Layer3(blocks={}, post=res.post.copy(), searched=np.zeros(res.post.shape[0], bool),
                    params={}, _res=res, _L2=L2)
    parts = {name: [] for name in _MOMENT_NAMES}
    ped_tabs, w_rows, latent_rows = [], [], []
    blk_rows = {'block': [], 'residual': [], 'approximate': []}
    unsearched = set()
    offset = 0
    for blk in L2.blocks:
        b = blk.block
        if blk.rows.size == 1:                       # a lone row
            t = _lone_tables(blk.rows, offset)
            for name in t:
                parts[name].append(t[name])
            offset += 1
            blk_rows['block'].append(b)
            blk_rows['residual'].append(0.0)
            blk_rows['approximate'].append(False)
            continue
        P0, reps = L2.block_partition(b)
        br = L3.blocks.get(b)
        if br is not None:
            hyps = [(h.partition, h.p) for h in br.hypotheses]
            if any(h[0] is None for h in hyps):
                raise ValueError('block %d: the hypotheses have no partitions' % b)
            res_b, appr_b = min(br.residual, 1.0), br.approximate
        else:
            hyps = [(P0, 1.0)]
            if blk.uncertain.size:
                unsearched.add(b)
                res_b, appr_b = 1.0, True
            else:
                res_b, appr_b = 0.0, False
        loc = {int(r): q for q, r in enumerate(reps.tolist())}
        row_person = np.array([loc[int(L2.rep[r])] for r in blk.rows], dtype=_I64)
        av = average_moments(P0, hyps, row_person, iids=iids[reps], block=b, pedigrees=True)
        t = av['tables']
        rows = blk.rows.astype(_I64)
        t['couples']['couple_id'] = t['couples']['couple_id'] + offset
        t['proband_couple'] = {'row': rows[t['proband_couple']['row']],
                               'couple_id': t['proband_couple']['couple_id'] + offset}
        t['couple_relative'] = dict(t['couple_relative'],
                                    couple_id=t['couple_relative']['couple_id'] + offset,
                                    genotyped_row=rows[t['couple_relative']['genotyped_row']])
        t['couple_couple'] = dict(t['couple_couple'],
                                  couple_id1=t['couple_couple']['couple_id1'] + offset,
                                  couple_id2=t['couple_couple']['couple_id2'] + offset)
        t['kinship_expected'] = dict(t['kinship_expected'],
                                     row1=rows[t['kinship_expected']['row1']],
                                     row2=rows[t['kinship_expected']['row2']])
        for name in _MOMENT_NAMES:
            parts[name].append(t[name])
        offset += t['couples']['couple_id'].size
        tabs = _block_pedigree_rows(L2, b, av['pedigrees'], iids)
        ped_tabs.extend(tabs)
        total = sum(h[1] for h in hyps)
        for k, h in enumerate(hyps):
            w_rows.append((b, k, br.hypotheses[k].log_score if br is not None else 0.0,
                           float(h[1]) / total))
        for name, p in av['latent'].items():
            latent_rows.append((b, name, min(p, 1.0)))
        blk_rows['block'].append(b)
        blk_rows['residual'].append(res_b)
        blk_rows['approximate'].append(appr_b)
    # rows in no block
    no_block = np.flatnonzero(L2.block_of < 0)
    if no_block.size:
        t = _lone_tables(no_block, offset)
        for name in t:
            parts[name].append(t[name])
        offset += no_block.size
    moments = _sorted_tables(parts)
    moments['kinship_expected'] = blend_kinship(moments['kinship_expected'], res, L3.post,
                                                pairwise_weight, n)
    pedigrees = (S.validate_table('pedigrees', _concat(ped_tabs, ped_tabs[0].keys()))
                 if ped_tabs else None)
    weights = (S.validate_table('pedigree_weights', {
        'block': np.array([r[0] for r in w_rows], dtype=_I64),
        'pedigree': np.array([r[1] for r in w_rows], dtype=_I64),
        'log_score': np.array([r[2] for r in w_rows], dtype=float),
        'p': np.array([r[3] for r in w_rows], dtype=float)}) if w_rows else None)
    blocks = S.validate_table('blocks', {
        'block': np.array(blk_rows['block'], dtype=_I64),
        'residual': np.array(blk_rows['residual'], dtype=float),
        'approximate': np.array(blk_rows['approximate'], dtype=bool)})
    comp = L3.components_table()
    if unsearched:
        flags = comp['flags'].astype(object).copy()
        pos = {int(b): q for q, b in enumerate(comp['block'].tolist())}
        for b in unsearched:
            flags[pos[b]] = flags[pos[b]] + ';unsearched'
        comp = S.validate_table('components', dict(comp, flags=flags.astype(str)))
    latent = {'block': np.array([r[0] for r in latent_rows], dtype=_I64),
              'iid': _pad_names([r[1] for r in latent_rows]),
              'p': np.array([r[2] for r in latent_rows], dtype=float)}
    p = dict(L3.params)
    p.update(params or {})
    p['moment_weights'] = 'kept pedigrees, normalized (the residual mass is not averaged in)'
    p['pairwise_weight'] = pairwise_weight
    p['moment_pairwise_weight'] = pairwise_weight
    p['moment_tables_blended'] = ['kinship_expected']
    p['moment_tables_pedigree_only'] = ['couples', 'proband_couple', 'couple_relative',
                                        'couple_couple']
    diag = {}
    if density:
        dens = getattr(L3, 'density', None)
        if dens is None:
            from .density import density as _density
            dens = _density(res, layer2=L2).headline()
        diag['density'] = dens
    diag.update({'n_unsearched_blocks': len(unsearched), 'n_couples': int(offset)})
    return PedImputeResult(pairs=L3.pairs_table(min_p, pairwise_weight=pairwise_weight),
                           skeleton=L2.skeleton_table(),
                           pedigrees=pedigrees, pedigree_weights=weights, blocks=blocks,
                           components=comp, iids=iids, sex=sex, params=p,
                           moments=moments, latent=latent,
                           diagnostics=diag).validate()


def latent_table(result):
    """The latent-person existence table of a result: (block, iid, p) with p the posterior
    probability, over the kept pedigrees, that the latent person exists (is listed)."""
    return result.latent


# ---- the joint matrix of section 7.2 ----------------------------------------------------------

def joint_matrix(fs):
    r"""The joint second-moment matrix of section 7.2 of a `FamilyStructure`, sparse, over
    the parent slots of every couple (mother slot of couple $c$ at index $2c$, father slot at
    $2c+1$) followed by the genotyped rows (at $2C + r$): the target covariances of `couples`
    and `couple_couple`, the cross-kinships of `couple_relative` and the kinships of
    `kinship_expected`.  A genotyped parent appears twice (as a slot and as a row), with
    kinship equal to her self-kinship between the copies, which keeps the matrix positive
    semidefinite."""
    c = fs.couples
    C = int(c['couple_id'].max()) + 1 if len(c['couple_id']) else 0
    n = fs.n
    ii, jj, vv = [], [], []

    def put(i, j, v):                       # both (i, j) and (j, i); diagonal once
        i, j, v = (np.asarray(x) for x in (i, j, v))
        off = i != j
        ii.extend([i, j[off]])
        jj.extend([j, i[off]])
        vv.extend([v, v[off]])

    cid = c['couple_id'].astype(_I64)
    put(2 * cid, 2 * cid, c['phi_mm'])
    put(2 * cid + 1, 2 * cid + 1, c['phi_ff'])
    put(2 * cid, 2 * cid + 1, c['phi_mf'])
    r = fs.couple_relative
    put(2 * r['couple_id'], 2 * C + r['genotyped_row'], r['phi_mother'])
    put(2 * r['couple_id'] + 1, 2 * C + r['genotyped_row'], r['phi_father'])
    if fs.couple_couple is not None:
        cc = fs.couple_couple
        a, b = cc['couple_id1'], cc['couple_id2']
        put(2 * a, 2 * b, cc['phi_mm'])
        put(2 * a, 2 * b + 1, cc['phi_mf'])
        put(2 * a + 1, 2 * b, cc['phi_fm'])
        put(2 * a + 1, 2 * b + 1, cc['phi_ff'])
    k = fs.kinship_expected
    put(2 * C + k['row1'], 2 * C + k['row2'], k['phi'])
    N = 2 * C + n
    return sp.coo_matrix((np.concatenate(vv), (np.concatenate(ii), np.concatenate(jj))),
                         shape=(N, N)).tocsr()


def check_joint_psd(fs, *, tol=1e-9, max_size=4000):
    r"""Test the joint matrix of section 7.2 (`joint_matrix`) on each connected piece (the
    parent slots and rows linked by a nonzero entry; for a pedImpute result these are within
    blocks).  Returns {'n_components', 'n_checked', 'largest', 'min_eigenvalue' (the smallest
    over the checked pieces), 'n_violations' (pieces with an eigenvalue below $-$tol),
    'worst' (the most negative eigenvalue, or 0)}; pieces over `max_size` are not checked."""
    J = joint_matrix(fs)
    ncomp, lab = connected_components((abs(J) > 0), directed=False)
    order = np.argsort(lab, kind='stable')
    bounds = np.r_[0, np.cumsum(np.bincount(lab, minlength=ncomp))]
    n_checked, largest, lo, viol = 0, 0, np.inf, 0
    for c in range(ncomp):
        idx = order[bounds[c]:bounds[c + 1]]
        largest = max(largest, idx.size)
        if idx.size > max_size:
            continue
        n_checked += 1
        e = np.linalg.eigvalsh(J[idx][:, idx].toarray())
        lo = min(lo, float(e[0]))
        viol += int(e[0] < -tol)
    return {'n_components': int(ncomp), 'n_checked': n_checked, 'largest': int(largest),
            'min_eigenvalue': float(lo) if n_checked else 0.0, 'n_violations': viol,
            'worst': float(min(lo, 0.0)) if n_checked else 0.0}


# ---- snipar-style pedigree files --------------------------------------------------------------

def write_ped(table, path, iids=None, *, sex=None):
    r"""Write pedigree tables (schema 'pedigrees', one pedigree) in snipar's layout: a
    space-separated file with the header `FID IID FATHER_ID MOTHER_ID`, a parent that is not
    in the pedigree written `0`.  `FID` is the nuclear family (a couple and their children; `fam<k>`, numbered in order of the
    first child) for a person with a listed parent and the person's own id otherwise.  Latent
    people are rows too, named as in the table.  With `iids`, the sampled people of `iids`
    that are not in the table are added as founders (lone rows).  With `sex` (True), a fifth
    column `SEX` in PLINK's coding (1 male, 2 female, 0 unknown) follows.  Returns the path."""
    iid = np.asarray(table['iid']).astype(str)
    fa = np.asarray(table['father']).astype(str)
    mo = np.asarray(table['mother']).astype(str)
    sx = np.asarray(table['sex']).astype(str)
    if iids is not None:
        extra = np.setdiff1d(np.asarray(iids).astype(str), iid)
        iid = np.concatenate([iid, extra])
        fa = np.concatenate([fa, np.full(extra.size, '')])
        mo = np.concatenate([mo, np.full(extra.size, '')])
        sx = np.concatenate([sx, np.full(extra.size, 'unknown')])
    fam, fid = {}, []
    for i, f, m in zip(iid.tolist(), fa.tolist(), mo.tolist()):
        if f or m:
            fid.append(fam.setdefault((f, m), 'fam%d' % len(fam)))
        else:
            fid.append(i)
    code = {'male': '1', 'female': '2', 'unknown': '0'}
    with open(path, 'w') as out:
        out.write('FID IID FATHER_ID MOTHER_ID' + (' SEX' if sex else '') + '\n')
        for k in np.lexsort((iid, np.array(fid))):
            row = [fid[k], iid[k], fa[k] or '0', mo[k] or '0']
            if sex:
                row.append(code[sx[k]])
            out.write(' '.join(row) + '\n')
    return path


def read_ped(path):
    """Read a pedigree file written by `write_ped` (or snipar's own layout) into a dict of
    arrays FID, IID, FATHER_ID, MOTHER_ID (and SEX if present), all strings; '0' stays '0'."""
    with open(path) as f:
        header = f.readline().split()
        rows = [ln.split() for ln in f if ln.strip()]
    if header[:4] != ['FID', 'IID', 'FATHER_ID', 'MOTHER_ID']:
        raise ValueError('not a pedigree file: header %r' % header)
    cols = np.array(rows, dtype=str).reshape(len(rows), len(header))
    return {h: cols[:, i] for i, h in enumerate(header)}
