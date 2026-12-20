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
  `params['moment_tables_blended']` record what was done).  The hand-over to fam_impute
  (`PedImputeResult.for_fam_impute`) takes `phi_layer3` wherever it is nonzero, so that it agrees
  with those tables, and the blend only for the layer-1-only relatives;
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
positive semidefinite, whatever the pairs listed (the blend of `kinship_expected` is not, which
is why the hand-over uses the pedigree average wherever it is nonzero; the layer-1-only entries
it keeps are approximate).  `joint_matrix` builds that matrix from the
tables and `check_joint_psd` tests it block by block.  Blocks searched only partly are covered
as well (the weights are normalized over the kept pedigrees); a block that was not searched at
all (`max_people`, see `Layer3`) contributes its skeleton as the single pedigree and is flagged
in `components.flags` ('unsearched') and in `blocks` (`residual` 1, `approximate`).  Relatives
known only by degree (layer 4) are not tabulated yet: pairs of different blocks have kinship 0.

*The dense driver (`dense.DenseLayer3`, the default layer 3).*  Its exact searches are keyed by
piece, and a block over budget is searched as several pieces (the blocks of a re-blocked layer
2 after the cousin fallback), with windows for pieces still over budget.  `assemble` maps every
piece back to the block of `L2` that holds it (`DenseLayer3.piece_block`; a later decimation
round's piece supersedes an earlier one over the same people) and builds each block's pedigree
set from its *groups*: the searched pieces, and the rest of the block's people under the
skeleton (one pedigree).  The groups share no parent class, so a pedigree of the block is one
pedigree per group and its weight is the product of theirs.  The moment tables and `latent`
use this product exactly (the tables are per-group averages; kinship between groups is 0 at
the pedigree level, the cousin-level pairs between them keep their layer-1 kinship through the
blend); `pedigrees` and `pedigree_weights` list the product's most probable
`max_joint_pedigrees` members (default `MAX_JOINT_PEDIGREES`), normalized over those listed,
with the listed share of the product in `diagnostics['joint_listed_mass_min']`.  A block's
residual is $1 - \prod_g (1 - r_g)$ over its groups.  The rest of a block with windowed pairs
keeps its skeleton pedigree, with residual 1 and `approximate` (flag 'windowed'; its pair
marginals in `pairs` are the windows'); a block searched as pieces is flagged 'split'.  The
windows' pedigrees are not listed, but their co-parent marginals are: `window_coparents` holds,
for every pair of people of one block that no exactly searched piece holds and that some window
makes co-parents, the combined window marginal (`dense` module notes; co-parents through a
latent offspring would otherwise read 0 in the skeleton pedigree), with the part through a
latent offspring and the spread across the windows that hold both;
`diagnostics['window_coparents']` sums it up.

Public names: assemble, average_moments, joint_matrix, check_joint_psd, latent_table,
read_ped, write_ped, MAX_JOINT_PEDIGREES.
"""
import heapq
import itertools
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import schema as S
from . import slots as Sl
from . import types as T
from .result import FamilyStructure, PedImputeResult, moment_tables

__all__ = ['assemble', 'average_moments', 'joint_matrix', 'check_joint_psd', 'latent_table',
           'read_ped', 'write_ped', 'MAX_JOINT_PEDIGREES']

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


def average_moments(P0, hyps, row_person, *, iids=None, block=0, pedigrees=False, validate=True):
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
    peds, latent = [], defaultdict(float)
    use_dense_acc = (C <= 64 and n_rows <= 64 and (w > 0).all())
    if use_dense_acc:
        acc_cr_m = np.zeros((C, n_rows), dtype=np.float64)
        acc_cr_f = np.zeros((C, n_rows), dtype=np.float64)
        acc_cc_mm = np.zeros((C, C), dtype=np.float64) if C > 1 else None
        acc_cc_mf = np.zeros((C, C), dtype=np.float64) if C > 1 else None
        acc_cc_fm = np.zeros((C, C), dtype=np.float64) if C > 1 else None
        acc_cc_ff = np.zeros((C, C), dtype=np.float64) if C > 1 else None
        acc_ke = np.zeros((n_rows, n_rows), dtype=np.float64)
        for k, ((part, _), wk) in enumerate(zip(hyps, w)):
            Q = part.canonical()
            qt = Q.quotient()
            nq = qt.node_of_row
            cm, cf = qt.mother[nq[first]], qt.father[nq[first]]
            ori = Q._couples_oriented(cm, cf)
            acc['oriented'] &= ori
            rn = nq[rp]
            all_q = np.concatenate([rn, cm, cf])
            Q_nodes, inv_q = np.unique(all_q, return_inverse=True)
            inv_q = inv_q.ravel()
            pr = inv_q[:n_rows]
            pm = inv_q[n_rows:n_rows + C]
            pf = inv_q[n_rows + C:]
            Phi = (Sl._henderson_dense_fast(qt.mother, qt.father, Q_nodes)
                   if Q_nodes.size else np.zeros((0, 0), dtype=np.float64))
            if C:
                acc['couples'][:, 0] += wk * Phi[pm, pm]
                acc['couples'][:, 1] += wk * Phi[pf, pf]
                acc['couples'][:, 2] += wk * Phi[pm, pf]
            if C and n_rows:
                Pm_all = Phi[pm]
                Pf_all = Phi[pf]
                acc_cr_m += wk * Pm_all[:, pr]
                acc_cr_f += wk * Pf_all[:, pr]
                if C > 1:
                    acc_cc_mm += wk * Pm_all[:, pm]
                    acc_cc_mf += wk * Pm_all[:, pf]
                    acc_cc_fm += wk * Pf_all[:, pm]
                    acc_cc_ff += wk * Pf_all[:, pf]
            elif C > 1:
                Pm_all = Phi[pm]
                Pf_all = Phi[pf]
                acc_cc_mm += wk * Pm_all[:, pm]
                acc_cc_mf += wk * Pm_all[:, pf]
                acc_cc_fm += wk * Pf_all[:, pm]
                acc_cc_ff += wk * Pf_all[:, pf]
            if n_rows:
                acc_ke += wk * Phi[pr][:, pr]
            if pedigrees:
                if iids is None:
                    raise ValueError('pedigrees needs iids')
                tab = Q.pedigree_table(iids, block=block, pedigree=k, validate=validate)
                peds.append(tab)
                for name, sampled in zip(tab['iid'].tolist(), tab['sampled'].tolist()):
                    if not sampled:
                        latent[name] += wk
        tables = {'couples': {'couple_id': np.arange(C), 'oriented': acc['oriented'],
                              'phi_mm': acc['couples'][:, 0], 'phi_ff': acc['couples'][:, 1],
                              'phi_mf': acc['couples'][:, 2]},
                  'proband_couple': {'row': np.arange(n_rows), 'couple_id': row_couple}}
        if C and n_rows:
            cr_c, cr_r = np.nonzero((acc_cr_m != 0) | (acc_cr_f != 0))
            tables['couple_relative'] = {'couple_id': cr_c.astype(_I64),
                                         'genotyped_row': cr_r.astype(_I64),
                                         'phi_mother': acc_cr_m[cr_c, cr_r],
                                         'phi_father': acc_cr_f[cr_c, cr_r]}
        else:
            tables['couple_relative'] = {'couple_id': np.zeros(0, dtype=_I64),
                                         'genotyped_row': np.zeros(0, dtype=_I64),
                                         'phi_mother': np.zeros(0), 'phi_father': np.zeros(0)}
        if C > 1:
            nz = (acc_cc_mm != 0) | (acc_cc_mf != 0) | (acc_cc_fm != 0) | (acc_cc_ff != 0)
            c1, c2 = np.nonzero(np.triu(nz, k=1))
            tables['couple_couple'] = {'couple_id1': c1.astype(_I64),
                                       'couple_id2': c2.astype(_I64),
                                       'phi_mm': acc_cc_mm[c1, c2], 'phi_mf': acc_cc_mf[c1, c2],
                                       'phi_fm': acc_cc_fm[c1, c2], 'phi_ff': acc_cc_ff[c1, c2]}
        else:
            tables['couple_couple'] = {'couple_id1': np.zeros(0, dtype=_I64),
                                       'couple_id2': np.zeros(0, dtype=_I64),
                                       'phi_mm': np.zeros(0), 'phi_mf': np.zeros(0),
                                       'phi_fm': np.zeros(0), 'phi_ff': np.zeros(0)}
        if n_rows:
            mask = np.triu(acc_ke != 0, k=1)
            mask[np.arange(n_rows), np.arange(n_rows)] = True
            r1, r2 = np.nonzero(mask)
            tables['kinship_expected'] = {'row1': r1.astype(_I64), 'row2': r2.astype(_I64),
                                          'phi': acc_ke[r1, r2]}
        else:
            tables['kinship_expected'] = {'row1': np.zeros(0, dtype=_I64),
                                          'row2': np.zeros(0, dtype=_I64), 'phi': np.zeros(0)}
    else:
        cr_k, cr_v, cc_k, cc_v, ke_k, ke_v = [], [], [], [], [], []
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
                tab = Q.pedigree_table(iids, block=block, pedigree=k, validate=validate)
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


def blend_kinship(ke, res, P3, eps, n, *, validate=True, eps_unlisted=None):
    r"""The layer-1 blend of the table `kinship_expected` (module notes).

    ke    the pedigree-averaged table (row1 <= row2, `phi`)
    res   `pairs.PairResult`; its classes' outbred kinships and layer-1 posterior
    P3    (m, K) the layer-3 pair marginals (`Layer3.post`), the same pairs and classes
    eps   the weight of layer 1 in [0, 1], either a scalar float or a (m,) per-listed-row
          array (source-stratified calibration, PED-A2)
    n     number of rows
    eps_unlisted  weight for entries in `ke` that have no layer-1 row (only needed when
          `eps` is a per-row array; default 0.0)

    Returns a table with `phi` = (1 - eps) phi_layer3 + eps phi_pairwise and the pure values
    in `phi_layer3` and `phi_pairwise`.  The layer-1 kinship of a listed pair is
    $\sum_c P_1(c)\,\phi_c$; a class with no kinship (NaN) counts as 0.  Entries of the
    table that layer 1 does not list keep $(1-\varepsilon)\phi_{\rm layer 3}$, and the diagonal
    is the pedigree value in all three columns (founders are unrelated; no consanguinity).
    With `eps` 0 `phi` equals `phi_layer3` exactly."""
    scalar_eps = np.ndim(eps) == 0
    if scalar_eps:
        eps_val = float(eps)
        if not 0.0 <= eps_val <= 1.0:
            raise ValueError('the pairwise weight must be in [0, 1]')
    else:
        eps_row = np.asarray(eps, float)
        if eps_row.ndim != 1 or eps_row.shape[0] != res.post.shape[0]:
            raise ValueError('per-row pairwise weights must have shape (%d,)' % res.post.shape[0])
        if (eps_row < 0.0).any() or (eps_row > 1.0).any():
            raise ValueError('the pairwise weight must be in [0, 1]')
        eps_u = 0.0 if eps_unlisted is None else float(eps_unlisted)
        if not 0.0 <= eps_u <= 1.0:
            raise ValueError('eps_unlisted must be in [0, 1]')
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
    if scalar_eps:
        phi = (1.0 - eps_val) * ph3 + eps_val * ph1
        sel = diag | (ph3 != 0) if eps_val == 0.0 else (
            diag | (np.abs(phi) >= MIN_BLENDED_PHI) | (ph3 != 0))
    else:
        eps_all = np.full(allk.size, eps_u, dtype=float)
        eps_all[inv[k_old.size:]] = eps_row[keep]
        eps_all[diag] = 0.0
        phi = (1.0 - eps_all) * ph3 + eps_all * ph1
        sel = diag | (np.abs(phi) >= MIN_BLENDED_PHI) | (ph3 != 0)
    out = {'row1': allk[sel] // n, 'row2': allk[sel] % n, 'phi': phi[sel],
           'phi_layer3': ph3[sel], 'phi_pairwise': ph1[sel]}
    return S.validate_table('kinship_expected', out) if validate else out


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


def _block_pedigree_rows(L2, rows, reps, tabs, iids):
    """Add the non-representative twin rows among `rows` (whose people are `reps`) to the
    pedigree tables `tabs`: each appears as a sibling of its twin, with the same parents."""
    if rows.size == reps.size:
        return tabs
    extra = np.setdiff1d(rows, reps)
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
        t = {c: np.concatenate([tab[c], np.full(k, tab[c][0], dtype=_I64)])
             for c in ('block', 'pedigree')}
        for c in add:
            t[c] = np.concatenate([tab[c], _pad_names(add[c])])
        t['sampled'] = np.concatenate([tab['sampled'], np.ones(k, dtype=bool)])
        out.append(t)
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


def _sorted_tables(parts, *, validate=True):
    out = {}
    for name in _MOMENT_NAMES:
        t = _concat(parts[name], _COLS[name])
        o = np.lexsort(tuple(t[c] for c in reversed(_SORT[name])))
        tab = {c: v[o] for c, v in t.items()}
        out[name] = S.validate_table(name, tab) if validate else tab
    return out


#: Most pedigrees listed for a block searched as several pieces (`assemble`, module notes).
MAX_JOINT_PEDIGREES = 100


@dataclass
class _Group:
    """People of one block searched together: the skeleton partition `P0` on the people
    `reps` (rows, in partition order), the kept pedigrees `hyps` [(partition, p, log_score)],
    the residual, the approximate flag, and the kind: 'block' (the whole block, one search),
    'piece' (a piece after the cousin fallback), 'skeleton' (people with nothing uncertain
    among them), 'windowed' or 'unsearched' (the skeleton pedigree in place of a search)."""
    P0: object
    reps: np.ndarray
    hyps: list
    residual: float
    approximate: bool
    kind: str


def _hyps_of(br):
    hyps = [(h.partition, h.p, h.log_score) for h in br.hypotheses]
    if any(h[0] is None for h in hyps):
        raise ValueError('block %d: the hypotheses have no partitions' % br.block)
    return hyps


def _restricted_skeleton(L2, b, people):
    """(partition, reps): the skeleton of block `b` restricted to the people `people` (rows
    among the block's reps), every slot keeping its class (as a window does)."""
    P0, reps = L2.block_partition(b)
    pos = np.flatnonzero(np.isin(reps, people))
    if pos.size == reps.size:
        return P0, reps
    q = P0.quotient()
    cls = q.cls.reshape(P0.n, P0.S)
    r = reps[pos]
    P = Sl.Partition(pos.size, L2._sex[r], L2._year[r], depth=P0.depth, min_gap=P0.min_gap)
    return P._from_classes(cls[pos].ravel(), pinned=q.pinned), r


def _block_groups(L2, L3):
    """{block id of L2: [_Group]} for the blocks layer 3 searched (any part of).  A plain
    `search.Layer3` is keyed by block already; a `dense.DenseLayer3` is keyed by piece and is
    mapped back by `piece_block` (module notes)."""
    if getattr(L3, 'piece_block', None) is None:
        out = {}
        for b, br in L3.blocks.items():
            P0, reps = L2.block_partition(b)
            out[b] = [_Group(P0, reps, _hyps_of(br), min(br.residual, 1.0), br.approximate,
                             'block')]
        return out
    from .dense import METHODS
    order = sorted(L3.blocks, key=lambda k: (-int(L3.piece_round[k]), k))
    covered = np.zeros(L2.n, dtype=bool)
    out = defaultdict(list)
    for k in order:
        L2x, bx = L3.pieces[k]
        br = L3.blocks[k]
        reps = np.asarray(L2x.blocks[bx].reps)
        if covered[reps].any():                  # superseded by a later round
            continue
        covered[reps] = True
        b = int(L3.piece_block[k])
        P0, reps0 = L2x.block_partition(bx)
        whole = L2x is L2 or np.array_equal(np.sort(reps0), np.sort(L2.blocks[b].reps))
        out[b].append(_Group(P0, reps0, _hyps_of(br), min(br.residual, 1.0), br.approximate,
                             'block' if whole else 'piece'))
    # the rest of every block with a searched piece or a windowed pair
    d = L3._res.data
    rep = np.asarray(L2.rep)
    a, c = rep[d.row1], rep[d.row2]
    win_code = METHODS.index('window')
    win = np.flatnonzero(L3.method == win_code)
    fb = L3.method == METHODS.index('fallback')
    blk_of = np.asarray(L2.block_of)
    todo = set(out) | {int(x) for x in blk_of[a[win]].tolist()}
    todo_rest = []
    rest_mask = np.zeros(L2.n, dtype=bool)
    for b in sorted(todo):
        blk = L2.blocks[b]
        rest = blk.reps[~covered[blk.reps]]
        if rest.size:
            rest_mask[rest] = True
            todo_rest.append((b, blk, rest))
    if todo_rest:
        win_in = win[rest_mask[a[win]] & rest_mask[c[win]] & (a[win] != c[win])
                     & (blk_of[a[win]] == blk_of[c[win]])]
        win_blocks = set(blk_of[a[win_in]].tolist())
        for b, blk, rest in todo_rest:
            if b in win_blocks:
                kind, r_, ap = 'windowed', 1.0, True
            else:
                u = np.asarray(blk.uncertain, dtype=_I64)
                if u.size and (rest_mask[a[u]] & rest_mask[c[u]] & (a[u] != c[u]) & ~fb[u]).any():
                    kind, r_, ap = 'unsearched', 1.0, True
                else:
                    kind, r_, ap = 'skeleton', 0.0, False
            P, reps = _restricted_skeleton(L2, b, rest)
            out[b].append(_Group(P, reps, [(P, 1.0, 0.0)], r_, ap, kind))
    return dict(out)


def _window_coparents(L2, L3, groups_of, iids):
    """The table 'window_coparents' (module notes): the dense driver's combined window co-parent
    marginals (`dense.DenseLayer3.coparents`) for the pairs of one block of `L2` that no exactly
    searched group (a block or a piece) holds; None when layer 3 has no windows."""
    cop = getattr(L3, 'coparents', None)
    if not cop:
        return None
    gid = np.full(L2.n, -1, dtype=_I64)
    k = 0
    for gs in groups_of.values():
        for g in gs:
            if g.kind in ('block', 'piece'):
                gid[np.asarray(g.reps, dtype=_I64)] = k
                k += 1
    blk = np.asarray(L2.block_of)
    rows = []
    for (a, b), v in cop.items():
        if blk[a] < 0 or blk[a] != blk[b] or (gid[a] >= 0 and gid[a] == gid[b]):
            continue
        x, y = str(iids[a]), str(iids[b])
        if x > y:
            x, y = y, x
        rows.append((x, y, int(blk[a]), v['p'], v['p_latent'], v['n_windows'], v['p_min'],
                     v['p_max']))
    rows.sort()
    cols = list(zip(*rows)) if rows else [[]] * 8
    return S.validate_table('window_coparents', {
        'id1': np.array(cols[0], dtype=str), 'id2': np.array(cols[1], dtype=str),
        'block': np.array(cols[2], dtype=_I64), 'p': np.array(cols[3], dtype=float),
        'p_latent': np.array(cols[4], dtype=float), 'n_windows': np.array(cols[5], dtype=_I64),
        'p_min': np.array(cols[6], dtype=float), 'p_max': np.array(cols[7], dtype=float)})


def _joint_pedigrees(weights, cap):
    """The most probable members of the product of the groups' pedigree sets: a list of
    (index per group, product weight), most probable first, at most `cap` of them.  `weights`
    is one array per group, normalized."""
    logs = [np.log(np.maximum(np.asarray(w, float), 1e-300)) for w in weights]
    sizes = [w.size for w in logs]
    if np.prod(sizes, dtype=float) <= cap:
        combos = [(idx, float(np.exp(sum(lw[i] for lw, i in zip(logs, idx)))))
                  for idx in itertools.product(*[range(n) for n in sizes])]
        combos.sort(key=lambda t: (-t[1], t[0]))
        return combos
    order = [np.argsort(-lw, kind='stable') for lw in logs]      # best-first per group
    def score(pos):
        return sum(lw[o[p]] for lw, o, p in zip(logs, order, pos))
    start = (0,) * len(logs)
    heap, seen, outl = [(-score(start), start)], {start}, []
    while heap and len(outl) < cap:
        s_, pos = heapq.heappop(heap)
        outl.append((tuple(int(o[p]) for o, p in zip(order, pos)), float(np.exp(-s_))))
        for g in range(len(pos)):
            if pos[g] + 1 < sizes[g]:
                nxt = pos[:g] + (pos[g] + 1,) + pos[g + 1:]
                if nxt not in seen:
                    seen.add(nxt)
                    heapq.heappush(heap, (-score(nxt), nxt))
    return outl


_ASSEMBLE_CTX = None


def _assemble_chunk(span):
    """Assemble moment tables, pedigree tables, weights, and diagnostics for L2.blocks[lo:hi].
    Pre-concatenates arrays per chunk so multiprocessing IPC transfers O(n_chunks) compact arrays."""
    lo, hi = span
    L2, groups_of, iids, rep, max_joint_pedigrees = _ASSEMBLE_CTX
    parts = {name: [] for name in _MOMENT_NAMES}
    ped_tabs, w_rows, latent_rows = [], [], []
    blk_b, blk_r, blk_a = [], [], []
    comp_upd = []
    unsearched = []
    n_split = n_windowed = n_truncated = 0
    listed_min = 1.0
    offset = 0
    for idx in range(lo, hi):
        blk = L2.blocks[idx]
        b = blk.block
        if blk.rows.size == 1:                       # a lone row
            t = _lone_tables(blk.rows, offset)
            for name in t:
                parts[name].append(t[name])
            offset += 1
            blk_b.append(b)
            blk_r.append(0.0)
            blk_a.append(False)
            continue
        groups = groups_of.get(b)
        if groups is None:
            P0, reps = L2.block_partition(b)
            if blk.uncertain.size:
                unsearched.append(b)
                groups = [_Group(P0, reps, [(P0, 1.0, 0.0)], 1.0, True, 'unsearched')]
            else:
                groups = [_Group(P0, reps, [(P0, 1.0, 0.0)], 0.0, False, 'skeleton')]
        kinds = {g.kind for g in groups}
        n_split += int('piece' in kinds)
        n_windowed += int('windowed' in kinds)
        g_tabs, g_w, g_ls, g_ent = [], [], [], []
        brow = blk.rows.astype(_I64)
        single_group = len(groups) == 1
        for g in groups:
            rows = brow if single_group else brow[np.isin(rep[brow], g.reps)]
            loc = {int(r): q for q, r in enumerate(g.reps.tolist())}
            row_person = np.array([loc[int(rep[r])] for r in rows.tolist()], dtype=_I64)
            hyps = [(h[0], h[1]) for h in g.hyps]
            av = average_moments(g.P0, hyps, row_person, iids=iids[g.reps], block=b,
                                 pedigrees=True, validate=False)
            t = av['tables']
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
            g_tabs.append(_block_pedigree_rows(L2, rows, g.reps, av['pedigrees'], iids))
            w = np.array([h[1] for h in g.hyps], dtype=float)
            w = w / w.sum()
            g_w.append(w)
            g_ls.append([float(h[2]) for h in g.hyps])
            g_ent.append(float(-(w[w > 0] * np.log(w[w > 0])).sum()))
            for name, p in av['latent'].items():
                latent_rows.append((b, name, min(p, 1.0)))
        if single_group:
            w0 = g_w[0]
            ls0 = g_ls[0]
            tabs0 = g_tabs[0]
            listed = float(w0.sum())
            for j in range(w0.size):
                ped_tabs.append(tabs0[j])
                w_rows.append((b, j, ls0[j], float(w0[j]) / listed))
            n_joint = int(w0.size)
        else:
            joint = _joint_pedigrees(g_w, max_joint_pedigrees)
            listed = sum(x for _, x in joint)
            if listed < 1.0 - 1e-12:
                n_truncated += 1
                listed_min = min(listed_min, listed)
            for j, (idx_j, x) in enumerate(joint):
                tabs = [g_tabs[gi][k] for gi, k in enumerate(idx_j)]
                tab = _concat(tabs, tabs[0].keys())
                tab['pedigree'] = np.full(tab['iid'].size, j, dtype=_I64)
                ped_tabs.append(tab)
                w_rows.append((b, j, sum(g_ls[gi][k] for gi, k in enumerate(idx_j)), x / listed))
            n_joint = len(joint)
        res_b = 1.0 - float(np.prod([1.0 - g.residual for g in groups]))
        appr_b = any(g.approximate for g in groups)
        blk_b.append(b)
        blk_r.append(min(max(res_b, 0.0), 1.0))
        blk_a.append(appr_b)
        extra = ['split'] * ('piece' in kinds) + ['windowed'] * ('windowed' in kinds)
        if 'unsearched' in kinds and groups_of.get(b) is not None:
            unsearched.append(b)
        comp_upd.append((b, n_joint, float(sum(g_ent)), extra))
    cat_parts = {name: (_concat(parts[name], _COLS[name]) if parts[name] else None)
                 for name in _MOMENT_NAMES}
    cat_ped = _concat(ped_tabs, ped_tabs[0].keys()) if ped_tabs else None
    return {
        'offset': offset,
        'parts': cat_parts,
        'ped': cat_ped,
        'w_rows': w_rows,
        'latent_rows': latent_rows,
        'blk_b': blk_b, 'blk_r': blk_r, 'blk_a': blk_a,
        'comp_upd': comp_upd,
        'unsearched': unsearched,
        'n_split': n_split, 'n_windowed': n_windowed,
        'n_truncated': n_truncated, 'listed_min': listed_min,
    }


def _assemble_chunks_parallel(spans, procs):
    """Run `_assemble_chunk` across `spans` in a forked ProcessPoolExecutor so abrupt worker
    death (e.g. kernel OOM SIGKILL) raises BrokenProcessPool immediately instead of hanging."""
    with ProcessPoolExecutor(max_workers=procs, mp_context=mp.get_context('fork')) as ex:
        return list(ex.map(_assemble_chunk, spans))


def assemble(res, L2, L3=None, *, individuals=None, min_p=0.01, params=None, pairwise_weight=None,
             pairwise_weight_block=None, pairwise_weight_window=None, stratified=False,
             temperature=1.0, density=True, max_joint_pedigrees=MAX_JOINT_PEDIGREES, mates=None,
             procs=None):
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
    max_joint_pedigrees  most pedigrees listed for a block searched as several pieces (the
                 product of the pieces' sets; module notes)
    mates        a `mates.MateEvidence` (the one layer 3 used, or a new one; prepared here):
                 adds the tables `mate_pairs`, `mate_offspring`, `inlaws` and `networks`
                 (`mates.mate_tables`) and `diagnostics['mates']`

    Takes a plain `search.Layer3` (keyed by block) or the dense driver's `dense.DenseLayer3`
    (keyed by piece; the default layer 3 of `multiway.infer_pedigrees`).  Needs the kept
    pedigrees' partitions (a `Hypothesis.partition` that was not dropped).
    """
    from .search import (Layer3, DEFAULT_PAIRWISE_WEIGHT, DEFAULT_PAIRWISE_WEIGHT_BLOCK,
                         DEFAULT_PAIRWISE_WEIGHT_WINDOW)
    use_stratified = bool(stratified or pairwise_weight_block is not None
                          or pairwise_weight_window is not None)
    if use_stratified:
        eps_block = (DEFAULT_PAIRWISE_WEIGHT_BLOCK if pairwise_weight_block is None
                     else float(pairwise_weight_block))
        eps_window = (DEFAULT_PAIRWISE_WEIGHT_WINDOW if pairwise_weight_window is None
                      else float(pairwise_weight_window))
        if not (0.0 <= eps_block <= 1.0 and 0.0 <= eps_window <= 1.0):
            raise ValueError('the pairwise weight must be in [0, 1]')
    else:
        pairwise_weight = (DEFAULT_PAIRWISE_WEIGHT if pairwise_weight is None
                           else float(pairwise_weight))
        if not 0.0 <= pairwise_weight <= 1.0:
            raise ValueError('the pairwise weight must be in [0, 1]')
    temperature = float(temperature)
    if temperature <= 0.0:
        raise ValueError('temperature must be positive')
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
    if procs is None:
        dn_p = L3.params.get('dense') if isinstance(L3.params, dict) else None
        if isinstance(dn_p, dict) and 'procs' in dn_p:
            procs = max(int(dn_p['procs']), 1)
        elif isinstance(L3.params, dict) and 'procs' in L3.params:
            procs = max(int(L3.params['procs']), 1)
        else:
            procs = 1
    else:
        procs = max(int(procs), 1)
    groups_of = _block_groups(L2, L3)
    comp = L2.components_table()
    cpos = {int(b): q for q, b in enumerate(comp['block'].tolist())}
    c_npd = comp['n_pedigrees'].copy()
    c_ent = comp['entropy'].copy()
    c_flags = comp['flags'].astype(object).copy()
    parts = {name: [] for name in _MOMENT_NAMES}
    ped_tabs, w_rows, latent_rows = [], [], []
    blk_rows = {'block': [], 'residual': [], 'approximate': []}
    unsearched = set()
    n_split, n_windowed, n_truncated, listed_min = 0, 0, 0, 1.0
    offset = 0
    rep = np.asarray(L2.rep)
    n_blocks = len(L2.blocks)
    if n_blocks:
        global _ASSEMBLE_CTX
        _ASSEMBLE_CTX = (L2, groups_of, iids, rep, max_joint_pedigrees)
        try:
            if procs > 1 and n_blocks >= 64:
                n_chunks = min(n_blocks, procs * 4)
                edges = np.linspace(0, n_blocks, n_chunks + 1, dtype=np.int64).tolist()
                spans = [(edges[i], edges[i + 1]) for i in range(n_chunks)
                         if edges[i] < edges[i + 1]]
                chunks = _assemble_chunks_parallel(spans, procs)
            else:
                chunks = [_assemble_chunk((0, n_blocks))]
        finally:
            _ASSEMBLE_CTX = None
        for ch in chunks:
            cp = ch['parts']
            if offset:
                if cp['couples'] is not None:
                    cp['couples']['couple_id'] = cp['couples']['couple_id'] + offset
                if cp['proband_couple'] is not None:
                    cp['proband_couple']['couple_id'] = cp['proband_couple']['couple_id'] + offset
                if cp['couple_relative'] is not None:
                    cp['couple_relative']['couple_id'] = cp['couple_relative']['couple_id'] + offset
                if cp['couple_couple'] is not None:
                    cp['couple_couple']['couple_id1'] = cp['couple_couple']['couple_id1'] + offset
                    cp['couple_couple']['couple_id2'] = cp['couple_couple']['couple_id2'] + offset
            for name in _MOMENT_NAMES:
                if cp[name] is not None:
                    parts[name].append(cp[name])
            offset += ch['offset']
            if ch['ped'] is not None:
                ped_tabs.append(ch['ped'])
            w_rows.extend(ch['w_rows'])
            latent_rows.extend(ch['latent_rows'])
            blk_rows['block'].extend(ch['blk_b'])
            blk_rows['residual'].extend(ch['blk_r'])
            blk_rows['approximate'].extend(ch['blk_a'])
            unsearched.update(ch['unsearched'])
            n_split += ch['n_split']
            n_windowed += ch['n_windowed']
            n_truncated += ch['n_truncated']
            if ch['listed_min'] < listed_min:
                listed_min = ch['listed_min']
            for b, n_joint, ent, extra in ch['comp_upd']:
                q = cpos[b]
                c_npd[q] = n_joint
                c_ent[q] = ent
                for f in extra:
                    c_flags[q] = c_flags[q] + ';' + f
    # rows in no block
    no_block = np.flatnonzero(L2.block_of < 0)
    if no_block.size:
        t = _lone_tables(no_block, offset)
        for name in t:
            parts[name].append(t[name])
        offset += no_block.size
    moments = _sorted_tables(parts, validate=False)
    del parts
    if use_stratified:
        pw_eff = L3.pairwise_weights(pairwise_weight_block=eps_block,
                                     pairwise_weight_window=eps_window, stratified=True)
        moments['kinship_expected'] = blend_kinship(moments['kinship_expected'], res, L3.post,
                                                    pw_eff, n, validate=False,
                                                    eps_unlisted=eps_block)
    else:
        moments['kinship_expected'] = blend_kinship(moments['kinship_expected'], res, L3.post,
                                                    pairwise_weight, n, validate=False)
    pedigrees = (_concat(ped_tabs, ped_tabs[0].keys()) if ped_tabs else None)
    del ped_tabs
    weights = ({
        'block': np.array([r[0] for r in w_rows], dtype=_I64),
        'pedigree': np.array([r[1] for r in w_rows], dtype=_I64),
        'log_score': np.array([r[2] for r in w_rows], dtype=float),
        'p': np.array([r[3] for r in w_rows], dtype=float)} if w_rows else None)
    del w_rows
    blocks = {
        'block': np.array(blk_rows['block'], dtype=_I64),
        'residual': np.array(blk_rows['residual'], dtype=float),
        'approximate': np.array(blk_rows['approximate'], dtype=bool)}
    del blk_rows
    for b in unsearched:
        c_flags[cpos[b]] = c_flags[cpos[b]] + ';unsearched'
    comp = dict(comp, n_pedigrees=c_npd, entropy=c_ent, flags=c_flags.astype(str))
    latent = {'block': np.array([r[0] for r in latent_rows], dtype=_I64),
              'iid': _pad_names([r[1] for r in latent_rows]),
              'p': np.array([r[2] for r in latent_rows], dtype=float)}
    del latent_rows
    p = dict(L3.params)
    p.update(params or {})
    p['moment_weights'] = ('kept pedigrees, normalized (the residual mass is not averaged '
                           'in); a block searched as pieces: the exact product of its pieces')
    p['max_joint_pedigrees'] = int(max_joint_pedigrees)
    if use_stratified:
        p['calibration_mode'] = 'stratified'
        p['pairwise_weight_block'] = eps_block
        p['pairwise_weight_window'] = eps_window
        p['pairwise_weight'] = eps_block
        p['moment_pairwise_weight'] = {'block': eps_block, 'window': eps_window}
    else:
        p['pairwise_weight'] = pairwise_weight
        p['moment_pairwise_weight'] = pairwise_weight
    if temperature != 1.0:
        p['calibration_temperature'] = temperature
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
    wcop = _window_coparents(L2, L3, groups_of, iids)
    if wcop is not None:
        diag['window_coparents'] = dict(getattr(L3, 'coparent_summary', {}) or {},
                                        n_rows=int(wcop['p'].size),
                                        n_rows_p_over_0_5=int((wcop['p'] > 0.5).sum()))
    diag.update({'n_unsearched_blocks': len(unsearched), 'n_couples': int(offset),
                 'n_split_blocks': n_split, 'n_windowed_blocks': n_windowed,
                 'n_joint_truncated_blocks': n_truncated, 'joint_listed_mass_min': listed_min})
    pairs_tab = (L3.pairs_table(min_p, pairwise_weight_block=eps_block,
                                pairwise_weight_window=eps_window, stratified=True,
                                temperature=temperature, validate=False)
                 if use_stratified
                 else L3.pairs_table(min_p, pairwise_weight=pairwise_weight,
                                     temperature=temperature, validate=False))
    out = PedImputeResult(pairs=pairs_tab,
                          skeleton=L2.skeleton_table(),
                          pedigrees=pedigrees, pedigree_weights=weights, blocks=blocks,
                          components=comp, iids=iids, sex=sex, params=p,
                          moments=moments, latent=latent, window_coparents=wcop,
                          diagnostics=diag).validate()
    if mates is not None:
        from . import mates as Mt
        mates.prepare(L2, res)
        tabs, mdiag = Mt.mate_tables(out, L2, mates)
        for k, v in tabs.items():
            setattr(out, k, v)
        out.diagnostics['mates'] = mdiag
        out.params.setdefault('mates', mates.params.to_dict())
    return out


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
