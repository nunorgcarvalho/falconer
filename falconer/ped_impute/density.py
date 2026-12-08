r"""How densely related a sample is: cohort-level density measures (task C1, decision D-0065).

"Sparse" and "dense" are design names in the simulations (`sparse_window`, `sparse_all_ages`,
`dense`); the quantities here make them numbers that can be computed for any cohort from its
pair table, so a real cohort can be placed against the simulated ones.  Words: a **nuclear
family** is a couple and their children; a **family** is the whole network of related people,
here a connected component of the relatedness graph at a stated degree.

The measures (`density`), all over the $n$ people of the universe (the people the pair table
was computed over, related or not):

1. **Relatives per person by degree band.**  For each person, the number of genotyped
   relatives of degree 1, of degree 2 or 3, and of degree 4 to 6 (twins, degree 0, are
   counted apart).  Reported as the mean, the fraction of people with at least one, and
   quantiles.  The headline number is $R_3$, the mean number of relatives through the third
   degree per person: it is what pedImpute's pedigree layer works on (its blocks join people
   through uncertain relationships of degree at most 3), and for a sampling fraction $f$ of a
   population it is close to $f$ times the number of living relatives through the third
   degree a person has, so it grows linearly with $f$.
2. **Kinship-weighted relative count** $K_i = \sum_{j \ne i} 2\varphi_{ij}$ over the relatives
   of $i$ through degree `max_degree` (and through degree 3, $K^{(3)}$): the number of
   genome-equivalents $i$ shares with the sample (a parent or a full sibling counts 1, a
   half sibling 1/2, a first cousin 1/8).  It weights relatives by how informative they are
   about $i$'s genome, which is what matters for imputing $i$'s parents.
3. **Families**: the connected components of the graph whose edges are the pairs of degree at
   most `family_degree` (default 3).  Reported: the number of families of at least two people,
   the largest family's size and its fraction of the sample $G$ (the *giant family*), the
   fraction of people in a family of at least $k$ people for $k$ in `family_sizes`, and the
   person-weighted mean family size $\sum_c s_c^2 / n$ (the size of a random person's family,
   counting singletons as 1).  A sample percolates (one family holds a finite fraction of it)
   once $R_3$ passes roughly 1 to 2.
4. **pedImpute's search blocks** (when a `skeleton.Layer2` is given): the same size statistics
   for the blocks, in people, and their uncertain pairs.  Blocks are what the search's cost
   depends on; they are at most as large as the families at degree 3.

Pair degrees come from, in this order of preference: the `degree` argument; a `pairs.PairResult`
(the most probable degree of each pair, and its expected kinship); a pair table's `kinship`
column; or its IBD fractions, $\hat\varphi = \tfrac14 \text{IBD1} + \tfrac12 \text{IBD2}$.  A
kinship $\varphi$ is put in degree $d$ when $2^{-(d+1.5)} < \varphi \le 2^{-(d+0.5)}$ (the
KING bins, `types.degree_of_kinship`).  The measures count only listed pairs, so they depend on
the source's detection limit for degrees 4 to 6 (exact segments of at least 3 cM find most
fourth- and fifth-degree relatives; KING `--degree 4` stops at the fourth); degrees 1 to 3 are
found by every source.

**R3 is the headline** (user decision 2026-12-07): the one number that says how dense a
cohort is, reported first in the logs and outputs of layer 3 (`dense.DenseLayer3.density`,
`outputs.assemble`'s diagnostics).  A cohort is *sparse* below `SPARSE_R3` = 1 and *dense*
above `DENSE_R3` = 2; in between the sample percolates (the giant family appears), the
*intermediate* regime (`regime`).  In the simulations, all ages sampled give $R_3 \approx 23 f$
at sampling fraction $f$; UK Biobank (0.44) and All of Us (about 0.3) are sparse, FinnGen
release 5 sits at the threshold, the Estonian Biobank is dense
(notes/fam_impute/pedImpute_density.md).

Public names: DensityResult, density, degrees_from_kinship, regime, BANDS, SPARSE_R3,
DENSE_R3.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from . import types as T

__all__ = ['DensityResult', 'density', 'degrees_from_kinship', 'regime', 'BANDS',
           'SPARSE_R3', 'DENSE_R3']

#: Degree bands of the relative counts: label -> (lowest, highest degree).
BANDS = {'0': (0, 0), '1': (1, 1), '2-3': (2, 3), '4-6': (4, 6)}
QUANTILES = (0.5, 0.9, 0.99)
#: R3 below this: a sparse cohort; above DENSE_R3: a dense one (module notes).
SPARSE_R3 = 1.0
DENSE_R3 = 2.0


def regime(r3):
    """'sparse' (R3 below `SPARSE_R3`), 'dense' (above `DENSE_R3`) or 'intermediate' (the
    percolation range in between)."""
    r3 = float(r3)
    return 'sparse' if r3 < SPARSE_R3 else ('dense' if r3 > DENSE_R3 else 'intermediate')


def degrees_from_kinship(phi):
    r"""(n,) int degrees of kinships: $d$ with $2^{-(d+1.5)} < \varphi \le 2^{-(d+0.5)}$
    (0 for $\varphi > 2^{-1.5}$), -1 for $\varphi \le 0$ or NaN."""
    phi = np.asarray(phi, float)
    out = np.full(phi.shape, -1, dtype=np.int64)
    ok = phi > 0
    out[ok] = np.maximum(np.round(-np.log2(phi[ok]) - 1.0), 0).astype(np.int64)
    return out


@dataclass
class DensityResult:
    """Output of `density`.

    n               people in the universe
    counts          {band: (n,) int} genotyped relatives per person in each degree band
    kin_mass        (n,) $K_i$ through `max_degree`;  kin_mass_3  (n,) through degree 3
    counts_le2      (n,) relatives through degree 2 (to compare with cohorts that report
                    first- and second-degree relatives only)
    family          (n,) family label at `family_degree` (singletons have their own label)
    family_size     (n,) size of each person's family (1 for a singleton)
    block_size      (n,) size in people of each person's search block (0: in no block), or
                    None without a Layer2;  block_sizes, block_uncertain  per block, its
                    people and its uncertain pairs
    params          the settings and the source of the degrees
    """
    n: int
    counts: dict
    kin_mass: np.ndarray
    kin_mass_3: np.ndarray
    family: np.ndarray
    family_size: np.ndarray
    params: dict
    block_size: np.ndarray = None
    counts_le2: np.ndarray = field(default=None, repr=False)
    block_sizes: list = field(default=None, repr=False)
    block_uncertain: list = field(default=None, repr=False)

    @property
    def R3(self):
        """Mean number of genotyped relatives through the third degree per person."""
        return float(sum(self.counts[b].mean() for b in ('0', '1', '2-3'))) if self.n else 0.0

    @property
    def giant(self):
        """Fraction of the sample in the largest family."""
        return float(self.family_size.max(initial=0) / self.n) if self.n else 0.0

    def summary(self):
        """The measures as a dict of aggregates (no individual-level values)."""
        n = max(self.n, 1)
        out = {'R3': self.R3, 'regime': regime(self.R3), 'n': int(self.n),
               'giant_family_fraction': self.giant,
               'params': dict(self.params), 'relatives': {}}
        for b, c in self.counts.items():
            out['relatives'][b] = _dist(c)
        r3 = sum(self.counts[b] for b in ('0', '1', '2-3'))
        out['relatives']['1-3'] = _dist(r3)
        if self.counts_le2 is not None:
            out['relatives']['1-2'] = _dist(self.counts_le2)
        out['kin_mass'] = _dist(self.kin_mass)
        out['kin_mass_3'] = _dist(self.kin_mass_3)
        out['families'] = _sizes(self.family, self.family_size, self.n,
                                 self.params['family_sizes'])
        if self.block_size is not None:
            bs = self.block_size
            sizes = np.asarray(self.block_sizes, dtype=np.int64)
            out['blocks'] = {
                'n_blocks': int(sizes.size), 'largest': int(sizes.max(initial=0)),
                'largest_fraction': float(sizes.max(initial=0) / n),
                'person_weighted_mean': float(np.where(bs > 0, bs, 1).mean()),
                'fraction_in_block_ge': {str(k): float((bs >= k).mean())
                                         for k in self.params['family_sizes']},
                'size_quantiles': {str(q): float(np.quantile(sizes, q)) for q in QUANTILES}
                if sizes.size else {},
                'uncertain_pairs_max': int(max(self.block_uncertain, default=0))}
        return out

    def headline(self):
        """The few numbers that place a cohort: R3 (the headline) and its `regime`, the
        fraction with any relative through the third degree, mean K, the giant family's
        fraction, the fraction in a family of at least 10, and (with blocks) the largest
        block."""
        s = self.summary()
        h = {'R3': s['R3'], 'regime': regime(s['R3']), 'n': s['n'], 'any_1_3': s['relatives']['1-3']['any'],
             'any_1_2': s['relatives'].get('1-2', {}).get('any'),
             'R1': s['relatives']['1']['mean'], 'R2_3': s['relatives']['2-3']['mean'],
             'R4_6': s['relatives']['4-6']['mean'], 'K': s['kin_mass']['mean'],
             'K3': s['kin_mass_3']['mean'], 'giant': s['giant_family_fraction'],
             'in_family_ge10': s['families']['fraction_in_family_ge'].get('10'),
             'family_size_person_mean': s['families']['person_weighted_mean']}
        if 'blocks' in s:
            h['largest_block'] = s['blocks']['largest']
            h['block_size_person_mean'] = s['blocks']['person_weighted_mean']
        return h


def _dist(x):
    x = np.asarray(x, float)
    if not x.size:
        return {'mean': 0.0, 'any': 0.0}
    return {'mean': float(x.mean()), 'any': float((x > 0).mean()),
            **{'q%g' % q: float(np.quantile(x, q)) for q in QUANTILES},
            'max': float(x.max())}


def _sizes(label, size, n, ks):
    _, cnt = np.unique(label, return_counts=True)
    return {'n_families': int((cnt >= 2).sum()), 'largest': int(cnt.max(initial=0)),
            'largest_fraction': float(cnt.max(initial=0) / max(n, 1)),
            'person_weighted_mean': float((cnt.astype(float) ** 2).sum() / max(n, 1)),
            'fraction_in_family_ge': {str(k): float((size >= k).mean()) if n else 0.0
                                      for k in ks},
            'size_quantiles': {str(q): float(np.quantile(cnt[cnt >= 2], q))
                               for q in QUANTILES} if (cnt >= 2).any() else {}}


def _from_table(pair_summary, universe):
    """(row1, row2, kinship, n, source) from a pair table and a universe."""
    ps = pair_summary
    if universe is None:
        ids = np.unique(np.r_[np.asarray(ps['id1'], str), np.asarray(ps['id2'], str)])
    elif isinstance(universe, (int, np.integer)):
        ids = None
        n = int(universe)
    else:
        u = universe['iid'] if isinstance(universe, dict) else universe
        ids = np.asarray(u, str)
    if ids is not None:
        n = ids.size
        order = np.argsort(ids)
        pos1 = np.searchsorted(ids[order], np.asarray(ps['id1'], str))
        pos2 = np.searchsorted(ids[order], np.asarray(ps['id2'], str))
        if (pos1 >= n).any() or (pos2 >= n).any() or \
                (ids[order][np.minimum(pos1, n - 1)] != np.asarray(ps['id1'], str)).any() or \
                (ids[order][np.minimum(pos2, n - 1)] != np.asarray(ps['id2'], str)).any():
            raise ValueError('pair table names people outside the universe')
        r1, r2 = order[pos1], order[pos2]
    else:
        r1 = np.asarray(ps['id1'], np.int64)
        r2 = np.asarray(ps['id2'], np.int64)
    if 'kinship' in ps and np.isfinite(np.asarray(ps['kinship'], float)).any():
        phi, src = np.asarray(ps['kinship'], float), 'kinship'
        if 'ibd1' in ps:          # rows without a kinship but with IBD fractions
            alt = 0.25 * np.asarray(ps['ibd1'], float) + \
                0.5 * np.nan_to_num(np.asarray(ps.get('ibd2', np.zeros(len(phi))), float))
            phi = np.where(np.isfinite(phi), phi, alt)
    elif 'ibd1' in ps:
        ibd2 = np.asarray(ps['ibd2'], float) if 'ibd2' in ps else np.zeros(len(r1))
        phi, src = 0.25 * np.asarray(ps['ibd1'], float) + 0.5 * np.nan_to_num(ibd2), 'ibd'
    else:
        raise ValueError('the pair table needs a kinship column or IBD fractions '
                         '(or pass degree=)')
    return r1, r2, phi, n, src


def density(pairs, universe=None, *, degree=None, kinship=None, max_degree=6, family_degree=3,
            family_sizes=(2, 5, 10, 100, 1000), layer2=None):
    r"""Cohort-level density measures (module notes).

    Parameters
    ----------
    pairs : dict of arrays, `schema.PedInput`, or `pairs.PairResult`
        A pair table with `id1`, `id2` and `kinship` or IBD fractions (`ibd1`, `ibd2`); a
        `PedInput` (its `pair_summary` and `universe`); or layer-1 output, whose most probable
        degree and expected kinship are used.  For one person per row, pass integer row
        indices as `id1`, `id2` and `universe` as the number of people.
    universe : int, array of str, or dict with 'iid'
        Everyone the pair table was computed over (people with no listed relative count as
        zeros).  Default: the people named in the table (which overstates every mean).
    degree : (m,) int, optional
        Degree of each pair (-1 or > `max_degree` for unrelated); overrides the table's.
    kinship : (m,) float, optional
        Kinship of each pair for $K$; default the table's, or $2^{-(d+1)}$ from `degree`.
    max_degree : int
        Relatives beyond this degree are not counted (default 6).
    family_degree : int
        Families join people related at this degree or closer (default 3).
    family_sizes : tuple of int
        The k of "fraction of people in a family of at least k".
    layer2 : skeleton.Layer2, optional
        Adds the size statistics of pedImpute's search blocks.

    Returns
    -------
    DensityResult
    """
    src = None
    if hasattr(pairs, 'post') and hasattr(pairs, 'data'):          # PairResult
        res = pairs
        d = res.data
        r1, r2 = np.asarray(d.row1, np.int64), np.asarray(d.row2, np.int64)
        n = int(universe) if isinstance(universe, (int, np.integer)) else int(d.n_people)
        dp, labels = res.degree_probs()
        # 'UN' and the distant class 'DS' (beyond the explicit degrees) are not counted
        top = np.array([int(x) if x.isdigit() else -1 for x in labels])[dp.argmax(axis=1)]
        phi = res.post @ np.array([T.kinship(c) if T.degree(c) is not None else 0.0
                                   for c in res.codes])
        deg, src = top, 'layer1_map_degree'
    else:
        if hasattr(pairs, 'pair_summary'):                           # PedInput
            if universe is None and getattr(pairs, 'universe', None) is not None:
                universe = pairs.universe
            pairs = pairs.pair_summary
        r1, r2, phi, n, src = _from_table(pairs, universe)
        deg = degrees_from_kinship(phi)
    if degree is not None:
        deg = np.asarray(degree, np.int64)
        src = 'given'
        if kinship is None:
            phi = np.where(deg >= 0, 2.0 ** -(np.maximum(deg, 0) + 1.0), 0.0)
    if kinship is not None:
        phi = np.asarray(kinship, float)
    phi = np.nan_to_num(np.asarray(phi, float))
    keep = (deg >= 0) & (deg <= max_degree) & (r1 != r2)
    r1, r2, deg, phi = r1[keep], r2[keep], deg[keep], phi[keep]
    # a pair listed twice (several profiles) counts once: keep its closest degree
    if r1.size:
        a, b = np.minimum(r1, r2), np.maximum(r1, r2)
        o = np.lexsort((deg, b, a))
        a, b, deg, phi = a[o], b[o], deg[o], phi[o]
        first = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])]
        r1, r2, deg, phi = a[first], b[first], deg[first], phi[first]
    counts = {}
    for band, (lo, hi) in BANDS.items():
        m = (deg >= lo) & (deg <= hi)
        counts[band] = (np.bincount(r1[m], minlength=n) + np.bincount(r2[m], minlength=n))
    m2 = deg <= 2
    le2 = np.bincount(r1[m2], minlength=n) + np.bincount(r2[m2], minlength=n)
    w = 2.0 * phi
    kin = np.bincount(r1, w, minlength=n) + np.bincount(r2, w, minlength=n)
    m3 = deg <= 3
    kin3 = np.bincount(r1[m3], w[m3], minlength=n) + np.bincount(r2[m3], w[m3], minlength=n)
    mf = deg <= family_degree
    g = sparse.coo_matrix((np.ones(int(mf.sum())), (r1[mf], r2[mf])), shape=(n, n))
    _, fam = csgraph.connected_components(g, directed=False)
    fsize = np.bincount(fam)[fam]
    params = {'max_degree': int(max_degree), 'family_degree': int(family_degree),
              'family_sizes': tuple(int(k) for k in family_sizes), 'source': src,
              'n_pairs_counted': int(r1.size)}
    out = DensityResult(n=n, counts=counts, kin_mass=kin, kin_mass_3=kin3,
                        family=fam.astype(np.int64), family_size=fsize.astype(np.int64),
                        params=params, counts_le2=le2)
    if layer2 is not None:
        if layer2.n != n:
            raise ValueError('layer2 is over %d people, the pair table over %d'
                             % (layer2.n, n))
        bs = np.zeros(n, dtype=np.int64)
        sizes = []
        for blk in layer2.blocks:
            bs[blk.rows] = blk.rows.size
            sizes.append(int(blk.rows.size))
        out.block_size = bs
        out.block_uncertain = [int(blk.uncertain.size) for blk in layer2.blocks]
        out.block_sizes = sizes
    return out
