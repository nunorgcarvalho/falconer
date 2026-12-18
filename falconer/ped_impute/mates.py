r"""Mates and in-laws for pedImpute (design note `docs/ped_impute_mates.md`).

A **mate pair** is two people listed in a mates table (input table 'mates': id1, id2, p_mate);
in UK Biobank, two participants with the same home cell, Townsend index, center and visit day,
opposite sex, unrelated, birth years under 13 apart, matched uniquely.  The listing is an
observation about the pedigree, and this module gives (1) its likelihood in layer 3 and
(2) the outputs it makes possible: the mate pairs with their posterior of being co-parents, the
offspring of each pair, in-law pairs and family networks.

**Co-parents.**  In a hypothesis $H$ (a `slots.Partition`) two sampled people $a, b$ are
*co-parents* when they are the mother and the father of one class of $H$, a sampled person or
a latent one (a grandparent couple of a sampled person is a co-parent pair through their latent
child).  Write $\kappa_{ab}(H) \in \{0, 1\}$.

**The likelihood of an observed mate link.**  A listing $E_{ab}$ is either correct (the two
are mates, probability $p_{ab}$ = `p_mate`) or a chance co-attendance ($1 - p_{ab}$), which
the pedigree does not explain and which carries the same probability under every $H$.  If the
link is correct, it is explained by one of two trees: one in which $a$ and $b$ are co-parents,
or the coincidence alternative, in which they are mates and also, by another route, relatives
of the same family (a later partner of a parent who is a blood relative of that parent's
offspring, a double relationship).  For a relative's parent with a listed mate, $q$ is the
probability that the mate is the other parent of a given offspring and $\varepsilon$ the
probability that a mate who is not the other parent is nonetheless a close blood relative of
it.  The likelihood ratio of the observed link between the two kinds of tree is therefore

$$\Lambda_{ab} = \frac{P(E_{ab} \mid \kappa_{ab} = 1)}{P(E_{ab} \mid \kappa_{ab} = 0)}
  = 1 - p_{ab} + p_{ab}\,\frac{q}{(1 - q)\,\varepsilon},$$

and layer 3 adds $\kappa_{ab}(H) \log \Lambda_{ab}$ to the log score of $H$ for every listed
pair of people of a block.  Defaults (`MateParams`): $q = 0.63$ and $\varepsilon = 0.01$,
measured in UK Biobank on 976 genotyped offspring of a parent with a listed mate (617 have the
mate as the other parent; under 20 of the other 359 are second-degree KING relatives of the
mate); with $p = 0.95$, $\log \Lambda \approx 5.1$.  The term only ever compares trees that
the genetic evidence already allows: two mates both second-degree to one person are the
grandparent couple or two relatives on different sides, which the pairs give about even odds;
the link moves that to about 0.99.  Co-parents of a sampled offspring are settled by the two
parent-offspring pairs (hundreds of nats either way), and the term changes nothing there.

**The likelihood of a missing link (absence term; binary form, `absence_model='binary'`).**  A
pair of sampled people who are co-parents under $H$ and both *listable*
(`individuals.mate_listable`: in UK Biobank, both have home coordinates and an assessment
visit) but are not listed has likelihood ratio $P(\bar E \mid \kappa = 1) / P(\bar E \mid
\kappa = 0) = 1 - r$ for the rule's recall $r$ (default 0.60, measured against genotyped
co-parent pairs), so $H$ gets $\log(1 - r) \approx -0.92$ for each such pair.  It never applies
to a latent parent or to a person who could not have been listed (no `mate_listable`, or
outside the cohort): there the absence says nothing. `MateParams.recall` sets $r$;
`absence=False` turns the term off.

**Match-pattern absence term (the default, `MateParams(absence_model='pattern')`; D-0228).**
The binary term (`absence_model='binary'`, now the option) treats every unlisted pair alike,
although two co-parents who were not listed mostly still share a home (UK Biobank: of 885
co-parent pairs that came on the same day, 290 were dropped by the uniqueness rule; 74 more
shared the home but came on another day), while two people who are not co-parents mostly live
apart.  The pattern term replaces $\log(1 - r)$ by the likelihood ratio of the pair's **match
pattern** $x_{ab}$ (`pair_pattern`, from the individuals columns `mate_home`, `mate_area`,
`mate_center`, `mate_date`): 'same_day' (the same home, area, center and day, but not listed:
an ambiguous match), 'same_home' (the same home, area and center, another day), 'same_cell'
(the same home key only) or 'apart'.  The ratio is

$$\mathrm{LR}(x) = \frac{P(x \mid \text{co-parents})}{P(x \mid \text{not co-parents, both
  related to a common person})},$$

whose denominator is the alternative a pedigree actually weighs: two people related to the same
person by different routes, not two random people (families cluster geographically, so a
random-pair denominator would overstate the evidence).  Defaults (`PATTERN_LOG_LR`), measured
in UK Biobank (h2est `10_mate_patterns.py`, EUR): numerator the 995 listable pairs of genotyped
parents of a genotyped offspring; denominator the 10,082 listable unrelated opposite-sex pairs
both related (degree 1 to 3) to a common genotyped person and not co-parents; 0.5 added to every
count.  A listed pair keeps $\log \Lambda$ (its pattern ratio, 'listed', is in
`PATTERN_LOG_LR` for comparison and is used instead with `pattern_listed=True`).  A pair with
an unknown key (either person) gets no term, as an unlistable one.

Both terms depend on $H$ only through its co-parent pairs, which a merge never undoes
(`slots.Partition` only adds identifications), so the listed term is the only one a search
bound needs to credit.  They enter through `multiway.rescore_block` (`terms['mates']`) in
mode 'rescore' (the default) and as a re-scoring after the search in mode 'search'
(`multiway.layer3_block`); the dense driver's windows carry them when they hold both people.

**Co-parents in the outputs** (`coparent_posteriors`).  The posterior that two people of one
block are co-parents is the weight of the kept pedigrees that make them so (`pedigrees`,
`pedigree_weights`).  Where the dense driver windowed part of a block, those tables hold its
skeleton only, which has first-degree links, so co-parents through a latent offspring would read
0; for the pairs no exactly searched piece holds, the posterior is the larger of the tables'
value (1 for a skeleton link, which is certain) and the windows' marginal (`window_coparents`,
`dense` module notes).  Where a piece was searched exactly, its pedigrees are used as they are.

**Outputs** (`mate_tables`, called by `outputs.assemble(mates=...)`):

* `mate_pairs`: every listed pair (status 'ok', 'related' when layer 1 calls the two
  relatives through degree 3 with probability above one half, which v1 cannot model and
  leaves out of the term, or 'outside' when a mate is not in the cohort) and every *genetic*
  co-parent pair the kept pedigrees give probability of at least `min_p` that is not listed
  (source 'genetic', `p_edge` its posterior); `p_coparent` is the co-parent posterior
  (`coparent_posteriors`: the block's kept pedigrees, and the windows' marginals where the block
  was windowed), 0 for two people of one component in different blocks (no pedigree can make
  them co-parents), NaN otherwise (the data are silent);
* `mate_offspring`: per mate pair and sampled offspring of either, the posterior that it is the
  pair's own (`p_both`) or of one of them only (`p_one`), from the block's pedigrees when all
  three are in one block, else from the parent-offspring marginals;
* `inlaws`: every path between two sampled-or-mate people that uses mate edges and blood
  relationships (the reported pair marginals of `pairs`, degree 1 to 3), of three kinds, each
  labeled: one mate edge with a blood leg of degree 1 to 3 on one side (`n_mate_edges` 1),
  one mate edge with first-degree legs on both sides, and two mate edges joined by the same
  person or a blood leg of degree 1 to 3 (`n_mate_edges` 2).  The probability of a path is the
  product of its edges' `p_edge`, its legs' marginals and the probability that its two ends
  are not blood relatives through degree 3; within one block the product of marginals is an
  approximation.  A missing row means *unknown*, never "not in-laws": in-laws through a mate
  who is not listed (about 40% of real partnerships in UK Biobank) are absent;
* `networks`: family networks, the components of layer 2 joined by mate edges, for reporting.

Public names: MateParams, MateEvidence, mate_tables, coparent_pairs, coparent_posteriors,
pair_pattern, PATTERNS, PATTERN_LOG_LR, INLAW_CLASSES.
"""
import math
from dataclasses import dataclass, asdict, field

import numpy as np

from . import schema as S
from . import types as T

__all__ = ['MateParams', 'MateEvidence', 'mate_tables', 'coparent_pairs', 'coparent_posteriors',
           'pair_pattern', 'PATTERNS', 'PATTERN_LOG_LR', 'INLAW_CLASSES']

_PAR, _CHI, _FS = 'u1v0a1', 'u0v1a1', 'u1v1a2'
_KEYS = ('mate_home', 'mate_area', 'mate_center', 'mate_date')
_I64 = np.int64

#: Named in-law classes by path (steps from id1: 'mate' or the type of the next person from the
#: current one's point of view).  Other paths: 'deg{d}_in_law' (one mate edge, a blood leg of
#: degree d >= 2 on one side), 'affinal_1edge' (one edge, other two-sided legs) and
#: 'affinal_2edge' (two edges).
INLAW_CLASSES = {
    ('mate', _PAR): 'parent_in_law', (_CHI, 'mate'): 'child_in_law',
    ('mate', _FS): 'sibling_in_law', (_FS, 'mate'): 'sibling_in_law',
    ('mate', _CHI): 'step_child', (_PAR, 'mate'): 'step_parent',
    (_PAR, 'mate', _CHI): 'step_sibling', (_CHI, 'mate', _PAR): 'co_parent_in_law',
    (_FS, 'mate', _FS): 'sibling_of_sibling_in_law',
    ('mate', 'mate'): 'co_partner', ('mate', _FS, 'mate'): 'co_sibling_in_law',
}


#: The match patterns of a pair under the listing rule (module notes), in order.
PATTERNS = ('listed', 'same_day', 'same_home', 'same_cell', 'apart')

#: log LR(pattern), co-parents against non-co-parent pairs both related to a common person; UK
#: Biobank (EUR, h2est 10_mate_patterns.py, 2026-12-16; 0.5 added to every count; bootstrap
#: 95% intervals over families in the comments).  Counts per pattern, co-parents of 995 /
#: alternative of 10,082: listed 595 / under 20, same_day 290 / under 20, same_home 74 / under
#: 20, same_cell under 20 / 72, apart 33 / 9,984.
PATTERN_LOG_LR = {
    'listed': 6.10,      # (5.67, 6.81); reported, used only with pattern_listed=True
    'same_day': 6.48,    # (5.80, 7.67)
    'same_home': 4.37,   # (3.85, 5.21)
    'same_cell': -0.72,  # (-2.65, 0.06)
    'apart': -3.38,      # (-3.77, -3.10)
}


def pair_pattern(home, area, center, date, a, b):
    """The match pattern of two unlisted people `a`, `b` (indices into the four key arrays,
    '' meaning unknown): 'same_day', 'same_home', 'same_cell' or 'apart'; None when the home or
    the date of either is unknown."""
    if not home[a] or not home[b] or not date[a] or not date[b]:
        return None
    if home[a] != home[b]:
        return 'apart'
    if area[a] == area[b] and center[a] == center[b] and area[a] and center[a]:
        return 'same_day' if date[a] == date[b] else 'same_home'
    return 'same_cell'


@dataclass
class MateParams:
    """Parameters of the mate terms (module notes), with their provenance.

    q        P(a parent's mate is the other parent of a given offspring); UK Biobank 0.632
             (617 of 976)
    eps      P(a mate who is not the other parent is a close blood relative of the
             offspring); UK Biobank under 20 of 359, default 0.01
    recall   P(two co-parents who could have been listed are listed); UK Biobank 0.594
             against genotyped co-parent pairs (595 of 1,001), default 0.60
    absence  apply the absence term (default True)
    absence_model  'pattern' (default, D-0228: the match-pattern likelihood ratio) or
             'binary' (log(1 - recall) for every unlisted co-parent pair of listable people)
    pattern_log_lr  {pattern: log LR} for 'pattern' (default PATTERN_LOG_LR)
    pattern_listed  with 'pattern', give a listed pair its pattern ratio instead of
             log Lambda (default False)
    min_p    smallest probability kept in the output tables (genetic co-parent edges, legs,
             paths)
    """
    q: float = 0.63
    eps: float = 0.01
    recall: float = 0.60
    absence: bool = True
    absence_model: str = 'pattern'
    pattern_log_lr: dict = field(default_factory=lambda: dict(PATTERN_LOG_LR))
    pattern_listed: bool = False
    min_p: float = 0.01
    provenance: str = ('q, eps, recall measured in UK Biobank (mates table rule_gap13 against '
                       'genotyped parent-offspring pairs, 2026-12-16)')

    def log_lr(self, p):
        """$\\log \\Lambda$ of a listed link with mate probability `p` (array or scalar)."""
        r = self.q / ((1.0 - self.q) * self.eps)
        return np.log(1.0 - np.asarray(p, float) + np.asarray(p, float) * r)

    def log_absence(self):
        """$\\log(1 - r)$, or 0 with `absence` off."""
        return math.log(1.0 - self.recall) if self.absence else 0.0

    def __post_init__(self):
        if self.absence_model not in ('binary', 'pattern'):
            raise ValueError("absence_model must be 'binary' or 'pattern', not %r"
                             % (self.absence_model,))
        if self.absence_model == 'pattern':
            miss = [p for p in PATTERNS if p not in self.pattern_log_lr]
            if miss:
                raise ValueError('pattern_log_lr lacks %s' % ', '.join(miss))

    def to_dict(self):
        d = asdict(self)
        d['log_lr_at_0.95'] = float(self.log_lr(0.95))
        d['log_absence'] = self.log_absence()
        return d


def coparent_pairs(P):
    """The co-parent pairs of a partition: a set of (row a, row b), a < b, of the partition's
    people (indices 0..n-1) that are the mother and the father of one class."""
    q = P.quotient()
    m, f, row = q.mother, q.father, q.row
    sel = (m >= 0) & (f >= 0)
    a, b = row[m[sel]], row[f[sel]]
    ok = (a >= 0) & (b >= 0)
    return {(int(min(x, y)), int(max(x, y))) for x, y in zip(a[ok].tolist(), b[ok].tolist())}


class MateEvidence:
    """The listed mate pairs of a cohort, for the layer-3 terms.

    iids        (n,) ids of the cohort's rows (the `individuals` table)
    mates       table 'mates' (pairs outside the cohort are ignored here)
    listable    (n,) bool: `individuals.mate_listable` (None: nobody, no absence term)
    params      MateParams
    keys        {'mate_home', 'mate_area', 'mate_center', 'mate_date': (n,) str} for the
                match-pattern absence term (None: no key known, so no pattern term)

    `prepare(L2, res)` maps the pairs to representative rows (twins) and marks pairs that layer
    1 calls relatives ('related', left out of the term); `term(P, reps)` is the log likelihood
    ratio of a hypothesis's mate observations (module notes)."""

    def __init__(self, iids, mates, listable=None, params=None, keys=None):
        self.params = params or MateParams()
        iids = np.asarray(iids).astype(str)
        self.n = iids.size
        pos = {x: k for k, x in enumerate(iids.tolist())}
        t = S.validate_table('mates', mates)
        a = np.array([pos.get(x, -1) for x in t['id1'].tolist()], dtype=_I64)
        b = np.array([pos.get(x, -1) for x in t['id2'].tolist()], dtype=_I64)
        src = t['source'] if 'source' in t else np.full(a.size, 'listed')
        self.table = t
        self.row1, self.row2 = a, b
        self.inside = (a >= 0) & (b >= 0)
        self.listed = src == 'listed'
        self.status = np.where(self.inside, 'ok', 'outside').astype(object)
        self.listable = (np.zeros(self.n, dtype=bool) if listable is None
                         else np.asarray(listable, dtype=bool))
        if self.listable.size != self.n:
            raise ValueError('listable has %d entries, the cohort %d' % (self.listable.size,
                                                                         self.n))
        kk = {}
        for c in _KEYS:
            v = None if keys is None else keys.get(c)
            v = np.full(self.n, '', dtype=object) if v is None else np.asarray(v).astype(str)
            if v.size != self.n:
                raise ValueError('%s has %d entries, the cohort %d' % (c, v.size, self.n))
            kk[c] = v.tolist()
        self.keys = kk
        self._pat = {}
        self.lam = {}
        self._rep = None
        self._build(np.arange(self.n))

    @classmethod
    def from_input(cls, inp, params=None):
        """From a validated `schema.PedInput` with a `mates` table (None if it has none)."""
        if inp.mates is None:
            return None
        ind = inp.individuals
        keys = {c: ind[c] for c in _KEYS if c in ind}
        return cls(ind['iid'], inp.mates, ind.get('mate_listable'), params, keys or None)

    def _build(self, rep):
        self._rep = np.asarray(rep, dtype=_I64)
        prm = self.params
        if prm.absence_model == 'pattern' and prm.pattern_listed:
            lam = np.full(len(self.table['p_mate']), float(prm.pattern_log_lr['listed']))
        else:
            lam = prm.log_lr(self.table['p_mate'])
        self.lam = {}
        self._pat = {}
        for k in np.flatnonzero(self.inside & self.listed).tolist():
            if self.status[k] != 'ok':
                continue
            x, y = int(rep[self.row1[k]]), int(rep[self.row2[k]])
            if x == y:
                continue
            self.lam[(min(x, y), max(x, y))] = float(lam[k])
        # a twin listed as a mate makes the twin group listable when either member is
        self.listable_rep = np.zeros(self.n, dtype=bool)
        np.logical_or.at(self.listable_rep, self._rep, self.listable)

    def prepare(self, L2, res, *, related_p=0.5):
        """Map to the representative rows of `L2` and mark the pairs that layer 1 (`res`)
        calls relatives of degree 1 to 3 with probability above `related_p`; returns self."""
        ins = np.flatnonzero(self.inside)
        if ins.size and res.post.size:
            deg = T.degree_array(res.codes)
            close = (deg >= 1) & (deg <= 3)
            pr = res.post[:, close].sum(axis=1)
            hi = np.flatnonzero(pr > related_p)
            if hi.size:
                in_mate = np.zeros(self.n, dtype=bool)
                in_mate[self.row1[ins]] = True
                in_mate[self.row2[ins]] = True
                pd = res.data
                r1 = np.asarray(pd.row1)[hi]
                r2 = np.asarray(pd.row2)[hi]
                keep = in_mate[r1] & in_mate[r2]
                if keep.any():
                    r1k, r2k = r1[keep], r2[keep]
                    rel_set = {(min(i, j), max(i, j))
                               for i, j in zip(r1k.tolist(), r2k.tolist())}
                    for k in ins.tolist():
                        i, j = int(self.row1[k]), int(self.row2[k])
                        if (min(i, j), max(i, j)) in rel_set:
                            self.status[k] = 'related'
        self._build(np.asarray(L2.rep))
        return self

    def term(self, P, reps):
        """(log likelihood ratio, number of listed co-parent pairs, number of unlisted
        listable ones) of the hypothesis `P` (a partition of the people `reps`, rows)."""
        reps = np.asarray(reps)
        lam, lab = self.lam, self.listable_rep
        prm = self.params
        pattern = prm.absence and prm.absence_model == 'pattern'
        la = 0.0 if pattern else prm.log_absence()
        v, n_l, n_a = 0.0, 0, 0
        for a, b in coparent_pairs(P):
            x, y = int(reps[a]), int(reps[b])
            k = (min(x, y), max(x, y))
            if k in lam:
                v += lam[k]
                n_l += 1
            elif not (lab[x] and lab[y]):
                continue
            elif pattern:
                t = self.pattern_term(*k)
                if t is not None:
                    v += t
                    n_a += 1
            elif la != 0.0:
                v += la
                n_a += 1
        return v, n_l, n_a

    def pattern(self, x, y):
        """The match pattern of two unlisted representative rows (`pair_pattern`)."""
        kk = self.keys
        return pair_pattern(kk['mate_home'], kk['mate_area'], kk['mate_center'],
                            kk['mate_date'], x, y)

    def pattern_term(self, x, y):
        """log LR of the pattern of the unlisted pair of rows x < y (None: unknown)."""
        k = (x, y)
        if k not in self._pat:
            p = self.pattern(x, y)
            self._pat[k] = None if p is None else float(self.params.pattern_log_lr[p])
        return self._pat[k]


# ---- outputs --------------------------------------------------------------------------------

def _is_latent(x):
    return x == '' or x.startswith(S.LATENT_PREFIX)


def _pedigree_coparents(result):
    """({(block, a, b): p}, {(a, b, child): p}) over the kept pedigrees of every block (ids,
    a < b), the second for sampled children only."""
    ped, w = result.pedigrees, result.pedigree_weights
    cop, kid = {}, {}
    if ped is None or w is None:
        return cop, kid
    fa_arr, mo_arr = ped['father'], ped['mother']
    if not fa_arr.size:
        return cop, kid
    both_sampled_par = ((fa_arr != '') & (mo_arr != '')
                        & ~np.char.startswith(fa_arr, S.LATENT_PREFIX)
                        & ~np.char.startswith(mo_arr, S.LATENT_PREFIX))
    if not both_sampled_par.any():
        return cop, kid
    wt = {(int(b), int(k)): float(p) for b, k, p in zip(w['block'].tolist(),
                                                       w['pedigree'].tolist(), w['p'].tolist())}
    seen = set()
    for b, k, i, fa, mo in zip(ped['block'][both_sampled_par].tolist(),
                               ped['pedigree'][both_sampled_par].tolist(),
                               ped['iid'][both_sampled_par].tolist(),
                               fa_arr[both_sampled_par].tolist(),
                               mo_arr[both_sampled_par].tolist()):
        a, c = (fa, mo) if fa < mo else (mo, fa)
        p = wt.get((b, k), 0.0)
        if (b, k, a, c) not in seen:
            seen.add((b, k, a, c))
            cop[(b, a, c)] = cop.get((b, a, c), 0.0) + p
        if not _is_latent(i):
            kid[(a, c, i)] = kid.get((a, c, i), 0.0) + p
    return cop, kid


def _coparent_posteriors_and_kids(result):
    """(cop, cop_src, kid) in a single pass over `result.pedigrees`."""
    cop, kid = _pedigree_coparents(result)
    src = {k: 'pedigrees' for k in cop}
    w = getattr(result, 'window_coparents', None)
    if w is not None:
        for a, c, b, p in zip(w['id1'].tolist(), w['id2'].tolist(), w['block'].tolist(),
                              w['p'].tolist()):
            k = (int(b), a, c)
            if p > cop.get(k, 0.0) + 1e-9:            # rounding never relabels a source
                cop[k] = float(p)
                src[k] = 'windows'
    return cop, src, kid


def coparent_posteriors(result):
    """({(block, a, b): p}, {(block, a, b): source}) the posterior that two sampled people of one
    block are co-parents (ids, a < b; module notes, 'Co-parents in the outputs'): from the kept
    pedigrees (`pedigrees`, `pedigree_weights`), and for the pairs no exactly searched piece
    holds, the larger of that and the dense driver's window marginal (`window_coparents`).
    Sources: 'pedigrees' or 'windows'."""
    cop, src, _ = _coparent_posteriors_and_kids(result)
    return cop, src


def _legs(pairs, min_p):
    """({x: [(y, code from x, p)]}, {(x, y): P(blood relatives through degree 3)}) from the
    reported pair marginals (orientations summed)."""
    ty_arr = pairs['type']
    if not ty_arr.size:
        return {}, {}
    u_ty, inv = np.unique(ty_arr, return_inverse=True)
    valid_u = np.zeros(u_ty.size, dtype=bool)
    for idx, ty in enumerate(u_ty.tolist()):
        if ty != S.OTHER:
            d = T.degree(ty)
            if d is not None and 1 <= d <= 3:
                valid_u[idx] = True
    keep = valid_u[inv.ravel()]
    if not keep.any():
        return {}, {}
    acc = {}
    for i, j, ty, p in zip(pairs['id1'][keep].tolist(), pairs['id2'][keep].tolist(),
                           ty_arr[keep].tolist(), pairs['p'][keep].tolist()):
        k = (i, j, ty)
        acc[k] = acc.get(k, 0.0) + p
    rel, blood = {}, {}
    rev_cache = {}
    for (i, j, ty), p in acc.items():
        ij = (i, j)
        blood[ij] = blood.get(ij, 0.0) + p
        if p < min_p:
            continue
        rty = rev_cache.get(ty)
        if rty is None:
            rty = T.reverse(ty)
            rev_cache[ty] = rty
        rel.setdefault(i, []).append((j, ty, p))
        rel.setdefault(j, []).append((i, rty, p))
    return rel, blood


def _deg(code):
    return 0 if code == 'mate' else int(T.degree(code))


def _class_of(path):
    name = INLAW_CLASSES.get(tuple(path))
    if name is not None:
        return name
    n_edges = sum(1 for s in path if s == 'mate')
    if n_edges == 2:
        return 'affinal_2edge'
    legs = [s for s in path if s != 'mate']
    if len(legs) == 1:
        return 'deg%d_in_law' % _deg(legs[0])
    return 'affinal_1edge'


def _inlaws(edges, rel, blood, direct, min_p):
    """In-law rows (module notes) from `edges` [(a, b, p_edge, source)]."""
    part = {}
    for a, b, p, src in edges:
        part.setdefault(a, []).append((b, p, src))
        part.setdefault(b, []).append((a, p, src))
    rows = {}

    path_meta_cache = {}

    def emit(i, j, path, via, pe, pl, src):
        if i == j or i > j or (i, j) in direct:
            return
        if len(set(via)) != len(via):
            return
        pu = 1.0 - blood.get((i, j), 0.0)
        if pu < 0.0:
            pu = 0.0
        p = pe * pl * pu
        if p < min_p:
            return
        meta = path_meta_cache.get(path)
        if meta is None:
            meta = (_class_of(path), sum(1 for s in path if s == 'mate'),
                    max(_deg(s) for s in path), '|'.join(path))
            path_meta_cache[path] = meta
        key = (i, j, meta[3], ','.join(via))
        rows[key] = (meta[0], meta[1], meta[2], src, pe, pl, pu, p)

    rev_cache = {}
    deg_cache = {}

    def _get_deg(c):
        d = deg_cache.get(c)
        if d is None:
            d = _deg(c)
            deg_cache[c] = d
        return d

    def _get_rev(c):
        r = rev_cache.get(c)
        if r is None:
            r = T.reverse(c)
            rev_cache[c] = r
        return r

    for a, b, pe, src in edges:
        for A, B in ((a, b), (b, a)):
            relA = rel.get(A, ())
            relB = rel.get(B, ())
            left = [(A, None, 1.0)] + [(i, _get_rev(c), p) for i, c, p in relA]
            right = [(B, None, 1.0)] + list(relB)
            for i, c1, p1 in left:
                d1 = 0 if c1 is None else _get_deg(c1)
                for j, c2, p2 in right:
                    if c1 is None and c2 is None:
                        continue
                    if c1 is not None and c2 is not None and (d1 > 1 or _get_deg(c2) > 1):
                        continue
                    if c1 is None:
                        path = ('mate', c2)
                        via = (A, B, j)
                    elif c2 is None:
                        path = (c1, 'mate')
                        via = (i, A, B)
                    else:
                        path = (c1, 'mate', c2)
                        via = (i, A, B, j)
                    emit(i, j, path, via, pe, p1 * p2, src)
            # two mate edges: A = B, then B's own other partner or a blood relative's partner
            for d, pe2, src2 in part.get(B, ()):
                if d == A:
                    continue
                emit(A, d, ('mate', 'mate'), (A, B, d), pe * pe2, 1.0,
                     src if src == src2 else 'mixed')
            for c, cm, pm in relB:
                for d, pe2, src2 in part.get(c, ()):
                    emit(A, d, ('mate', cm, 'mate'), (A, B, c, d), pe * pe2, pm,
                         src if src == src2 else 'mixed')
    keys = sorted(rows)
    cols = list(zip(*[rows[k] for k in keys])) if keys else [[]] * 8
    return {'id1': np.array([k[0] for k in keys], dtype=str),
            'id2': np.array([k[1] for k in keys], dtype=str),
            'class': np.array(cols[0], dtype=str), 'path': np.array([k[2] for k in keys], dtype=str),
            'via': np.array([k[3] for k in keys], dtype=str),
            'n_mate_edges': np.array(cols[1], dtype=_I64),
            'max_leg_degree': np.array(cols[2], dtype=_I64),
            'source': np.array(cols[3], dtype=str), 'p_edges': np.array(cols[4], dtype=float),
            'p_legs': np.array(cols[5], dtype=float),
            'p_unrelated': np.array(cols[6], dtype=float), 'p': np.array(cols[7], dtype=float)}


def _edges_by_pattern(me, mp, pos):
    """{pattern: [n genetic co-parent edges, sum of p_coparent]} by match pattern ('unknown':
    a key or `mate_listable` missing); aggregates only."""
    out = {}
    for a, c, src, p in zip(mp['id1'].tolist(), mp['id2'].tolist(), mp['source'].tolist(),
                            mp['p_coparent'].tolist()):
        if src != 'genetic':
            continue
        x, y = pos[a], pos[c]
        pat = me.pattern(x, y) if me.listable[x] and me.listable[y] else None
        s = out.setdefault(pat or 'unknown', [0, 0.0])
        s[0] += 1
        s[1] += float(p)
    return out


def mate_tables(result, L2, me, *, params=None):
    """The tables of the mates layer (module notes) for a `PedImputeResult` and the
    `skeleton.Layer2` it was built from, with `me` a `MateEvidence` (its `prepare` done).
    Returns ({name: table}, diagnostics dict)."""
    prm = params or me.params
    min_p = prm.min_p
    iids = np.asarray(result.iids).astype(str)
    pos = {x: k for k, x in enumerate(iids.tolist())}
    comp, blk = np.asarray(L2.component), np.asarray(L2.block_of)
    cop, cop_src, kid = _coparent_posteriors_and_kids(result)
    cop_any = {}
    for (b, a, c), p in cop.items():
        cop_any[(a, c)] = cop_any.get((a, c), 0.0) + p
    t = me.table
    rows = []                     # (id1, id2, source, p_edge, comp1, comp2, block, p_cop, status)
    listed_keys = set()
    for k in range(len(t['id1'])):
        a, c = str(t['id1'][k]), str(t['id2'][k])
        src = str(t['source'][k]) if 'source' in t else 'listed'
        listed_keys.add((a, c))
        ra, rc = pos.get(a, -1), pos.get(c, -1)
        c1 = int(comp[ra]) if ra >= 0 else -1
        c2 = int(comp[rc]) if rc >= 0 else -1
        b = int(blk[ra]) if ra >= 0 and rc >= 0 and blk[ra] == blk[rc] else -1
        if b >= 0:
            pc = min(1.0, cop.get((b, a, c), 0.0))
        elif c1 >= 0 and c1 == c2:
            pc = 0.0
        else:
            pc = math.nan
        rows.append((a, c, src, float(t['p_mate'][k]), c1, c2, b, pc, str(me.status[k])))
    for (a, c), p in sorted(cop_any.items()):
        if (a, c) in listed_keys or p < min_p:
            continue
        ra = pos[a]
        rows.append((a, c, 'genetic', min(1.0, p), int(comp[ra]), int(comp[pos[c]]),
                     int(blk[ra]), min(1.0, p), 'ok'))
    cols = list(zip(*rows)) if rows else [[]] * 9
    mp = {'id1': np.array(cols[0], dtype=str), 'id2': np.array(cols[1], dtype=str),
          'source': np.array(cols[2], dtype=str), 'p_edge': np.array(cols[3], dtype=float),
          'component1': np.array(cols[4], dtype=_I64),
          'component2': np.array(cols[5], dtype=_I64), 'block': np.array(cols[6], dtype=_I64),
          'p_coparent': np.array(cols[7], dtype=float), 'status': np.array(cols[8], dtype=str)}
    edges = [(r[0], r[1], r[3], r[2]) for r in rows if r[8] != 'related']
    direct = {(min(e[0], e[1]), max(e[0], e[1])) for e in edges}
    # offspring of each pair
    rel, blood = _legs(result.pairs, min_p)
    par = {}                                          # child -> {parent: p}
    children_of = {}                                  # parent -> [child, ...]
    for x, lst in rel.items():
        for y, code, p in lst:
            if code == _PAR:                         # y is x's parent
                par.setdefault(x, {})[y] = p
                children_of.setdefault(y, []).append(x)
    mo = []
    for a, c, pe, src in edges:
        ka = children_of.get(a)
        kc = children_of.get(c)
        if not ka and not kc:
            continue
        if ka and kc:
            kids = sorted(set(ka) | set(kc))
        else:
            kids = sorted(set(ka if ka else kc))
        for k in kids:
            pa, pc = par[k].get(a, 0.0), par[k].get(c, 0.0)
            ra, rc, rk = pos.get(a, -1), pos.get(c, -1), pos.get(k, -1)
            same = min(ra, rc, rk) >= 0 and blk[ra] == blk[rc] == blk[rk] and blk[ra] >= 0
            if same:
                pb = min(1.0, kid.get((a, c, k), 0.0))
                method = 'pedigrees'
            else:
                pb = pa * pc
                method = 'marginals'
            p1 = max(0.0, min(1.0, pa + pc - 2.0 * pb))
            if pb + p1 < min_p:
                continue
            mo.append((a, c, src, k, pb, p1, method))
    cols = list(zip(*mo)) if mo else [[]] * 7
    mof = {'id1': np.array(cols[0], dtype=str), 'id2': np.array(cols[1], dtype=str),
           'source': np.array(cols[2], dtype=str), 'offspring': np.array(cols[3], dtype=str),
           'p_both': np.array(cols[4], dtype=float), 'p_one': np.array(cols[5], dtype=float),
           'method': np.array(cols[6], dtype=str)}
    inl = _inlaws(edges, rel, blood, direct, min_p)
    # networks: layer-2 components joined by mate edges, outside mates included
    people = list(iids.tolist())
    extra = sorted({x for e in edges for x in e[:2]} - set(pos))
    allp = people + extra
    idx = {x: k for k, x in enumerate(allp)}
    parent = list(range(len(allp)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    first = {}
    for r, cl in enumerate(np.asarray(comp).tolist()):
        if cl in first:
            parent[find(r)] = find(first[cl])
        else:
            first[cl] = r
    for a, c, _, _ in edges:
        ra, rc = find(idx[a]), find(idx[c])
        if ra != rc:
            parent[ra] = rc
    root = np.array([find(k) for k in range(len(allp))], dtype=_I64)
    _, lab = np.unique(root, return_inverse=True)
    size = np.bincount(lab)
    ne = np.zeros(size.size, dtype=_I64)
    for a, c, _, _ in edges:
        ne[lab[idx[a]]] += 1
    in_net = (size[lab] > 1)
    net = {'iid': np.array(allp, dtype=str)[in_net], 'network': lab[in_net].astype(_I64),
           'n_people': size[lab][in_net].astype(_I64), 'n_mate_edges': ne[lab][in_net]}
    tabs = {'mate_pairs': S.validate_table('mate_pairs', mp),
            'mate_offspring': S.validate_table('mate_offspring', mof),
            'inlaws': S.validate_table('inlaws', inl),
            'networks': S.validate_table('networks', net)}
    st = mp['status']
    diag = {'n_listed': int((mp['source'] == 'listed').sum()),
            'n_listed_inside': int(((mp['source'] == 'listed') & (st != 'outside')).sum()),
            'n_related': int((st == 'related').sum()),
            'n_genetic_edges': int((mp['source'] == 'genetic').sum()),
            'n_listed_in_one_block': int(((mp['source'] == 'listed') & (mp['block'] >= 0)).sum()),
            'n_inlaw_rows': int(inl['p'].size),
            'inlaw_rows_by_class': {c: int(n) for c, n in zip(*np.unique(inl['class'],
                                                                     return_counts=True))},
            'mean_p_both_listed': (float(np.mean(mof['p_both'][mof['source'] == 'listed']))
                                   if (mof['source'] == 'listed').any() else math.nan),
            'largest_network': int(size.max()) if size.size else 0,
            'genetic_edges_by_pattern': _edges_by_pattern(me, mp, pos),
            'n_coparent_from_windows': int(sum(v == 'windows' for v in cop_src.values())),
            'n_listed_coparent_from_windows': int(sum(
                cop_src.get((int(b), a, c)) == 'windows' for a, c, s_, b in
                zip(mp['id1'].tolist(), mp['id2'].tolist(), mp['source'].tolist(),
                    mp['block'].tolist()) if s_ == 'listed' and b >= 0)),
            'params': prm.to_dict()}
    return tabs, diag
