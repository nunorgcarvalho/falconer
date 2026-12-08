r"""Links: the outside relationship of two window founders as one small hidden variable (TM-2c;
design `notes/fam_impute/descent_design.md` 3.4.2).

**The object.**  For two founder units of a window (a founder: both of her alleles; a
non-founder with a missing parent: the allele of that side) whose relationship outside the
window is known, a link group is one hidden variable with the values *off* and *on*$(i, j)$:
allele $i$ of one end and allele $j$ of the other are copies of one allele outside (plus the
double values, both allele pairs at once, for relationships that can share both alleles).  The
compiler (`LinkInput`, `CompiledPedigree.links`) codes the values one-hot in bits and makes the
two founder alleles one class while a value is on; this module holds the law.

**The law** (`LinkLaw`, `PairLaw`).  Per allele pair $k$: $p_k$, the stationary probability that
the two alleles are one copy, and the meioses of the outside path(s) by the sex of the
transmitting parent.  The design writes $p_k=\sum_p 2^{-m_p}$ over the outside paths; counted
from the kinship of the two ends' outside parents it is $\sum_p 2^{1-m_p}(1+F_{A_p})$ with
$m_p$ the meioses of path $p$ including the two into the ends (two half-sibs: $m=2$,
$p=\tfrac12$), which is what keeps the window's kinship equal to the full pedigree's:
`outside_links` takes $p_k$ as the kinship of the two outside parents, exactly.
Group values: a double $(k_1,k_2)$ has stationary weight $p_{k_1}p_{k_2}$ (the two paths are
taken as independent), a single $k$ the rest of $p_k$, and *off* the remainder.  Rates: a value
is left at the summed crossover rate of its path's meioses (each on its transmitting parent's
map: `leave_map`), and entered at the rate detailed balance gives; from a double, losing path
$k_2$ leads to the single $k_1$.  This is the Markov approximation of 4.5.3 (the prototype's
lumped chain on "two children and a cousin through a latent aunt" is exactly a window with one
link).
"""
from dataclasses import dataclass, field

import numpy as np

from ._maps import PiecewiseMap

__all__ = ['PairLaw', 'LinkLaw', 'group_law', 'leave_map']


@dataclass(frozen=True)
class PairLaw:
    """The law of one allele pair of a link.

    p          stationary probability that the two alleles are one copy
    n_female   the rate at which the pair stops being one copy (*off*), in crossovers per
               Morgan of the female map: the female-transmitted meioses on the outside path
               (a weighted mean over the paths; unknown sex counts half to each), less the
               share of crossovers that switch to another pair (`LinkLaw.switch`)
    n_male     the same on the male map"""
    p: float
    n_female: float
    n_male: float

    @property
    def meioses(self):
        return self.n_female + self.n_male


@dataclass(frozen=True)
class LinkLaw:
    """The law of a link group: one `PairLaw` per pair of its `LinkInput` (same order);
    `switch` {(k1, k2): (female, male)}: the rate from pair k1 straight to pair k2 (a crossover
    at the meiosis where their paths fork, times the chance that the rest of k2's path is
    one copy; detailed balance holds pair by pair); `weight` ranks links (the builder's),
    `info` anything descriptive."""
    pairs: tuple
    weight: float = 0.0
    info: dict = field(default_factory=dict, compare=False, hash=False)
    switch: dict = field(default_factory=dict, compare=False, hash=False)

    def total(self, k):
        """(female, male): pair k's whole leaving rate (to off and to other pairs)."""
        f, m = self.pairs[k].n_female, self.pairs[k].n_male
        for (a, b), (x, y) in self.switch.items():
            if a == k:
                f, m = f + x, m + y
        return f, m


def group_law(law, doubles):
    """Stationary weights of a group's values: (pi_off, pi (values: singles then doubles))."""
    p = np.array([q.p for q in law.pairs], float)
    pd = np.array([p[a] * p[b] for a, b in doubles], float)
    ps = p.copy()
    for (a, b), x in zip(doubles, pd):
        ps[a] -= x
        ps[b] -= x
    pi = np.concatenate([ps, pd])
    if (pi < 0).any():
        raise ValueError('a double value outweighs its single values')
    tot = pi.sum()
    if tot >= 1.0:                              # a degenerate law: keep off possible
        pi = pi * (1.0 - 1e-9) / tot
    return 1.0 - pi.sum(), pi


def leave_map(sexmaps, chrom, pl):
    """The cumulative map (cM, against sex-averaged cM) at rate coefficients `pl` (a
    `PairLaw`, or a (female, male) tuple): female coefficient times the female map plus male
    coefficient times the male map."""
    f, m = (pl.n_female, pl.n_male) if isinstance(pl, PairLaw) else pl
    F, M = sexmaps.sex_map(chrom, 0), sexmaps.sex_map(chrom, 1)
    x = np.union1d(F.x, M.x)
    return PiecewiseMap(x, f * F.at(x) + m * M.at(x))


def scaled(pm, c):
    """A PiecewiseMap times a constant."""
    return PiecewiseMap(pm.x, pm.y * float(c))


# ---- the builder (design 3.4.2, rules for the builder) ------------------------------------------

def _lines(fam, x, depth):
    """Ancestor lines of graph node x: tuples (x, parent, grandparent, ...) up to `depth`
    generations (every prefix is a line)."""
    out = []
    stack = [(int(x),)]
    while stack:
        ln = stack.pop()
        out.append(ln)
        if len(ln) > depth:
            continue
        top = ln[-1]
        for p in (int(fam.mother[top]), int(fam.father[top])):
            if p >= 0 and p not in ln:
                stack.append(ln + (p,))
    return out


def _paths(fam, Pa, Pb, depth, F):
    """Wright paths between graph nodes Pa and Pb: list of (line_a, line_b, weight) with
    line_a from Pa up to the common ancestor A (and line_b from Pb), disjoint but for A;
    weight 2^-(generations + 1) (1 + F_A), so the weights sum to the kinship of Pa and Pb
    (paths deeper than `depth` generations per line are left out)."""
    La, Lb = {}, {}
    for ln in _lines(fam, Pa, depth):
        La.setdefault(ln[-1], []).append(ln)
    for ln in _lines(fam, Pb, depth):
        Lb.setdefault(ln[-1], []).append(ln)
    out = []
    for A in set(La) & set(Lb):
        for a in La[A]:
            sa = set(a[:-1])
            for b in Lb[A]:
                if sa & set(b[:-1]):
                    continue
                if Pa == Pb and (len(a) > 1 or len(b) > 1):
                    continue                      # the same parent: the self path only
                g = len(a) - 1 + len(b) - 1
                out.append((a, b, 2.0 ** -(g + 1) * (1.0 + F[A])))
    return out


def _sexw(fam, x):
    s = int(fam.sex[x]) if fam.sex is not None else -1
    return (1.0, 0.0) if s == 0 else ((0.0, 1.0) if s == 1 else (0.5, 0.5))


def window_founder_alleles(fam, win):
    """Founder alleles of a window: list of (local node, side, outside parent graph node or -1),
    for every founder's two sides and every non-founder's missing side."""
    nodes = np.asarray(win['nodes'])
    out = []
    for v in range(nodes.size):
        for u, par in ((0, win['mother']), (1, win['father'])):
            if par[v] < 0:
                g = int(nodes[v])
                P = int(fam.mother[g] if u == 0 else fam.father[g])
                out.append((v, u, P))
    return out


def outside_links(fam, win, ids, threshold=2.0 ** -9, max_links=None, depth=8, tol=1e-9,
                  double_min=0.125):
    r"""Links for a window (design 3.4.2, rules for the builder): (links, unconstrained, info).

    The founder alleles of the window (`window_founder_alleles`) whose outside parents are
    related in the full pedigree `fam` are one copy with probability $p$ = the kinship of the
    two outside parents (exact; `PairLaw.p`).  With $c_x(\alpha)$ the chance that a random
    allele of window member $x$ is a copy of founder allele $\alpha$ inside the window, a
    genotyped pair's excess kinship (full minus window) is $\sum_{\alpha\ne\beta}
    c_x(\alpha)c_y(\beta)p_{\alpha\beta}$; `info['excess_err']` is the largest difference from
    the kinships, a check.  Rules:
      1. a masked pair (excess above `tol`) with excess below `threshold` stays masked;
      2. the founder units (a founder, or a missing-parent allele) contributing to the excess
         of the pairs above it get one link per pair of units, valued on each allele pair
         with p > 0 (doubles where both allele pairs of two founders have p >= `double_min`);
      3. the links are ranked by the excess they explain over those pairs, and at most
         `max_links` are kept (None: all); a pair above the threshold is left constrained only
         when every unit pair contributing to its excess has a kept link (and no founder of
         its ancestry is inbred, which a link cannot represent); the rest stay masked.
    Rates (`PairLaw`, `LinkLaw.switch`) come from the Wright paths between the outside parents
    (each line at most `depth` generations), each weighted by its share of the kinship: a
    path's value is left at the summed crossover rate of its meioses (the two into the window
    founders included), and a crossover at the meiosis below a fork moves it to the other
    path at rate $r_e\,w_{p''}\,2^{m_{shared}}$.

    links          list of `LinkInput` in the window's local node indices (meta: `LinkLaw`)
    unconstrained  pairs of person ids left unconstrained (masked)
    info           dict of counts (masked, above, candidates, kept, unmasked, excess_err, ...)"""
    from .._kinship import kinship_matrix
    from ._compile import LinkInput
    nodes = np.asarray(win['nodes'])
    mo, fa = np.asarray(win['mother']), np.asarray(win['father'])
    n = nodes.size
    gen = np.flatnonzero(np.asarray(win['genotyped'], bool))
    fal = window_founder_alleles(fam, win)
    A = len(fal)
    # c: window contributions (n, A), in topological order
    idx = {(v, u): k for k, (v, u, _) in enumerate(fal)}
    c = np.zeros((n, A))
    done = np.zeros(n, bool)

    def fill(v):
        if done[v]:
            return
        for u, par in ((0, mo), (1, fa)):
            if par[v] < 0:
                c[v, idx[(v, u)]] += 0.5
            else:
                fill(int(par[v]))
                c[v] += 0.5 * c[int(par[v])]
        done[v] = True
    for v in range(n):
        fill(v)
    # p between founder alleles
    par = np.array([P for _, _, P in fal], np.int64)
    known = np.flatnonzero(par >= 0)
    p = np.zeros((A, A))
    if known.size:
        up = np.unique(par[known])
        K = fam.kinship_matrix(up)
        pos = {int(x): i for i, x in enumerate(up)}
        for a in known.tolist():
            for b in known.tolist():
                if a != b:
                    p[a, b] = K[pos[int(par[a])], pos[int(par[b])]]
    owner = np.array([v for v, _, _ in fal], np.int64)
    unit = np.array([(v if (mo[v] < 0 and fa[v] < 0) else n + k) for k, (v, _, _) in
                     enumerate(fal)], np.int64)
    same = unit[:, None] == unit[None, :]
    info = dict(masked=0, above=0, candidates=0, kept=0, unmasked=0, excess_err=0.0,
                inbred_units=int(((p > tol) & same).any(axis=1).sum() // 2))
    if gen.size < 2:
        return [], [], info
    full = fam.kinship_matrix(nodes[gen])
    loc = kinship_matrix(mo, fa, gen)
    exc = full - loc
    pred = c[gen] @ p @ c[gen].T
    iu = np.triu_indices(gen.size, 1)
    info['excess_err'] = float(np.abs((exc - pred)[iu]).max()) if iu[0].size else 0.0
    masked = [(i, j) for i, j in zip(*iu) if abs(exc[i, j]) > tol]
    above = [(i, j) for i, j in masked if exc[i, j] >= threshold]
    info['masked'], info['above'] = len(masked), len(above)
    # contributions of unit pairs to each pair above the threshold
    units = sorted(set(unit.tolist()))
    upos = {u: q for q, u in enumerate(units)}
    contrib = {}
    weight = {}
    bad = set()
    for i, j in above:
        ci, cj = c[gen[i]], c[gen[j]]
        M = (np.outer(ci, cj) + np.outer(cj, ci)) * p   # both orders of the pair's alleles
        a_, b_ = np.nonzero(np.triu(M, 0) > tol * 1e-3)
        cs = {}
        for a, b in zip(a_.tolist(), b_.tolist()):
            if unit[a] == unit[b]:
                bad.add((i, j))                       # an inbred founder unit
                continue
            key = tuple(sorted((int(unit[a]), int(unit[b]))))
            cs[key] = cs.get(key, 0.0) + M[a, b]
        contrib[(i, j)] = cs
        for key, x in cs.items():
            weight[key] = weight.get(key, 0.0) + x
    ranked = sorted(weight, key=lambda k: (-weight[k], k))
    info['candidates'] = len(ranked)
    kept = ranked if max_links is None else ranked[:int(max_links)]
    info['kept'] = len(kept)
    keep = set(kept)
    unmask = {(i, j) for (i, j) in above if (i, j) not in bad and set(contrib[(i, j)]) <= keep}
    info['unmasked'] = len(unmask)
    # laws
    F = None
    if kept:
        F = np.asarray(fam.henderson.F)
    links = []
    for key in kept:
        ua, ub = key
        al_a = [k for k in range(A) if unit[k] == ua and par[k] >= 0]
        al_b = [k for k in range(A) if unit[k] == ub and par[k] >= 0]
        pairs, laws, pathsets = [], [], []
        for a in al_a:
            for b in al_b:
                if p[a, b] <= tol * 1e-3:
                    continue
                pairs.append((a, b))
                pathsets.append(_paths(fam, int(par[a]), int(par[b]), depth, F))
        if not pairs:
            continue
        va, vb = int(owner[pairs[0][0]]), int(owner[pairs[0][1]])
        # per path: weight (rescaled so a pair's weights sum to its p), total rate, the
        # node sequences from each end upward (for forks)
        P = []
        for k, ((a, b), ps) in enumerate(zip(pairs, pathsets)):
            tot = sum(w for _, _, w in ps)
            for la, lb, w in ps:
                rf, rm = 0.0, 0.0
                for ln in (la, lb):
                    for x in ln:                 # each node of a line transmits once down it
                        f_, m_ = _sexw(fam, x)
                        rf, rm = rf + f_, rm + m_
                P.append(dict(k=k, w=w * p[a, b] / tot, rate=(rf, rm), la=la, lb=lb))
            if not ps:                           # beyond the depth: a path of the right length
                m = max(2.0, 1.0 - np.log2(p[a, b]))
                P.append(dict(k=k, w=p[a, b], rate=(m / 2, m / 2), la=(), lb=()))
        npair = len(pairs)
        leave = np.zeros((npair, 2))
        sw = {}
        pk = np.array([p[a, b] for a, b in pairs])
        for q, x in enumerate(P):
            out = np.array(x['rate'], float)
            for r, y in enumerate(P):
                if r == q or not x['la'] or not y['la']:
                    continue
                for side in ('la', 'lb'):
                    A1, A2 = x[side], y[side]
                    # shared from the bottom (the outside parent) up to a fork node Y below
                    # both apexes, where the lines go to Y's two different parents
                    s = 0
                    while s < min(len(A1), len(A2)) and A1[s] == A2[s]:
                        s += 1
                    if s == 0 or s >= len(A1) or s >= len(A2):
                        continue
                    Y = A1[s - 1]
                    m_shared = s                     # meioses: end <- A1[0] <- ... <- Y
                    rate = np.array(_sexw(fam, Y)) * y['w'] * 2.0 ** m_shared
                    out = out - rate
                    if y['k'] != x['k']:
                        key2 = (x['k'], y['k'])
                        sw[key2] = sw.get(key2, np.zeros(2)) + x['w'] * rate / pk[x['k']]
            leave[x['k']] += x['w'] * np.maximum(out, 0.0) / pk[x['k']]
        swd = {k: (float(v[0]), float(v[1])) for k, v in sw.items()}
        # sides of each end
        sides = [(int(fal[a][1]), int(fal[b][1])) for a, b in pairs]
        dbl = []
        if mo[va] < 0 and fa[va] < 0 and mo[vb] < 0 and fa[vb] < 0:
            for q1 in range(npair):
                for q2 in range(q1 + 1, npair):
                    (i1, j1), (i2, j2) = sides[q1], sides[q2]
                    if i1 != i2 and j1 != j2 and pk[q1] >= double_min and pk[q2] >= double_min:
                        dbl.append((q1, q2))
        law = LinkLaw(tuple(PairLaw(float(pk[q]), float(leave[q, 0]), float(leave[q, 1]))
                            for q in range(npair)), weight=float(weight[key]),
                      info=dict(paths=len(P)), switch=swd)
        links.append(LinkInput(va, vb, tuple(sides), tuple(dbl), law, tuple(swd)))
    unc = [(str(ids[int(nodes[gen[i]])]), str(ids[int(nodes[gen[j]])]))
           for i, j in masked if (i, j) not in unmask]
    return links, unc, info
