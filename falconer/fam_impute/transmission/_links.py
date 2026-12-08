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
