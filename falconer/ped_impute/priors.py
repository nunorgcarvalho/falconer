"""Priors of pedImpute: universal defaults, the expected numbers of relatives $N_R$, and the
pair prior (design section 2.4; decisions D-0045 (b) and D-0047 Q2).

Two levels.  **Universal** values are fixed forms (the counts $N_R$ of the simple family model,
the Gaussian birth-year model of `ages`) and a table of **default values** for their
parameters, each with a literature source (`DEFAULTS`).  **Sample-level** values (how common
each degree is, an enrichment per type, the age parameters, the nuisance parameters of the
likelihood library) are learned by `learn.fit` where the data allow, shrinking toward the
defaults with a stated pseudo-count, or set by the user.

The pair prior.  For a pair with known birth years $b_i, b_j$ and $\\Delta = b_j - b_i$, the
prior odds of type $R$ against "unrelated" are

$$\\frac{P(R \\mid b_i, b_j)}{P(U \\mid b_i, b_j)} = \\frac{N_R\\, e_R\\, g_R(\\Delta)}{\\nu},$$

with $g_R$ the density of $\\Delta$ under $R$ (`ages`), $e_R$ an enrichment (1 by default) and
$\\nu$ the births per year.  A recruitment that depends only on birth year cancels.  The constant
$\\nu$ and the sampling fraction are absorbed into a learned rate per degree $r_d$, so the log
prior weight of type $R$ for a pair is

$$\\log r_{d(R)} + \\log e_R + \\log N_R + \\log g_R(\\Delta),$$

normalized over the type space, with 'UN' at $\\log r_{UN}$ (no age term).  When an age is
missing, $g_R(\\Delta)$ is replaced by its average over the cohort's own birth-year distribution
$h$ (`ages.Ages.log_density`).

$N_R$ (S3 section 4.2), with $k$ the mean number of children of a person, $\\kappa =
\\mathrm{E}[K(K-1)]/\\mathrm{E}[K]$ the expected number of full siblings of a person ($K$ the
children of a couple) and $\\eta$ the expected number of children a parent has with other
partners:

    ancestors (u, 0, 1)          2^u
    descendants (0, v, 1)        k^v
    full collateral (u, v, 2)    2^(u-1) kappa k^(v-1)
    half collateral (u, v, 1)    2^u eta k^(v-1)
    twins (0, 0, 1)              twin_rate
    double first cousins         dfc_rate
    degree class 'deg{d}'        the sum over every (u, v, a) of degree d

Public names: Default, DEFAULTS, default_values, defaults_table, FamilyModel, n_relatives,
degree_members, explicit_space.
"""
from dataclasses import dataclass

import numpy as np

from . import types as T

__all__ = ['Default', 'DEFAULTS', 'default_values', 'defaults_table', 'FamilyModel',
           'n_relatives', 'degree_members', 'explicit_space']


@dataclass(frozen=True)
class Default:
    """One universal default value.

    value       the number
    unit        its unit
    meaning     what it is
    source      where the value comes from
    verified    True when the figure was read in the source for this table (2026-12-01);
                False when it is derived, or quoted from a secondary source
    """
    value: float
    unit: str
    meaning: str
    source: str
    verified: bool


# Default values for a European cohort born in the 20th century (UK Biobank-like).  Each is a
# fallback: the sample's own data override the age values, and the counts only set the split
# within a degree (the rates of the degrees are learned).
DEFAULTS = {
    'mean_mother': Default(
        27.3, 'years', 'mean age of the mother at a birth (maternal generation interval)',
        'Fenner (2005) Am J Phys Anthropol 128:415, mean female generation interval over '
        'nation states (27.3), as tabulated in Langergraber et al. (2012) PNAS 109:15716, '
        'Table 1', False),
    'mean_father': Default(
        30.8, 'years', 'mean age of the father at a birth (paternal generation interval)',
        'Fenner (2005), mean male generation interval over nation states (30.8), as '
        'tabulated in Langergraber et al. (2012), Table 1', False),
    'sd_spacing': Default(
        3.0, 'years', 'SD of a child\'s birth year around its parents\' mean (full siblings '
        'differ with SD sqrt(2) * 3.0 = 4.2)',
        'derived: a median interval of about 3 years between successive births (ONS, Births '
        'by parents\' characteristics, England and Wales) in sibships of 2 to 3 children',
        False),
    'sd_interval': Default(
        4.5, 'years', 'SD of a parent\'s age at the mean birth year of their children (a '
        'child is then a parent\'s age at birth plus N(0, 4.5^2 + 3.0^2), SD 5.4)',
        'derived: the SD of maternal age at birth in England and Wales of about 5.5 years '
        '(ONS birth statistics), less the spacing variance', False),
    'min_parent_age': Default(
        13.0, 'years', 'smallest parental age at a birth (a hard constraint)',
        'h2est pipeline convention (design section 2.1)', True),
    'k': Default(
        2.0, 'children', 'mean number of children of a person',
        'ONS cohort fertility, England and Wales: completed family size 1.91 for women born '
        'in 1969 (higher for earlier cohorts); 2 keeps the population constant', False),
    'kappa': Default(
        1.8, 'full siblings', 'expected number of full siblings of a person, '
        'E[K(K-1)]/E[K] over the children K of a couple',
        'derived from the ONS parity distribution of women born in 1969 (0/1/2/3/4+: '
        '18/17/37/18/10 percent; E[K(K-1)]/E[K] = 1.87) reduced for children with other '
        'partners; the same data give popstatgensim\'s uk_1970 offspring preset', False),
    'eta': Default(
        0.25, 'children', 'expected number of children a parent has with other partners, '
        'seen from a child (a person has 2 eta half siblings)',
        '1970 British Cohort Study at age 42: 11 to 14 percent of parents have children by '
        'two or more partners (Educational gradient of multi-partner fertility: first '
        'estimates for the UK, Eur J Popul 2024, as used by popstatgensim\'s uk_1970 '
        'preset); about 0.5 half siblings per person', False),
    'twin_rate': Default(
        0.007, 'co-twins', 'expected number of monozygotic co-twins of a person',
        'monozygotic twinning of about 3.5 per 1000 maternities, roughly constant across '
        'populations (e.g. Smits and Monden 2011, Twin Res Hum Genet 14:119)', False),
    'dfc_rate': Default(
        0.002, 'relatives', 'expected number of double first cousins of a person',
        'assumption (no population figure found): a sibling-exchange marriage in about one '
        'family in a thousand', False),
}

# Figures of the design marked "(check)", as verified for this table.
CHECKED = {
    'ukb_related_pairs': (
        'UK Biobank: 107,162 related pairs (third degree or closer) among 488,377 genotyped '
        'participants, 147,731 (30.3%) with at least one relative; 22,666 sibling pairs',
        'Bycroft et al. (2018) Nature 562:203, read in the full text (Europe PMC '
        'PMC6786975)'),
    'map_lengths': (
        'autosomal map lengths 42.81 Morgans (female) and 25.90 Morgans (male), ratio 1.65; '
        'the design\'s "about 44 and 27" are these totals rescaled to the 35.6 Morgan '
        'sex-averaged map that popstatgensim and the library use (44.3 and 26.9 at ratio '
        '1.65)',
        'Kong et al. (2002) Nat Genet 31:241, read in the full text'),
}


def default_values():
    """{name: value} of the universal defaults."""
    return {k: d.value for k, d in DEFAULTS.items()}


def defaults_table():
    """The defaults as a table (dict of arrays): name, value, unit, meaning, source,
    verified."""
    names = list(DEFAULTS)
    return {'name': np.array(names, dtype=str),
            'value': np.array([DEFAULTS[n].value for n in names]),
            'unit': np.array([DEFAULTS[n].unit for n in names], dtype=str),
            'meaning': np.array([DEFAULTS[n].meaning for n in names], dtype=str),
            'source': np.array([DEFAULTS[n].source for n in names], dtype=str),
            'verified': np.array([DEFAULTS[n].verified for n in names], dtype=bool)}


@dataclass(frozen=True)
class FamilyModel:
    """The simple family model of S3 section 4.2: k, kappa, eta, twin_rate, dfc_rate (see
    the module notes).  `FamilyModel.default()` takes the `DEFAULTS`."""
    k: float = 2.0
    kappa: float = 1.8
    eta: float = 0.25
    twin_rate: float = 0.007
    dfc_rate: float = 0.002

    @classmethod
    def default(cls, **overrides):
        v = default_values()
        kw = {f: v[f] for f in ('k', 'kappa', 'eta', 'twin_rate', 'dfc_rate')}
        kw.update(overrides)
        return cls(**kw)

    def to_dict(self):
        return {'k': self.k, 'kappa': self.kappa, 'eta': self.eta,
                'twin_rate': self.twin_rate, 'dfc_rate': self.dfc_rate}


def degree_members(d, *, max_steps=None):
    """Codes (u, v, a) of every simple type of degree d (a in {1, 2}, lineal types included),
    in a fixed order.  `max_steps` caps u and v (default d + 1)."""
    d = int(d)
    top = d + 1 if max_steps is None else int(max_steps)
    out = []
    for a in (1, 2):
        for u in range(0, top + 1):
            for v in range(0, top + 1):
                if a == 2 and (u == 0 or v == 0):
                    continue
                if (u, v) == (0, 0):
                    continue
                if u + v - (a - 1) == d:
                    out.append(T.type_code(u, v, a))
    return out


def _n_simple(u, v, a, fm):
    if (u, v) == (0, 0):
        return fm.twin_rate
    if a == 4:
        return fm.dfc_rate
    if v == 0:
        return 2.0 ** u
    if u == 0:
        return fm.k ** v
    if a == 2:
        return 2.0 ** (u - 1) * fm.kappa * fm.k ** (v - 1)
    return 2.0 ** u * fm.eta * fm.k ** (v - 1)


def n_relatives(code, fm=None):
    """Expected number $N_R$ of type-R relatives of a person (see the module notes); a degree
    class is the sum over its members.  'UN' and 'CX' have none (ValueError)."""
    fm = FamilyModel.default() if fm is None else fm
    try:                                  # any u{u}v{v}a{a}, also outside the type space
        return float(_n_simple(*T.parse_code(code), fm))
    except ValueError:
        pass
    t = T.get_type(code)
    if t.explicit:
        return float(_n_simple(t.u, t.v, t.a, fm))
    if T.is_degree_class(t.code):
        return float(sum(_n_simple(*T.parse_code(c), fm) for c in degree_members(t.degree)))
    raise ValueError('no expected count for %r' % code)


def explicit_space(d_max, distant=False):
    """The scored type space of layer 1: the explicit codes (both orientations) through degree
    3, 'deg4' ... 'deg{d_max}', 'DS' when `distant` (D-0063), and 'UN' ('CX' has no density
    and is not scored)."""
    return T.type_space(d_max, include_other=False, distant=distant) + [T.UNRELATED]
