r"""Genetic maps and label evidence for stage B (TM-2; design `descent_design.md` 2.1, 3.3 and
3.5).

**Maps.**  Segments are in sex-averaged cM (as IBD callers report them).  Each meiosis flips at
rate 1 per Morgan of the map of its transmitting parent's sex, so stage B needs, per
chromosome, the female and the male map as functions of the sex-averaged position.
`SexMaps` holds them as piecewise-linear knots (sex-averaged cM -> female cM, male cM), from
  * `SexMaps.from_genome_map(gm)`: a popstatgensim `GenomeMap` (duck-typed: `chrom`, `pos_cm`,
    `chrom_cm` and, when sex-specific, `pos_cm_female`, `pos_cm_male`, `chrom_cm_female`,
    `chrom_cm_male`), which reads the published maps (Bherer et al. 2017, Halldorsson et al.
    2019, Palsson et al. 2025: `popstatgensim.io.load_genetic_maps`);
  * `SexMaps.from_arrays(...)`: the same arrays given directly;
  * `SexMaps.uniform(lengths, ratio_fm)`: a uniform map per chromosome, for tests.
No rates are compiled in: a sex-averaged map gives equal female and male maps (then the
orientation of a couple is not learned, design 3.5).  Between knots the maps are linear, as
popstatgensim places crossovers.

**Label evidence** (design 3.3).  Per genotyped person: whether her labels are tracked
(`labeled`), `origin_prior` $=\Pr(\sigma_i=1)$ at the start of each chromosome (haplotype 1,
label 0, is maternal), `switch` (a label-switch rate per cM, plus optional intervals with a
flip probability inside each: a phasing tool's own table; a probability of 1/2 is a boundary
between phase sets) and `origin_evidence` (intervals with a probability that haplotype 1 is
maternal).  `LabelModel.preset` gives the three data levels: 'unphased' (no one labeled),
'phased' (everyone labeled, a constant switch rate), 'origin' (labeled, with the origin
probabilities given per person).  Each label's switch process becomes one more map
(cumulative Morgans of switches along the sex-averaged position), so the chain treats
crossovers and label switches alike.

**The default reading is phased** (D-0159).  Stage B's entry points (`trace_window`,
`trace_pedigree`, `trace_couple`) take `labels=None` (or 'phased') to mean: every genotyped
person is labeled, with the switch rate `SWITCH_PER_CM`; `labels='unphased'` reads the
segments without haplotype indices; a `LabelModel` is used as given (`resolve_labels`).
Phased reading needs a haplotype index on both sides of every segment: segments without them
raise an error that names `labels='unphased'` (no silent fallback).

`SWITCH_PER_CM` = 0.033 label switches per cM (sex-averaged) per person, also the default of
`LabelModel.preset('phased' | 'origin')`.  It is the rate the J-3 caller census measured
(`notes/fam_impute/J3_caller_errors.md`: label changes along true IBD1 segments of hap-IBD
calls, phasing errors at 0.1% of heterozygous sites on array-density founders with LD, about
0.033 per cM), and the rate the J-3b benches used for both the label model and the soft
model's switch charge (`fam_impute/bench/j0b_contradictions.py`, measured call models, 3.3
per Morgan).
"""
from dataclasses import dataclass, field

import numpy as np

__all__ = ['SexMaps', 'LabelModel', 'PiecewiseMap', 'SWITCH_PER_CM', 'resolve_labels']

# label switches per cM per person of the phased reading (module notes: the J-3 census)
SWITCH_PER_CM = 0.033


class PiecewiseMap:
    """A non-decreasing piecewise-linear function from sex-averaged cM to cM: knots `x`
    (increasing) and values `y`.  `at(x)` interpolates (flat beyond the ends), `slope(x)` is
    the slope of the piece holding x (the local rate, cM per sex-averaged cM)."""

    def __init__(self, x, y):
        x = np.asarray(x, float).ravel()
        y = np.asarray(y, float).ravel()
        if x.size != y.size or x.size < 2:
            raise ValueError('a map needs at least two knots')
        o = np.argsort(x, kind='stable')
        x, y = x[o], np.maximum.accumulate(y[o])
        keep = np.ones(x.size, bool)
        keep[1:] = np.diff(x) > 0
        # at repeated positions keep the last value (the map cannot jump: equal in practice)
        last = np.r_[np.flatnonzero(keep)[1:] - 1, x.size - 1]
        self.x, self.y = x[keep], y[last]
        if self.x.size < 2:
            raise ValueError('a map needs two distinct knots')

    def at(self, x):
        return np.interp(np.asarray(x, float), self.x, self.y)

    def slope(self, x):
        x = np.asarray(x, float)
        i = np.clip(np.searchsorted(self.x, x, side='right') - 1, 0, self.x.size - 2)
        return (self.y[i + 1] - self.y[i]) / (self.x[i + 1] - self.x[i])

    @property
    def length(self):
        return float(self.x[-1])


class SexMaps:
    """Female and male maps per chromosome, against sex-averaged cM (module notes).

    maps   dict chromosome name (str) -> (PiecewiseMap female, PiecewiseMap male)
    sex_specific  whether the two differ anywhere"""

    def __init__(self, maps, sex_specific=None):
        self.maps = {str(k): v for k, v in maps.items()}
        if sex_specific is None:
            sex_specific = any(not (np.array_equal(f.x, m.x) and np.allclose(f.y, m.y))
                               for f, m in self.maps.values())
        self.sex_specific = bool(sex_specific)

    @property
    def chroms(self):
        return list(self.maps)

    def length(self, chrom):
        """Sex-averaged length (cM) of a chromosome."""
        return self.maps[str(chrom)][0].length

    def sex_map(self, chrom, sex):
        """The PiecewiseMap of `sex` (0 female, 1 male) on a chromosome."""
        return self.maps[str(chrom)][int(sex)]

    @classmethod
    def from_arrays(cls, chrom, pos_cm, chrom_cm, pos_cm_female=None, pos_cm_male=None,
                    chrom_cm_female=None, chrom_cm_male=None, names=None):
        """Maps from per-site arrays (chromosome index `chrom` (M,), sex-averaged `pos_cm` (M,)
        from the chromosome's start, lengths `chrom_cm` (C,)), with optional sex-specific
        positions and lengths (the female and male maps; their mean is the average).  `names`:
        chromosome names (default str of the index)."""
        chrom = np.asarray(chrom, np.int64).ravel()
        pos = np.asarray(pos_cm, float).ravel()
        L = np.asarray(chrom_cm, float).ravel()
        sexed = pos_cm_female is not None
        pf = np.asarray(pos_cm_female, float).ravel() if sexed else pos
        pm = np.asarray(pos_cm_male, float).ravel() if sexed else pos
        Lf = np.asarray(chrom_cm_female, float).ravel() if chrom_cm_female is not None else L
        Lm = np.asarray(chrom_cm_male, float).ravel() if chrom_cm_male is not None else L
        names = [str(c) for c in range(L.size)] if names is None else [str(x) for x in names]
        out = {}
        for c in range(L.size):
            s = chrom == c
            x = np.r_[0.0, pos[s], L[c]]
            out[names[c]] = (PiecewiseMap(x, np.r_[0.0, pf[s], Lf[c]]),
                             PiecewiseMap(x, np.r_[0.0, pm[s], Lm[c]]))
        return cls(out, sex_specific=sexed)

    @classmethod
    def from_genome_map(cls, gm, names=None):
        """Maps from a popstatgensim `GenomeMap` (duck-typed; module notes)."""
        sexed = bool(getattr(gm, 'sex_specific', False))
        kw = {}
        if sexed:
            kw = dict(pos_cm_female=np.asarray(gm.pos_cm_female),
                      pos_cm_male=np.asarray(gm.pos_cm_male),
                      chrom_cm_female=np.asarray(gm.chrom_cm_female),
                      chrom_cm_male=np.asarray(gm.chrom_cm_male))
        return cls.from_arrays(np.asarray(gm.chrom), np.asarray(gm.pos_cm),
                               np.asarray(gm.chrom_cm), names=names, **kw)

    @classmethod
    def uniform(cls, lengths, ratio_fm=1.0):
        """Uniform maps: `lengths` {name: sex-averaged cM}; the female map is `ratio_fm` times
        the male one and their mean is the average."""
        r = float(ratio_fm)
        out = {}
        for k, L in lengths.items():
            L = float(L)
            out[str(k)] = (PiecewiseMap([0, L], [0, L * 2 * r / (1 + r)]),
                           PiecewiseMap([0, L], [0, L * 2 / (1 + r)]))
        return cls(out, sex_specific=r != 1.0)


@dataclass
class LabelModel:
    """Label evidence per genotyped person (module notes).  Keys are person ids (str).

    labeled          set of ids whose labels are tracked
    origin_prior     {id: P(haplotype 1 is maternal) at each chromosome's start}; default 1/2
    switch_per_cm    default label-switch rate per cM (sex-averaged) of every labeled person
    switch           {id: rate per cM} overriding the default
    switch_table     list of (id, chrom, start_cm, end_cm, p): a flip with probability p inside
                     the interval (p = 1/2: a boundary between phase sets)
    origin_evidence  list of (id, chrom, start_cm, end_cm, prob): haplotype 1 is maternal there
                     with probability prob (a likelihood, applied at the interval's midpoint)"""
    labeled: set = field(default_factory=set)
    origin_prior: dict = field(default_factory=dict)
    switch_per_cm: float = 0.0
    switch: dict = field(default_factory=dict)
    switch_table: list = field(default_factory=list)
    origin_evidence: list = field(default_factory=list)

    @classmethod
    def preset(cls, name, ids=(), *, switch_per_cm=None, origin=None):
        """'unphased' (nobody labeled), 'phased' (all `ids` labeled, switch rate
        `switch_per_cm`, default `SWITCH_PER_CM` = 0.033 per cM, the J-3 census's rate; module
        notes), 'origin' (as phased, with `origin` {id: P(haplotype 1 maternal)}, or a
        number for everyone; default 1, the parent of origin known)."""
        ids = {str(i) for i in ids}
        switch_per_cm = SWITCH_PER_CM if switch_per_cm is None else switch_per_cm
        if name == 'unphased':
            return cls()
        if name == 'phased':
            return cls(labeled=ids, switch_per_cm=float(switch_per_cm))
        if name == 'origin':
            o = 1.0 if origin is None else origin
            pri = {i: float(o) for i in ids} if np.isscalar(o) else \
                {str(k): float(v) for k, v in o.items()}
            return cls(labeled=ids, switch_per_cm=float(switch_per_cm), origin_prior=pri)
        raise ValueError("preset must be 'unphased', 'phased' or 'origin'")

    def is_labeled(self, pid):
        return str(pid) in self.labeled

    def prior(self, pid):
        return float(self.origin_prior.get(str(pid), 0.5))

    def switch_map(self, pid, chrom, length):
        """The PiecewiseMap of person `pid`'s label switches on a chromosome, in cM of switch
        events (cumulative Morgans x 100, the unit of the crossover maps: the chain reads the
        expected number of switches as map / 100): its slope is 100 times the rate per cM; a
        table entry adds -ln(1-2p)/2 Morgans spread over its interval."""
        pid, chrom = str(pid), str(chrom)
        r = float(self.switch.get(pid, self.switch_per_cm))
        rows = [t for t in self.switch_table if str(t[0]) == pid and str(t[1]) == chrom]
        x = {0.0, float(length)}
        for t in rows:
            x.update((max(0.0, float(t[2])), min(float(length), float(t[3]))))
        x = np.array(sorted(x))
        # the map is in cM of switch events (the chain reads Morgans as map / 100, the expected
        # number of events, as for the crossover maps): r switches per cM is 100 r cM per cM
        rate = np.full(x.size - 1, 100.0 * r)
        for t in rows:
            a, b = max(0.0, float(t[2])), min(float(length), float(t[3]))
            if b <= a:
                continue
            p = min(float(t[4]), 0.5 - 1e-12)
            cm = -50.0 * np.log1p(-2.0 * p)                 # Morgans * 100
            sel = (x[:-1] >= a) & (x[1:] <= b)
            rate[sel] += cm / (b - a)
        y = np.r_[0.0, np.cumsum(rate * np.diff(x))]
        return PiecewiseMap(x, y)

    def has_switches(self, pid, chrom):
        pid = str(pid)
        return float(self.switch.get(pid, self.switch_per_cm)) > 0 or any(
            str(t[0]) == pid and str(t[1]) == str(chrom) for t in self.switch_table)

    def evidence(self, pid, chrom):
        """Origin evidence records of a person on a chromosome: list of (midpoint cM, prob)."""
        pid, chrom = str(pid), str(chrom)
        return [(0.5 * (float(t[2]) + float(t[3])), float(t[4])) for t in self.origin_evidence
                if str(t[0]) == pid and str(t[1]) == chrom]


def resolve_labels(labels, ids, segments=None):
    """The `LabelModel` of a stage-B call (module notes, D-0159).

    labels    None or 'phased' (the default: every person of `ids` labeled, switch rate
              `SWITCH_PER_CM`), 'unphased' (nobody labeled), or a `LabelModel` (as given)
    ids       person ids of the genotyped people the phased reading labels
    segments  `SegmentIndex`: the phased reading raises a ValueError when it has segments
              without haplotype indices"""
    if isinstance(labels, LabelModel):
        return labels
    if labels is None or labels == 'phased':
        ids = [str(i) for i in ids]
        if ids and segments is not None and getattr(segments, 'n', 0) and \
                not getattr(segments, 'phased', True):
            raise ValueError(
                'the default reading of segments is phased (D-0159), but some segments have no '
                'haplotype indices (hap1, hap2); pass labels=\'unphased\' to read them unphased')
        return LabelModel.preset('phased', ids)
    if labels == 'unphased':
        return LabelModel()
    raise ValueError("labels must be None, 'phased', 'unphased' or a LabelModel")
