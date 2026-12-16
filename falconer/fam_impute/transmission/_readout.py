r"""Stage C of `transmission`: the per-SNP allele readout (TM-3; design `descent_design.md` 2.3,
3.3, 4.1, 6.2; decisions D-0076 items 1, 2 and 7, D-0078 item 9).

**What it computes.**  Stage B gives, along a chromosome, the posterior weights $w_c$ of the
**copy configurations** $c$ of a window: the joint IBD partition of the genotyped people's
alleles and the targets' alleles (design 2.3).  At one SNP $k$, with allele frequency $f_k$,
each class of $c$ is a founder allele with an unknown value $x\in\{0,1\}$ and prior
$\Pr(x=1)=f_k$; each genotyped person is an edge between the classes of her two alleles, whose
factor is the probability of her call given the two values (the **founder-allele graph**,
4.1).  Per configuration the readout gives the likelihood of the calls
$Z_c(k)=\Pr(g_{O,k}\mid c)$ and the posterior of the target classes given them; across
configurations
$$\Pr(\cdot\mid g_{O,k},\text{segments})=\sum_c\pi_c(k)\Pr(\cdot\mid c,g_{O,k}),\qquad
  \pi_c(k)\propto w_c(k)\,Z_c(k).$$
The reweighting by $Z_c$ is the genotypes' say on configurations the IBD left open (which
haplotype three unphased people share, a pair left unconstrained, the single-locus prior of
`single_locus_weights`); between configurations with the same observed partition $Z_c$ is equal
(design 2.3, Fact 1) and the weights are stage B's.  This is exact at one SNP given the map; the
SNPs of an interval are not pooled (design 3.3's "one product per candidate over the interval's
SNPs" would feed $\prod_k Z_c(k)$ back into stage B; not built here).

**Edges** (per person and SNP; $s=x_A+x_B$, $\varepsilon$ the per-call genotyping-error rate,
D-0076 item 7: a call is the true genotype with probability $1-\varepsilon$ and each other
genotype with $\varepsilon/2$):
  * unlabeled person: $e(g\mid s)$, symmetric in the two classes;
  * labeled person (a phased call $(h_1,h_2)$ on haplotypes 1 and 2), whose configuration names
    the class $A$ of her haplotype 1 and $B$ of her haplotype 2: with probability $r$ the alleles
    are the other way round (design 3.3: the per-site error $\eta$), so a heterozygous call has
    factor $(1-\varepsilon)\big((1-r)[x_A=h_1]+r[x_B=h_1]\big)$ when $x_A\ne x_B$ and
    $\varepsilon/4$ otherwise (the orientation of a wrong call is uniform), and a homozygous one
    $e(g\mid s)$.  $r=\eta=0$ is the phased readout, $r=\tfrac12$ the unphased one;
  * a person whose free label was dropped on the chromosome (side-coded, labels 2 and 3 of the
    map: classes of her graph-maternal and graph-paternal alleles): the same factor with
    $1-r=q(1-\eta)+(1-q)\eta$, $q$ stage B's posterior that her haplotype 1 is maternal;
  * a missing call: no edge.
With $\varepsilon=0$ every component of the graph has at most two consistent assignments
(4.1); with $\varepsilon>0$ the edges are soft and no cell is impossible (this replaces snipar's
NaN cells and the Hardy-Weinberg fallback).  The graph is summed out by variable elimination
over the classes (greedy smallest-table order, rescaled per SNP), vectorized over SNPs.

**Outputs** (`Readout`): per target, and per genotyped person on request, the posterior mean
and variance of the genotype; for the couple `(mother, father)` (each a target or a genotyped
person) the parental sum, its variance, the two margins and their covariance; with
`probands`, per proband the four parental alleles relative to her (design 6.2: the allele each
parent passed to her and the one she did not; each parent's two sum to her genotype, the two
transmitted ones to the proband's), as probabilities that the allele is 1.  Which of the
proband's alleles came from which parent is read from the configuration: the class shared
with the mother is the maternal one.  If both orders fit (the parents share a class there,
possible only with a loop) the two are averaged with equal weight; a side-coded proband's
sides are known.  The mother and father labels are the graph's (an unoriented couple's
orientation posterior is stage B's).

**Interface.**  The readout consumes configurations as stage B reports them
(`ChromTrace.keys`: a sorted tuple of classes (older frozensets are still read), each a tuple of members ('obs', person id, label) or
('target', person id, -1)) with weights per SNP, so any chain that reports configurations at
that level, the exact one or a lumped one (TM-2b), feeds it.  It needs, per configuration:
which haplotype (label 0, 1) of each labeled person is in which class, the sides of side-coded
people, and which classes hold target alleles.  `read_chrom` interpolates a `ChromTrace`'s site
weights to the SNPs (linearly between the sites of an interval); `single_locus_weights` gives
the weights of the single-locus prior (every state compatible with given pair codes, uniformly,
from the compiled pedigree): with only the nuclear family's IBD constrained it is
`snipar_lin` with the exact Mendelian prior (design 2.4), and it is the readout for spans with
no map (design 3.4.1).
"""
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sps

__all__ = ['Readout', 'ConfigTable', 'parse_config', 'read_configs', 'read_chrom', 'chrom_weights',
           'masked_snps', 'single_locus_weights', 'ERROR_RATE']

ERROR_RATE = 1e-3                 # default per-call genotyping-error rate (D-0076 item 7)
_LETTERS = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXY'
_KIND_CODE = {'u': 0, 'l': 1, 's': 2}


# ---- configurations ---------------------------------------------------------------------------

@dataclass
class ConfigTable:
    """Compact integer representation of `n_cfg` configurations over `obs_ids` and `tgt_ids`.

    obs_ids   list[str] of length n_obs
    tgt_ids   list[str] of length n_tgt
    n_cls     (n_cfg,) int32: number of founder-allele classes per configuration
    obs_kind  (n_cfg, n_obs) int8: -1 absent, 0 'u' (unlabeled), 1 'l' (labeled), 2 's' (side-coded)
    obs_a     (n_cfg, n_obs) int16: class of allele/hap/side 0 (-1 if absent)
    obs_b     (n_cfg, n_obs) int16: class of allele/hap/side 1 (-1 if absent)
    tgt_a     (n_cfg, n_tgt) int16: class of target allele 0 (-1 if absent)
    tgt_b     (n_cfg, n_tgt) int16: class of target allele 1 (-1 if absent)
    """
    obs_ids: list
    tgt_ids: list
    n_cls: np.ndarray
    obs_kind: np.ndarray
    obs_a: np.ndarray
    obs_b: np.ndarray
    tgt_a: np.ndarray
    tgt_b: np.ndarray

    @property
    def n_cfg(self):
        return int(self.n_cls.size)

    @classmethod
    def from_c_slots(cls, obs_ids, tgt_ids, obs_kind_1d, cfg_ncls, cfg_slots):
        """Construct directly from `tm_extract_configs` output without string-tuple keys."""
        obs_ids = [str(x) for x in obs_ids]
        tgt_ids = [str(x) for x in tgt_ids]
        no, nt = len(obs_ids), len(tgt_ids)
        nc = int(cfg_ncls.size)
        ok1 = np.asarray(obs_kind_1d, dtype=np.int8)
        obs_kind = np.broadcast_to(ok1[None, :], (nc, no)).copy() if no else np.zeros((nc, 0), np.int8)
        if nc and no:
            obs_a = np.ascontiguousarray(cfg_slots[:, :2 * no:2], dtype=np.int16)
            obs_b = np.ascontiguousarray(cfg_slots[:, 1:2 * no:2], dtype=np.int16)
        else:
            obs_a = np.full((nc, no), -1, dtype=np.int16)
            obs_b = np.full((nc, no), -1, dtype=np.int16)
        if nc and nt:
            tgt_a = np.ascontiguousarray(cfg_slots[:, 2 * no::2], dtype=np.int16)
            tgt_b = np.ascontiguousarray(cfg_slots[:, 2 * no + 1::2], dtype=np.int16)
        else:
            tgt_a = np.full((nc, nt), -1, dtype=np.int16)
            tgt_b = np.full((nc, nt), -1, dtype=np.int16)
        return cls(obs_ids, tgt_ids, np.ascontiguousarray(cfg_ncls, dtype=np.int32),
                   obs_kind, obs_a, obs_b, tgt_a, tgt_b)

    @classmethod
    def from_keys(cls, keys):
        """Parse string-tuple configuration keys into a `ConfigTable`."""
        structs = [parse_config(k) for k in keys]
        obs_set, tgt_set = {}, {}
        for cs in structs:
            for pid in cs.obs:
                if pid not in obs_set:
                    obs_set[pid] = len(obs_set)
            for pid in cs.targets:
                if pid not in tgt_set:
                    tgt_set[pid] = len(tgt_set)
        obs_ids = sorted(obs_set)
        tgt_ids = sorted(tgt_set)
        opos = {p: i for i, p in enumerate(obs_ids)}
        tpos = {p: i for i, p in enumerate(tgt_ids)}
        nc, no, nt = len(structs), len(obs_ids), len(tgt_ids)
        n_cls = np.empty(nc, dtype=np.int32)
        obs_kind = np.full((nc, no), -1, dtype=np.int8)
        obs_a = np.full((nc, no), -1, dtype=np.int16)
        obs_b = np.full((nc, no), -1, dtype=np.int16)
        tgt_a = np.full((nc, nt), -1, dtype=np.int16)
        tgt_b = np.full((nc, nt), -1, dtype=np.int16)
        for c, cs in enumerate(structs):
            n_cls[c] = cs.n
            for pid, (kd, a, b) in cs.obs.items():
                j = opos[pid]
                obs_kind[c, j] = _KIND_CODE[kd]
                obs_a[c, j] = a
                obs_b[c, j] = b
            for pid, (a, b) in cs.targets.items():
                t = tpos[pid]
                tgt_a[c, t] = a
                tgt_b[c, t] = b
        return cls(obs_ids, tgt_ids, n_cls, obs_kind, obs_a, obs_b, tgt_a, tgt_b)

    def to_keys(self):
        """Materialize string-tuple configuration keys (`_trace._config_key` format) on demand."""
        nc = self.n_cfg
        obs_ids, tgt_ids = self.obs_ids, self.tgt_ids
        no, nt = len(obs_ids), len(tgt_ids)
        keys = []
        for c in range(nc):
            classes = [[] for _ in range(int(self.n_cls[c]))]
            for j in range(no):
                kd = int(self.obs_kind[c, j])
                if kd < 0:
                    continue
                pid = obs_ids[j]
                a, b = int(self.obs_a[c, j]), int(self.obs_b[c, j])
                if kd == 0:
                    classes[a].append(('obs', pid, -1))
                    classes[b].append(('obs', pid, -1))
                elif kd == 1:
                    classes[a].append(('obs', pid, 0))
                    classes[b].append(('obs', pid, 1))
                else:
                    classes[a].append(('obs', pid, 2))
                    classes[b].append(('obs', pid, 3))
            for t in range(nt):
                a = int(self.tgt_a[c, t])
                if a < 0:
                    continue
                b = int(self.tgt_b[c, t])
                pid = tgt_ids[t]
                classes[a].append(('target', pid, -1))
                classes[b].append(('target', pid, -1))
            keys.append(tuple(sorted(tuple(sorted(mem)) for mem in classes)))
        return keys

    def to_structs(self):
        """Convert to a list of `ConfigStruct` objects (for the Python readout fallback)."""
        nc = self.n_cfg
        obs_ids, tgt_ids = self.obs_ids, self.tgt_ids
        no, nt = len(obs_ids), len(tgt_ids)
        kmap = ('u', 'l', 's')
        out = []
        for c in range(nc):
            obs = {}
            for j in range(no):
                kd = int(self.obs_kind[c, j])
                if kd >= 0:
                    obs[obs_ids[j]] = (kmap[kd], int(self.obs_a[c, j]), int(self.obs_b[c, j]))
            tg = {}
            for t in range(nt):
                a = int(self.tgt_a[c, t])
                if a >= 0:
                    tg[tgt_ids[t]] = (a, int(self.tgt_b[c, t]))
            out.append(ConfigStruct(int(self.n_cls[c]), obs, tg))
        return out

@dataclass
class ConfigStruct:
    """A configuration parsed for the readout.

    n        number of classes (sorted, with the classes a frozenset merged restored:
             `_restore`)
    obs      {person id: (kind, class of allele/label/side 0, class of 1)}: kind 'u'
             (unlabeled; the two classes unordered), 'l' (labeled: haplotypes 1, 2) or 's'
             (side-coded: graph-maternal, graph-paternal)
    targets  {person id: (class, class)} of the target alleles (unordered)"""
    n: int
    obs: dict
    targets: dict


def parse_config(key):
    """`ConfigStruct` of a configuration key (`_trace._config_key` format)."""
    unl, lab, side, tg = {}, {}, {}, {}
    classes = _restore(key)
    for q, cls in enumerate(classes):
        for kind, pid, l in cls:
            if kind == 'target':
                tg.setdefault(pid, []).append(q)
            elif l == -1:
                unl.setdefault(pid, []).append(q)
            elif l in (0, 1):
                lab.setdefault(pid, [None, None])[l] = q
            elif l in (2, 3):
                side.setdefault(pid, [None, None])[l - 2] = q
            else:
                raise ValueError('unknown label %r' % (l,))
    n = len(classes)
    obs = {}
    for pid, c in unl.items():
        if len(c) != 2:
            raise ValueError('person %s has %d alleles in the configuration' % (pid, len(c)))
        obs[pid] = ('u', c[0], c[1])
    for kind, d in (('l', lab), ('s', side)):
        for pid, c in d.items():
            if pid in obs or None in c:
                raise ValueError('person %s is incomplete in the configuration' % pid)
            obs[pid] = (kind, c[0], c[1])
    for pid, c in tg.items():
        if len(c) != 2:
            raise ValueError('target %s has %d alleles in the configuration' % (pid, len(c)))
    return ConfigStruct(n, obs, {p: tuple(c) for p, c in tg.items()})


def _restore(key):
    """The classes of a key, sorted, with the classes a frozenset merged restored.  Two classes
    with the same members are one element of a frozenset: both alleles of an unlabeled person
    (or target) shared with nobody, or two unlabeled people IBD2 with each other and with nobody
    else.  Then each member of the class is met once in the key, while every person and target
    has two alleles; such a class is counted twice.  (A sorted tuple of classes would keep
    them; keys of that form pass through unchanged.)"""
    classes = sorted(key)
    if not isinstance(key, (frozenset, set)):
        return classes
    cnt = {}
    for cls in classes:
        for kind, pid, lab in cls:
            if kind == 'target' or lab == -1:
                cnt[(kind, pid)] = cnt.get((kind, pid), 0) + 1
    extra = []
    for cls in classes:
        once = [(kind, pid) for kind, pid, lab in cls
                if (kind == 'target' or lab == -1) and cnt[(kind, pid)] == 1]
        if not once:
            continue
        if len(once) != len(cls):
            raise ValueError('inconsistent configuration key: %r' % (cls,))
        extra.append(cls)
    return sorted(classes + extra)


# ---- the founder-allele graph -----------------------------------------------------------------

def _emission(g, eps):
    """(m, 3) e(g | s) for true sums s = 0, 1, 2 (NaN calls: rows of ones)."""
    m = g.size
    out = np.full((m, 3), 0.5 * eps)
    ok = np.isfinite(g)
    gi = np.where(ok, g, 0).astype(np.int64)
    out[np.arange(m), np.clip(gi, 0, 2)] = 1.0 - eps
    out[~ok] = 1.0
    return out


def _edge(kind, g, h, r, eps):
    """(m, 2, 2) factor over (x_A, x_B) of one person's call (module notes), or None where
    every call is missing.  g (m,) call (NaN missing); h (m, 2) phased call or None; r (m,)
    swap probability (labeled and side-coded)."""
    ok = np.isfinite(g)
    if not ok.any():
        return None
    e = _emission(g, eps)                                       # (m, 3)
    F = np.empty((g.size, 2, 2))
    F[:, 0, 0], F[:, 1, 1] = e[:, 0], e[:, 2]
    F[:, 0, 1] = F[:, 1, 0] = e[:, 1]
    if kind == 'u' or h is None:
        return F
    hok = np.isfinite(h).all(1) & ok
    het = hok & (h[:, 0] != h[:, 1])
    if het.any():
        h1 = np.where(het, h[:, 0], 0).astype(np.int64)
        rr = np.broadcast_to(np.asarray(r, float), g.shape)
        # x_A = 1, x_B = 0: haplotype 1 carries 1 unless swapped
        p10 = np.where(h1 == 1, 1.0 - rr, rr)
        F[het, 1, 0] = (1.0 - eps) * p10[het]
        F[het, 0, 1] = (1.0 - eps) * (1.0 - p10[het])
        F[het, 0, 0] = F[het, 1, 1] = 0.25 * eps
    return F


_PLANS = {}


def _elim_plan(n, vlist, query):
    """The elimination plan of `_eliminate` for factors over the variable tuples `vlist`: the
    greedy order depends on the structure only, so it is computed once per structure.  Returns
    (steps, final): each step (hit, rest, subscripts, n_out) replaces the factors at positions
    `hit` by their product summed over the eliminated variable, appended after those at `rest`;
    `final` the subscripts of the joint (None: no factor left)."""
    key = (n, vlist, query)
    plan = _PLANS.get(key)
    if plan is not None:
        return plan
    fs = list(vlist)
    keep = set(query)
    elim = [v for v in range(n) if v not in keep]
    steps = []
    while elim:
        # greedy: the variable whose product table is smallest
        best, bsz = None, None
        for v in elim:
            u = set()
            for vs in fs:
                if v in vs:
                    u.update(vs)
            if bsz is None or len(u) < bsz:
                best, bsz = v, len(u)
        v = best
        elim.remove(v)
        hit = [i for i, vs in enumerate(fs) if v in vs]
        rest = [i for i, vs in enumerate(fs) if v not in vs]
        if not hit:
            continue
        allv = sorted(set().union(*[set(fs[i]) for i in hit]))
        out = [x for x in allv if x != v]
        loc = {x: _LETTERS[i] for i, x in enumerate(allv)}
        sub = ','.join('Z' + ''.join(loc[x] for x in fs[i]) for i in hit)
        sub += '->Z' + ''.join(loc[x] for x in out)
        steps.append((hit, rest, sub, len(out)))
        fs = [fs[i] for i in rest] + [tuple(out)]
    final = None
    if fs:
        loc = {x: _LETTERS[i] for i, x in enumerate(query)}
        final = ','.join('Z' + ''.join(loc[x] for x in vs) for vs in fs)
        final += '->Z' + ''.join(loc[x] for x in query)
    plan = (steps, final)
    if len(_PLANS) > 100000:
        _PLANS.clear()
    _PLANS[key] = plan
    return plan


def _eliminate(n, factors, query, m):
    """Sum out the classes not in `query` (sorted list) from `factors` [(vars, (m, 2, ...))]:
    the joint (m, 2, ..., 2) over `query` (unnormalized) and its log scale (m,): the true joint
    is joint * exp(scale)."""
    steps, final = _elim_plan(n, tuple(tuple(vs) for vs, _ in factors), tuple(query))
    scale = np.zeros(m)
    fs = [a for _, a in factors]
    for hit, rest, sub, nout in steps:
        res = np.einsum(sub, *[fs[i] for i in hit])
        if nout:
            mx = res.reshape(m, -1).max(1)
        else:
            mx = res.reshape(m)
        good = mx > 0
        mxs = np.where(good, mx, 1.0)
        res = res / mxs.reshape((m,) + (1,) * nout)
        scale += np.where(good, np.log(mxs), -np.inf)
        fs = [fs[i] for i in rest] + [res]
    if final is None:
        return np.ones((m,) + (2,) * len(query)), scale
    return np.einsum(final, *fs), scale


# ---- the readout ------------------------------------------------------------------------------

@dataclass
class Readout:
    """Per-SNP output of the readout (module notes); every array (m,), NaN where `status` is
    not 0.

    status      0 ok; 1 no configuration (no map at the SNP); 2 impossible (every
                configuration has likelihood 0: only with error rate 0)
    log_lik     log sum_c w_c Z_c: the log-likelihood of the calls given the map
    genotype    {person id: (mean, variance)} of every target and requested person
    par_sum, par_var        the couple's parental sum and its posterior variance
    mother, father          the two margins (posterior means; a genotyped parent's call where
                            `keep_calls`), mother_var, father_var, cov (their covariance)
    alleles     {proband id: dict(mother_transmitted, mother_untransmitted, father_transmitted,
                father_untransmitted)}: P(the allele is 1); the variance of each is p (1 - p)
    n_configs   (m,) configurations with weight at the SNP
    masked      (m,) bool: the SNP lies in a masked region (`read_chrom`; design
                `J3_soft_evidence_design.md` section 11): nothing was observed there, and its
                configurations are the chain's posterior across the region
    diagnostics dict"""
    status: np.ndarray
    log_lik: np.ndarray
    genotype: dict
    par_sum: np.ndarray = None
    par_var: np.ndarray = None
    mother: np.ndarray = None
    father: np.ndarray = None
    mother_var: np.ndarray = None
    father_var: np.ndarray = None
    cov: np.ndarray = None
    alleles: dict = field(default_factory=dict)
    n_configs: np.ndarray = None
    diagnostics: dict = field(default_factory=dict)
    masked: np.ndarray = None


def _as_rows(x, ids, m, name):
    """{id: (m,) array or scalar} or (n, m) array -> function id -> (m,) array or None."""
    if x is None:
        return lambda pid: None
    if isinstance(x, dict):
        return lambda pid: (None if pid not in x else np.broadcast_to(
            np.asarray(x[pid], float), (m,)))
    if np.isscalar(x):
        v = np.full(m, float(x))
        return lambda pid: v
    raise TypeError('%s must be a scalar or a dict {person id: value}' % name)


def _transmission(cs, child, mother, father):
    """Per-allele classes of `child` relative to the couple in configuration `cs`: list of
    (mother transmitted, mother untransmitted, father transmitted, father untransmitted) class
    quadruples, equally weighted (module notes); [] when the child or a parent is absent or no
    order fits."""
    def classes(pid):
        if pid in cs.targets:
            return list(cs.targets[pid])
        if pid in cs.obs:
            return list(cs.obs[pid][1:])
        return None
    c = cs.obs.get(child)
    M, F = classes(mother), classes(father)
    if c is None or M is None or F is None:
        return []
    kind, a, b = c
    orders = [(a, b)] if kind == 's' else [(a, b), (b, a)]
    out = []
    for mat, pat in orders:
        if mat in M and pat in F:
            mu = M[1] if M[0] == mat else M[0]
            fu = F[1] if F[0] == pat else F[0]
            q = (mat, mu, pat, fu)
            if q not in out:
                out.append(q)
    return out


def read_configs(keys, W, ids, G, f, *, haps=None, site_error=0.0, side_post=None,
                 error=ERROR_RATE, couple=None, probands=(), persons=(), keep_calls=True,
                 targets=None, parent_tilt=None):
    r"""The readout of configurations with per-SNP weights (module notes).

    keys        list of configuration keys (`ChromTrace.keys` format)
    W           (m, len(keys)) weights (scipy sparse or dense; rows need not sum to 1)
    ids         (n,) person ids of the rows of G (every genotyped person of the configurations)
    G           (n, m) calls 0/1/2, NaN missing
    f           (m,) allele frequencies (of the allele counted by G)
    haps        (n, m, 2) phased calls (haplotype 1, 2; NaN missing) for the labeled people, or
                None; a labeled person with no phased call at a SNP gets the unlabeled edge
    site_error  per-site phase error eta of the labeled (design 3.3): a scalar or {id: scalar or
                (m,)}; default 0
    side_post   {id: (m,) P(haplotype 1 maternal)} of side-coded people (from `chrom_weights`)
    error       per-call genotyping-error rate (D-0076 item 7; 0 reproduces snipar's cells)
    couple      (mother id, father id) or None: each a target or a genotyped person
    probands    ids of genotyped children of the couple for the per-allele output
    persons     genotyped ids whose genotype posterior is wanted too (missing calls)
    keep_calls  a genotyped parent's margin is her call where called (variance 0)
    targets     target ids to report (default every target of the configurations)
    parent_tilt (m, 3, 3) log-factor over (G_mother, G_father) of the couple, or None: the
                kinship tilt of untraced relatives (TM-4b, `_tilt.KinshipTilt.log_factor`),
                multiplied into every configuration's founder-allele graph (it reweights the
                configurations and tilts the alleles the graph leaves unobserved); needs
                `couple`.  `log_lik` then includes the log of the factor's predictive ratio
    Returns a `Readout`."""
    G = np.asarray(G, dtype=np.float64)
    if G.ndim != 2:
        raise ValueError('G must be (n, m)')
    n, m = G.shape
    f = np.broadcast_to(np.asarray(f, dtype=np.float64), (m,))
    ids = [str(x) for x in ids]
    row = {pid: i for i, pid in enumerate(ids)}
    W = sps.csc_matrix(W) if not sps.issparse(W) else W.tocsc()
    if W.shape != (m, len(keys)):
        raise ValueError('W must be (%d, %d)' % (m, len(keys)))
    eta = _as_rows(site_error, ids, m, 'site_error')
    side_post = side_post or {}
    H = None if haps is None else np.asarray(haps, dtype=np.float64)
    prior = np.stack([1.0 - f, f], axis=1)                      # (m, 2)
    structs = [parse_config(k) for k in keys]
    if targets is None:
        tset = set()
        for cs in structs:
            tset.update(cs.targets)
        targets = sorted(tset)
    targets = [str(t) for t in targets]
    persons = [str(p) for p in persons]
    probands = [str(p) for p in probands]
    couple = None if couple is None else (str(couple[0]), str(couple[1]))
    if parent_tilt is not None:
        if couple is None:
            raise ValueError('parent_tilt needs couple')
        parent_tilt = np.asarray(parent_tilt, dtype=np.float64)
        if parent_tilt.shape != (m, 3, 3):
            raise ValueError('parent_tilt must be (%d, 3, 3)' % m)
    qpeople = list(dict.fromkeys(targets + persons + ([] if couple is None else list(couple))))
    # per (config, SNP) entries: log weight, and the moments
    names = []
    for p in qpeople:
        names += ['m1:' + p, 'm2:' + p]
    if couple is not None:
        names.append('mf')
        for c in probands:
            names += ['%s:%s' % (q, c) for q in ('tm', 'um', 'tf', 'uf')]
    col = {nm: i for i, nm in enumerate(names)}
    logp = np.full(W.nnz, -np.inf)
    mom = np.full((W.nnz, len(names)), np.nan)
    snp = np.empty(W.nnz, np.int64)
    n_imp_cfg = 0
    edges = {}

    def _edge_full(pid, kind):
        """A person's edge factor at every SNP (it is elementwise in the SNP, so each
        configuration takes its SNPs' rows): (ok (m,), (F, its diagonal, F transposed)) or
        (None, None) where every call is missing."""
        i = row.get(pid)
        if i is None:
            raise ValueError('no calls for person %s of the configurations' % pid)
        g = G[i]
        h = None if (H is None or kind == 'u') else H[i]
        r = None
        if kind == 'l':
            e = eta(pid)
            r = np.zeros(m) if e is None else e
        elif kind == 's':
            e = eta(pid)
            e = np.zeros(m) if e is None else e
            qm = side_post.get(pid)
            qm = np.full(m, 0.5) if qm is None else np.asarray(qm, float)
            r = 1.0 - (qm * (1.0 - e) + (1.0 - qm) * e)
        F = _edge(kind, g, h, r, error)
        if F is None:
            return None, None
        return np.isfinite(g), (F, np.einsum('zaa->za', F), F.transpose(0, 2, 1))
    for c, cs in enumerate(structs):
        lo, hi = W.indptr[c], W.indptr[c + 1]
        if hi == lo:
            continue
        idx = W.indices[lo:hi]
        w = W.data[lo:hi]
        snp[lo:hi] = idx
        k = idx.size
        fac = []
        for q in range(cs.n):
            fac.append(((q,), prior[idx]))
        for pid, (kind, a, b) in cs.obs.items():
            ent = edges.get((pid, kind))
            if ent is None:
                ent = edges[(pid, kind)] = _edge_full(pid, kind)
            ok_, F = ent
            if F is None or not ok_[idx].any():
                continue
            if a == b:
                fac.append(((a,), F[1][idx]))
            elif a < b:
                fac.append(((a, b), F[0][idx]))
            else:
                fac.append(((b, a), F[2][idx]))
        # query classes
        qcls = {}
        for p in qpeople:
            if p in cs.targets:
                qcls[p] = cs.targets[p]
            elif p in cs.obs:
                qcls[p] = cs.obs[p][1:]
        Q = sorted(set(x for v in qcls.values() for x in v))
        if len(Q) > 16:
            raise ValueError('too many query classes (%d) in one configuration' % len(Q))
        joint, scale = _eliminate(cs.n, fac, Q, k)
        J = joint.reshape(k, -1)
        # values of the query classes in the joint's cells
        cells = (np.arange(J.shape[1])[:, None] >> np.arange(len(Q))[::-1][None, :]) & 1
        val = {x: cells[:, j].astype(float) for j, x in enumerate(Q)}
        if parent_tilt is not None and all(p in qcls for p in couple):
            # the kinship tilt (TM-4b): lambda(G_M, G_F) per cell, rescaled per SNP
            gmi = (val[qcls[couple[0]][0]] + val[qcls[couple[0]][1]]).astype(np.int64)
            gfi = (val[qcls[couple[1]][0]] + val[qcls[couple[1]][1]]).astype(np.int64)
            lt = parent_tilt[idx][:, gmi, gfi]                          # (k, cells)
            lmx = lt.max(1)
            J = J * np.exp(lt - lmx[:, None])
            scale = scale + lmx
        Z = J.sum(1)
        ok = Z > 0
        n_imp_cfg += int((~ok).sum())
        with np.errstate(divide='ignore'):
            logp[lo:hi] = np.where(ok, np.log(np.where(ok, Z, 1.0)) + scale, -np.inf) + \
                np.log(np.maximum(w, 1e-300))
        J = J / np.where(ok, Z, 1.0)[:, None]
        for p, (x, y) in qcls.items():
            gv = val[x] + val[y]
            mom[lo:hi, col['m1:' + p]] = J @ gv
            mom[lo:hi, col['m2:' + p]] = J @ (gv * gv)
        if couple is not None and all(p in qcls for p in couple):
            gm = val[qcls[couple[0]][0]] + val[qcls[couple[0]][1]]
            gf = val[qcls[couple[1]][0]] + val[qcls[couple[1]][1]]
            mom[lo:hi, col['mf']] = J @ (gm * gf)
            for ch in probands:
                quads = _transmission(cs, ch, couple[0], couple[1])
                if not quads:
                    continue
                for j, nm in enumerate(('tm', 'um', 'tf', 'uf')):
                    v = sum(val[qd[j]] for qd in quads) / len(quads)
                    mom[lo:hi, col['%s:%s' % (nm, ch)]] = J @ v
    # mixture over configurations, per SNP
    mx = np.full(m, -np.inf)
    np.maximum.at(mx, snp, logp)
    has = np.bincount(snp, minlength=m) > 0 if W.nnz else np.zeros(m, bool)
    fin = np.isfinite(mx)
    status = np.where(~has, 1, np.where(fin, 0, 2)).astype(np.int8)
    pw = np.where(np.isfinite(logp), np.exp(logp - np.where(fin, mx, 0.0)[snp]), 0.0)
    tot = np.bincount(snp, weights=pw, minlength=m)
    good = status == 0
    with np.errstate(divide='ignore', invalid='ignore'):
        log_lik = np.where(good, mx + np.log(np.where(good, tot, 1.0)), np.nan)
        # the weights of the map at each SNP, for log_lik's normalization
        wsum = np.asarray(W.sum(axis=1)).ravel()
        log_lik = log_lik - np.log(np.where(wsum > 0, wsum, 1.0))
    pn = pw / np.where(tot > 0, tot, 1.0)[snp]

    def mix(nm):
        v = mom[:, col[nm]]
        use = pn > 0
        okv = np.isfinite(v) | ~use
        out = np.bincount(snp[use], weights=(pn * np.where(np.isfinite(v), v, 0.0))[use],
                          minlength=m)
        bad = np.bincount(snp[~okv], minlength=m) > 0
        return np.where(good & ~bad, out, np.nan)
    res = Readout(status=status, log_lik=log_lik, genotype={},
                  n_configs=np.bincount(snp, minlength=m) if W.nnz else np.zeros(m, np.int64))
    for p in qpeople:
        m1, m2 = mix('m1:' + p), mix('m2:' + p)
        res.genotype[p] = (m1, np.maximum(m2 - m1 * m1, 0.0))
    if couple is not None:
        mo, fa = couple
        em, vm = res.genotype[mo]
        ef, vf = res.genotype[fa]
        cv = mix('mf') - em * ef
        em, vm, ef, vf = em.copy(), vm.copy(), ef.copy(), vf.copy()
        if keep_calls:
            for p, (e, v) in ((mo, (em, vm)), (fa, (ef, vf))):
                if p in row and p not in targets:
                    g = G[row[p]]
                    c = np.isfinite(g) & good
                    e[c], v[c] = g[c], 0.0
                    cv[c] = 0.0
        res.mother, res.father, res.mother_var, res.father_var, res.cov = em, ef, vm, vf, cv
        res.par_sum = em + ef
        res.par_var = np.maximum(vm + vf + 2.0 * cv, 0.0)
        for ch in probands:
            res.alleles[ch] = {
                'mother_transmitted': mix('tm:' + ch), 'mother_untransmitted': mix('um:' + ch),
                'father_transmitted': mix('tf:' + ch), 'father_untransmitted': mix('uf:' + ch)}
    res.diagnostics = dict(configs=len(keys), impossible_cells=int((status == 2).sum()),
                           no_map=int((status == 1).sum()), impossible_config_cells=n_imp_cfg,
                           error=float(error), tilt=parent_tilt is not None)
    return res


# ---- weights from stage B, and from the single-locus prior ------------------------------------

def chrom_weights(ct, snp_cm, mix=None):
    """Per-SNP configuration weights from a `ChromTrace` (status 'ok'): (W (m, len(keys))
    sparse, side_post {id: (m,)}, interval (m,) index or -1 where no interval holds the SNP).
    Weights are linear between the two sites of the SNP's interval around it (the chain's
    sites: the interval's ends and knots); a SNP outside every interval (a dropped span, or
    past the chromosome's ends) has no weights.

    mix     the end-error rate rho (per Morgan) of soft evidence (J-3, `_soft`): the chain
            places an event exactly at a breakpoint, but the true position is within the end
            error of it, so a SNP at distance d from a breakpoint between two abutting
            intervals takes weight (1/2) exp(-rho d) from the site on the far side (design
            `J3_soft_evidence_design.md` section 6, point 5), up to the model's reach.  None
            (default): rho of the trace's soft model when it ran with one, else no mixing;
            False: no mixing.  With truncations (edit T) in the model, a called end that one
            pair sees alone also gives a SNP on its lower side, at distance d below the
            caller's minimum length m, the weight s (m - d) of the far side (s the two
            people's switch rates summed: the chance the true end lies beyond d; design 9.4).

    A SNP in a masked region (the trace's diagnostics 'masked_regions'; design section 11)
    between two intervals takes the weights of the two sites on either side of the region,
    linear in its position across the region (the chain crosses the region in one step, so
    this is its posterior there up to the interpolation); in a masked region at a chromosome's
    end, the weights of the nearest site.  `masked_snps` flags them."""
    x = np.asarray(snp_cm, dtype=np.float64)
    m = x.size
    nk = len(ct.keys)
    if ct.status != 'ok' or ct.configs is None:
        return sps.csr_matrix((m, nk)), {}, np.full(m, -1, np.int64)
    pos = np.asarray(ct.pos, float)
    itv = np.asarray(ct.interval)
    K = pos.size
    # interval table
    first = np.r_[True, itv[1:] != itv[:-1]]
    s0 = np.flatnonzero(first)
    s1 = np.r_[s0[1:], K] - 1
    a = np.asarray(ct.interval_start, float)[s0]
    b = np.asarray(ct.interval_end, float)[s0]
    j = np.searchsorted(a, x, side='right') - 1
    jj = np.clip(j, 0, a.size - 1)
    inside = (j >= 0) & (x <= b[jj])
    # the last interval holds its end; a SNP on a shared breakpoint goes to the later one
    k0 = np.empty(m, np.int64)
    k1 = np.empty(m, np.int64)
    t = np.zeros(m)
    if K and (pos[1:] >= pos[:-1]).all():
        # sites sorted along the chromosome (the usual case): one search over all sites,
        # clipped to the SNP's interval, equals the search within the interval
        sel = np.flatnonzero(inside)
        q = jj[sel]
        xs = x[sel]
        u = np.clip(np.searchsorted(pos, xs, side='right') - 1, s0[q], s1[q])
        v = np.minimum(u + 1, s1[q])
        d = pos[v] - pos[u]
        tt = np.where(d > 0, (xs - pos[u]) / np.where(d > 0, d, 1.0), 0.0)
        k0[sel], k1[sel], t[sel] = u, v, np.clip(tt, 0.0, 1.0)
        intervals = ()
    else:
        intervals = np.unique(jj[inside]).tolist()
    for q in intervals:
        sel = np.flatnonzero(inside & (jj == q))
        ps = pos[s0[q]:s1[q] + 1]
        u = np.clip(np.searchsorted(ps, x[sel], side='right') - 1, 0, ps.size - 1)
        v = np.minimum(u + 1, ps.size - 1)
        d = ps[v] - ps[u]
        tt = np.where(d > 0, (x[sel] - ps[u]) / np.where(d > 0, d, 1.0), 0.0)
        k0[sel], k1[sel], t[sel] = s0[q] + u, s0[q] + v, np.clip(tt, 0.0, 1.0)
    # mixing across breakpoints (soft evidence)
    soft = (ct.diagnostics or {}).get('soft') or {}
    reach = float(soft.get('model', {}).get('reach_cm', 0.0))
    if mix is None:
        mix = soft.get('model', {}).get('rho') if soft else None
    if mix is False:
        mix = None
    wl = np.zeros(m)
    wr = np.zeros(m)
    kl = np.zeros(m, np.int64)
    kr = np.zeros(m, np.int64)
    if mix:
        rho = float(mix)
        reach = reach if reach > 0 else 7.0 / rho * 100.0
        abut_l = np.r_[False, np.abs(a[1:] - b[:-1]) < 1e-9]
        abut_r = np.r_[abut_l[1:], False]
        sel = np.flatnonzero(inside)
        q = jj[sel]
        dl = x[sel] - a[q]
        dr = b[q] - x[sel]
        okl = abut_l[q] & (dl <= reach)
        okr = abut_r[q] & (dr <= reach)
        wl[sel[okl]] = 0.5 * np.exp(-rho * dl[okl] / 100.0)
        kl[sel[okl]] = s1[q[okl] - 1]
        wr[sel[okr]] = 0.5 * np.exp(-rho * dr[okr] / 100.0)
        kr[sel[okr]] = s0[q[okr] + 1]
        model = soft.get('model', {})
        ends = soft.get('ends') or []
        if 'T' in str(model.get('edits', '')) and ends:
            s_ = 2.0 * float(model.get('switch_rate', 0.0))
            mm = float(model.get('min_cm', 0.0))
            ex = np.array([e[0] for e in ends])
            elow = np.array([e[2] if e[1] == 1 else 0 for e in ends])

            def low_at(xb):
                """The lower side of the lone called end at xb (0: none)."""
                i = np.clip(np.searchsorted(ex, xb), 0, ex.size - 1)
                return np.where(np.abs(ex[i] - xb) < 1e-9, elow[i], 0)

            # left boundary a[q], lower side right (the SNP's side): weight from the left
            tl = abut_l[q] & (low_at(a[q]) == 1) & (dl < mm)
            wl[sel[tl]] += s_ * (mm - dl[tl]) / 100.0
            kl[sel[tl]] = s1[q[tl] - 1]
            tr_ = abut_r[q] & (low_at(b[q]) == -1) & (dr < mm)
            wr[sel[tr_]] += s_ * (mm - dr[tr_]) / 100.0
            kr[sel[tr_]] = s0[q[tr_] + 1]
            tot = wl + wr
            big = tot > 1.0
            wl[big] /= tot[big]
            wr[big] /= tot[big]
    # SNPs in masked regions: the sites on either side of the region
    msk = _in_masked(ct, x) & ~inside
    for i in np.flatnonzero(msk).tolist():
        lo_, hi_ = _masked_span(ct, x[i])
        ql = np.flatnonzero(np.abs(b - lo_) < 1e-9)
        qr = np.flatnonzero(np.abs(a - hi_) < 1e-9)
        if ql.size and qr.size:
            k0[i], k1[i] = s1[ql[0]], s0[qr[0]]
            t[i] = min(1.0, max(0.0, (x[i] - lo_) / (hi_ - lo_))) if hi_ > lo_ else 0.0
        elif ql.size and ql[0] == a.size - 1:
            k0[i] = k1[i] = s1[ql[0]]
            t[i] = 0.0
        elif qr.size and qr[0] == 0:
            k0[i] = k1[i] = s0[qr[0]]
            t[i] = 0.0
        else:
            msk[i] = False                    # next to a dropped span: no weights
    W = _site_mix(ct.configs, K, np.flatnonzero(inside | msk), k0, k1, t, kl, kr, wl, wr,
                  (m, nk))
    sp_ = {}
    for pid in (ct.side_coded or []):
        lp = (ct.label_post or {}).get(pid)
        if lp is None:
            continue
        lp = np.asarray(lp, float)
        v = np.full(m, 0.5)
        on = inside | msk
        v[on] = (1.0 - t[on]) * lp[k0[on]] + t[on] * lp[k1[on]]
        sp_[pid] = v
    return W, sp_, np.where(inside, jj, -1)


def _site_mix(configs, K, snps, k0, k1, t, kl, kr, wl, wr, shape):
    """`chrom_weights`' sparse weights: SNP i takes the configurations of up to four sites
    (k0, k1 linear in t, and the far sides kl, kr of soft evidence with weights wl, wr), each
    scaled by its weight; sites with weight <= 0 are skipped.  Entries are laid out SNP by
    SNP, site by site in that order, then each site's configurations in order, and duplicate
    (SNP, configuration) entries are summed by scipy as before."""
    nk = shape[1]
    if snps.size == 0 or K == 0:
        return sps.csr_matrix(shape)
    ix = [np.asarray(configs[k][0], np.int64) for k in range(K)]
    ww = [np.asarray(configs[k][1], np.float64) for k in range(K)]
    L = np.array([a.size for a in ix], np.int64)
    off = np.r_[0, np.cumsum(L)[:-1]]
    IX = np.concatenate(ix) if L.sum() else np.zeros(0, np.int64)
    WW = np.concatenate(ww) if L.sum() else np.zeros(0)
    wn = 1.0 - wl[snps] - wr[snps]
    ts = t[snps]
    S = np.stack([k0[snps], k1[snps], kl[snps], kr[snps]], axis=1).ravel()
    WT = np.stack([wn * (1.0 - ts), wn * ts, wl[snps], wr[snps]], axis=1).ravel()
    keep = ~(WT <= 0)
    es, ew = S[keep], WT[keep]
    er = np.repeat(snps, 4)[keep]
    lens = L[es]
    tot = int(lens.sum())
    rep = np.repeat(np.arange(es.size), lens)
    gi = np.repeat(off[es] - (np.cumsum(lens) - lens), lens) + np.arange(tot)
    W = sps.csr_matrix((ew[rep] * WW[gi], (er[rep], IX[gi])), shape=(shape[0], nk))
    W.sum_duplicates()
    return W


def _masked_regions(ct):
    return [tuple(map(float, x)) for x in ((ct.diagnostics or {}).get('masked_regions') or [])]


def _in_masked(ct, x):
    mr = _masked_regions(ct)
    x = np.asarray(x, float)
    out = np.zeros(x.shape, bool)
    for lo, hi in mr:
        out |= (x >= lo) & (x <= hi)
    return out


def _masked_span(ct, x):
    for lo, hi in _masked_regions(ct):
        if lo <= x <= hi:
            return lo, hi
    return None


def masked_snps(ct, snp_cm):
    """(m,) bool: SNPs (sex-averaged cM) inside a masked region of the trace (design
    `J3_soft_evidence_design.md` section 11): nothing was observed there; `chrom_weights`
    gives them the chain's posterior across the region.  A SNP on a region's edge counts as
    inside."""
    return _in_masked(ct, snp_cm)


def read_chrom(ct, snp_cm, ids, G, f, mix=None, **kw):
    """`read_configs` on a `ChromTrace` (stage B on one chromosome) at SNPs `snp_cm`
    (sex-averaged cM of the SNPs, the map stage B ran on); `mix` as `chrom_weights`; other
    keywords as `read_configs` (side_post comes from the trace)."""
    W, side_post, _ = chrom_weights(ct, snp_cm, mix)
    if ct.side_coded and 'side_post' not in kw:
        kw['side_post'] = side_post
    rd = read_configs(ct.keys or [], W, ids, G, f, **kw)
    rd.masked = masked_snps(ct, snp_cm)
    return rd


def single_locus_weights(cp, ids, codes, *, max_states=200000, max_steps=5_000_000):
    """The single-locus prior as configuration weights: every state of the compiled pedigree
    `cp` compatible with the pair codes (rows of `codes`, `PairObservation` order; -1 leaves a
    pair unconstrained) has the same prior weight (Mendelian inheritance at one locus, no
    linkage; no links or fixed bits).  `ids` (person id of each input node of the compile).

    codes   (r, n_pairs) distinct code rows
    Returns (keys, W (r, len(keys)) sparse, normalized per row).  Index rows of W by each
    SNP's code row to get per-SNP weights.  With only the nuclear family's pairs constrained,
    the readout of these weights is `snipar_lin` with the exact Mendelian prior (design
    2.4)."""
    from ._states import StateSpace, LimitExceeded
    from ._trace import _config_key
    if cp.links:
        raise ValueError('single_locus_weights: links are not supported')
    sp = StateSpace(cp)
    gid = [str(x) for x in ids]
    ids_obs = [gid[int(cp.nodes[v])] for v in cp.observed.tolist()]
    tids = [gid[int(cp.nodes[v])] for v in cp.targets.tolist()]
    codes = np.atleast_2d(np.asarray(codes, dtype=np.int64))
    keys, kidx = [], {}
    rows, cols, vals = [], [], []
    for r in range(codes.shape[0]):
        P, _, stopped = sp.start(codes[r], cap=max_states, max_steps=max_steps)
        if stopped is not None:
            raise LimitExceeded('live' if stopped == 'cap' else 'steps',
                                'single-locus enumeration')
        if P.shape[0] == 0:
            continue
        parts, _, w = sp.configurations(P, np.ones(P.shape[0]))
        w = w / w.sum()
        acc = {}
        for p, wt in zip(parts, w.tolist()):
            key = _config_key(p, cp, ids_obs, tids)
            q = kidx.get(key)
            if q is None:
                q = kidx[key] = len(keys)
                keys.append(key)
            acc[q] = acc.get(q, 0.0) + wt
        for q, wt in acc.items():
            rows.append(r)
            cols.append(q)
            vals.append(wt)
    W = sps.csr_matrix((vals, (rows, cols)), shape=(codes.shape[0], len(keys)))
    return keys, W
