#!/usr/bin/env python3
r"""Guan et al. (2025, Nat Genet 57:1044) family-GWAS simulations replicated with popstatgensim
and falconer.fgwas, and the same designs scored with our parental imputations.

Populations (`--pop`), all on unlinked sites (popstatgensim `GenomeMap.unlinked_sites`, as
Guan et al.'s blocks of one site), founders from Balding-Nichols islands at `--fst`, mating
within islands, one generation of couples with exactly two children each:

    sib       K = 2 islands, ancestral frequency 0.5 at every site, F couples per island; both
              children kept in 10% of families, one in 90% (Guan et al. Figs 2 and 4, Extended
              Data Fig. 3; F = 20,000 there)
    sibonly   the same population, both children of every family (Extended Data Fig. 4)
    po        the same population; in 10% of families one child and one parent (mother or
              father, alternately) kept, one child in 90%: the one-parent case (SI 2.1.2)
    k100      K = 100 islands, ancestral minor allele frequencies with density 1/f on
              [0.05, 0.5], F couples per island, 10% sib pairs (Fig. 3; F = 1,000 there)
    ped       the comparison population: K = 2 islands, 4 generations of Poisson families,
              a random 20%, 35% and 60% of the last three generations genotyped, so trios,
              one-parent families, sibships, relatives-only and lone probands all occur

Phenotypes: 'strat' (all populations): y = mu_k + e with the island means mu_k explaining half
the variance (K = 2: mu = +-1; K = 100: mu_k ~ N(0, 1)) and e ~ N(0, 1), no genetic effect, so
any departure from the null is stratification bias (Guan et al.'s setup).  For `ped` also
'ige' (random mating, --fst 0): y = sum_j (delta_j g_j + eta_j g_par,j + gamma_j g_gp,j) + e
with independent effects at every site of variance 0.2 / m (direct), 0.1 / (2 m) (parental,
per parent) and 0.2 / (4 m) (grandparental, per grandparent) and e of variance 0.5; the
weighted regression of each estimator's delta_hat on (delta, eta, gamma) over the sites gives
its slope on the direct effect (1 if unbiased) and its leakage of indirect effects (0).

Estimators (falconer.fgwas; the sibship variance component by REML throughout, as snipar):
population (standard GWAS), sib_difference, robust and nt (NT groups from the true IBD states
and the genotyped parents; transmitted alleles from the true phase), young and unified with the
parents from:
    true          the simulator's parents (oracle)
    snipar        falconer.fam_impute 'snipar' (snipar fork, true IBD, unphased)
    phased        snipar's phased imputation with perfect phase and IBD (Guan et al. Fig. 1c),
                  from the simulator's haplotype origins (`phased_oracle`; fam_impute's phased
                  snipar matches haplotypes in windows, which unlinked sites do not have)
    snipar_rel    'snipar_rel' (the exact Mendelian prior from relatives, D-0074)
                  (neither covers a proband with both parents genotyped: in 'ped', 'young'
                  leaves the children of trios out and 'unified' fills their parents with
                  g/2 + f; 'guan' and 'best' observe them)
    guan          'ped' only: observed, snipar (first-degree relatives only) and linear for the
                  rest: what Guan et al. recommend
    best          'ped' only: falconer's default cascade (observed, snipar_rel, glaive, ...,
                  uaf_pop): relatives of any degree
    glaive        'ped' only: glaive for every proband with a genotyped relative
    best_pc       'best' with fam_impute's PC mean (10 PCs at most): lone probands get uaf_pc
                  (the PC-predicted frequency) in place of g/2 + f, so 'unified' adds them with
                  a structure-aware linear imputation
    pc_cascade    'ped' only: observed, snipar_pc, glaive:mean=pc, uaf_pc (the PC mean for every
                  method that can use it; it predates snipar_rel:mean=pc, D-0112)
and, for `po`, 'robust_snipar': snipar's robust_est regression in the parent groups
(y ~ g + g_obs + t, the coefficient on g; see falconer.fgwas) in place of Table 1's.  'young'
uses rows whose imputation is not linear in the proband alone; 'unified' adds everyone else with
g/2 + f per parent.

Metrics per estimator (one tidy row each): n, the variance components, mean Z^2 and the
nonsampling variance with jackknife SEs (fgwas.bias_summary; Guan et al. Eq. 2), the
trio-equivalent N_eff (harmonic mean over SNPs of fgwas.trio_equivalent_neff) and the a-priori
Model 1 value from the imputation's theta_perp (falconer.fam_impute.neff.pooled_m1), the mean sampling variance
(for the relative effective sample size against sib-difference), and for 'ige' the slopes.  The
fit's N_eff columns (fgwas.NEFF_COLUMNS: neff_dir, neff_ntc, neff_pop, neff_dir_pred,
neff_dir_tan) as medians and harmonic means over SNPs (`<col>_med`, `<col>_harm`), and the
predicted-vs-realized check: `pred_ratio_med` (median over SNPs of neff_dir / neff_dir_pred,
the prediction at the fitted sibling correlation `r_fitted` from each row's theta_perp and, for
Model 2, Omega~), `pred_ratio_harm` (ratio of the harmonic means) and `pred_r0` (the design
value at r = 0).

Usage (popstatgensim from PSGS_SRC):

    S=gwas/bench/guan2025.py
    python3 $S run --pop sib --fst 0.01 --couples 20000 --m 5000 --seed 1 --work W --threads 4
    python3 $S report --work W            # -> W/guan2025_summary.md and figures

Simulated data only."""
import argparse
import glob
import json
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
_LUT = np.array([2.0, np.nan, 1.0, 0.0], dtype=np.float32)


def _psgs():
    src = os.environ.get('PSGS_SRC')
    if src and src not in sys.path:
        sys.path.insert(0, src)
    import popstatgensim  # noqa: F401


def unpack(packed, n):
    out = np.empty((n, packed.shape[0]), dtype=np.float32)
    rows = np.arange(n)
    shift = (2 * (rows % 4)).astype(np.uint8)
    for a in range(0, packed.shape[0], 2048):
        b = packed[a:a + 2048][:, rows // 4]
        out[:, a:a + 2048] = _LUT[(b >> shift) & 3].T
    return out


# ---- simulation -------------------------------------------------------------------------------

def simulate(a, log):
    _psgs()
    import popstatgensim as psg
    from popstatgensim.cohort import Cohort
    from popstatgensim.cohort.famimpute import fam_impute_input
    m, F, seed = a.m, a.couples, a.seed
    rng = np.random.default_rng(seed + 101)
    if a.pop == 'k100':
        K, afs = 100, ('neutral', 0.05)
    else:
        K, afs = 2, np.full(m, 0.5)
    t0 = time.time()
    if a.pop == 'ped':
        nper = a.couples
        pop = psg.Population(
            genome=psg.GenomeMap.unlinked_sites(m),
            founders=psg.founders.Structured.islands(K, n=nper, fst=a.fst, afs=('uniform', 0.05, 0.95)),
            structure=psg.Structure.islands(K, n=nper, m=0.0),
            mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=seed,
            keep_genotypes='all', storage_options={'track_origin': True})
        pop.run(4)
    else:
        nper = 2 * F
        pop = psg.Population(
            genome=psg.GenomeMap.unlinked_sites(m),
            founders=psg.founders.Structured.islands(K, n=nper, fst=a.fst, afs=afs),
            structure=psg.Structure.islands(K, n=nper, m=0.0),
            mating=psg.Mating(offspring=psg.Offspring.pmf(np.array([0.0, 0.0, 1.0]))), seed=seed,
            keep_genotypes='all', storage_options={'track_origin': True})
        pop.run(1)
    ind = pop.individuals
    gen = np.asarray(ind.generation)
    mo_all, fa_all = np.asarray(ind.mother), np.asarray(ind.father)
    deme_all = np.asarray(ind.deme)
    G_last = int(gen.max())
    log('population: %d individuals, %d generations, %.0f s' % (gen.size, G_last + 1, time.time() - t0))
    if a.pop == 'ped':
        frac = (0.2, 0.35, 0.6)
        idx = np.sort(np.concatenate([np.flatnonzero((gen == G_last - 2 + i) & (rng.random(gen.size) < f))
                                      for i, f in enumerate(frac)]))
        pheno = np.isin(gen[idx], (G_last - 1, G_last))       # phenotyped: last two generations
    else:
        kids = np.flatnonzero(gen == 1)
        cpl, inv = np.unique(mo_all[kids], return_inverse=True)
        nc = cpl.size
        first = np.zeros(kids.size, dtype=bool)
        first[np.unique(inv, return_index=True)[1]] = True     # one child per couple
        if a.pop == 'sibonly':
            keep_kids = kids
            extra = np.zeros(0, dtype=np.int64)
        else:
            sel = rng.random(nc) < 0.10                        # the 10% of families
            if a.pop in ('sib', 'k100'):
                keep_kids = kids[first | sel[inv]]
                extra = np.zeros(0, dtype=np.int64)
            else:                                              # po
                keep_kids = kids[first]
                c_of = inv[first]
                fam_sel = sel[c_of]
                which = rng.integers(0, 2, keep_kids.size)    # 0 mother, 1 father
                extra = np.where(which == 0, mo_all[keep_kids], fa_all[keep_kids])[fam_sel]
        idx = np.sort(np.concatenate([keep_kids, extra]))
        pheno = gen[idx] == 1
    cohort = Cohort(pop, idx)
    inp = fam_impute_input(cohort, window=1 if a.pop != 'ped' else 3)
    packed, n = inp.geno
    deme = deme_all[idx]
    # phenotypes
    if K == 2:
        mu = np.where(deme == 0, 1.0, -1.0)
    else:
        mu = np.random.default_rng(seed + 7).standard_normal(K)[deme]
    y = mu + rng.standard_normal(n)
    y[~pheno] = np.nan
    out = dict(pop=pop, cohort=cohort, inp=inp, packed=packed, n=n, idx=idx, deme=deme,
               y_strat=y, pheno=pheno, mo=mo_all[idx], fa=fa_all[idx], gen=gen[idx])
    if a.pop == 'ped' and a.fst == 0:
        out['y_ige'], out['effects'] = ige_phenotype(pop, idx, inp, pheno, m, seed, log)
    log('cohort: %d genotyped, %d phenotyped, %.0f s' % (n, int(pheno.sum()), time.time() - t0))
    return out


def ige_phenotype(pop, idx, inp, pheno, m, seed, log):
    """Direct, parental and grandparental effects at every site (module docstring)."""
    rng = np.random.default_rng(seed + 31)
    d = rng.normal(0, np.sqrt(0.2 / m), m)
    e = rng.normal(0, np.sqrt(0.1 / (2 * m)), m)
    c = rng.normal(0, np.sqrt(0.2 / (4 * m)), m)
    ind = pop.individuals
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    sites = inp.sites

    def geno(ix):
        out = np.full((ix.size, m), np.nan)
        ok = ix >= 0
        if ok.any():
            h = pop.genome.haplotypes(ix[ok], sites)
            out[ok] = h.sum(axis=1)
        return out

    g = geno(idx)
    pm, pf = mo[idx], fa[idx]
    gpar = geno(pm) + geno(pf)
    gp_ix = [np.where(p >= 0, q[np.maximum(p, 0)], -1) for p in (pm, pf) for q in (mo, fa)]
    ggp = sum(geno(ix) for ix in gp_ix)
    y = g @ d + gpar @ e + ggp @ c
    y = y + rng.normal(0, np.sqrt(0.5), y.size)
    y[~pheno | ~np.isfinite(y)] = np.nan
    log('ige phenotype: %d with all four grandparents' % int(np.isfinite(y).sum()))
    return y, dict(direct=d, parental=e, grandparental=c)


# ---- groups and imputations ---------------------------------------------------------------------

def pair_states(inp, pairs, m):
    """(P, m) IBD states of the pairs from the true segments (-1 where no segment covers a site)."""
    r1, r2, ch, s0, s1, v = (np.asarray(x) for x in inp.true_ibd(pairs).arrays())
    pos = np.asarray(inp.pos, dtype=np.int64)
    chrom = np.asarray(inp.chrom).astype(str)
    labs, cs = np.unique(np.concatenate([chrom, ch.astype(str)]), return_inverse=True)
    c_site, c_seg = cs[:m].astype(np.int64), cs[m:].astype(np.int64)
    key = c_site << 40 | pos
    order = np.argsort(key, kind='stable')
    ks = key[order]
    lo = np.searchsorted(ks, c_seg << 40 | s0.astype(np.int64), 'left')
    hi = np.searchsorted(ks, c_seg << 40 | s1.astype(np.int64), 'right')
    n_ = int(max(pairs.max(), r1.max(), r2.max())) + 1 if len(pairs) else 1
    pk = pairs[:, 0].astype(np.int64) * n_ + pairs[:, 1]
    po = np.argsort(pk)
    sk = r1.astype(np.int64) * n_ + r2
    j = np.searchsorted(pk[po], sk)
    j = np.minimum(j, len(pk) - 1)
    ok = (pk[po][j] == sk) & (hi > lo)
    k, lo, hi, v = po[j][ok], lo[ok], hi[ok], v[ok]
    ln = hi - lo
    seg = np.repeat(np.arange(k.size), ln)
    off = np.arange(seg.size) - np.repeat(np.cumsum(ln) - ln, ln)
    st = np.full((len(pairs), m), -1, dtype=np.int8)
    st[k[seg], order[lo[seg] + off]] = v[seg]
    return st


def full_sib_pairs(sim):
    mo, fa = sim['mo'], sim['fa']
    ok = (mo >= 0) & (fa >= 0)
    rows = np.flatnonzero(ok)
    keyv = mo[rows] * 10 ** 9 + fa[rows]
    order = np.argsort(keyv, kind='stable')
    pairs = []
    for a in range(len(order) - 1):
        i, j = rows[order[a]], rows[order[a + 1]]
        if keyv[order[a]] == keyv[order[a + 1]]:
            pairs.append((i, j))
    # keep each individual in at most one pair (nt_groups' rule)
    used, out = set(), []
    for i, j in pairs:
        if i not in used and j not in used:
            out.append((i, j))
            used.update((i, j))
    return np.asarray(out, dtype=np.int64).reshape(-1, 2)


def genotyped_parents(sim):
    """(n, 2) parent status [mother, father] (0 genotyped, -1 not) and the parents' rows."""
    pos = {int(g): r for r, g in enumerate(sim['idx'])}
    mrow = np.array([pos.get(int(x), -1) for x in sim['mo']])
    frow = np.array([pos.get(int(x), -1) for x in sim['fa']])
    st = np.where(np.column_stack([mrow, frow]) >= 0, 0, -1).astype(np.int8)
    return st, mrow, frow


def family_labels(sim):
    """Sibship labels: full sibs share their couple's label; others alone."""
    mo, fa = sim['mo'], sim['fa']
    lab = np.full(sim['n'], -1, dtype=np.int64)
    ok = (mo >= 0) & (fa >= 0)
    _, inv = np.unique(mo[ok] * 10 ** 9 + fa[ok], return_inverse=True)
    lab[ok] = inv.reshape(-1)
    return lab


def phased_oracle(sim, pairs, ibd, st_obs, trans, G, f):
    """Snipar's phased imputation with perfect phase and IBD, computed from the simulator's
    haplotype origins (unlinked sites leave snipar's haplotype matching nothing to match).
    Sib pairs without a genotyped parent: IBD0 g1 + g2, IBD1 g1 + (g2 - a) + f with a the shared
    allele, IBD2 g1 + 2 f.  A child with one genotyped parent: the observed parent's genotype and
    (g - t) + f for the other, t the allele the observed parent transmitted.  theta_perp is
    1 - (unknown parental alleles) / 2 averaged over SNPs (falconer.fam_impute._profile's v
    table: IBD1 and one parent 1/2, IBD0 1, IBD2 0)."""
    n, m = G.shape
    S = np.full((n, m), np.nan, dtype=np.float32)
    mo = np.full((n, m), np.nan, dtype=np.float32)
    fa = np.full((n, m), np.nan, dtype=np.float32)
    unk = np.full((n, m), np.nan)
    nopar = (st_obs < 0).all(axis=1)
    keep = nopar[pairs[:, 0]] & nopar[pairs[:, 1]] if pairs.size else np.zeros(0, bool)
    if keep.any():
        pr = pairs[keep]
        st = ibd[keep]
        rows = np.unique(pr.ravel())
        gid = np.asarray(sim['idx'])[rows]
        org = sim['pop'].genome.origin(gid, sim['inp'].sites)
        hap = sim['pop'].genome.haplotypes(gid, sim['inp'].sites).astype(np.float32)
        loc = {int(r): k for k, r in enumerate(rows)}
        for (i, j), s_ in zip(pr, st):
            a_, b_ = loc[int(i)], loc[int(j)]
            mat = org[a_, 0] == org[b_, 0]
            shared = np.where(mat, hap[a_, 0], hap[a_, 1])
            for r, o in ((i, j), (j, i)):
                S[r] = np.where(s_ == 0, G[r] + G[o],
                                np.where(s_ == 1, G[r] + G[o] - shared + f, G[r] + 2 * f))
                unk[r] = np.where(s_ == 0, 0.0, np.where(s_ == 1, 1.0, 2.0))
    one = (st_obs == 0).sum(axis=1) == 1
    if one.any():
        r = np.flatnonzero(one)
        obs_is_mo = st_obs[r, 0] == 0
        prow = np.where(obs_is_mo, sim['mrow'][r], sim['frow'][r])
        g_obs = G[prow]
        g_mis = (G[r] - trans[r]) + f
        mo[r] = np.where(obs_is_mo[:, None], g_obs, g_mis)
        fa[r] = np.where(obs_is_mo[:, None], g_mis, g_obs)
        S[r] = mo[r] + fa[r]
        unk[r] = 1.0
    rel = np.isfinite(S).all(axis=1)
    tp = np.where(rel, 1.0 - np.nanmean(np.where(np.isfinite(unk), unk, np.nan), axis=1) / 2, 0.0)
    # Omega~ (pp, pm, mm) for Model 2: one parent observed, the other from phase (neff.OMEGA);
    # sib-pair rows have no per-parent values (Model 2 fills both with g/2 + f: Omega~ 0)
    om = np.zeros((n, 3))
    if one.any():
        om[r] = np.where(obs_is_mo[:, None], [0.25, -0.25, 0.75], [0.75, -0.25, 0.25])
    st = np.where(rel[:, None], 1, -1).repeat(2, 1).astype(np.int8)
    return dict(par_sum=S, mother=mo if one.any() else None, father=fa if one.any() else None,
                related=rel, parent_status=st, theta_perp=tp, omega=om, pair_only=not one.any())


def impute(sim, key, threads, log, phased=False, pc=False, sites=None, pcs=None):
    import falconer.fam_impute as fi
    inp = sim['inp']
    kw = dict(chrom=inp.chrom, pos=inp.pos, cm=inp.cm, n_threads=threads)
    if pc:
        kw.update(mean='pc', mean_options={'max_pcs': 10})
        if pcs is not None:
            kw['pcs'] = pcs
    if sites is not None:
        kw['sites'] = sites
    if key not in ('observed', 'uaf_pop') and key != 'glaive':
        kw['ibd'] = inp.true_ibd().arrays()
    if phased:
        h = sim['pop'].genome.haplotypes(sim['cohort'].idx, inp.sites)
        kw['phased'] = np.ascontiguousarray(np.transpose(h, (0, 2, 1)))
    t = time.time()
    res = fi.impute((sim['packed'], sim['n']), inp.fam, key, per_parent=True, **kw)
    log('impute %-28s %.1f s  sources %s' % (key if isinstance(key, str) else '>'.join(key),
                                            time.time() - t,
                                            dict(zip(*np.unique(np.asarray(res.source).astype(str),
                                                                return_counts=True)))))
    return res


# ---- the fits -------------------------------------------------------------------------------------

def fit_halves(fgwas, G, y, fam, kw, U):
    """fgwas.fit with leave-half-out PCs: even SNPs with U[0] (from the odd SNPs), odd SNPs with
    U[1]; the per-SNP outputs stitched together (variance components from the first fit)."""
    from types import SimpleNamespace
    m = G.shape[1]
    ev = np.arange(m) % 2 == 0
    r0 = fgwas.fit(G, y, U[0], family=fam, **kw)
    r1 = fgwas.fit(G, y, U[1], family=fam, **kw)
    out = SimpleNamespace(n=r0.n, varcomp=r0.varcomp, individuals=r0.individuals,
                          diagnostics=r0.diagnostics)
    for k in ('beta', 'se', 'neff', 'beta_population', 'se_population') + fgwas.NEFF_COLUMNS:
        a0, a1 = getattr(r0, k, None), getattr(r1, k, None)
        setattr(out, k, None if a0 is None else np.where(ev, a0, a1))
    return out


def run(a):
    from falconer import fgwas
    os.makedirs(a.work, exist_ok=True)
    tag = '%s_fst%g_s%d' % (a.pop, a.fst, a.seed)
    logf = open(os.path.join(a.work, tag + '.log'), 'w')

    def log(s):
        line = '[%s] %s' % (time.strftime('%H:%M:%S'), s)
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    log('args %s' % vars(a))
    sim = simulate(a, log)
    n, m = sim['n'], a.m
    packed = sim['packed']
    geno = (packed, n)
    fam = family_labels(sim)
    st_obs, mrow, frow = genotyped_parents(sim)
    pairs = full_sib_pairs(sim)
    ibd = pair_states(sim['inp'], pairs, m) if pairs.size else np.zeros((0, m), np.int8)
    grp = fgwas.nt_groups(n, m, parent_status=st_obs, sib_pairs=pairs, ibd_state=ibd)
    log('sib pairs %d, one-parent %d, trios %d' % (len(pairs), int((st_obs == 0).sum(1).__eq__(1).sum()),
                                                  int((st_obs == 0).all(1).sum())))
    h = sim['pop'].genome.haplotypes(sim['cohort'].idx, sim['inp'].sites)   # [:, 0] maternal
    trans = np.where(st_obs[:, 1:2] == 0, h[:, 1], h[:, 0]).astype(np.float32)
    del h
    truth = sim['inp'].true_parent_sum().astype(np.float32)
    rows_out = []

    def emit(pheno, est, metric, value):
        rows_out.append(dict(pop=a.pop, fst=a.fst, seed=a.seed, couples=a.couples, m=m,
                             pheno=pheno, estimator=est, metric=metric,
                             value=float(value) if value is not None else np.nan))

    # imputations: per-parent dosages, status, related, theta_perp per row
    imps = {}

    def add_imp(label, res):
        imps[label] = fgwas.parents_from_fam_impute(res, n)     # with theta_perp and omega

    G = unpack(packed, n)
    # oracle parents for the probands that have a genotyped first-degree relative (or all, ped)
    rel_true = (grp != 0).any(axis=1) | (st_obs == 0).any(axis=1)
    if a.pop == 'ped':
        rel_true = np.isfinite(truth).all(axis=1)
    S_true = np.where(rel_true[:, None], truth, np.nan).astype(np.float32)
    imps['true'] = dict(par_sum=S_true, related=rel_true,
                        parent_status=np.where(rel_true[:, None], 0, -1).repeat(2, 1).astype(np.int8),
                        theta_perp=np.where(rel_true, 1.0, 0.0))
    keys = [('snipar', 'snipar', False), ('snipar_rel', 'snipar_rel', False), ('best_pc', 'best', True)]
    if a.pop == 'ped':
        keys += [('guan', ['observed', 'snipar', 'uaf_pop'], False), ('best', 'best', False),
                 ('glaive', ['observed', 'glaive', 'uaf_pop'], False),
                 ('pc_cascade', ['observed', 'snipar_pc', 'glaive:mean=pc', 'uaf_pc'], True)]
    # leave-half-out PCs, for the PC covariates and the PC mean of the imputations alike
    from falconer import pca
    t = time.time()
    k_pc = 99 if a.pop == 'k100' else 10
    sim['U'] = [np.asarray(pca.pca((np.ascontiguousarray(packed[h::2]), n), k=k_pc,
                                   n_threads=a.threads).vectors) for h in (1, 0)]
    log('PCA: %d PCs from each half of the SNPs, %.0f s' % (k_pc, time.time() - t))

    def impute_pc_halves(key):
        """A PC-mean imputation whose PCs never contain the imputed SNP: even SNPs with the
        PCs of the odd ones and vice versa (fam_impute's own PC mean would use all SNPs)."""
        out = None
        tps = []
        for h in (0, 1):
            cols = np.arange(h, m, 2)
            res = impute(sim, key, a.threads, log, pc=True, sites=cols, pcs=sim['U'][h][:, :10])
            d = fgwas.parents_from_fam_impute(res, n)
            if out is None:
                out = {k_: (None if v is None else (np.full((n, m), np.nan, np.float32)
                                                    if np.ndim(v) == 2 and np.shape(v)[1] == cols.size
                                                    else v)) for k_, v in d.items()}
            for k_ in ('par_sum', 'mother', 'father'):
                if d.get(k_) is not None:
                    out[k_][:, cols] = d[k_]
            tp = np.full(n, np.nan)
            tp[np.asarray(res.individuals)] = np.asarray(res.theta_perp)[np.asarray(res.target)]
            tps.append(tp)
        out['theta_perp'] = np.nanmean(np.column_stack(tps), axis=1)
        return out

    for label, key, pc in keys:
        try:
            if pc:
                imps[label] = impute_pc_halves(key)
            else:
                add_imp(label, impute(sim, key, a.threads, log, pc=pc))
        except Exception as e:                                       # noqa: BLE001
            log('impute %s ERROR %r' % (label, e))
            log(traceback.format_exc(limit=4))
    if a.pop != 'ped':
        from falconer.grm import allele_freq
        sim['mrow'], sim['frow'] = mrow, frow
        imps['phased'] = phased_oracle(sim, pairs, ibd, st_obs, trans, G,
                                       allele_freq((packed, n))[0].astype(np.float32))
    phenos = [('strat', sim['y_strat'])]
    if 'y_ige' in sim:
        phenos.append(('ige', sim['y_ige']))
    for pname, y in phenos:
        fits = [('population', dict(design='population')),
                ('sib_difference', dict(design='sib_difference')) if len(pairs) else None,
                ('robust', dict(design='robust', nt_group=grp, transmitted=trans,
                                mother=imps.get('snipar', {}).get('mother'),
                                father=imps.get('snipar', {}).get('father'))),
                ]
        if imps.get('snipar', {}).get('mother') is not None:
            fits.append(('nt', dict(design='nt', nt_group=grp, mother=imps['snipar']['mother'],
                                    father=imps['snipar']['father'])))
        if a.pop == 'po' and imps.get('snipar', {}).get('mother') is not None:
            # snipar's robust_est in the parent groups: y ~ g + g_obs + t (coefficient on g),
            # i.e. the 'nt' regression with the unobserved parent replaced by t
            pg = (grp == fgwas.NT_PATERNAL) | (grp == fgwas.NT_MATERNAL)
            mo_ = np.where(grp == fgwas.NT_PATERNAL, trans, imps['snipar']['mother'])
            fa_ = np.where(grp == fgwas.NT_MATERNAL, trans, imps['snipar']['father'])
            fits.append(('robust_snipar', dict(design='nt', nt_group=np.where(pg, grp, 0),
                                               mother=mo_.astype(np.float32),
                                               father=fa_.astype(np.float32))))
        for lab, d in imps.items():
            for design in ('young', 'unified'):
                kw = dict(design=design, par_sum=d['par_sum'], related=d['related'],
                          parent_status=d['parent_status'], theta_perp=d.get('theta_perp'))
                fits.append(('%s[%s]' % (design, lab), kw))
                if a.pop in ('po', 'ped') and d.get('mother') is not None and lab != 'true':
                    fits.append(('%s2[%s]' % (design, lab),
                                 dict(design=design, mother=d['mother'], father=d['father'],
                                      related=d['related'], parent_status=d['parent_status'],
                                      theta_perp=d.get('theta_perp'), omega=d.get('omega'),
                                      parsum=False)))
        # PCs as covariates: standard GWAS (Guan et al. Fig. 3) and the unified estimator, whose
        # singletons then inform delta + alpha within ancestry (see the module docstring).
        # Leave-half-out PCs (the LOCO analogue for unlinked sites): SNPs of even index are tested
        # with PCs from the odd ones and vice versa.  PCs that contain the tested SNP carry its
        # Mendelian noise, which then predicts the residual ancestry effect and biases every
        # within-family estimator when n >> m (mean Z^2 ~10 with true parents in a pilot).
        U = sim['U']                      # U[0] from odd SNPs (tests even), U[1] from even
        for kk in ((20, 50, 99) if a.pop == 'k100' else (10,)):
            fits.append(('population_pc%d' % kk, dict(design='population', X=kk)))
        kk = U[0].shape[1]
        for lab in ('true', 'snipar', 'phased', 'best', 'best_pc', 'guan', 'pc_cascade'):
            if lab in imps:
                d = imps[lab]
                fits.append(('unified_pc%d[%s]' % (kk, lab),
                             dict(design='unified', X=kk, par_sum=d['par_sum'], related=d['related'],
                                  parent_status=d['parent_status'], theta_perp=d.get('theta_perp'))))
        for est, kw in filter(None, fits):
            t = time.time()
            kw = dict(kw)
            X = kw.pop('X', None)
            try:
                if X is None:
                    r = fgwas.fit(G, y, None, family=fam, **kw)
                else:
                    r = fit_halves(fgwas, G, y, fam, kw, [u[:, :X] for u in sim['U']])
            except Exception as e:                                   # noqa: BLE001
                log('fit %-24s ERROR %r' % (est, e))
                log(traceback.format_exc(limit=4))
                continue
            b = fgwas.bias_summary(r.beta, r.se)
            for k_, v_ in b.items():
                emit(pname, est, k_, v_)
            emit(pname, est, 'n', r.n)
            emit(pname, est, 'sigma2_s', r.varcomp['sigma2_s'])
            emit(pname, est, 'sigma2_e', r.varcomp['sigma2_e'])
            ok = np.isfinite(r.se)
            emit(pname, est, 'mean_var', float(np.mean(r.se[ok] ** 2)))
            emit(pname, est, 'neff_harm', float(1.0 / np.mean(1.0 / r.neff[np.isfinite(r.neff)])))
            # the N_eff columns: medians, harmonic means, and realized / predicted
            from falconer.fam_impute import neff as _neff
            for col in fgwas.NEFF_COLUMNS:
                sm = _neff.summarize(getattr(r, col))
                if sm['n_snps']:
                    emit(pname, est, col + '_med', sm['median'])
                    emit(pname, est, col + '_harm', sm['harmonic_mean'])
            if np.isfinite(r.neff_dir_pred).any():
                with np.errstate(divide='ignore', invalid='ignore'):
                    sm = _neff.summarize(r.neff_dir / r.neff_dir_pred)
                emit(pname, est, 'pred_ratio_med', sm['median'])
                hp = _neff.summarize(r.neff_dir_pred)['harmonic_mean']
                emit(pname, est, 'pred_ratio_harm',
                     _neff.summarize(r.neff_dir)['harmonic_mean'] / hp if hp > 0 else np.nan)
                emit(pname, est, 'pred_r0', r.diagnostics['neff'].get('neff_dir_pred_r0', np.nan))
                emit(pname, est, 'r_fitted', r.diagnostics['neff']['r'])
            if r.beta_population is not None:
                bp = fgwas.bias_summary(r.beta_population, r.se_population)
                emit(pname, est, 'pop_mean_z2', bp['mean_z2'])
                emit(pname, est, 'pop_nonsampling', bp['nonsampling'])
            lab = est[est.find('[') + 1:-1] if '[' in est else None
            if lab in imps and est.startswith(('young[', 'unified')) and '2[' not in est:
                used = np.zeros(n, dtype=bool)
                used[r.individuals] = True
                tp = np.where(np.isfinite(imps[lab]['theta_perp']), imps[lab]['theta_perp'], 0.0)
                from falconer.fam_impute import neff as _neff
                tpu = np.clip(tp[used], 0.0, None)
                emit(pname, est, 'neff_pred_model1', _neff.pooled_m1(tpu.size, tpu.sum())['delta'])
                emit(pname, est, 'neff_pred_stratified', _neff.neff_stratified_sum(tpu))
            if pname == 'ige':
                eff = sim['effects']
                Z = np.column_stack([np.ones(m), eff['direct'], eff['parental'], eff['grandparental']])
                ok = np.isfinite(r.beta) & np.isfinite(r.se)
                wgt = 1.0 / r.se[ok] ** 2
                A = Z[ok] * wgt[:, None]
                cf = np.linalg.solve(Z[ok].T @ A, A.T @ r.beta[ok])
                cv = np.linalg.inv(Z[ok].T @ A) * np.sum(wgt * (r.beta[ok] - Z[ok] @ cf) ** 2) / (ok.sum() - 4)
                for j, nm in enumerate(('slope_direct', 'slope_parental', 'slope_grandparental')):
                    emit(pname, est, nm, cf[j + 1])
                    emit(pname, est, 'se_' + nm, np.sqrt(cv[j + 1, j + 1]))
            log('fit %-6s %-24s n=%6d mean_z2=%.3f nonsampling=%.3g neff=%.0f  %.1f s'
                % (pname, est, r.n, b['mean_z2'], b['nonsampling'],
                   1.0 / np.mean(1.0 / r.neff[np.isfinite(r.neff)]), time.time() - t))
    import pandas as pd
    pd.DataFrame(rows_out).to_csv(os.path.join(a.work, 'guan_%s.csv' % tag), index=False)
    log('done: %d rows' % len(rows_out))


# ---- report -------------------------------------------------------------------------------------

def _md(df):
    """A DataFrame as a markdown table (no tabulate dependency)."""
    idx = [' / '.join(map(str, i)) if isinstance(i, tuple) else str(i) for i in df.index]
    head = '| %s | %s |' % (' / '.join(str(n) for n in df.index.names if n) or '',
                           ' | '.join(map(str, df.columns)))
    rows = ['| %s | %s |' % (i, ' | '.join('' if (isinstance(v, float) and not np.isfinite(v))
                                           else str(v) for v in r))
            for i, r in zip(idx, df.itertuples(index=False))]
    return '\n'.join([head, '|' + '---|' * (df.shape[1] + 1)] + rows)


def report(a):
    import pandas as pd
    fs = sorted(glob.glob(os.path.join(a.work, 'guan_*.csv')))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    out = []
    for (pop, pheno), d in df.groupby(['pop', 'pheno']):
        wide = d.pivot_table(index=['fst', 'estimator'], columns='metric', values='value', aggfunc='mean')
        # Guan et al.'s scale: nonsampling variance relative to standard GWAS at Fst = 0.001
        ref = np.nan
        if (0.001, 'population') in wide.index:
            ref = wide.loc[(0.001, 'population'), 'nonsampling']
        wide['bias_rel'] = wide['nonsampling'] / ref
        wide['se_bias_rel'] = wide['se_nonsampling'] / abs(ref)
        sd = wide.xs('sib_difference', level='estimator')['mean_var'] if 'sib_difference' in \
            wide.index.get_level_values(1) else None
        if sd is not None:
            wide['rel_neff_vs_sibdiff'] = [sd.get(f, np.nan) / v for (f, _), v in
                                           zip(wide.index, wide['mean_var'])]
        cols = [c for c in ('n', 'mean_z2', 'se_mean_z2', 'bias_rel', 'se_bias_rel', 'neff_harm',
                            'neff_pred_model1', 'neff_pred_stratified', 'neff_dir_med',
                            'neff_dir_pred_med', 'pred_ratio_med', 'pred_ratio_harm', 'r_fitted',
                            'neff_ntc_med', 'neff_pop_med', 'neff_dir_tan_med', 'rel_neff_vs_sibdiff',
                            'slope_direct', 'se_slope_direct', 'slope_parental',
                            'slope_grandparental', 'se_slope_grandparental', 'sigma2_s')
                if c in wide.columns]
        out.append('## %s, phenotype %s: all metrics\n\n%s\n' % (pop, pheno, _md(wide[cols].round(4))))

        def cell(v, e, fmt):
            return '' if not np.isfinite(v) else (fmt % v) + ('' if not np.isfinite(e) else ' (%s)' % (fmt % e))
        # compact: estimators x Fst, mean Z^2 (SE) and nonsampling variance (SE)
        for met, se_, fmt in (('mean_z2', 'se_mean_z2', '%.3f'), ('nonsampling', 'se_nonsampling', '%.2g'),
                              ('rel_neff_vs_sibdiff', None, '%.2f'), ('pred_ratio_med', None, '%.3f')):
            if met not in wide.columns:
                continue
            t = {}
            for (fst, est), r in wide.iterrows():
                t.setdefault(est, {})[fst] = cell(r[met], r[se_] if se_ else np.nan, fmt)
            tab = pd.DataFrame(t).T
            tab = tab[sorted(tab.columns)]
            tab.columns = ['Fst %g' % c for c in tab.columns]
            out.append('### %s, %s: %s\n\n%s\n' % (pop, pheno, met, _md(tab)))
    path = os.path.join(a.work, 'guan2025_summary.md')
    with open(path, 'w') as f:
        f.write('\n'.join(out))
    df.to_csv(os.path.join(a.work, 'guan2025_all.csv'), index=False)
    print(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--pop', required=True, choices=('sib', 'sibonly', 'po', 'k100', 'ped'))
    r.add_argument('--fst', type=float, default=0.0)
    r.add_argument('--couples', type=int, default=20000, help='couples per island (ped: founders per island)')
    r.add_argument('--m', type=int, default=5000)
    r.add_argument('--seed', type=int, default=1)
    r.add_argument('--threads', type=int, default=1)
    r.add_argument('--work', required=True)
    q = sub.add_parser('report')
    q.add_argument('--work', required=True)
    a = p.parse_args(argv)
    if a.cmd == 'run':
        run(a)
    else:
        report(a)


if __name__ == '__main__':
    main()
