#!/usr/bin/env python3
r"""falconer.fam_impute on popstatgensim's simulated families: accuracy, calibration, genetic
values, downstream RDR and trio-GWAS bias, and cost of every parental-imputation method, by
family configuration (design notes/fam_impute/fam_impute_design.md, section 12; task BEN-1).

The simulator knows every parent's genotype, so each method's imputed parental sum
$\hat S = \hat G_m + \hat G_f$ is scored against the truth $S$.

Populations (`POPS`), simulated by popstatgensim with Poisson sibship sizes; the cohort is a
random fraction of each of the last three generations (20%, 35%, 60%, oldest first), so trios,
one-parent families, sibships, 2nd- to 4th-degree-only relatives and singletons all occur; the
family graph keeps three generations of ancestors above the cohort (`fam_impute_input`):

    rm        random mating, one deme, two linked chromosomes of 1 M each      (S1, S4, S5)
    rm_unl    the same on unlinked sites (GenomeMap.unlinked_sites)              (S1u)
    bn005     two Balding-Nichols demes at F = 0.005, mating within demes        (S2a)
    bn05      the same at F = 0.05                                               (S2b)
    mig05     F = 0.05 with 20% of adults mating in the other deme (admixed)     (S2x)
    am3, am6  assortative mating on the trait at r = 0.3 and 0.6, 8 generations   (S3a, S3b)

Variants of the `rm` population (`VARIANTS`): per-call missingness 1%, 5%, 10% at random and 5%
batch-correlated (S4); and pedigree input through pedImpute's hand-over,
`FamilyStructure.from_pedigree` -> `FamilyGraph.from_structure`, with the true pedigree or
injected errors (a parent-offspring pair recorded as full sibs, full sibs recorded as parent
and child, a spurious cousin link between two families), each with `kinship='expected'` and
`'realized'` (realized kinship from the genotypes' GRM for pairs of expected kinship >= 1/32)
(S5).  Until pedImpute's phase 2 exists, S5 runs on these injected errors.

The trait `y` = direct additive effects (var 0.4) + parental (indirect) genetic effects (var
0.1, the parents' genotype sum) + noise (0.5).  Genetic values are scored on the trait's direct
effects and on 20 random effect vectors over all SNPs (for the ancestry-correlated bias).

Metrics (one tidy row per scenario x variant x method x class x metric x replicate):
  * accuracy per configuration class: pooled $r^2$, MSE / Var(T), bias, Berkson slope (truth
    on estimate), realized $\theta$ and $\theta^\perp = 1 - \mathrm{MSE}/\mathrm{MSE}_{uaf}$,
    per-row and per-SNP $r^2$; on the mean-parent scale $T = S/2$ in $\sigma^2 = 2p(1-p)$ units;
  * calibration: reported $\theta$ (binned) against realized $r^2$; reported $\tau^2$ against
    realized error variance; coverage of $\pm1.96\sqrt{\tau^2}$ by minor allele frequency;
  * genetic values: $r^2$, slope, realized error variance over `gv_var`, and the error's
    regression on ancestry (deme bias; in units of the true genetic value's SD);
  * downstream: RDR ($R_{oo}, R_{pp}, R_{op}$ from `falconer.grm.rdr` with the method's
    parental sums, Haseman-Elston by `falconer.he`) against the same fit with the true parents
    (the oracle), with and without the $R_{pp} + 2P$ correction for posterior-mean methods
    (BLUP plans, snipar, cascades), plus each fit's expected bias given the genotypes; trio GWAS
    (`falconer.gwas`, design 'trio') at the causal sites: slopes of the direct and parental
    estimates on the true direct and parental effects, against the oracle;
  * arbitrary nodes (rm only): latent grandparents and masked genotyped sibs by
    `impute_nodes`;
  * cost: wall time and the peak resident memory of each call (VmHWM after a reset).

Usage (popstatgensim through PSGS_SRC, its src/ directory, unless installed):

    S=fam_impute/bench/vs_popstatgensim.py; W=$SCRATCH/fam_impute_bench
    python3 $S run --pop rm --variants base,miss_r05 --size small --work $W --threads 4
    python3 $S suite --size small --work $W --threads 4 --seeds 1,2,3   # all, 3 replicates
    python3 $S table --work $W                             # -> $W/table.csv, summary.txt
    python3 $S figures --work $W                           # -> $W/fig_*.png

Sizes: `small` (about 2,000 genotyped people, 2,000 SNPs: the suite, one allocation) and
`medium` (about 20,000 people, `--m` SNPs, default 20,000, on one linked chromosome; one
population per job).  Simulated data only."""
import argparse
import glob
import json
import os
import sys
import time
import traceback
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SIZES = {
    'tiny': dict(n_gen=400, m=400, n_chrom=2, n_causal=100, rdr_n=1000, n_nodes_test=50),
    'small': dict(n_gen=1800, m=2000, n_chrom=2, n_causal=500, rdr_n=3000, n_nodes_test=300),
    'medium': dict(n_gen=16000, m=20000, n_chrom=1, n_causal=2000, rdr_n=8000, n_nodes_test=500),
    'large': dict(n_gen=86000, m=20000, n_chrom=1, n_causal=2000, rdr_n=8000, n_nodes_test=500),
}
FRACTIONS = (0.2, 0.35, 0.6)          # sampled share of generations G-2, G-1, G
N_RANDOM_EFFECTS = 20
MAF_BINS = (0.01, 0.05, 0.1, 0.2, 0.5)
THETA_BINS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.999, 1.001)
CLASSES = ('trio', 'parent', 'sibs2+', 'sib1', 'child', 'deg2', 'deg3', 'deg4', 'none')

# Each entry is a popstatgensim population profile (`pop`, with its parameters `params`) and a
# `generations` ascertainment profile (`fractions`, oldest of the last generations first); the
# genome and the trait are slots filled by `simulate`.  `unlinked`: sites that assort
# independently.  `n_mult`: the generation size is the size's `n_gen` times this.  The mapping is
# in popstatgensim's docs/profiles/authoring.md, section 10.
DISPERSED = (0.45, 0.10, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02)
POPS = {
    'rm': dict(scenario='S1', pop='random_mating@1'),
    'rm_unl': dict(scenario='S1u', pop='random_mating@1', unlinked=True,
                   params=dict(track_origin=True, keep_genotypes='all')),
    'bn005': dict(scenario='S2a', pop='demes@1', params=dict(fst=0.005, migration=0.0)),
    'bn05': dict(scenario='S2b', pop='demes@1', params=dict(fst=0.05, migration=0.0)),
    'mig05': dict(scenario='S2x', pop='demes@1', params=dict(fst=0.05, migration=0.2)),
    'am3': dict(scenario='S3a', pop='assortative@1', params=dict(r=0.3)),
    'am6': dict(scenario='S3b', pop='assortative@1', params=dict(r=0.6)),
    # BEN-2: a dense cohort (all of the last generation, half its parents' and a tenth of its
    # grandparents' generation genotyped, dispersed sibship sizes up to
    # 9; mean 2.12, retargeted to the exact total), for FI-7's capped neighborhoods; and
    # biobank-like sparse sampling under structure, where most probands have no genotyped
    # relative (4x the population, 3%, 6%, 12% sampled)
    'dense': dict(scenario='S6', pop='random_mating@1', params=dict(offspring_pmf=DISPERSED),
                  fractions=(0.1, 0.5, 1.0)),
    'bn05_sparse': dict(scenario='S2b-sparse', pop='demes@1', params=dict(fst=0.05, migration=0.0),
                        fractions=(0.03, 0.06, 0.12), n_mult=4),
    'mig05_sparse': dict(scenario='S2x-sparse', pop='demes@1',
                         params=dict(fst=0.05, migration=0.2), fractions=(0.03, 0.06, 0.12),
                         n_mult=4),
}


def is_structured(key):
    """Whether the population has demes (the ones the PC benches run on)."""
    return POPS[key]['pop'].startswith('demes')


VARIANTS = {
    'base': dict(scenario=None),
    'miss_r01': dict(scenario='S4', miss=0.01),
    'miss_r05': dict(scenario='S4', miss=0.05),
    'miss_r10': dict(scenario='S4', miss=0.10),
    'miss_b05': dict(scenario='S4', miss=0.05, batch=True),
    'ped_true': dict(scenario='S5', ped=None),
    'ped_true_real': dict(scenario='S5', ped=None, realized=True),
    'ped_po_fs': dict(scenario='S5', ped='po_fs'),
    'ped_po_fs_real': dict(scenario='S5', ped='po_fs', realized=True),
    'ped_fs_po': dict(scenario='S5', ped='fs_po'),
    'ped_fs_po_real': dict(scenario='S5', ped='fs_po', realized=True),
    'ped_cousin': dict(scenario='S5', ped='cousin'),
    'ped_cousin_real': dict(scenario='S5', ped='cousin', realized=True),
}
SUITE = (('rm', ('base', 'miss_r01', 'miss_r05', 'miss_r10', 'miss_b05', 'ped_true',
                 'ped_true_real', 'ped_po_fs', 'ped_po_fs_real', 'ped_fs_po', 'ped_fs_po_real',
                 'ped_cousin', 'ped_cousin_real')),
         ('rm_unl', ('base',)), ('bn005', ('base',)), ('bn05', ('base',)), ('mig05', ('base',)),
         ('am3', ('base',)), ('am6', ('base',)))

# (label, registry key, run options): pc = run on the variant's PC mean model; ibd = 'true'
# (segments from the simulator) or 'infer' (snipar's HMM); phased = the simulator's true
# haplotypes as snipar's phased input
# BEN-2: `best` with every relatives-based member on the PC mean (D-0058 keeps `best` pooled;
# this is the alternative it weighs); snipar_pc without backup, as snipar in `best`
BEST_PC = ['observed', 'snipar_pc:backup=false', 'glaive:mean=pc', 'lin_FS', 'lin_eq2', 'lin_eq3',
           'lin_eq4', 'uaf_pc', 'af_pc']
# D-0112: `best` with snipar_rel and glaive both on the PC mean (the PC-aware form of the default)
BEST_REL_PC = ['observed', 'snipar_rel:mean=pc', 'glaive:mean=pc', 'lin_FS', 'lin_eq2', 'lin_eq3',
               'lin_eq4', 'uaf_pc', 'af_pc']
CAPS = (10, 20, 50)
# HB-4: the tempering of snipar_rel's Gaussian message (0.7, the default since HB-4, is `snipar_rel`;
# 0.8 was the default before)
KAPPAS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
LIN = [('lin_FS', 'lin_FS')] + [('lin_eq%d' % k, 'lin_eq%d' % k) for k in (1, 2, 3, 4)] + \
      [('lin_leq%d' % k, 'lin_leq%d' % k) for k in (1, 2, 3, 4)]
METHODS = ([('observed', 'observed', {}), ('af_pop', 'af_pop', {}), ('uaf_pop', 'uaf_pop', {}),
            ('af_pc', 'af_pc', {'pc': True}), ('uaf_pc', 'uaf_pc', {'pc': True})]
           + [(lab + '[blup]', key, {}) for lab, key in LIN]
           + [(lab + '[equal]', key + ':weights=equal', {}) for lab, key in LIN]
           + [('glaive', 'glaive', {}), ('glaive[precision]', 'glaive:form=precision', {}),
              ('glaive[pc]', 'glaive:mean=pc', {'pc': True}),
              ('snipar', 'snipar', {'ibd': 'true'}),
              ('snipar[backup]', 'snipar:backup=true', {'ibd': 'true'}),
              ('snipar[infer]', 'snipar', {'ibd': 'infer'}),
              ('snipar_pc', 'snipar_pc', {'ibd': 'true', 'pc': True}),
              ('snipar[phased]', 'snipar', {'ibd': 'true', 'phased': True}),
              ('best', 'best', {'ibd': 'true'}),
              ('best[pc]', 'best', {'ibd': 'true', 'pc': True}),
              ('best_pc', BEST_PC, {'ibd': 'true', 'pc': True})]
           + [('glaive[cap%d]' % k, 'glaive:max_relatives=%d' % k, {}) for k in CAPS]
           + [('glaive[nocap]', 'glaive:max_relatives=none', {}),
              ('glaive[deg4]', 'glaive:degree=4', {}),
              ('glaive[deg4-nocap]', 'glaive:degree=4,max_relatives=none', {})]
           # HB-4: snipar_rel (snipar with the relatives' prior), the proband-level cascade
           # `best_proband` against the allele-level `best`, and snipar_rel's options: missing
           # calls filled with the mean instead of left out, phased input, snipar's IBD HMM,
           # and the kappa grid of the recalibration
           + [('snipar_rel', 'snipar_rel', {'ibd': 'true'}),
              ('snipar_rel[phased]', 'snipar_rel', {'ibd': 'true', 'phased': True}),
              ('best_proband', 'best_proband', {'ibd': 'true'}),
              ('snipar_rel[fill]', 'snipar_rel:missing=fill', {'ibd': 'true'}),
              ('snipar_rel[infer]', 'snipar_rel', {'ibd': 'infer'})]
           + [('snipar_rel[k%.2f]' % k, 'snipar_rel:kappa=%g' % k, {'ibd': 'true'})
              for k in KAPPAS]
           # HB-5: the exact Mendelian relatives' prior, against the linear (Gaussian) one
           + [('snipar_rel[mendelian]', 'snipar_rel:prior=mendelian', {'ibd': 'true'}),
              ('snipar_rel[mendelian_all]', 'snipar_rel:prior=mendelian,ancestors=all', {'ibd': 'true'}),
              ('snipar_rel[mendelian_auto]', 'snipar_rel:prior=mendelian,ancestors=auto', {'ibd': 'true'}),
              ('snipar_rel[mendelian_phased]', 'snipar_rel:prior=mendelian',
               {'ibd': 'true', 'phased': True}),
              ('snipar_rel[k0.70_phased]', 'snipar_rel:kappa=0.7',
               {'ibd': 'true', 'phased': True})])
# run only when named in --methods: snipar's IBD HMM costs minutes even at the small size; the
# neighborhood caps are for the dense cohort; the kappa grid and missing=fill are for HB-4
OPT_IN = (('snipar[infer]',) + tuple('glaive[cap%d]' % k for k in CAPS)
          + ('glaive[nocap]', 'glaive[deg4]', 'glaive[deg4-nocap]')
          + ('snipar_rel[fill]', 'snipar_rel[infer]')
          + tuple('snipar_rel[k%.2f]' % k for k in KAPPAS)
          + ('snipar_rel[mendelian]', 'snipar_rel[mendelian_phased]', 'snipar_rel[k0.70_phased]',
             'snipar_rel[mendelian_all]', 'snipar_rel[mendelian_auto]'))
# pedigree-error variants: the methods that read the graph's relationships
S5_METHODS = ('uaf_pop', 'lin_FS[blup]', 'lin_FS[equal]', 'lin_eq2[blup]', 'lin_leq3[blup]',
              'lin_leq3[equal]', 'glaive', 'snipar', 'best')
# methods whose results feed RDR and trio GWAS (all others are scored for accuracy only); not
# uaf_*: a lone proband's imputed sum is its own genotype plus a mean, collinear with it, so
# neither RDR nor the trio regression is identified
DOWNSTREAM = ('observed', 'lin_FS[blup]', 'lin_FS[equal]', 'lin_eq2[blup]',
              'lin_eq2[equal]', 'lin_leq3[blup]', 'lin_leq3[equal]', 'glaive', 'glaive[pc]',
              'snipar', 'snipar[backup]', 'snipar_pc', 'snipar[phased]', 'best', 'best[pc]',
              'best_pc', 'snipar_rel', 'snipar_rel[phased]', 'best_proband',
              'snipar_rel[k0.70]', 'snipar_rel[mendelian]')
# HB-4: methods scored for the cross-family error covariance (cousins' nuclear families)
XFAM = ('glaive', 'snipar', 'snipar[backup]', 'snipar[phased]', 'snipar_rel',
        'snipar_rel[phased]', 'best', 'best_proband', 'snipar_rel[k0.70]', 'snipar_rel[mendelian]')


# ---- helpers -------------------------------------------------------------------------------------

def _psgs():
    src = os.environ.get('PSGS_SRC')
    if src and src not in sys.path:
        sys.path.insert(0, src)
    import popstatgensim  # noqa: F401


def _falconer():
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import falconer.fam_impute as fi
    return fi


def _status(key):
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith(key + ':'):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return -1


def _reset_peak():
    try:
        with open('/proc/self/clear_refs', 'w') as f:
            f.write('5')
        return True
    except OSError:
        return False


_LUT = np.array([2.0, np.nan, 1.0, 0.0], dtype=np.float32)    # PLINK codes, A1 counted


def unpack(packed, n, rows=None, cols=None):
    """(len(rows), len(cols)) float32 dosages of A1 from PLINK SNP-major 2-bit genotypes."""
    rows = np.arange(n) if rows is None else np.asarray(rows, dtype=np.int64)
    cols = np.arange(packed.shape[0]) if cols is None else np.asarray(cols, dtype=np.int64)
    out = np.empty((rows.size, cols.size), dtype=np.float32)
    shift = (2 * (rows % 4)).astype(np.uint8)
    for a in range(0, cols.size, 4096):
        c = cols[a:a + 4096]
        b = packed[c][:, rows // 4]
        out[:, a:a + c.size] = _LUT[(b >> shift) & 3].T
    return out


def set_missing(packed, n, mask):
    """Code the (n, m) True cells of `mask` as missing (01) in a copy of `packed`."""
    out = packed.copy()
    for s in range(4):
        r = np.arange(s, n, 4)
        if r.size == 0:
            continue
        sub = mask[r].T                                             # (m, len(r))
        byte = out[:, r // 4]
        clear = np.uint8(~(3 << (2 * s)) & 0xFF)
        byte = np.where(sub, (byte & clear) | np.uint8(1 << (2 * s)), byte)
        out[:, r // 4] = byte
    return out


def _ols_slopes(y, X):
    """Coefficients and standard errors of y on [1, X] (columns of X)."""
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X = y[ok], X[ok]
    A = np.column_stack([np.ones(y.size), X])
    if y.size <= A.shape[1] + 1:
        return np.full(X.shape[1], np.nan), np.full(X.shape[1], np.nan)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    s2 = res @ res / (y.size - A.shape[1])
    cov = s2 * np.linalg.pinv(A.T @ A)
    return coef[1:], np.sqrt(np.diag(cov)[1:])


def _psgs_commit():
    """The commit of the popstatgensim checkout that is imported, or None."""
    import subprocess
    import popstatgensim
    d = os.path.dirname(os.path.abspath(popstatgensim.__file__))
    try:
        return subprocess.run(['git', '-C', d, 'rev-parse', 'HEAD'], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:                                            # noqa: BLE001
        return None


def profile_records(sc):
    """What reproduces a simulated cohort: the popstatgensim commit and version, and the build
    records of the population profile and the ascertainment profile (profile label with its
    version, digest, parameters, seeds)."""
    import popstatgensim
    from popstatgensim import profiles
    rec = profiles.build_record(sc)
    return dict(psgs_commit=_psgs_commit(), psgs_version=popstatgensim.__version__,
                population=rec['population'], ascertainment=rec['cohort'])


def profile_summary(records):
    """One line naming the profiles and the popstatgensim commit of `profile_records`."""
    return 'profiles %s, %s; popstatgensim %s' % (
        records['population']['profile'], records['ascertainment']['profile'],
        (records['psgs_commit'] or 'unknown')[:8])


def write_profiles(sim, path):
    """Write the profile records of a `simulate` result as JSON at `path`; returns the summary."""
    import json
    with open(path, 'w') as f:
        json.dump(sim['profiles'], f, indent=1, default=str)
    return profile_summary(sim['profiles'])


# ---- simulation ----------------------------------------------------------------------------------

LAST_PROFILES = None      # the profile records of the latest `simulate` call (for the benches that
                          # reach it through a setup function)


def simulate(pop_key, size, seed):
    """The population, its cohort, the fam_impute input with truth, and the trait's effects."""
    _psgs()
    import popstatgensim as psg
    from popstatgensim.cohort.famimpute import fam_impute_input
    from popstatgensim import profiles
    P, Z = POPS[pop_key], SIZES[size]
    m = Z['m']
    if P.get('unlinked'):
        # sites that assort independently: psgs then keeps a dense store (a linked map with 2 M
        # between sites, as BEN-1 used, records about two crossovers per site interval in the
        # mosaic store and ran out of memory at the medium size in BEN-2)
        gmap = psg.GenomeMap.unlinked_sites(m)
    else:
        nc = Z['n_chrom']
        gmap = psg.GenomeMap.uniform(m, n_chrom=nc, morgans=1.0 * nc)
    arch = psg.Architecture()
    arch.trait('y', psg.Additive(var=0.4, n_causal=Z['n_causal']),
               psg.ParentalGenetic(var=0.1, n_causal=Z['n_causal']), psg.Noise(var=0.5))
    n = Z['n_gen'] * P.get('n_mult', 1)
    prof = profiles.population(P['pop'], **P.get('params', {}))
    pop = prof.build(n, seed=seed, genome=gmap, traits=arch)
    A = profiles.ascertainment('generations@1', fractions=tuple(P.get('fractions', FRACTIONS)))
    sc = A.sample(pop, seed=seed + 1000)
    ind = pop.individuals
    gen = np.asarray(ind.generation)
    G = int(gen.max())
    idx = np.asarray(sc.cohort.idx)
    records = profile_records(sc)
    global LAST_PROFILES
    LAST_PROFILES = records
    cohort = sc.cohort
    inp = fam_impute_input(cohort, window=3)
    # ancestry: founders' deme of birth (one-hot for deme 0), the parents' mean below
    anc = None
    if is_structured(pop_key):
        mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
        deme = np.asarray(ind.deme)
        a = np.where(deme == 0, 1.0, 0.0)
        for g in range(1, G + 1):
            c = np.flatnonzero((gen == g) & (mo >= 0) & (fa >= 0))
            a[c] = 0.5 * (a[mo[c]] + a[fa[c]])
        anc = a[idx]
    arch_r = pop.architecture
    s_dir, b_dir = arch_r.effects('y', 'additive')
    s_par, b_par = arch_r.effects('y', 'parental_genetic')
    y = np.asarray(pop.values.get('y', None, individuals=idx), dtype=np.float64)
    g_dir = np.asarray(pop.values.get('y', 'additive', individuals=idx), dtype=np.float64)
    g_par = np.asarray(pop.values.get('y', 'parental_genetic', individuals=idx), dtype=np.float64)

    def haplotypes():
        """(n, m, 2) uint8 true haplotypes of the cohort's rows (A1 counted), snipar's layout."""
        h = pop.genome.haplotypes(cohort.idx, inp.sites)
        return np.ascontiguousarray(np.transpose(h, (0, 2, 1)))

    return dict(pop=pop, cohort=cohort, inp=inp, anc=anc, profiles=records, y=y, g_dir=g_dir, g_par=g_par,
                haplotypes=haplotypes,
                s_dir=np.asarray(s_dir), b_dir=np.asarray(b_dir), s_par=np.asarray(s_par),
                b_par=np.asarray(b_par), gen=gen[idx], G=G)


# ---- family configuration classes -------------------------------------------------------------------

def config_classes(fam, rows):
    """(len(rows),) configuration class of each proband (CLASSES), from the true graph: the
    closest genotyped relatives (parents, then full sibs, then a genotyped child, then the
    nearest degree 2..4), mixtures taking the closest class."""
    fi = _falconer()
    cov = fi.Coverage(fam, rows)
    pp = fam.parents_of(rows)
    n_par = (pp.status == 0).sum(axis=1)
    cp = fam.couples()
    kid_gen = fam.genotyped[cp.children].astype(np.int64)
    per = np.add.reduceat(kid_gen, cp.indptr[:-1]) if cp.children.size else np.zeros(0, np.int64)
    nsib = np.zeros(rows.size, dtype=np.int64)
    ok = pp.couple >= 0
    nsib[ok] = per[pp.couple[ok]] - fam.genotyped[pp.node[ok]].astype(np.int64)
    out = np.full(rows.size, 'none', dtype=object)
    for name, sel in (('deg4', cov.token('deg_eq4')), ('deg3', cov.token('deg_eq3')),
                      ('deg2', cov.token('deg_eq2')), ('child', cov.token('deg_eq1')),
                      ('sib1', nsib == 1), ('sibs2+', nsib >= 2), ('parent', n_par == 1),
                      ('trio', n_par == 2)):
        out[sel] = name
    return out.astype(str)


# HB-4: relative availability of a latent parent, strongest first: both of her parents (the
# children's grandparents) genotyped, one of them, two or more of her full sibs (the children's
# aunts and uncles), one, a child of a full sib (the children's first cousin), another relative
# within degree 3 (a half sib, a grandparent's sib, ...), none
SIDE_LABELS = ('2gp', 'gp', '2aunt', 'aunt', 'cousin', 'other', 'none')
SNIPAR_CLASSES = ('parent', 'sibs2+', 'sib1')


def theta_u(r2):
    r"""The share of an unobserved parental allele's error variance a relatives' prior removes,
    $\theta_u=R_p^2/(2-R_p^2)$ (design hybrid_design.md 6.1); 0 for a side without relatives."""
    r2 = np.nan_to_num(np.asarray(r2, dtype=np.float64))
    return r2 / (2.0 - r2)


def relative_classes(fam, rows, cls):
    r"""Relative availability of the latent parents of the probands snipar covers (classes
    `parent`, `sibs2+`, `sib1`): (relcls (n,) str, pred (n,), r2 (n, 2)).

    relcls is '<nuclear class>|<label>' with label '<side label>:missing' for a one-parent
    family (the missing parent's relatives), and for no genotyped parent '<strongest side
    label>:both' (each latent parent has some relative), ':one' (one of them has) or 'none';
    '' for probands snipar does not cover.  r2 is each side's $R_p^2$ from the relatives-only
    message (`_messages.message_plan`, degree 3, as snipar_rel builds it; NaN for a genotyped
    side).  pred is the design's analytic share of snipar's error a relatives' prior removes
    (hybrid_design.md 6.1): $\theta_u$ of the missing parent in a one-parent family, the mean
    of the two sides' $\theta_u$ with no genotyped parent."""
    from falconer.fam_impute._messages import message_plan
    rows = np.asarray(rows, dtype=np.int64)
    n = rows.size
    relcls = np.full(n, '', dtype=object)
    pred = np.full(n, np.nan)
    r2 = np.full((n, 2), np.nan)
    pp = fam.parents_of(rows)
    snip = np.isin(cls, SNIPAR_CLASSES) & (pp.couple >= 0)
    if not snip.any():
        return relcls.astype(str), pred, r2
    couples, inv = np.unique(pp.couple[snip], return_inverse=True)
    mp = message_plan(fam, couples, degree=3)
    r2[snip] = np.asarray(mp.r2, dtype=np.float64)[inv]
    cp = fam.couples()
    gen = fam.genotyped
    mo, fa = fam.mother, fam.father
    gk = np.flatnonzero(gen)
    ngk = np.zeros(fam.n_nodes, dtype=np.int64)            # genotyped children of each node
    np.add.at(ngk, mo[gk][mo[gk] >= 0], 1)
    np.add.at(ngk, fa[gk][fa[gk] >= 0], 1)
    memo = {}

    def side(p, r2p):
        if p in memo:
            return memo[p]
        n_gp = int(mo[p] >= 0 and gen[mo[p]]) + int(fa[p] >= 0 and gen[fa[p]])
        n_aunt = n_cous = 0
        c = cp.of_node[p]
        if c >= 0:
            sibs = cp.children_of(int(c))
            sibs = sibs[sibs != p]
            n_aunt = int(gen[sibs].sum())
            n_cous = int(ngk[sibs].sum())
        lab = ('2gp' if n_gp == 2 else 'gp' if n_gp == 1 else '2aunt' if n_aunt >= 2
               else 'aunt' if n_aunt == 1 else 'cousin' if n_cous else
               'other' if np.nan_to_num(r2p) > 1e-12 else 'none')
        memo[p] = lab
        return lab

    tu = theta_u(r2)
    for i in np.flatnonzero(snip):
        st = pp.status[i]
        nuc = cls[i]
        if (st == 0).sum() == 1:                                # one genotyped parent
            s = 0 if st[0] == 1 else 1
            p = pp.mother[i] if s == 0 else pp.father[i]
            lab = side(int(p), r2[i, s]) + ':missing'
            pred[i] = tu[i, s]
        else:
            lm = side(int(pp.mother[i]), r2[i, 0])
            lf = side(int(pp.father[i]), r2[i, 1])
            k = min(SIDE_LABELS.index(lm), SIDE_LABELS.index(lf))
            n_with = (lm != 'none') + (lf != 'none')
            lab = ('none' if n_with == 0 else
                   SIDE_LABELS[k] + (':both' if n_with == 2 else ':one'))
            pred[i] = 0.5 * (tu[i, 0] + tu[i, 1])
        relcls[i] = '%s|%s' % (nuc, lab)
    return relcls.astype(str), pred, r2


def cousin_pairs(fam, rows, max_pairs=4000, seed=0):
    """(k, 2) pairs of proband rows in different nuclear families whose latent parents are full
    sibs (the probands are first cousins through two latent parents): the pairs whose families
    snipar-type methods impute without each other's data (task F5's cross-family term)."""
    rows = np.asarray(rows, dtype=np.int64)
    pp = fam.parents_of(rows)
    cp = fam.couples()
    gen = fam.genotyped
    by = {}
    for i in range(rows.size):
        if pp.couple[i] < 0:
            continue
        for par in (pp.mother[i], pp.father[i]):
            if par < 0 or gen[par]:
                continue
            g = cp.of_node[par]
            if g >= 0:
                by.setdefault(int(g), []).append((int(rows[i]), int(par), int(pp.couple[i])))
    pairs = []
    for lst in by.values():
        for a in range(len(lst)):
            for b in range(a + 1, len(lst)):
                if lst[a][1] != lst[b][1] and lst[a][2] != lst[b][2]:
                    pairs.append((lst[a][0], lst[b][0]))
    pairs = np.unique(np.sort(np.asarray(pairs, dtype=np.int64).reshape(-1, 2), axis=1), axis=0)
    if pairs.shape[0] > max_pairs:
        rng = np.random.default_rng(seed)
        pairs = pairs[np.sort(rng.choice(pairs.shape[0], max_pairs, replace=False))]
    return pairs


# ---- unrelated fit set for the PC mean ------------------------------------------------------------

def unrelated_set(fam, n_rows, max_degree=3, seed=0):
    """Genotype rows no two of which are related within `max_degree` in the graph (a greedy
    maximal set in random order).  In a closed simulated population the whole cohort is one
    pedigree component, so the default fit set (one member per component) has one row."""
    rng = np.random.default_rng(seed)
    nodes = fam.row_node[:n_rows]
    order = rng.permutation(n_rows)
    rel = fam.relatives(np.maximum(nodes, 0), max_degree, min_degree=1, genotyped_only=True)
    blocked = np.zeros(fam.n_nodes, dtype=bool)
    keep = []
    for r in order:
        v = nodes[r]
        if v < 0:
            keep.append(r)
            continue
        if blocked[v]:
            continue
        keep.append(r)
        blocked[v] = True
        blocked[rel.nodes[rel.indptr[r]:rel.indptr[r + 1]]] = True
    return np.sort(np.asarray(keep, dtype=np.int64))


# ---- pedigree errors (S5) -----------------------------------------------------------------------------

def perturb_pedigree(arrays, kind, rate, seed):
    """Copy of the graph's pedigree arrays with injected errors, and the genotype rows of the
    probands whose recorded family changed.  kind: None (the truth), 'po_fs' (a genotyped child
    of a genotyped parent recorded as that parent's full sib), 'fs_po' (of two genotyped full
    sibs, one recorded as the other's parent), 'cousin' (a parent of one family recorded as a
    full sib of a parent of another, so their children become first cousins); `rate` = share of
    the eligible units changed."""
    rng = np.random.default_rng(seed)
    mo, fa = arrays['mother'].copy(), arrays['father'].copy()
    sex, row = arrays['sex'], arrays['row']
    N = mo.size
    touched = []
    if kind == 'po_fs':
        kids = np.flatnonzero((row >= 0) & (mo >= 0) & (fa >= 0))
        par = np.where(row[np.maximum(mo[kids], 0)] >= 0, mo[kids], fa[kids])
        okp = (row[np.maximum(par, 0)] >= 0) & (mo[par] >= 0) & (fa[par] >= 0)
        kids, par = kids[okp], par[okp]
        pick = rng.random(kids.size) < rate
        for c, q in zip(kids[pick], par[pick]):
            mo[c], fa[c] = arrays['mother'][q], arrays['father'][q]
            touched.append(c)
    elif kind == 'fs_po':
        gkids = np.flatnonzero((row >= 0) & (mo >= 0) & (fa >= 0))
        key = mo[gkids] * np.int64(N) + fa[gkids]
        o = np.argsort(key, kind='stable')
        k, g = key[o], gkids[o]
        first = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
        sizes = np.diff(np.r_[first, k.size])
        for s0, sz in zip(first, sizes):
            if sz >= 2 and rng.random() < rate:
                a, b = g[s0], g[s0 + 1]                       # b recorded as a's child
                if sex[a] == 0:
                    mo[b] = a
                else:
                    fa[b] = a
                touched.append(b)
    elif kind == 'cousin':
        kids = np.flatnonzero((row >= 0) & (mo >= 0) & (fa >= 0))
        fathers = np.unique(fa[kids])
        fathers = fathers[(mo[fathers] >= 0) & (fa[fathers] >= 0)]
        mothers = np.unique(mo[kids])
        mothers = mothers[(mo[mothers] >= 0) & (fa[mothers] >= 0)]
        n_pick = int(round(rate * fathers.size))
        fpick = rng.choice(fathers, n_pick, replace=False)
        # a mother of the same generation, so the new link cannot close a cycle
        gen = arrays['generation']
        mpick = []
        for f_ in fpick:
            cand = mothers[gen[mothers] == gen[f_]]
            mpick.append(rng.choice(cand) if cand.size else -1)
        orig_m, orig_f = arrays['mother'], arrays['father']
        for f_, m_ in zip(fpick, mpick):
            if m_ < 0:
                continue
            if orig_m[f_] == orig_m[m_] and orig_f[f_] == orig_f[m_]:
                continue                                      # already sibs
            mo[f_], fa[f_] = orig_m[m_], orig_f[m_]
            touched.extend(np.flatnonzero((arrays['father'] == f_) | (arrays['mother'] == m_)))
    elif kind is not None:
        raise ValueError('unknown pedigree error %r' % (kind,))
    t = np.unique(np.asarray(touched, dtype=np.int64))
    t = t[row[t] >= 0]
    return dict(mother=mo, father=fa, sex=sex, generation=arrays['generation']), np.sort(row[t])


def structure_graph(arrays_ped, row, n_rows, realized_phi=None):
    """pedImpute's hand-over of a (possibly wrong) pedigree, as fam_impute's graph."""
    _falconer()
    from falconer.ped_impute.result import FamilyStructure
    from falconer.fam_impute import FamilyGraph
    node_of_row = np.full(n_rows, -1, dtype=np.int64)
    node_of_row[row[row >= 0]] = np.flatnonzero(row >= 0)
    fs = FamilyStructure.from_pedigree(arrays_ped, node_of_row)
    realized = None
    if realized_phi is not None:
        ke = fs.kinship_expected
        r1, r2, ph = (np.asarray(ke[c]) for c in ('row1', 'row2', 'phi'))
        sel = (r1 != r2) & (ph >= 1.0 / 32)
        realized = {'row1': r1[sel], 'row2': r2[sel], 'phi': realized_phi[r1[sel], r2[sel]]}
    return FamilyGraph.from_structure(fs, realized=realized), fs


def grm_kinship(packed, n, p):
    """(n, n) kinship (GRM / 2) from the standardized genotypes, missing calls at the mean."""
    poly = (p > 0.01) & (p < 0.99)
    X = unpack(packed, n, cols=np.flatnonzero(poly)).astype(np.float64)
    pp = p[poly]
    Z = (X - 2 * pp) / np.sqrt(2 * pp * (1 - pp))
    Z[~np.isfinite(Z)] = 0.0
    return (Z @ Z.T) / (2.0 * Z.shape[1])


# ---- scoring -------------------------------------------------------------------------------------------

class Truth:
    """What every method is scored against, for one variant."""

    def __init__(self, sim, packed, n, fam_true, size):
        inp = sim['inp']
        self.n = n
        self.S = inp.true_parent_sum().astype(np.float32)             # (n, m), NaN = no parents
        self.p = np.asarray(inp.freq, dtype=np.float64)
        maf = np.minimum(self.p, 1 - self.p)
        self.valid = maf >= 0.01
        self.vcols = np.flatnonzero(self.valid)
        self.sig = np.sqrt(2 * self.p * (1 - self.p))
        self.maf_bin = np.digitize(maf, MAF_BINS) - 1                 # -1 below 0.01
        self.has = np.isfinite(self.S[:, 0])
        self.cls = np.full(n, '', dtype=object)
        rows = np.flatnonzero(self.has)
        self.cls[rows] = config_classes(fam_true, rows)
        self.cls = self.cls.astype(str)
        # HB-4: relative availability of the latent parents (snipar's classes only), the
        # design's predicted share of snipar's error removed, and cousins' family pairs
        self.relcls = np.full(n, '', dtype=object)
        self.pred = np.full(n, np.nan)
        self.r2rel = np.full((n, 2), np.nan)
        rc, pr, r2 = relative_classes(fam_true, rows, self.cls[rows])
        self.relcls[rows], self.pred[rows], self.r2rel[rows] = rc, pr, r2
        self.relcls = self.relcls.astype(str)
        self.xpairs = cousin_pairs(fam_true, rows)
        m = self.p.size
        rng = np.random.default_rng(12345)
        B = np.zeros((m, 1 + N_RANDOM_EFFECTS))
        B[sim['s_dir'], 0] = sim['b_dir']
        B[:, 1:] = rng.standard_normal((m, N_RANDOM_EFFECTS)) / np.sqrt(m)
        B[~self.valid] = 0.0
        self.B = B
        S0 = np.where(np.isfinite(self.S), self.S, 0.0)
        self.GV = np.where(self.has[:, None], S0 @ B, np.nan)           # (n, k) true parental GV
        self.anc = sim['anc']
        self.y = sim['y']
        self.g_dir, self.g_par = sim['g_dir'], sim['g_par']
        self.sites_gwas = np.union1d(sim['s_dir'], sim['s_par'])
        self.beta_true = np.zeros(m)
        self.beta_true[sim['s_dir']] = sim['b_dir']
        self.delta_true = np.zeros(m)
        self.delta_true[sim['s_par']] = sim['b_par']
        self.packed = packed
        self.affected = None
        Z = SIZES[size]
        cand = np.flatnonzero(self.has)
        rng2 = np.random.default_rng(7)
        self.rdr_rows = np.sort(rng2.choice(cand, min(Z['rdr_n'], cand.size), replace=False))
        self._xo_cache = {}

    def xo(self, rows, cols):
        key = (rows.tobytes(), cols.tobytes())
        if key not in self._xo_cache:
            self._xo_cache = {key: unpack(self.packed, self.n, rows, cols)}
        return self._xo_cache[key]


def per_proband(res, truth):
    """Per-proband sums over the valid SNPs of u = (S_hat - 4p) / (2 sigma) and t (the truth),
    the coverage of +-1.96 sqrt(tau2) by MAF bin, and per-SNP sums for per-SNP r^2."""
    rows = np.asarray(res.individuals, dtype=np.int64)
    keep = truth.has[rows]
    sel = np.flatnonzero(keep)
    rows = rows[keep]
    tgt = np.asarray(res.target)[sel]
    tau2 = np.asarray(res.tau2, dtype=np.float64)[tgt]
    vc = truth.vcols
    mu, s2 = 4 * truth.p[vc], 2 * truth.sig[vc]
    mb = truth.maf_bin[vc]
    nb = len(MAF_BINS) - 1
    acc = {k: np.zeros(rows.size) for k in ('n', 'su', 'st', 'suu', 'stt', 'sut', 'see')}
    snp = {k: np.zeros(vc.size) for k in ('n', 'su', 'st', 'suu', 'stt', 'sut')}
    cov_in, cov_n = np.zeros(nb), np.zeros(nb)
    anc = None if truth.anc is None else truth.anc[rows]
    if anc is not None:
        sa = {k: np.zeros(vc.size) for k in ('n', 'a', 'aa', 'e', 'ae', 's', 'as')}
    ps = res.par_sum
    for a in range(0, rows.size, 2048):
        i = slice(a, a + 2048)
        U = (np.asarray(ps[sel[i]], dtype=np.float64)[:, vc] - mu) / s2
        T = (truth.S[rows[i]][:, vc].astype(np.float64) - mu) / s2
        fin = np.isfinite(U)
        U0, T0 = np.where(fin, U, 0.0), np.where(fin, T, 0.0)
        E = U0 - T0
        acc['n'][i] = fin.sum(1)
        acc['su'][i], acc['st'][i] = U0.sum(1), T0.sum(1)
        acc['suu'][i], acc['stt'][i] = (U0 ** 2).sum(1), (T0 ** 2).sum(1)
        acc['sut'][i], acc['see'][i] = (U0 * T0).sum(1), (E ** 2).sum(1)
        snp['n'] += fin.sum(0)
        snp['su'] += U0.sum(0)
        snp['st'] += T0.sum(0)
        snp['suu'] += (U0 ** 2).sum(0)
        snp['stt'] += (T0 ** 2).sum(0)
        snp['sut'] += (U0 * T0).sum(0)
        if anc is not None:
            A = np.where(fin, anc[i][:, None], 0.0)
            Sr = np.where(fin, truth.S[rows[i]][:, vc].astype(np.float64), 0.0)
            Er = np.where(fin, np.asarray(ps[sel[i]], dtype=np.float64)[:, vc], 0.0) - Sr
            sa['n'] += fin.sum(0)
            sa['a'] += A.sum(0)
            sa['aa'] += (A * A).sum(0)
            sa['e'] += Er.sum(0)
            sa['ae'] += (A * Er).sum(0)
            sa['s'] += Sr.sum(0)
            sa['as'] += (A * Sr).sum(0)
        tz = tau2[i]
        okt = np.isfinite(tz) & (tz > 0)
        if okt.any():
            inside = (np.abs(E[okt]) <= 1.96 * np.sqrt(tz[okt])[:, None]) & fin[okt]
            for b in range(nb):
                c = mb == b
                cov_in[b] += inside[:, c].sum()
                cov_n[b] += fin[okt][:, c].sum()
    pdiag = (np.asarray(res.pcov.diagonal(), dtype=np.float64)[tgt] if res.pcov is not None
             else np.full(tgt.size, np.nan))
    return dict(rows=rows, sel=sel, tgt=tgt, tau2=tau2, pdiag=pdiag,
                theta=np.asarray(res.theta, dtype=np.float64)[tgt],
                theta_perp=np.asarray(res.theta_perp, dtype=np.float64)[tgt],
                acc=acc, snp=snp, cov_in=cov_in, cov_n=cov_n,
                anc=sa if anc is not None else None)


def _pooled(acc, idx):
    """Pooled statistics over the probands idx (into the acc arrays)."""
    N = acc['n'][idx].sum()
    if N == 0:
        return None
    su, st = acc['su'][idx].sum() / N, acc['st'][idx].sum() / N
    suu, stt = acc['suu'][idx].sum() / N, acc['stt'][idx].sum() / N
    sut, see = acc['sut'][idx].sum() / N, acc['see'][idx].sum() / N
    vu, vt, c = suu - su * su, stt - st * st, sut - su * st
    tiny = 1e-8 * max(vt, 1e-300)
    return dict(N=N, mse=see, var_t=stt, bias=su - st,
                r2=c * c / (vu * vt) if vu > tiny and vt > 0 else np.nan,
                slope=c / vu if vu > tiny else np.nan)


def rel_groups(relcls):
    """HB-4's relative-availability groups over all rows: 'rel:<nuclear>|<label>' for each
    class present, 'rel:<nuclear>|any' and 'rel:<nuclear>|none' (some relative or none), and
    'rel:all|any', 'rel:all|none' over snipar's three nuclear classes."""
    out = []
    lab = np.char.partition(relcls.astype(str), '|')[:, 2]
    nuc = np.char.partition(relcls.astype(str), '|')[:, 0]
    has = relcls != ''
    lab = np.where(np.char.startswith(lab, 'none'), 'none', lab)    # 'none:missing' too
    for v in sorted(set(relcls[has].tolist())):
        out.append(('rel:' + v, relcls == v))
    seen = {name for name, _ in out}
    for c in SNIPAR_CLASSES + ('all',):
        sel = has & ((nuc == c) if c != 'all' else True)
        for name, s in (('rel:%s|any' % c, sel & (lab != 'none')),
                        ('rel:%s|none' % c, sel & (lab == 'none'))):
            if name not in seen:
                out.append((name, s))
    return out


def accuracy_rows(pp, truth, uaf_see, emit):
    """Accuracy and calibration rows by class (and 'all', 'affected')."""
    acc = pp['acc']
    covered = acc['n'] > 0
    cls = truth.cls[pp['rows']]
    groups = [('all', np.ones(cls.size, bool))] + [(c, cls == c) for c in CLASSES]
    if truth.affected is not None:
        groups.append(('affected', np.isin(pp['rows'], truth.affected)))
    n_class = {c: int((truth.cls == c).sum()) for c in CLASSES}
    for name, sel in rel_groups(truth.relcls):
        groups.append((name, sel[pp['rows']]))
        n_class[name] = int(sel.sum())
    n_class['all'] = int(truth.has.sum())
    if truth.affected is not None:
        n_class['affected'] = int(truth.affected.size)
    for name, g in groups:
        idx = np.flatnonzero(g & covered)
        emit(name, 'n_probands', idx.size)
        emit(name, 'coverage', idx.size / max(n_class.get(name, 1), 1))
        st = _pooled(acc, idx)
        if st is None:
            continue
        emit(name, 'r2', st['r2'])
        emit(name, 'mse_rel', st['mse'] / st['var_t'])
        emit(name, 'mse', st['mse'])
        emit(name, 'bias', st['bias'])
        emit(name, 'slope', st['slope'])
        emit(name, 'theta_mse', 1 - st['mse'] / 0.5)
        emit(name, 'snp_coverage', acc['n'][idx].sum() / (idx.size * truth.vcols.size))
        # per-row r^2: mean over probands
        n_i = acc['n'][idx]
        ok = n_i > 2
        if ok.any():
            ni = n_i[ok]
            su, st_ = acc['su'][idx][ok] / ni, acc['st'][idx][ok] / ni
            vu = acc['suu'][idx][ok] / ni - su ** 2
            vt = acc['stt'][idx][ok] / ni - st_ ** 2
            c = acc['sut'][idx][ok] / ni - su * st_
            with np.errstate(invalid='ignore', divide='ignore'):
                emit(name, 'r2_row', float(np.nanmean(c * c / (vu * vt))))
        th, ta, tp = pp['theta'][idx], pp['tau2'][idx], pp['theta_perp'][idx]
        if np.isfinite(th).any():
            emit(name, 'theta_reported', float(np.nanmean(th)))
            emit(name, 'theta_perp_reported', float(np.nanmean(tp)))
            fin = np.isfinite(ta)
            if fin.any():
                emit(name, 'tau2_reported', float(np.mean(ta[fin])))
                st2 = _pooled(acc, idx[fin])
                emit(name, 'tau2_realized', st2['mse'])
                mt = float(np.mean(ta[fin]))
                emit(name, 'tau2_ratio', st2['mse'] / mt if mt > 1e-9 else np.nan)
        # the posterior variance in pcov (snipar's and mixed targets' included) against the
        # realized error variance (over the cells imputed: a NaN cell counts 1/2 in P)
        pdg = pp['pdiag'][idx]
        fin = np.isfinite(pdg)
        if fin.any():
            st3 = _pooled(acc, idx[fin])
            mp = float(np.mean(pdg[fin]))
            emit(name, 'pcov_reported', mp)
            emit(name, 'pcov_realized', st3['mse'])
            emit(name, 'pcov_ratio', st3['mse'] / mp if mp > 1e-9 else np.nan)
            # HB-4: the same over the imputed cells only (pcov counts a NaN cell as 1/2, which
            # missing calls make common in snipar-type output)
            cov_ = acc['n'][idx[fin]].sum() / (idx[fin].size * truth.vcols.size)
            mpc = (mp - 0.5 * (1 - cov_)) / max(cov_, 1e-9)
            emit(name, 'pcov_ratio_covered', st3['mse'] / mpc if mpc > 1e-9 else np.nan)
        if uaf_see is not None:
            rows = pp['rows'][idx]
            us = uaf_see[rows]
            okk = np.isfinite(us)
            if okk.any():
                den = us[okk].sum()
                emit(name, 'theta_perp_realized', 1 - acc['see'][idx][okk].sum() / den)
    # reported theta, binned, against realized r^2 and 1 - 2 MSE
    th = pp['theta']
    if np.isfinite(th).any():
        b = np.digitize(th, THETA_BINS) - 1
        for k in range(len(THETA_BINS) - 1):
            idx = np.flatnonzero((b == k) & covered)
            if idx.size < 5:
                continue
            st = _pooled(acc, idx)
            lab = 'theta_%.3f' % THETA_BINS[k]
            emit(lab, 'n_probands', idx.size)
            emit(lab, 'theta_reported', float(np.mean(th[idx])))
            emit(lab, 'r2', st['r2'])
            emit(lab, 'theta_mse', 1 - st['mse'] / 0.5)
            ta = pp['tau2'][idx]
            if np.isfinite(ta).all():
                emit(lab, 'tau2_reported', float(np.mean(ta)))
                emit(lab, 'tau2_realized', st['mse'])
    # coverage of +-1.96 sqrt(tau2), by MAF bin
    for k in range(len(MAF_BINS) - 1):
        if pp['cov_n'][k] > 0:
            emit('maf_%.2f' % MAF_BINS[k], 'ci95_coverage', pp['cov_in'][k] / pp['cov_n'][k])
    # ancestry bias per SNP: regress the error and the truth on ancestry, SNP by SNP; the
    # error slopes regressed on the truth slopes (through 0) = the share of the true ancestry
    # difference of the parental sum that the estimate gets wrong (0: unbiased; -1: misses it)
    sa = pp.get('anc')
    if sa is not None:
        n_ = np.maximum(sa['n'], 1)
        va = sa['aa'] / n_ - (sa['a'] / n_) ** 2
        ok = (sa['n'] > 20) & (va > 1e-6)
        if ok.sum() > 10:
            be = (sa['ae'] / n_ - sa['a'] / n_ * sa['e'] / n_)[ok] / va[ok]
            bs = (sa['as'] / n_ - sa['a'] / n_ * sa['s'] / n_)[ok] / va[ok]
            emit('all', 'anc_bias_snp', float(be @ bs / (bs @ bs)))
            emit('all', 'anc_bias_snp_rms', float(np.sqrt(np.mean(be ** 2))))
    # per-SNP r^2 (over all covered probands), mean overall and by MAF bin
    s = pp['snp']
    ok = s['n'] > 10
    if ok.any():
        n_ = s['n'][ok]
        su, st_ = s['su'][ok] / n_, s['st'][ok] / n_
        vu, vt = s['suu'][ok] / n_ - su ** 2, s['stt'][ok] / n_ - st_ ** 2
        c = s['sut'][ok] / n_ - su * st_
        with np.errstate(invalid='ignore', divide='ignore'):
            r2 = np.where(vu > 1e-8 * vt, c * c / (vu * vt), np.nan)
        emit('all', 'r2_snp', float(np.nanmean(r2)))
        mb = truth.maf_bin[truth.vcols][ok]
        for k in range(len(MAF_BINS) - 1):
            if (mb == k).any():
                emit('maf_%.2f' % MAF_BINS[k], 'r2_snp', float(np.nanmean(r2[mb == k])))


def gv_rows(res, pp, truth, emit):
    """Genetic-value accuracy, calibration and ancestry bias."""
    if res.gv is None:
        return
    gv = np.asarray(res.gv, dtype=np.float64)[pp['sel']]
    gvv = None if res.gv_var is None else np.asarray(res.gv_var, dtype=np.float64)[pp['sel']]
    rows = pp['rows']
    gt = truth.GV[rows]
    ok = np.all(np.isfinite(gv), axis=1) & (pp['acc']['n'] > 0)
    if ok.sum() < 10:
        return
    cls = truth.cls[rows]
    sd = np.std(truth.GV[truth.has], axis=0)
    for name, g in [('all', ok)] + [(c, ok & (cls == c)) for c in CLASSES]:
        if g.sum() < 10:
            continue
        e, t = gv[g], gt[g]
        r2, sl = [], []
        for k in range(e.shape[1]):
            c = np.cov(e[:, k], t[:, k])
            r2.append(c[0, 1] ** 2 / (c[0, 0] * c[1, 1]) if c[0, 0] > 0 else np.nan)
            sl.append(c[0, 1] / c[0, 0] if c[0, 0] > 0 else np.nan)
        emit(name, 'gv_r2_trait', r2[0])
        emit(name, 'gv_slope_trait', sl[0])
        emit(name, 'gv_r2_random', float(np.nanmean(r2[1:])))
        emit(name, 'gv_slope_random', float(np.nanmean(sl[1:])))
        if gvv is not None and np.isfinite(gvv[g]).all():
            err = ((e - t) ** 2).mean(0)
            mv = gvv[g].mean(0)
            if np.all(mv > 1e-12):
                emit(name, 'gv_var_ratio_trait', err[0] / mv[0])
                emit(name, 'gv_var_ratio_random', float(np.mean(err[1:] / mv[1:])))
    if truth.anc is not None:
        a = truth.anc[rows][ok]
        if np.var(a) > 1e-6:
            err = (gv[ok] - gt[ok]) / sd
            gaps, ses = [], []
            for k in range(err.shape[1]):
                b, s = _ols_slopes(err[:, k], a[:, None])
                gaps.append(b[0])
                ses.append(s[0])
            gaps, ses = np.asarray(gaps), np.asarray(ses)
            emit('all', 'gv_deme_gap_trait', gaps[0])
            emit('all', 'gv_deme_gap_rms', float(np.sqrt(np.mean(gaps[1:] ** 2))))
            emit('all', 'gv_deme_gap_se_rms', float(np.sqrt(np.mean(ses[1:] ** 2))))
            emit('all', 'gv_deme_gap_rms_net', float(np.sqrt(max(0.0, np.mean(gaps[1:] ** 2)
                                                                 - np.mean(ses[1:] ** 2)))))


def _he(fi_he, G, y):
    r = fi_he.fit(G, y)
    return np.asarray(r.var[:3], dtype=np.float64)


# the variance components the expected-bias rows are evaluated at: (Var(g_o), Var(g_par),
# 2 Cov), as simulated (random mating: no covariance in expectation)
RDR_THETA = np.array([0.4, 0.1, 0.0])


def _expected_he_bias(R_hat, R_true, theta=RDR_THETA):
    """Bias of Haseman-Elston on the matrices R_hat when E[y_i y_k] = sum_c theta_c R_true,c
    off the diagonal: the fit is A theta with A = (X'X)^-1 X' X_true over the pairs i < k, so the
    bias, (A - I) theta, carries no phenotype noise (task F5)."""
    k = R_hat[0].shape[0]
    iu = np.triu_indices(k, 1)
    X = np.column_stack([r[iu] for r in R_hat])
    Xt = np.column_stack([r[iu] for r in R_true])
    A = np.linalg.solve(X.T @ X, X.T @ Xt)
    return A @ theta - theta


def rdr_rows(res, pp, truth, emit, cache, threads):
    """RDR variance components with the method's parental sums against the true parents: the
    difference of the phenotype fits (method minus oracle; noisy, about +-0.1 at 8,000
    offspring), and the expected bias given the genotypes (`_expected_he_bias`)."""
    from falconer import grm, he
    from falconer.greml import GRMSet
    covered = set(pp['rows'][pp['acc']['n'] > 0].tolist())
    rows = np.asarray([r for r in truth.rdr_rows if r in covered], dtype=np.int64)
    if rows.size < 200:
        return
    vc = truth.vcols
    xo = truth.xo(truth.rdr_rows, vc)
    pos = np.searchsorted(truth.rdr_rows, rows)
    X = xo[pos]
    loc = np.searchsorted(pp['rows'], rows)
    Shat = np.asarray(res.par_sum[pp['sel'][loc]], dtype=np.float32)[:, vc]
    y = truth.y[rows]
    key = rows.tobytes()
    if key not in cache:
        Gt = grm.rdr(X, parental_sum=truth.S[rows][:, vc], n_threads=threads)
        cache.clear()
        cache[key] = (_he(he, Gt, y), [Gt.columns(j, np.arange(rows.size)).astype(np.float64)
                                       for j in range(3)])
    est_true, R_true = cache[key]
    Gm = grm.rdr(X, parental_sum=Shat, n_threads=threads)
    est = _he(he, Gm, y)
    for j, nm in enumerate(('v_o', 'v_p', 'c_op')):
        emit('all', 'rdr_%s' % nm, est[j])
        emit('all', 'rdr_%s_oracle' % nm, est_true[j])
        emit('all', 'rdr_%s_diff' % nm, est[j] - est_true[j])
    emit('all', 'rdr_n', rows.size)
    # truth in the sample: Var(g_o), Var(g_par), 2 Cov
    emit('all', 'rdr_v_o_true', np.var(truth.g_dir[rows]))
    emit('all', 'rdr_v_p_true', np.var(truth.g_par[rows]))
    emit('all', 'rdr_c_op_true', 2 * np.cov(truth.g_dir[rows], truth.g_par[rows])[0, 1])
    # the expected bias of the fit given the genotypes (dense (n, n) matrices)
    n = rows.size
    R = [Gm.columns(k, np.arange(n)).astype(np.float64) for k in range(3)]
    eb = _expected_he_bias(R, R_true)
    for j, nm in enumerate(('v_o', 'v_p', 'c_op')):
        emit('all', 'rdr_%s_exp_bias' % nm, eb[j])
    # the R_pp + 2 P correction, for posterior-mean estimates (BLUP plans, snipar and the
    # cascades built of them; P from pcov, else tau2 on shared targets): with errors orthogonal
    # to the estimate, E[Z_p_hat Z_p_hat'] = E[Z_p Z_p'] - 4 P, i.e. R_pp = R_pp_hat + 2 P.  Not
    # for equal weights (not a BLUP; and one target per proband, so P is diagonal, which
    # Haseman-Elston does not use)
    tau2 = pp['tau2'][loc]
    tg = pp['tgt'][loc]
    have_p = res.pcov is not None and np.isfinite(res.pcov.diagonal()[tg]).all()
    if (have_p or np.isfinite(tau2).all()) and '[equal]' not in str(res.method):
        if res.pcov is not None:
            P = np.asarray(res.pcov[tg][:, tg].todense(), dtype=np.float64)
            pc = 'pcov'
        else:
            P = np.where(tg[:, None] == tg[None, :], tau2[:, None], 0.0)
            pc = 'tau2'
        if np.isfinite(P).all():
            R[1] = R[1] + 2.0 * P
            Gc = GRMSet.from_arrays([r.astype(np.float32) for r in R], names=['o', 'p', 'op'])
            estc = _he(he, Gc, y)
            ebc = _expected_he_bias(R, R_true)
            for j, nm in enumerate(('v_o', 'v_p', 'c_op')):
                emit('all', 'rdr_%s_corr' % nm, estc[j])
                emit('all', 'rdr_%s_corr_diff' % nm, estc[j] - est_true[j])
                emit('all', 'rdr_%s_corr_exp_bias' % nm, ebc[j])
            emit('all', 'rdr_corr_from_' + pc, 1.0)


def xfam_rows(res, pp, truth, emit):
    r"""The cross-family term that $\hat R_{pp}$ misses (task F5; hybrid_design.md 5), on pairs
    of first cousins' nuclear families (`cousin_pairs`): over the pairs and valid SNPs, in
    $\sigma^2$ units on the mean-parent scale, the true covariance $E[T_tT_u]$, the imputed
    one $E[\hat T_t\hat T_u]$, their difference (what RDR's $R_{pp}$ misses between the
    families) and the error covariance $E[e_te_u]$, $e=\hat T-T$; centered at the population
    mean 2p."""
    pr = truth.xpairs
    if pr.shape[0] < 20:
        return
    pos = {int(r): i for i, r in enumerate(pp['rows'])}
    keep = np.asarray([a in pos and b in pos for a, b in pr], dtype=bool)
    pr = pr[keep]
    if pr.shape[0] < 20:
        return
    vc = truth.vcols
    mu, s2 = 4 * truth.p[vc], 2 * truth.sig[vc]
    acc = np.zeros(5)                                  # n, tt, uu, ee, cells
    for a in range(0, pr.shape[0], 500):
        q = pr[a:a + 500]
        la = np.asarray([pos[int(r)] for r in q[:, 0]])
        lb = np.asarray([pos[int(r)] for r in q[:, 1]])
        Ua = (np.asarray(res.par_sum[pp['sel'][la]], dtype=np.float64)[:, vc] - mu) / s2
        Ub = (np.asarray(res.par_sum[pp['sel'][lb]], dtype=np.float64)[:, vc] - mu) / s2
        Ta = (truth.S[q[:, 0]][:, vc].astype(np.float64) - mu) / s2
        Tb = (truth.S[q[:, 1]][:, vc].astype(np.float64) - mu) / s2
        fin = np.isfinite(Ua) & np.isfinite(Ub)
        z = lambda x: np.where(fin, x, 0.0)            # noqa: E731
        acc += (fin.sum(), (z(Ta) * z(Tb)).sum(), (z(Ua) * z(Ub)).sum(),
                (z(Ua - Ta) * z(Ub - Tb)).sum(), 0)
    N = max(acc[0], 1)
    emit('all', 'xfam_n_pairs', pr.shape[0])
    emit('all', 'xfam_true', acc[1] / N)
    emit('all', 'xfam_imputed', acc[2] / N)
    emit('all', 'xfam_missed', (acc[1] - acc[2]) / N)
    emit('all', 'xfam_errcov', acc[3] / N)


def trio_rows(res, pp, truth, emit, cache, threads):
    """Trio GWAS at the causal sites with the method's parental sums against the true parents:
    slopes of the direct and parental estimates on the true direct (beta) and parental (delta)
    effects, jointly."""
    from falconer import gwas
    rows = pp['rows'][pp['acc']['n'] > 0]
    if rows.size < 200:
        return
    sites = truth.sites_gwas[truth.valid[truth.sites_gwas]]
    X = unpack(truth.packed, truth.n, rows, sites)
    sh = np.asarray(res.par_sum[pp['sel'][pp['acc']['n'] > 0]], dtype=np.float32)[:, sites]
    y = truth.y[rows]
    key = rows.tobytes()
    if key not in cache:
        St = truth.S[rows][:, sites]
        r = gwas.assoc(X, y, design='trio', mother=St / 2, father=St / 2, n_threads=threads)
        cache.clear()
        cache[key] = (np.asarray(r.beta[:, 0]), np.asarray(r.beta_parental[:, 0]))
    bo, po = cache[key]
    r = gwas.assoc(X, y, design='trio', mother=sh / 2, father=sh / 2, n_threads=threads)
    bm, pm = np.asarray(r.beta[:, 0]), np.asarray(r.beta_parental[:, 0])
    D = np.column_stack([truth.beta_true[sites], truth.delta_true[sites]])
    for lab, b, p in (('', bm, pm), ('_oracle', bo, po)):
        cd, _ = _ols_slopes(b, D)
        cp, _ = _ols_slopes(p, D)
        emit('all', 'trio_direct_on_beta' + lab, cd[0])
        emit('all', 'trio_direct_on_delta' + lab, cd[1])
        emit('all', 'trio_parental_on_delta' + lab, cp[1])
        emit('all', 'trio_parental_on_beta' + lab, cp[0])
    cdd, _ = _ols_slopes(bm - bo, D)
    emit('all', 'trio_direct_diff_on_beta', cdd[0])
    emit('all', 'trio_direct_diff_on_delta', cdd[1])
    emit('all', 'trio_direct_rmsd', float(np.sqrt(np.nanmean((bm - bo) ** 2))))
    emit('all', 'trio_n', rows.size)


# ---- one variant ---------------------------------------------------------------------------------------

def run_variant(sim, pop_key, variant, size, seed, threads, methods, log):
    fi = _falconer()
    from falconer.fam_impute import MeanModel
    inp = sim['inp']
    V = VARIANTS[variant]
    packed, n = inp.geno
    fam_true = inp.fam
    rows_out = []
    scen = V['scenario'] or POPS[pop_key]['scenario']

    def emitter(method, label, key):
        def emit(cls, metric, value):
            rows_out.append(dict(scenario=scen, pop=pop_key, variant=variant, size=size, seed=seed,
                                 method=method, key=key, cls=cls, metric=metric,
                                 value=float(value) if value is not None else np.nan))
        return emit

    t0 = time.time()
    # genotypes of the variant (S4: missing calls)
    if V.get('miss'):
        rng = np.random.default_rng(seed + 77)
        m = packed.shape[0]
        r = V['miss']
        if V.get('batch'):
            batch = rng.integers(0, 4, n)
            bad = rng.random((4, m)) < 0.2
            rate = np.where(bad[batch], 4 * r, 0.25 * r)
            mask = rng.random((n, m)) < rate
        else:
            mask = rng.random((n, m)) < r
        packed = set_missing(packed, n, mask)
        log('variant %s: %.2f%% of calls set missing' % (variant, 100 * mask.mean()))
    fam = fam_true
    kinship = 'expected'
    affected = None
    truth = Truth(sim, packed, n, fam_true, size)
    if V['scenario'] == 'S5':
        arrays = inp.arrays
        ped, affected = perturb_pedigree(arrays, V['ped'], 0.1, seed + 5)
        phi = grm_kinship(packed, n, truth.p) if V.get('realized') else None
        fam, _ = structure_graph(ped, arrays['row'], n, phi)
        kinship = 'realized' if V.get('realized') else 'expected'
        truth.affected = affected
        log('variant %s: %d probands with a changed recorded family; kinship %s'
            % (variant, affected.size, kinship))
    ibd_true = inp.true_ibd()
    if V['scenario'] == 'S5' and V.get('ped') in ('po_fs', 'fs_po'):
        # true IBD of the pairs the wrong pedigree calls full sibs (what an IBD caller returns)
        cp = fam.couples()
        pr = []
        for c in range(cp.indptr.size - 1):
            kids = fam.row[cp.children[cp.indptr[c]:cp.indptr[c + 1]]]
            kids = np.sort(kids[kids >= 0])
            pr.extend((a, b) for i, a in enumerate(kids) for b in kids[i + 1:])
        ibd_true = inp.true_ibd(np.asarray(pr, dtype=np.int64).reshape(-1, 2))
    ibd_arr = ibd_true.arrays()
    base_kw = dict(chrom=inp.chrom, pos=inp.pos, cm=inp.cm, n_threads=threads, kinship=kinship,
                   betas=truth.B)
    t_setup = time.time() - t0
    emitter('setup', '', '')('all', 'seconds', t_setup)
    # HB-4: the relative-availability classes (method-free): probands, the messages' mean R^2
    # of the latent sides, and the design's predicted share of snipar's error removed
    emc = emitter('classes', '', '')
    for name, sel in rel_groups(truth.relcls):
        emc(name, 'n_probands', int(sel.sum()))
        if sel.any():
            emc(name, 'pred_removed', float(np.mean(truth.pred[sel])))
            r2s = truth.r2rel[sel]
            if np.isfinite(r2s).any():
                emc(name, 'r2_msg_mean', float(np.nanmean(r2s)))
    emc('all', 'xfam_n_pairs', truth.xpairs.shape[0])
    # the PC mean model, fitted once on its default fit set (genotyped people unrelated beyond
    # degree 3, task F1; BEN-1 passed its own greedy set, `unrelated_set`)
    pcm = None
    need_pc = any(o.get('pc') for lab, k, o in METHODS if lab in methods)
    if need_pc:
        t1 = time.time()
        _reset_peak()
        rss0 = _status('VmRSS')
        try:
            pcm = MeanModel.pc((packed, n), np.arange(packed.shape[0]), fam,
                               n_threads=threads, max_pcs=10)
            n_fit = int(pcm.diagnostics.get('n_fit', -1))
            em = emitter('pc_model', '', '')
            em('all', 'seconds', time.time() - t1)
            em('all', 'peak_extra_bytes', _status('VmHWM') - rss0)
            em('all', 'n_unrelated', n_fit)
            em('all', 'n_pcs', getattr(pcm, 'n_pcs', np.nan))
            log('PC mean: %d unrelated rows, K = %s, %.1f s' % (n_fit, getattr(pcm, 'n_pcs', '?'),
                                                               time.time() - t1))
        except Exception as e:                                   # noqa: BLE001
            log('PC mean failed: %r' % (e,))
            pcm = None
    uaf_see = None
    rdr_cache, trio_cache = {}, {}
    haps = None
    for lab, key, opt in METHODS:
        if lab not in methods:
            continue
        emit = emitter(lab, lab, key if isinstance(key, str) else '>'.join(key))
        kw = dict(base_kw)
        if opt.get('pc'):
            if pcm is None:
                emit('all', 'error', 1.0)
                continue
            kw['mean'] = pcm
        if opt.get('ibd') == 'true':
            kw['ibd'] = ibd_arr
        elif opt.get('ibd') == 'infer':
            kw['ibd'] = 'infer'
        if opt.get('phased'):
            if haps is None:
                haps = sim['haplotypes']()
            kw['phased'] = haps
        _reset_peak()
        rss0 = _status('VmRSS')
        t1 = time.time()
        try:
            res = fi.impute((packed, n), fam, key, **kw)
        except Exception as e:                                   # noqa: BLE001
            log('%-22s ERROR %r' % (lab, e))
            log(traceback.format_exc(limit=3))
            emit('all', 'error', 1.0)
            continue
        sec = time.time() - t1
        emit('all', 'seconds', sec)
        emit('all', 'peak_extra_bytes', _status('VmHWM') - rss0)
        pp = per_proband(res, truth)
        accuracy_rows(pp, truth, uaf_see, emit)
        if lab == 'uaf_pop':
            uaf_see = np.full(n, np.nan)
            uaf_see[pp['rows']] = pp['acc']['see']
        gv_rows(res, pp, truth, emit)
        if V['scenario'] != 'S5' and lab in DOWNSTREAM:
            try:
                rdr_rows(res, pp, truth, emit, rdr_cache, threads)
                trio_rows(res, pp, truth, emit, trio_cache, threads)
            except Exception as e:                               # noqa: BLE001
                log('%-22s downstream ERROR %r' % (lab, e))
                log(traceback.format_exc(limit=3))
        if V['scenario'] != 'S5' and lab in XFAM:
            xfam_rows(res, pp, truth, emit)
        # glaive's solver choice (FI-7): neighborhood sizes and how many sets the cap cut
        for dk, dv in (res.diagnostics or {}).items():
            if isinstance(dv, dict) and 'max_neighborhood_obs' in dv:
                for kk in ('max_neighborhood_obs', 'n_sets_capped', 'n_targets_neighborhood',
                           'max_group_obs', 'pcov_two_set_pairs'):
                    if kk in dv:
                        emit('diag:' + str(dk), kk, dv[kk])
        # snipar_rel (HB-4): couples whose prior is not Hardy-Weinberg; core mismatches; the
        # cascade's per-SNP fills
        for dk, dv in (res.diagnostics or {}).items():
            if isinstance(dv, dict) and isinstance(dv.get('relatives'), dict):
                rr = dv['relatives']
                for kk in ('n_targets', 'n_with_relatives', 'n_sides_with_relatives', 'r2_mean'):
                    if kk in rr:
                        emit('diag:' + str(dk), kk, rr[kk])
                pc_ = dv.get('pcov')
                if isinstance(pc_, dict) and 'mismatch_cells' in pc_:
                    emit('diag:' + str(dk), 'mismatch_cells', pc_['mismatch_cells'])
                pe_ = dv.get('mendelian')
                if isinstance(pe_, dict):                 # HB-5: the exact prior's counts
                    for kk in ('n_exact', 'n_fallback', 'n_no_relatives', 'n_shapes',
                               'nodes_mean', 'evidence_mean', 'inconsistent_cells'):
                        if kk in pe_:
                            emit('diag:' + str(dk), 'mendelian_' + kk, pe_[kk])
                    for w_, c_ in (pe_.get('width') or {}).items():
                        emit('diag:' + str(dk), 'mendelian_width%d' % int(w_), c_)
        cf = (res.diagnostics or {}).get('cascade_fill')
        if isinstance(cf, (int, float, np.integer, np.floating)):
            emit('diag:cascade', 'fill_cells', cf)
        elif isinstance(cf, dict):
            for kk, vv in cf.items():
                if isinstance(vv, (int, float, np.integer, np.floating)):
                    emit('diag:cascade', 'fill_' + str(kk), vv)
        src = dict(zip(*np.unique(np.asarray(res.source).astype(str), return_counts=True)))
        if lab.startswith('best'):
            for s_, c_ in src.items():
                emit('source:' + (s_ or 'none'), 'n_probands', c_)
        log('%-22s %6.1f s  n=%5d  r2=%s' % (lab, sec, int((pp['acc']['n'] > 0).sum()),
                                            _fmt(_pooled(pp['acc'], np.flatnonzero(pp['acc']['n'] > 0)))))
        del res, pp
    # arbitrary nodes: latent grandparents and masked genotyped sibs (base of rm only)
    if variant == 'base' and pop_key == 'rm' and SIZES[size]['n_nodes_test'] > 0:
        node_rows(sim, packed, n, size, seed, threads, emitter, log)
    return rows_out


def _fmt(st):
    return 'nan' if st is None else '%.3f' % st['r2']


def node_rows(sim, packed, n, size, seed, threads, emitter, log):
    fi = _falconer()
    inp = sim['inp']
    fam = inp.fam
    a = inp.arrays
    rng = np.random.default_rng(seed + 9)
    k = SIZES[size]['n_nodes_test']
    gen = a['generation']
    G = int(gen.max())
    row = a['row']
    mo, fa = a['mother'], a['father']
    # latent grandparents of genotyped members of the last generation
    kids = np.flatnonzero((row >= 0) & (gen == G))
    gp = np.concatenate([mo[mo[kids][mo[kids] >= 0]], fa[mo[kids][mo[kids] >= 0]],
                         mo[fa[kids][fa[kids] >= 0]], fa[fa[kids][fa[kids] >= 0]]])
    gp = np.unique(gp[gp >= 0])
    gp = gp[row[gp] < 0]
    # genotyped members of the last generation with a genotyped full sib
    key = np.where((mo >= 0) & (fa >= 0), mo * np.int64(mo.size) + fa, -1)
    kk = key[kids]
    u, cnt = np.unique(kk[kk >= 0], return_counts=True)
    sib = kids[np.isin(kk, u[cnt >= 2])]
    for lab, nodes in (('grandparent', gp), ('masked_sib', sib)):
        if nodes.size == 0:
            continue
        nodes = np.sort(rng.choice(nodes, min(k, nodes.size), replace=False))
        emit = emitter('glaive[nodes]', 'glaive', 'impute_nodes')
        t1 = time.time()
        try:
            r = fi.impute_nodes((packed, n), fam, nodes, n_threads=threads)
        except Exception as e:                                   # noqa: BLE001
            log('impute_nodes %s ERROR %r' % (lab, e))
            emit(lab, 'error', 1.0)
            continue
        est = np.asarray(r.dosage, dtype=np.float64)
        tru = inp.true_node_genotypes(nodes).astype(np.float64)
        p = np.asarray(inp.freq, dtype=np.float64)
        ok = (np.minimum(p, 1 - p) >= 0.01)
        sig = np.sqrt(2 * p * (1 - p))
        U = (est[:, ok] - 2 * p[ok]) / sig[ok]
        T = (tru[:, ok] - 2 * p[ok]) / sig[ok]
        fin = np.isfinite(U) & np.isfinite(T)
        u, t = U[fin], T[fin]
        c = np.cov(u, t)
        emit(lab, 'seconds', time.time() - t1)
        emit(lab, 'n_nodes', nodes.size)
        emit(lab, 'r2', c[0, 1] ** 2 / (c[0, 0] * c[1, 1]))
        emit(lab, 'slope', c[0, 1] / c[0, 0])
        emit(lab, 'mse', float(np.mean((u - t) ** 2)))
        tau2 = np.asarray(r.tau2, dtype=np.float64)
        emit(lab, 'tau2_reported', float(np.nanmean(tau2)))
        emit(lab, 'tau2_ratio', float(np.mean((u - t) ** 2) / np.nanmean(tau2)))
        emit(lab, 'theta_reported', float(np.nanmean(np.asarray(r.theta, dtype=np.float64))))
        log('impute_nodes %-12s n=%d r2=%.3f mse/tau2=%.3f'
            % (lab, nodes.size, c[0, 1] ** 2 / (c[0, 0] * c[1, 1]),
               np.mean((u - t) ** 2) / np.nanmean(tau2)))


# ---- commands ------------------------------------------------------------------------------------------

def _write(rows, path):
    import csv
    cols = ('scenario', 'pop', 'variant', 'size', 'seed', 'method', 'key', 'cls', 'metric', 'value')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def cmd_run(a):
    os.makedirs(a.work, exist_ok=True)
    # glaive[precision] is a default method at the small size only (BEN-2 F4: it did not finish
    # one call in 4 h at medium)
    methods = ([m for m, _, _ in METHODS if m not in OPT_IN
                and not (m == 'glaive[precision]' and a.size != 'small')]
               if a.methods == 'all' else a.methods.split(','))
    variants = a.variants.split(',')
    logf = open(os.path.join(a.work, 'log_%s_%s_s%d.txt' % (a.pop, a.size, a.seed)), 'a')

    def log(*x):
        line = ' '.join(str(v) for v in x)
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    t0 = time.time()
    _reset_peak()
    sim = simulate(a.pop, a.size, a.seed)
    inp = sim['inp']
    log(write_profiles(sim, os.path.join(a.work, 'profiles_%s_%s_s%d.json'
                                         % (a.pop, a.size, a.seed))))
    log('== %s (%s) size %s seed %d: %d genotyped, %d graph nodes, %d SNPs, simulated in %.1f s'
        % (a.pop, POPS[a.pop]['scenario'], a.size, a.seed, inp.view.n, inp.nodes.size, inp.view.m,
           time.time() - t0))
    for v in variants:
        out = os.path.join(a.work, 'rows_%s_%s_%s_s%d%s.csv' % (a.pop, v, a.size, a.seed,
                                                              '_' + a.tag if a.tag else ''))
        if os.path.exists(out) and not a.force:
            log('-- %s: done already (%s)' % (v, out))
            continue
        meth = methods
        if VARIANTS[v]['scenario'] == 'S5':
            meth = [m for m in methods if m in S5_METHODS]
        log('-- variant %s (%d methods)' % (v, len(meth)))
        t1 = time.time()
        rows = run_variant(sim, a.pop, v, a.size, a.seed, a.threads, meth, log)
        _write(rows, out)
        log('-- variant %s done in %.1f s, %d rows -> %s' % (v, time.time() - t1, len(rows), out))
    log('== %s done in %.1f s; process peak RSS %.2f GB'
        % (a.pop, time.time() - t0, _status('VmHWM') / 2 ** 30))


def cmd_suite(a):
    t0 = time.time()
    pops = [p for p, _ in SUITE] if a.pops == 'all' else a.pops.split(',')
    for seed in [int(x) for x in a.seeds.split(',')]:
        for pop, variants in SUITE:
            if pop not in pops:
                continue
            b = argparse.Namespace(**vars(a))
            b.pop, b.variants, b.seed = pop, ','.join(variants), seed
            try:
                cmd_run(b)
            except Exception:                                    # noqa: BLE001
                traceback.print_exc()
    print('suite done in %.1f s' % (time.time() - t0))


def _report():
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import report
    return report


def main(argv=None):
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'suite'):
        p = sub.add_parser(name)
        p.add_argument('--work', required=True)
        p.add_argument('--size', default='small', choices=sorted(SIZES))
        p.add_argument('--seed', type=int, default=1)
        p.add_argument('--threads', type=int, default=1)
        p.add_argument('--methods', default='all')
        p.add_argument('--m', type=int, default=None, help='SNPs (overrides the size)')
        p.add_argument('--force', action='store_true')
        p.add_argument('--tag', default='', help='suffix of the rows file (partial method sets)')
        p.add_argument('--no-nodes', action='store_true', help='skip the impute_nodes test')
        if name == 'run':
            p.add_argument('--pop', required=True, choices=sorted(POPS))
            p.add_argument('--variants', default='base')
        else:
            p.add_argument('--pops', default='all')
            p.add_argument('--seeds', default='1', help='replicates, e.g. 1,2,3')
    for name in ('table', 'figures'):
        p = sub.add_parser(name)
        p.add_argument('--work', required=True)
        if name == 'figures':
            p.add_argument('--size', default=None)
    a = ap.parse_args(argv)
    if getattr(a, 'no_nodes', False):
        SIZES[a.size] = dict(SIZES[a.size], n_nodes_test=0)
    if getattr(a, 'm', None) and a.cmd in ('run', 'suite'):
        SIZES[a.size] = dict(SIZES[a.size], m=a.m)
    if a.cmd == 'run':
        cmd_run(a)
    elif a.cmd == 'suite':
        cmd_suite(a)
    elif a.cmd == 'table':
        _report().table(a.work)
    else:
        _report().figures(a.work, a.size)


if __name__ == '__main__':
    main()
