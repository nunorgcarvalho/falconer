#!/usr/bin/env python3
r"""J-0: headroom for a joint pedImpute + transmission design (notes/fam_impute/
joint_pedimpute_transmission.md, sections 7-8).  Simulated data only; aggregates only.

Three measurements, on populations that follow the TM-1 benches' demography (`rm`, `dense`,
`bn05_sparse` of `vs_popstatgensim.POPS`, same sampling fractions and offspring laws) and on
popstatgensim's UK Biobank-like preset, with a human-sized genome (22 chromosomes), birth years
and exact IBD segments of at least 3 cM, so that pedImpute's likelihood library applies:

1. Where the true pedigree stands in pedImpute's candidate list.  pedImpute's default layer 3
   (`dense.infer_pedigrees_dense`: exact search of the blocks within budget, cousin fallback,
   windows of 8 people) runs on the pair table; every exactly searched block or piece and every
   window is a *job*.  A job's kept hypotheses (log score within log(1e6) of the best, the
   search's wide window; the default output is those within log(1e3)) are compared with the true
   pedigree by their pair types: a hypothesis matches the truth when every pair of the job's
   people has the true explicit type (degrees 1 to 3) in it.  Reported: rank, posterior weight,
   and whether the truth is in the list at all.
2. Candidates per window under the proposal rule (side note section 3.2 and joint note section 5:
   across degrees prune by the composite score as today, within a degree keep every type and
   placement whose prior and age terms are within Delta of the best).  The rule is emulated by the
   search itself: each pair's evidence and layer-1 posterior are replaced by their within-degree
   mixture (flat across the types of a degree, the degree's mass kept), so the search keeps every
   within-degree alternative that the prior, the ages and the degree-level evidence allow.
3. Imputation error with the true pedigree against pedImpute's weights, with `snipar_rel`
   (prior='mendelian', true IBD) as the imputer (`impute` stage).

Stages (each reads the previous one's output in --work):

    python3 fam_impute/bench/j0_headroom.py prepare --pop rm --seed 1 --work W
    python3 fam_impute/bench/j0_headroom.py pedimpute --work W --procs 8
    python3 fam_impute/bench/j0_headroom.py impute --work W [--ranks 5]
    python3 fam_impute/bench/j0_headroom.py report --work W1,W2,...

popstatgensim through PYTHONPATH (its src/ directory).
"""
import argparse
import math
import os
import pickle
import sys
import time
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE, os.path.join(ROOT, 'ped_impute', 'sim')):
    if p not in sys.path:
        sys.path.insert(0, p)

from falconer.ped_impute import types as T          # noqa: E402

# demography as in vs_popstatgensim.POPS (generation size is the TM-1 'small' size times n_mult,
# scaled by --n)
POPS = {
    'rm': dict(n=6000, gens=5, fractions=(0.2, 0.35, 0.6), offspring='poisson'),
    'dense': dict(n=6000, gens=5, fractions=(0.1, 0.5, 1.0), offspring='dispersed'),
    'bn05_sparse': dict(n=24000, gens=5, demes=2, fst=0.05, mig=0.0,
                        fractions=(0.03, 0.06, 0.12), offspring='poisson'),
    'ukb_like': dict(ukb=True, n_cohort=10000),
}
DISPERSED = (0.45, 0.10, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02)
N_SITES = 4000
MIN_CM = 3.0
PHI_SIB = 0.15              # listed pairs at least this related get true IBD states (imputation)
D_MAX = 6
THRESH = (math.log(10.0), math.log(100.0), math.log(1000.0), math.log(1e6))


def log(*a):
    print(*a, flush=True)


def _dump(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f, protocol=4)


def _load(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


# ---- prepare: simulate, sample, pair table, truth ----------------------------------------------

def simulate(pop_key, seed, scale):
    import popstatgensim as psg
    from popstatgensim import profiles
    from popstatgensim.cohort import Cohort
    from popstatgensim.mating import Mating, Offspring
    from popstatgensim.population import BirthYearModel, assign_birth_years
    P = POPS[pop_key]
    gmap = psg.GenomeMap.human_like(N_SITES)
    if P.get('ukb'):
        sc = profiles.simulation('ukb_like').cohort(
            int(P['n_cohort'] * scale), population_seed=seed, sampling_seed=seed + 2,
            genome=gmap, storage='mosaic')
        cohort = sc.cohort
        return cohort.pop, cohort, np.asarray(cohort.idx)
    n = int(P['n'] * scale)
    mating = Mating(offspring=(Offspring.pmf(np.asarray(DISPERSED))
                               if P['offspring'] == 'dispersed' else Offspring.poisson()))
    kw = {}
    if P.get('demes'):
        k = P['demes']
        kw['founders'] = psg.founders.Structured.islands(k, n=n // k, fst=P['fst'])
        kw['structure'] = psg.Structure.islands(k, n=n // k, m=P['mig'])
    else:
        kw['founders'] = psg.founders.Independent(n=n)
    pop = psg.Population(genome=gmap, mating=mating, seed=seed, storage='mosaic', **kw)
    pop.run(P['gens'])
    assign_birth_years(pop, BirthYearModel(method='joint'), seed=seed + 1)
    ind = pop.individuals
    gen = np.asarray(ind.generation)
    G = int(gen.max())
    rng = np.random.default_rng(seed + 1000)
    idx = np.sort(np.concatenate([np.flatnonzero((gen == G - 2 + i) & (rng.random(gen.size) < f))
                                  for i, f in enumerate(P['fractions'])]))
    return pop, Cohort(pop, idx), idx


def close_pairs(pop, idx, depth=3):
    """Cohort-row pairs (i < j) that share an ancestor within `depth` generations of either
    (every pair of true degree 1 to 3 is among them)."""
    ind = pop.individuals
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    cur = idx.copy()
    rows = np.arange(idx.size)
    A, R = [idx], [rows]
    for _ in range(depth):
        m = np.concatenate([mo[cur], fa[cur]])
        r = np.concatenate([rows, rows])
        ok = m >= 0
        cur, rows = m[ok], r[ok]
        A.append(cur)
        R.append(rows)
    anc = np.concatenate(A)
    row = np.concatenate(R)
    o = np.argsort(anc, kind='stable')
    anc, row = anc[o], row[o]
    cut = np.flatnonzero(anc[1:] != anc[:-1]) + 1
    out = set()
    for g in np.split(row, cut):
        g = np.unique(g)
        if g.size > 1:
            a, b = np.triu_indices(g.size, 1)
            out.update(zip(g[a].tolist(), g[b].tolist()))
    pr = np.array(sorted(out), dtype=np.int64).reshape(-1, 2)
    return pr


def stage_prepare(a):
    import check_pairs as CQ
    from falconer.ped_impute import validate as V
    from popstatgensim.cohort import relatedness as Rel
    from popstatgensim.cohort.famimpute import fam_impute_input
    os.makedirs(a.work, exist_ok=True)
    t0 = time.time()
    pop, cohort, idx = simulate(a.pop, a.seed, a.scale)
    n = idx.size
    log('%s seed %d: %d individuals, %d sampled (%.0f s)' % (a.pop, a.seed, pop.individuals.n, n,
                                                          time.time() - t0))
    t0 = time.time()
    inp, _ = CQ.cohort_input(pop, idx, MIN_CM, seed=a.seed + 3)
    ps = inp.pair_summary
    log('pair table: %d listed pairs (%.0f s)' % (len(ps['id1']), time.time() - t0))
    # true types of every pair of degree 1 to 3 (listed or not), from i's view with i < j rows
    t0 = time.time()
    pr = close_pairs(pop, idx)
    t = Rel.pair_types(pop.pedigree, idx[pr[:, 0]], idx[pr[:, 1]])
    cls = V.scored_truth(t, D_MAX)
    deg = np.asarray(t['degree'])
    keep = ((deg >= 1) & (deg <= 3)) | (np.asarray(cls) == 'CX')
    truth = dict(i=pr[keep, 0], j=pr[keep, 1], cls=np.asarray(cls)[keep].astype(str),
                 degree=deg[keep])
    log('true close pairs: %d (of %d candidates; %.0f s)' % (keep.sum(), pr.shape[0],
                                                           time.time() - t0))
    # imputation inputs: genotypes, the truth, family arrays, IBD states of the pairs that may be
    # sibs under some hypothesis
    t0 = time.time()
    fi_inp = fam_impute_input(cohort, window=3)
    packed, n_rows = fi_inp.geno
    S = fi_inp.true_parent_sum().astype(np.float32)
    iid = np.asarray(inp.individuals['iid']).astype(str)
    pos_of = {s: q for q, s in enumerate(iid.tolist())}
    i1 = np.array([pos_of[s] for s in np.asarray(ps['id1']).astype(str)])
    i2 = np.array([pos_of[s] for s in np.asarray(ps['id2']).astype(str)])
    phi = 0.25 * np.asarray(ps['ibd1'], float) + 0.5 * np.asarray(ps['ibd2'], float)
    sib = np.asarray(cohort.pairs('full_siblings')).reshape(-1, 2)
    cand = np.unique(np.concatenate([np.stack([np.minimum(i1, i2), np.maximum(i1, i2)], 1)[
        phi >= PHI_SIB], np.sort(sib, axis=1)]), axis=0)
    ibd = fi_inp.true_ibd(cand).arrays()
    imp = dict(arrays=fi_inp.arrays, packed=packed, n=int(n_rows), S=S, freq=np.asarray(fi_inp.freq),
               chrom=fi_inp.chrom, pos=fi_inp.pos, cm=fi_inp.cm, ibd=ibd, ibd_pairs=cand,
               iid=iid)
    log('imputation inputs: %d sites, %d IBD pairs (%.0f s)' % (S.shape[1], cand.shape[0],
                                                              time.time() - t0))
    _dump(dict(pop=a.pop, seed=a.seed, scale=a.scale, inp=inp, truth=truth, idx=idx,
               n_total=int(pop.individuals.n)), os.path.join(a.work, 'prep.pkl'))
    _dump(imp, os.path.join(a.work, 'imp.pkl'))


# ---- pedimpute: layers 1 to 3, jobs with the truth and the proposal rule ------------------------

_CTX = {}


def truth_signature(reps, keys=None):
    """frozenset of (a, b, code) over pairs of positions a < b of `reps` (only those in `keys`
    when given) with a true explicit type of degree 1 to 3 (a's view), and whether such a true
    pair is complex."""
    out, cx = [], False
    r = np.asarray(reps)
    pos = _CTX['truth_pos']
    for u in range(r.size):
        for v in range(u + 1, r.size):
            if keys is not None and (u, v) not in keys:
                continue
            lo, hi = (r[u], r[v]) if r[u] < r[v] else (r[v], r[u])
            c = pos.get((int(lo), int(hi)))
            if c is None:
                continue
            if c == 'CX':
                cx = True
                continue
            tt = T.get_type(c)
            if not (tt.explicit and tt.degree is not None and 1 <= tt.degree <= 3):
                continue
            out.append((u, v, c if r[u] < r[v] else T.reverse(c)))
    return frozenset(out), cx


def hyp_signature(types, keys=None):
    out = []
    for (a, b), c in types.items():
        if keys is not None and (a, b) not in keys:
            continue
        tt = T.get_type(c)
        if tt.explicit and tt.degree is not None and 1 <= tt.degree <= 3:
            out.append((a, b, c))
    return frozenset(out)


def make_flat(res):
    """(loglik, post) of `res` with the evidence and the layer-1 posterior of every pair flat
    across the explicit types of a degree (degrees 1 to 3): the degree's prior-weighted mean
    likelihood and its posterior mass split evenly."""
    from scipy import special
    codes = list(res.codes)
    ll, lp, post = res.loglik, res.logprior, res.post
    LL, PP = ll.copy(), post.copy()
    for d in (1, 2, 3):
        cols = np.array([k for k, c in enumerate(codes)
                         if T.get_type(c).explicit and T.get_type(c).degree == d], dtype=np.int64)
        if cols.size < 2:
            continue
        w = lp[:, cols]
        mix = special.logsumexp(w + ll[:, cols], axis=1) - special.logsumexp(w, axis=1)
        LL[:, cols] = mix[:, None]
        PP[:, cols] = (post[:, cols].sum(axis=1) / cols.size)[:, None]
    return LL, PP


class _Overlay:
    """Row access to a flat array with some rows zeroed (the driver's flat fallback rows)."""

    def __init__(self, base, zero):
        self.base, self.zero = base, zero

    def __getitem__(self, r):
        v = self.base[r]
        return np.zeros_like(v) if int(r) in self.zero else v


def job_summary(kind, brw, br, brf, n_people, sig, cx, quot, keys=None, sigF=None):
    """Aggregates of one job."""
    out = dict(kind=kind, n_people=int(n_people), n_uncertain=int(brw.stats['n_uncertain']),
               seconds=float(brw.stats['seconds']), approximate=bool(brw.approximate),
               residual=float(br.residual), n_wide=len(brw.hypotheses), n_kept=len(br.hypotheses),
               truth_complex=bool(cx))
    sc = np.array([h.log_score for h in brw.hypotheses])
    best = float(sc.max())
    match = np.array([hyp_signature(h.types, keys) == sig for h in brw.hypotheses], dtype=bool)
    out['best_p_wide'] = float(np.exp(sc.max() - np.logaddexp.reduce(sc)))
    out['entropy_kept'] = float(br.entropy)
    # the default list is the wide one trimmed to log(1e3) of the best
    kept = sc >= best - THRESH[2]
    order = np.argsort(-sc, kind='stable')
    rank = np.empty_like(order)
    rank[order] = np.arange(1, order.size + 1)
    out['n_within'] = {('%g' % math.exp(t)): int((sc >= best - t).sum()) for t in THRESH}
    if sigF is not None:                      # truth over every pair of the job's people
        mF = np.array([hyp_signature(h.types) == sigF for h in brw.hypotheses], dtype=bool)
        out['truth_full'] = dict(found=bool(mF.any()),
                                 rank=int(rank[np.flatnonzero(mF)[0]]) if mF.any() else -1)
    if match.any():
        q = int(np.flatnonzero(match)[0])
        lse_k = float(np.logaddexp.reduce(sc[kept]))
        out['truth'] = dict(found=True, rank=int(rank[q]), in_kept=bool(kept[q]),
                            logdiff=float(best - sc[q]),
                            p_kept=float(np.exp(np.logaddexp.reduce(sc[match & kept]) - lse_k)
                                         * (1.0 - br.residual)) if (match & kept).any() else 0.0,
                            p_wide=float(np.exp(np.logaddexp.reduce(sc[match])
                                                - np.logaddexp.reduce(sc))),
                            n_match=int(match.sum()))
    else:
        out['truth'] = dict(found=False)
    if brf is not None:
        fs = np.array([h.log_score for h in brf.hypotheses])
        fb = float(fs.max())
        fm = np.array([hyp_signature(h.types, keys) == sig for h in brf.hypotheses], dtype=bool)
        f = dict(approximate=bool(brf.approximate), seconds=float(brf.stats['seconds']),
                 n_wide=len(fs), n_within={('%g' % math.exp(t)): int((fs >= fb - t).sum())
                                           for t in THRESH},
                 expanded=int(brf.stats.get('expanded', -1)))
        if fm.any():
            q = int(np.flatnonzero(fm)[0])
            fo = np.argsort(-fs, kind='stable')
            fr = np.empty_like(fo)
            fr[fo] = np.arange(1, fo.size + 1)
            f['truth'] = dict(found=True, rank=int(fr[q]), logdiff=float(fb - fs[q]),
                              in_1e3=bool(fs[q] >= fb - THRESH[2]))
        else:
            f['truth'] = dict(found=False)
        out['flat'] = f
    if quot:
        out['hyps'] = [dict(p=float(h.p), mother=h.partition.quotient().mother,
                            father=h.partition.quotient().father,
                            row=h.partition.quotient().row,
                            node_of_row=h.partition.quotient().node_of_row,
                            sex=h.partition.quotient().sex) for h in br.hypotheses]
        out['reps'] = np.asarray(br.reps)
        out['truth_index'] = (int(np.flatnonzero(
            np.array([hyp_signature(h.types, keys) == sig for h in br.hypotheses]))[0])
            if any(hyp_signature(h.types, keys) == sig for h in br.hypotheses) else -1)
    return out


def _run_j0(job):
    """`dense._run` that also keeps the job's summary: the wide search, the default list, the
    truth's place in them, and the search under the proposal rule."""
    from falconer.ped_impute import dense as Dn
    from falconer.ped_impute import multiway as MW
    from falconer.ped_impute import search as Se
    kind, key = job
    L2x, res, b, rows, kw = Dn._JOBS[key]
    skw = {k: v for k, v in kw.items() if not k.startswith('_')}
    mws = kw['_multiway']
    t0 = time.perf_counter()
    brw = Se.search_block(L2x, res, b, rows=rows, delta=mws['search_delta'], **skw)
    br = MW.rescore_block(L2x, res, brw, None, rows=rows, delta=mws['delta'],
                          temperature=skw.get('temperature', 1.0),
                          eps_cand=skw.get('eps_cand', Se.DEFAULT_EPS_CAND),
                          weights=mws['weights'])
    reps = np.asarray(brw.reps)
    loc = {int(r): q for q, r in enumerate(reps.tolist())}
    pd = res.data
    keys = set()
    for r in np.asarray(L2x.blocks[b].uncertain, dtype=np.int64).tolist():
        u, v = loc[int(L2x.rep[pd.row1[r]])], loc[int(L2x.rep[pd.row2[r]])]
        if u != v:
            keys.add((min(u, v), max(u, v)))
    sig, cx = truth_signature(reps, keys)
    sigF, _ = truth_signature(reps)
    brf = None
    if _CTX.get('flat') is not None and brw.stats['n_uncertain'] > 0:
        LLF, PPF = _CTX['flat']
        zero = {int(r) for r in rows if not np.any(res.loglik[r])
                and np.any(_CTX['res'].loglik[r])}
        resf = replace(res, loglik=_Overlay(LLF, zero), post=PPF)
        try:
            brf = Se.search_block(L2x, resf, b, rows=rows, delta=THRESH[3], **skw)
        except Exception as e:                                   # noqa: BLE001
            log('flat search failed: %r' % (e,))
    s = job_summary(kind, brw, br, brf, reps.size, sig, cx, quot=(kind == 'block'), keys=keys,
                    sigF=sigF)
    s['seconds_total'] = time.perf_counter() - t0
    s['key'] = key
    if kind == 'window':
        return key, {'pair_post': br.pair_post, 'seconds': br.stats['seconds'],
                     'approximate': bool(br.approximate), 'residual': float(br.residual),
                     'people': int(br.stats['n_people']),
                     'uncertain': int(br.stats['n_uncertain']), 'j0': s}
    for h in br.hypotheses:
        h.partition = None
    br.j0 = s
    return key, br


def _run_all_j0(jobs, procs):
    import multiprocessing as mp
    if procs <= 1 or len(jobs) <= 1:
        out = [_run_j0(j) for j in jobs]
    else:
        with mp.get_context('fork').Pool(procs) as pool:
            out = pool.map(_run_j0, jobs, chunksize=1)
    for key, o in out:
        _CTX.setdefault('jobs', []).append(o['j0'] if isinstance(o, dict) else o.j0)
    return out


def stage_pedimpute(a):
    from falconer.ped_impute import dense as Dn
    from falconer.ped_impute import multiway as MW
    from falconer.ped_impute import pairs as Pa
    from falconer.ped_impute import skeleton as Sk
    prep = _load(os.path.join(a.work, 'prep.pkl'))
    inp = prep['inp']
    tr = prep['truth']
    _CTX['truth'] = tr
    _CTX['truth_pos'] = {(int(i), int(j)): c for i, j, c in zip(tr['i'], tr['j'], tr['cls'])}
    t0 = time.time()
    res = Pa.infer_pairs(inp, min_kinship=None, n_iter=60)
    log('layer 1: %d pairs (%.0f s)' % (res.post.shape[0], time.time() - t0))
    t0 = time.time()
    L2 = Sk.build(res, inp.individuals)
    log('layer 2: %d blocks, largest %d (%.0f s)' % (len(L2.blocks),
                                                     max(b.reps.size for b in L2.blocks),
                                                     time.time() - t0))
    _CTX['res'] = res
    _CTX['flat'] = make_flat(res) if not a.no_flat else None
    Dn._run, Dn._run_all = _run_j0, _run_all_j0
    t0 = time.time()
    L3 = MW.infer_pedigrees(L2, res, None, driver='dense', mode='rescore', verbose=True,
                            dense_kw=dict(procs=a.procs, keep_partitions=True,
                                          individuals=inp.individuals,
                                          block_time_limit=a.block_time,
                                          window_time_limit=a.window_time))
    log('layer 3: %.0f s; methods %s' % (time.time() - t0, L3.method_counts()))
    jobs = _CTX['jobs']
    _dump(dict(jobs=jobs, method=L3.method, summary=L3.summary(),
               n=int(L2.n), rows_listed=int(res.post.shape[0]),
               density=L3.density, args=vars(a)), os.path.join(a.work, 'ped.pkl'))
    log('%d jobs' % len(jobs))



# ---- impute: the headroom in imputation error ----------------------------------------------------

def _topo(mother, father):
    """Order of the nodes with every parent before its children."""
    N = len(mother)
    indeg = np.zeros(N, dtype=np.int64)
    kids = [[] for _ in range(N)]
    for c in range(N):
        for p in (mother[c], father[c]):
            if p >= 0:
                indeg[c] += 1
                kids[p].append(c)
    order = [c for c in range(N) if indeg[c] == 0]
    q = 0
    while q < len(order):
        for c in kids[order[q]]:
            indeg[c] -= 1
            if indeg[c] == 0:
                order.append(c)
        q += 1
    if len(order) != N:
        raise ValueError('cycle in the pedigree')
    return np.array(order)


def pedimpute_graph(fi, n, sex_row, blocks, rank_of):
    """FamilyGraph over genotype rows 0..n-1 from pedImpute's block pedigrees: block b uses
    its hypothesis rank_of(b) (index into its kept list); rows in no block get two latent
    parents."""
    mother, father, row, sex = [], [], [], []

    def new(r, s):
        mother.append(-1)
        father.append(-1)
        row.append(r)
        sex.append(s)
        return len(row) - 1

    node_of_row = np.array([new(r, sex_row[r]) for r in range(n)])
    seen = np.zeros(n, dtype=bool)
    for b in blocks:
        reps = b['reps']
        h = b['hyps'][min(rank_of(b), len(b['hyps']) - 1)]
        cn = np.full(len(h['mother']), -1, dtype=np.int64)
        for c in range(len(h['mother'])):
            cn[c] = node_of_row[reps[h['row'][c]]] if h['row'][c] >= 0 else new(-1, int(h['sex'][c]))
        for c in range(len(h['mother'])):
            if h['mother'][c] >= 0:
                mother[cn[c]] = cn[h['mother'][c]]
            if h['father'][c] >= 0:
                father[cn[c]] = cn[h['father'][c]]
        seen[reps] = True
    for r in np.flatnonzero(~seen):
        mother[node_of_row[r]] = new(-1, 0)
        father[node_of_row[r]] = new(-1, 1)
    mother, father = np.array(mother), np.array(father)
    row, sex = np.array(row), np.array(sex, dtype=np.int8)
    o = _topo(mother, father)
    inv = np.empty_like(o)
    inv[o] = np.arange(o.size)
    mp = lambda a: np.where(a >= 0, inv[np.maximum(a, 0)], -1)           # noqa: E731
    return fi.FamilyGraph.from_pedigree(mp(mother)[o], mp(father)[o], row[o], sex[o], n_rows=n)


def sq_errors(imp, rows, par_sum):
    """Per proband sums over valid SNPs of the squared standardized error and of the squared
    standardized truth (see `vs_popstatgensim.per_proband`), and the SNP count."""
    p = np.asarray(imp['freq'], float)
    maf = np.minimum(p, 1 - p)
    vc = np.flatnonzero(maf >= 0.01)
    sig2 = 2 * np.sqrt(2 * p[vc] * (1 - p[vc]))
    mu = 4 * p[vc]
    see = np.zeros(len(rows))
    stt = np.zeros(len(rows))
    cnt = np.zeros(len(rows))
    for a in range(0, len(rows), 1024):
        i = slice(a, a + 1024)
        S = imp['S'][rows[i]][:, vc].astype(np.float64)
        U = np.asarray(par_sum[i], dtype=np.float64)[:, vc]
        fin = np.isfinite(U) & np.isfinite(S)
        E = np.where(fin, (U - S) / sig2, 0.0)
        Tt = np.where(fin, (S - mu) / sig2, 0.0)
        see[i], stt[i], cnt[i] = (E ** 2).sum(1), (Tt ** 2).sum(1), fin.sum(1)
    return see, stt, cnt


def stage_impute(a):
    import vs_popstatgensim as bench
    from falconer import fam_impute as fi
    imp = _load(os.path.join(a.work, 'imp.pkl'))
    ped = _load(os.path.join(a.work, 'ped.pkl'))
    n = imp['n']
    arr = imp['arrays']
    sex_row = np.zeros(n, dtype=np.int8)
    sex_row[arr['row'][arr['row'] >= 0]] = arr['sex'][arr['row'] >= 0]
    fam_true = fi.FamilyGraph.from_pedigree(arr['mother'], arr['father'], arr['row'], arr['sex'],
                                            n_rows=n)
    blocks = [j for j in ped['jobs'] if j['kind'] == 'block' and 'hyps' in j]
    K = int(a.ranks)
    kw = dict(chrom=imp['chrom'], pos=imp['pos'], cm=imp['cm'], n_threads=a.threads)
    ibd = imp['ibd']
    geno = (imp['packed'], n)
    S0 = imp['S']
    probands = np.flatnonzero(np.isfinite(S0[:, 0]))
    log('%d probands with known parents, %d exactly searched jobs' % (probands.size, len(blocks)))

    def run(fam, key, **o):
        t0 = time.time()
        r = fi.impute(geno, fam, key, **kw, **o)
        rows = np.asarray(r.individuals, dtype=np.int64)
        ps = np.full((n, imp['S'].shape[1]), np.nan, dtype=np.float32)
        ps[rows] = np.asarray(r.par_sum, dtype=np.float32)
        log('  %s: %d probands, %.0f s' % (key, rows.size, time.time() - t0))
        return ps

    arms = {}
    arms['uaf'] = run(fam_true, 'uaf_pop')
    # two imputers: snipar_rel with the exact Mendelian prior, which needs genotyped sibs or a
    # parent, and glaive (the BLUP from the genotyped relatives), which also covers probands
    # with only more distant relatives
    for tag, key, o in (('lin', 'snipar_rel:prior=mendelian', dict(ibd=ibd)), ('gl', 'glaive', {})):
        arms[tag + ':true'] = run(fam_true, key, **o)
        runs = []
        for k in range(K):
            fam = pedimpute_graph(fi, n, sex_row, blocks, lambda b, k=k: k)
            runs.append(run(fam, key, **o))
        arms[tag + ':ped_map'] = runs[0]
        # pedImpute's weights: the mixture over its first K hypotheses (weights renormalized)
        mix = runs[0].copy()
        acc = np.zeros_like(runs[0], dtype=np.float64)
        inb = np.zeros(n, dtype=bool)
        for b in blocks:
            w = np.array([h['p'] for h in b['hyps'][:K]])
            w = w / w.sum()
            inb[b['reps']] = True
            for k in range(min(K, len(w))):
                acc[b['reps']] += w[k] * runs[k][b['reps']]
        mix[inb] = acc[inb]
        arms[tag + ':ped_mix'] = mix
        # the truth's hypothesis where it is in the kept list, the top one elsewhere
        fam = pedimpute_graph(fi, n, sex_row, blocks,
                              lambda b: b['truth_index'] if b['truth_index'] >= 0 else 0)
        arms[tag + ':ped_truthpick'] = run(fam, key, **o)
    # per proband bookkeeping
    cls = np.full(n, '', dtype=object)
    cls[probands] = bench.config_classes(fam_true, probands)
    jinfo = np.zeros((n, 4), dtype=np.int64)       # in block job, uncertain pairs, top is truth, truth found
    for b in blocks:
        t = b['truth_index']
        jinfo[b['reps']] = (1, b['n_uncertain'], int(t == 0), int(t >= 0))
    out = dict(rows=probands, cls=cls[probands].astype(str), jinfo=jinfo[probands], arms={})
    for name, ps in arms.items():
        see, stt, cnt = sq_errors(imp, probands, ps[probands])
        out['arms'][name] = dict(see=see, stt=stt, cnt=cnt)
        log('%-18s MSE/Var(T) %.4f (%d probands covered)' % (name, see.sum() / max(stt.sum(), 1e-300), (cnt > 0).sum()))
    _dump(out, os.path.join(a.work, 'imp_result.pkl'))


def restricted_true_graph(fi, arr, n, blk):
    """The true pedigree with every relationship cut that crosses two exactly searched jobs.

    `blk[r]` is the job of genotype row r (-1 for none: the row is its own job).  A link from a
    child to a genotyped parent is kept only when both are in the same job; ungenotyped
    ancestors are copied once per job, so relatives inside a job still share them while pairs
    in different jobs share nothing.  This is the true graph as seen through pedImpute's
    coverage, without any choice among its candidates."""
    mo, fa, rw, sx = arr['mother'], arr['father'], arr['row'], arr['sex']
    N = len(mo)
    key_of = np.where(rw >= 0, np.where(blk[np.maximum(rw, 0)] >= 0, blk[np.maximum(rw, 0)],
                                        -1 - rw), -1)
    mother, father, row, sex = [], [], [], []

    def new(r, s):
        mother.append(-1)
        father.append(-1)
        row.append(r)
        sex.append(s)
        return len(row) - 1

    gnode = {}
    for v in np.flatnonzero(rw >= 0):
        gnode[v] = new(int(rw[v]), int(sx[v]))
    cop = {}

    def get(v, k):
        """Node for true node v as seen from job k."""
        if rw[v] >= 0:
            return gnode[v] if key_of[v] == k else new(-1, int(sx[v]))
        if (v, k) not in cop:
            cop[(v, k)] = new(-1, int(sx[v]))
            nd = cop[(v, k)]
            for lst, par in ((mother, mo[v]), (father, fa[v])):
                if par >= 0:
                    lst[nd] = get(par, k)
        return cop[(v, k)]

    for v in np.flatnonzero(rw >= 0):
        k = key_of[v]
        for lst, par in ((mother, mo[v]), (father, fa[v])):
            if par >= 0:
                lst[gnode[v]] = get(par, k)
    mother, father = np.array(mother), np.array(father)
    row, sex = np.array(row), np.array(sex, dtype=np.int8)
    o = _topo(mother, father)
    inv = np.empty_like(o)
    inv[o] = np.arange(o.size)
    mp = lambda a: np.where(a >= 0, inv[np.maximum(a, 0)], -1)           # noqa: E731
    return fi.FamilyGraph.from_pedigree(mp(mother)[o], mp(father)[o], row[o], sex[o], n_rows=n)


def stage_restrict(a):
    """True-pedigree imputation with the relationships across exactly searched jobs cut
    (isolates the coverage part of the gap to pedImpute); adds arms to imp_result.pkl."""
    from falconer import fam_impute as fi
    imp = _load(os.path.join(a.work, 'imp.pkl'))
    ped = _load(os.path.join(a.work, 'ped.pkl'))
    res = _load(os.path.join(a.work, 'imp_result.pkl'))
    n = imp['n']
    arr = imp['arrays']
    blk = np.full(n, -1)
    for q, j in enumerate(ped['jobs']):
        if j['kind'] == 'block' and 'hyps' in j:
            blk[j['reps']] = q
    fam = restricted_true_graph(fi, arr, n, blk)
    kw = dict(chrom=imp['chrom'], pos=imp['pos'], cm=imp['cm'], n_threads=a.threads)
    geno = (imp['packed'], n)
    for tag, key, o in (('lin', 'snipar_rel:prior=mendelian', dict(ibd=imp['ibd'])), ('gl', 'glaive', {})):
        t0 = time.time()
        r = fi.impute(geno, fam, key, **kw, **o)
        rows = np.asarray(r.individuals, dtype=np.int64)
        ps = np.full((n, imp['S'].shape[1]), np.nan, dtype=np.float32)
        ps[rows] = np.asarray(r.par_sum, dtype=np.float32)
        see, stt, cnt = sq_errors(imp, res['rows'], ps[res['rows']])
        res['arms'][tag + ':true_cut'] = dict(see=see, stt=stt, cnt=cnt)
        log('%s:true_cut MSE/Var(T) %.4f (%d covered, %.0f s)' % (
            tag, see.sum() / max(stt.sum(), 1e-300), (cnt > 0).sum(), time.time() - t0))
    _dump(res, os.path.join(a.work, 'imp_result.pkl'))


def report_restrict(works):
    print('\n### Coverage test: true pedigree with the relationships across exactly searched jobs cut\n')
    print('Same probands as the tables above (covered by every arm shown). "true_cut" keeps only the true '
          'relationships inside one exactly searched job; coverage explains the gap when true_cut is close to ped_map.\n')
    print('| imputer | population | probands | uaf | true | true_cut | ped_map | gap map-true | gap cut-true | share of the gap explained by the cut |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for tag, nm in (('lin', 'snipar_rel'), ('gl', 'glaive')):
        for name, res in works:
            A = res['arms']
            if tag + ':true_cut' not in A:
                continue
            cov = np.ones(len(res['rows']), dtype=bool)
            for k in ('true', 'true_cut', 'ped_map'):
                cov &= A[tag + ':' + k]['cnt'] > 0
            v = {k: (A['uaf'] if k == 'uaf' else A[tag + ':' + k])['see'][cov].sum()
                 / (A['uaf'] if k == 'uaf' else A[tag + ':' + k])['stt'][cov].sum()
                 for k in ('uaf', 'true', 'true_cut', 'ped_map')}
            gm, gc = v['ped_map'] - v['true'], v['true_cut'] - v['true']
            print('| %s | %s | %d | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %s |' % (
                nm, name, cov.sum(), v['uaf'], v['true'], v['true_cut'], v['ped_map'], gm, gc,
                _pct(gc / gm) if abs(gm) > 1e-9 else '-'))


# ---- report ---------------------------------------------------------------------------------------

def _pct(x):
    return '%.1f%%' % (100.0 * x)


def _size_class(u):
    return '1' if u == 1 else '2-3' if u <= 3 else '4-8' if u <= 8 else '9+'


def report_ranks(works):
    print('\n### True pedigree in pedImpute\'s candidate list (jobs with at least one uncertain pair)\n')
    print('| population | job | uncertain pairs | jobs | truth complex or n/a | in the wide list (1e6) '
          '| in the default list (1e3) | top-1 | median rank (found) | rank <= 3 | mean weight of the '
          'truth | mean weight when top-1 is wrong | default list size, mean (p90, max) | approximate |')
    print('|' + '---|' * 14)
    for name, ped in works:
        for kind in ('block', 'window'):
            for sc in ('1', '2-3', '4-8', '9+', 'all'):
                J = [j for j in ped['jobs'] if j['kind'] == kind and j['n_uncertain'] >= 1
                     and (sc == 'all' or _size_class(j['n_uncertain']) == sc)]
                if not J:
                    continue
                ok = [j for j in J if not j['truth_complex']]
                found = [j for j in ok if j['truth']['found']]
                kept = [j for j in found if j['truth']['in_kept']]
                top1 = [j for j in found if j['truth']['rank'] == 1]
                w = np.array([j['truth']['p_kept'] if j['truth']['found'] else 0.0 for j in ok])
                wrong = np.array([not (j['truth']['found'] and j['truth']['rank'] == 1) for j in ok])
                rk = np.array([j['truth']['rank'] for j in found])
                nk = np.array([j['n_kept'] for j in J])
                print('| %s | %s | %s | %d | %d | %s | %s | %s | %s | %s | %.3f | %s | %.1f (%d, %d) | %s |' % (
                    name, kind, sc, len(J), len(J) - len(ok),
                    _pct(len(found) / max(len(ok), 1)), _pct(len(kept) / max(len(ok), 1)),
                    _pct(len(top1) / max(len(ok), 1)),
                    '%g' % np.median(rk) if rk.size else '-',
                    _pct((rk <= 3).sum() / max(len(ok), 1)), w.mean() if w.size else float('nan'),
                    '%.3f' % w[wrong].mean() if wrong.any() else '-',
                    nk.mean(), np.percentile(nk, 90), nk.max(),
                    _pct(np.mean([j['approximate'] for j in J]))))


def report_flat(works):
    print('\n### Candidates per window under the proposal rule (within-degree evidence flat)\n')
    print('| population | job | Delta | jobs | current rule: mean (median, p90, max) | proposal rule: '
          'mean (median, p90, max) | truth in the list, current | truth in the list, proposal | '
          'proposal search approximate |')
    print('|' + '---|' * 9)
    for name, ped in works:
        for kind in ('block', 'window'):
            J = [j for j in ped['jobs'] if j['kind'] == kind and j['n_uncertain'] >= 1 and 'flat' in j]
            if not J:
                continue
            ok = [j for j in J if not j['truth_complex']]
            for tag in ('10', '100', '1000', '1e+06'):
                cur = np.array([j['n_within'][tag] for j in J])
                fl = np.array([j['flat']['n_within'][tag] for j in J])
                lim = {'10': 1, '100': 2, '1000': 3, '1e+06': 4}[tag]
                fnd_c = [j for j in ok if j['truth']['found'] and
                         j['truth']['logdiff'] <= THRESH[lim - 1]]
                fnd_f = [j for j in ok if j['flat']['truth']['found'] and
                         j['flat']['truth']['logdiff'] <= THRESH[lim - 1]]
                print('| %s | %s | %s | %d | %.1f (%g, %g, %d) | %.1f (%g, %g, %d) | %s | %s | %s |' % (
                    name, kind, tag, len(J), cur.mean(), np.median(cur), np.percentile(cur, 90),
                    cur.max(), fl.mean(), np.median(fl), np.percentile(fl, 90), fl.max(),
                    _pct(len(fnd_c) / max(len(ok), 1)), _pct(len(fnd_f) / max(len(ok), 1)),
                    _pct(np.mean([j['flat']['approximate'] for j in J]))))


def report_impute(works):
    arms = ('uaf', 'true', 'ped_truthpick', 'ped_mix', 'ped_map')
    for tag, title in (('lin', 'snipar_rel with the exact prior (probands with a genotyped sib or parent)'),
                       ('gl', 'glaive (BLUP from the genotyped relatives)')):
        print('\n### Imputation error, MSE / Var(T) of the parental sum: %s\n' % title)
        print('Probands covered by the true-pedigree run; "uaf" is the allele-frequency imputation on '
              'the same probands.\n')
        print('| population | subset | probands | ' + ' | '.join(arms) + ' | gap map-true (share of '
              'uaf-true) | gap mix-true | gap truthpick-true |')
        print('|' + '---|' * (len(arms) + 6))
        for name, res in works:
            A = res['arms']
            if tag + ':true' not in A:
                continue
            cov = np.ones(len(res['rows']), dtype=bool)
            for k in ('true', 'ped_map', 'ped_mix', 'ped_truthpick'):
                cov &= A[tag + ':' + k]['cnt'] > 0
            for label, sel in (('all covered', cov),
                               ('in an exact job with uncertain pairs',
                                cov & (res['jinfo'][:, 0] == 1) & (res['jinfo'][:, 1] >= 1)),
                               ('... top-1 is the truth', cov & (res['jinfo'][:, 0] == 1)
                                & (res['jinfo'][:, 1] >= 1) & (res['jinfo'][:, 2] == 1)),
                               ('... top-1 is not the truth', cov & (res['jinfo'][:, 0] == 1)
                                & (res['jinfo'][:, 1] >= 1) & (res['jinfo'][:, 2] == 0))):
                if sel.sum() < 10:
                    continue
                v = {}
                for k in arms:
                    d = A['uaf'] if k == 'uaf' else A[tag + ':' + k]
                    v[k] = d['see'][sel].sum() / d['stt'][sel].sum()
                den = v['uaf'] - v['true']
                f = lambda x: '%.4f (%s)' % (x, _pct(x / den) if den else '-')      # noqa: E731
                print('| %s | %s | %d | %s | %s | %s | %s |' % (
                    name, label, sel.sum(), ' | '.join('%.4f' % v[a] for a in arms),
                    f(v['ped_map'] - v['true']), f(v['ped_mix'] - v['true']),
                    f(v['ped_truthpick'] - v['true'])))
    print('\nBy configuration class of the proband (true graph), glaive, probands it covers:\n')
    print('| population | class | probands | ' + ' | '.join(arms) + ' |')
    print('|' + '---|' * (len(arms) + 3))
    for name, res in works:
        A = res['arms']
        if 'gl:true' not in A:
            continue
        for c in sorted(set(res['cls'])):
            sel = (res['cls'] == c) & (A['gl:true']['cnt'] > 0) & (A['gl:ped_map']['cnt'] > 0)
            if sel.sum() < 20:
                continue
            v = {k: (A['uaf'] if k == 'uaf' else A['gl:' + k])['see'][sel].sum()
                 / (A['uaf'] if k == 'uaf' else A['gl:' + k])['stt'][sel].sum() for k in arms}
            print('| %s | %s | %d | %s |' % (name, c, sel.sum(), ' | '.join('%.4f' % v[k] for k in arms)))


def report_coverage(works):
    print('\n### Share of true close pairs that sit together in one exactly searched job\n')
    print('| population | degree | true pairs | in one exact job | in neither person\'s job | only in windows or fallback |')
    print('|---|---|---|---|---|---|')
    for name, ped, prep in works:
        blk = np.full(ped['n'], -1)
        for q, j in enumerate(ped['jobs']):
            if j['kind'] == 'block' and 'reps' in j:
                blk[j['reps']] = q
        tr = prep['truth']
        for d in (1, 2, 3):
            m = tr['degree'] == d
            i, j = tr['i'][m], tr['j'][m]
            same = (blk[i] >= 0) & (blk[i] == blk[j])
            neither = (blk[i] < 0) & (blk[j] < 0)
            print('| %s | %d | %d | %s | %s | %s |' % (name, d, m.sum(), _pct(same.mean()),
                                                      _pct(neither.mean()),
                                                      _pct(1 - same.mean() - neither.mean())))


def stage_report(a):
    names = a.work.split(',')
    peds, imps = [], []
    for w in names:
        nm = os.path.basename(w.rstrip('/'))
        pp = os.path.join(w, 'ped.pkl')
        if os.path.exists(pp):
            peds.append((nm, _load(pp)))
        ip = os.path.join(w, 'imp_result.pkl')
        if os.path.exists(ip):
            imps.append((nm, _load(ip)))
    for nm, ped in peds:
        print('%s: %d people, %d listed pairs, %d jobs; layer-3 sources %s' % (
            nm, ped['n'], ped['rows_listed'], len(ped['jobs']),
            ped['summary'].get('method')))
    report_ranks(peds)
    report_flat(peds)
    report_coverage([(nm, ped, _load(os.path.join(w, 'prep.pkl')))
                     for (nm, ped), w in zip(peds, [w for w in names if os.path.exists(os.path.join(w, 'ped.pkl'))])])
    if imps:
        report_impute(imps)
        report_restrict(imps)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--pop', default='rm', choices=sorted(POPS))
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--scale', type=float, default=1.0)
    p.add_argument('--work', required=True)
    p = sub.add_parser('report')
    p.add_argument('--work', required=True, help='comma-separated work directories')
    p = sub.add_parser('impute')
    p.add_argument('--work', required=True)
    p.add_argument('--ranks', type=int, default=5)
    p.add_argument('--threads', type=int, default=1)
    p = sub.add_parser('restrict')
    p.add_argument('--work', required=True)
    p.add_argument('--threads', type=int, default=1)
    p = sub.add_parser('pedimpute')
    p.add_argument('--work', required=True)
    p.add_argument('--procs', type=int, default=1)
    p.add_argument('--no-flat', action='store_true')
    p.add_argument('--block-time', type=float, default=20.0)
    p.add_argument('--window-time', type=float, default=5.0)
    a = ap.parse_args(argv)
    {'prepare': stage_prepare, 'pedimpute': stage_pedimpute, 'impute': stage_impute, 'restrict': stage_restrict, 'report': stage_report}[a.cmd](a)


if __name__ == '__main__':
    main()
