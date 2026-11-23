#!/usr/bin/env python3
"""Task 14 (MAGMA gene and gene-set analysis): score a run against the published program
(Track A) and against the simulation truth (Track B).  Rules and metrics: task.md."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lib'))
import evalcore as E  # noqa: E402

# Track A tolerances (fixed before any comparison was looked at, except where task.md says otherwise)
P_SMALL = 1e-8                  # below this the published program's p-values are not reliable (task.md)
P_RTOL, P_ATOL = 1e-3, 1e-10    # gene p-value, where the reference p-value is >= P_SMALL
Z_ATOL = 2e-3                   # gene Z statistic, same genes
P_EXCEPTIONS = 1e-3             # fraction of the set's gene p-values that may be outside the tolerance (added later: task.md)
CORR_ATOL = 1e-4                # gene-gene correlations and (relative) the mean minor allele count
GSA_RTOL, GSA_ATOL = 1e-4, 1e-7           # gene-set results from the SAME gene results (gsa_fixed)
E2E_RTOL, E2E_ATOL, E2E_LOGP = 0.01, 0.01, 0.02   # gene-set results end to end: BETA and SE, log10 P

a = E.args('14_magma')
tdir = os.path.join(a.task_dir, 'truth', a.set)
self_ref = os.path.abspath(a.reference) == os.path.abspath(a.submission)
traits = sorted(f[:-10] for f in os.listdir(a.submission) if f.endswith('.genes.out') and '.gsa.' not in f)
have_ref = (not self_ref) and os.path.isdir(a.reference) and any(f.endswith('.genes.out') for f in os.listdir(a.reference))


def genes_out(d, t):
    p = os.path.join(d, t + '.genes.out')
    return pd.read_csv(p, sep=r'\s+', comment='#', dtype={'GENE': str}) if os.path.exists(p) else None


def genes_raw(d, t):
    p = os.path.join(d, t + '.genes.raw')
    if not os.path.exists(p):
        return None
    out = {}
    with open(p) as f:
        for line in f:
            if line[0] != '#':
                x = line.split()
                out[x[0]] = np.array(x[7:], dtype=float)           # MAC, ZSTAT, correlations
    return out


def gsa(d, t):
    p = os.path.join(d, t + '.gsa.out')
    return pd.read_csv(p, sep=r'\s+', comment='#', dtype={'VARIABLE': str}) if os.path.exists(p) else None


def annot(d):
    p = os.path.join(d, 'annot.genes.annot')
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return {line.split('\t', 1)[0]: line.rstrip('\n') for line in f if line[0] != '#'}


def cmp_genes(r, s):
    out = dict(genes_reference=int(len(r)), genes_submission=int(len(s)))
    r, s = r.set_index('GENE'), s.set_index('GENE')
    k = r.index.intersection(s.index)
    out['genes_missing'], out['genes_extra'] = int(len(r) - len(k)), int(len(s) - len(k))
    r, s = r.loc[k], s.loc[k]
    for c in ('CHR', 'START', 'STOP', 'NSNPS', 'NPARAM', 'N'):
        out[c.lower() + '_different'] = int((r[c].astype(str).values != s[c].astype(str).values).sum())
    big = r.P.values >= P_SMALL
    dp = np.abs(s.P.values - r.P.values)
    badp = big & (dp > P_RTOL * r.P.values + P_ATOL)
    dz = np.abs(s.ZSTAT.values - r.ZSTAT.values)
    badz = big & (dz > Z_ATOL) & badp                      # a Z outside tolerance only counts with its p-value
    small_bad = (~big) & (s.P.values >= 10 * P_SMALL)
    out.update(genes_reference_p_below_1e8=int((~big).sum()),
               genes_reference_p_at_floor_5e10=int((np.abs(r.P.values - 5e-10) < 1e-15).sum()),
               p_outside_tolerance=int(badp.sum()), z_outside_tolerance=int((big & (dz > Z_ATOL)).sum()),
               small_p_not_small_in_submission=int(small_bad.sum()),
               max_rel_diff_p=float((dp[big] / r.P.values[big]).max()) if big.any() else 0.0,
               max_abs_diff_z=float(dz[big].max()) if big.any() else 0.0)
    if badp.any():
        w = np.flatnonzero(badp)[np.argsort(-(dp / r.P.values)[badp])][:10]
        out['worst_p'] = [dict(gene=k[i], nsnps=int(r.NSNPS.values[i]), reference=float(r.P.values[i]), submission=float(s.P.values[i])) for i in w]
    out['strict_pass'] = bool(not badp.any() and not badz.any())
    out['pass'] = bool(out['genes_missing'] == 0 and out['genes_extra'] == 0 and not small_bad.any()      # p-values: see gene_p_budget
                       and all(out[c + '_different'] == 0 for c in ('chr', 'start', 'stop', 'nsnps', 'nparam', 'n')))
    return out


def cmp_raw(r, s, order_r, order_s):
    """Correlations are compared as values of gene pairs, whichever of the two rows holds them:
    MAGMA's order of genes that have the same start and stop is not stable from run to run."""
    def pairs(d, order):
        out = {}
        for i, g in enumerate(order):
            c = d[g][2:]
            for k, v in enumerate(c):
                h = order[i - len(c) + k]
                out[(g, h) if g < h else (h, g)] = v
        return out
    pr, ps = pairs(r, order_r), pairs(s, order_s)
    common = [k for k in pr if k in ps]
    d = np.abs(np.array([pr[k] for k in common]) - np.array([ps[k] for k in common])) if common else np.zeros(0)
    mac_bad = int(sum(abs(r[g][0] - s[g][0]) > CORR_ATOL * max(abs(r[g][0]), 1.0) for g in r if g in s))
    return {'correlations': len(pr), 'correlations_outside_tolerance': int((d > CORR_ATOL).sum()), 'max_abs_diff': float(d.max()) if len(d) else 0.0,
            'pairs_missing': len(pr) - len(common), 'pairs_extra': len(ps) - len(common), 'mac_outside_tolerance': mac_bad,
            'genes_in_other_order': int(sum(x != y for x, y in zip(order_r, order_s))),
            'pass': bool(len(pr) > 0 and (d <= CORR_ATOL).all() and len(pr) == len(common) == len(ps) and mac_bad == 0)}


def cmp_gsa(r, s, rtol, atol, logp=None):
    out = dict(sets_reference=int(len(r)), sets_submission=int(len(s)))
    r, s = r.set_index('VARIABLE'), s.set_index('VARIABLE')
    k = r.index.intersection(s.index)
    out['sets_missing'], out['sets_extra'] = int(len(r) - len(k)), int(len(s) - len(k))
    r, s = r.loc[k], s.loc[k]
    bad = int((r.NGENES.values != s.NGENES.values).sum())
    out['ngenes_different'] = bad
    for c in ('BETA', 'BETA_STD', 'SE', 'P'):
        d = np.abs(r[c].values - s[c].values)
        if c == 'P' and logp is not None:
            dl = np.abs(np.log10(np.maximum(r.P.values, 1e-300)) - np.log10(np.maximum(s.P.values, 1e-300)))
            nb = int((dl > logp).sum())
            out['max_abs_diff_log10_P'] = float(dl.max()) if len(dl) else 0.0
        else:
            nb = int((d > atol + rtol * np.abs(r[c].values)).sum())
        out['max_abs_diff_' + c], out['outside_tolerance_' + c] = float(d.max()) if len(d) else 0.0, nb
        bad += nb
    out['pass'] = bool(len(k) > 0 and bad == 0 and out['sets_missing'] == 0 and out['sets_extra'] == 0)
    return out


# ---------------------------------------------------------------- Track A
equivalence = None
if have_ref:
    checks = {}
    ra, sa = annot(a.reference), annot(a.submission)
    if ra is not None:
        checks['annot'] = {'genes_reference': len(ra), 'genes_submission': len(sa or {}),
                           'lines_different': int(sum(1 for g in ra if (sa or {}).get(g) != ra[g])) + int(sum(1 for g in (sa or {}) if g not in ra)),
                           'pass': bool(sa == ra)}
    ref_traits = sorted(f[:-10] for f in os.listdir(a.reference) if f.endswith('.genes.out') and '.gsa.' not in f)
    informational = {}
    for t in ref_traits:
        r, s = genes_out(a.reference, t), genes_out(a.submission, t)
        if s is None:
            checks['genes.out:' + t] = {'pass': False, 'error': 'missing'}
            continue
        checks['genes.out:' + t] = cmp_genes(r, s)
        rr, sr = genes_raw(a.reference, t), genes_raw(a.submission, t)
        checks['genes.raw:' + t] = cmp_raw(rr, sr, list(rr), list(sr)) if sr is not None else {'pass': False, 'error': 'missing'}
        rg, sg = gsa(a.reference, t), gsa(a.submission, t)
        if rg is not None:
            e2e = cmp_gsa(rg, sg, E2E_RTOL, E2E_ATOL, E2E_LOGP) if sg is not None else {'pass': False, 'error': 'missing'}
            # end to end the gene-set results are required to agree only when the reference gene analysis has
            # no p-value in the range where the published program is unreliable (see task.md)
            if checks['genes.out:' + t]['genes_reference_p_below_1e8'] == 0:
                checks['gsa.out:' + t] = e2e
            else:
                informational['gsa.out:' + t] = e2e
            sf = gsa(os.path.join(a.submission, 'fixed'), t)
            if sf is not None:
                checks['gsa_fixed:' + t] = cmp_gsa(rg, sf, GSA_RTOL, GSA_ATOL)
    n_cmp = sum(v.get('genes_reference', 0) for kk, v in checks.items() if kk.startswith('genes.out'))
    n_out = sum(v.get('p_outside_tolerance', 0) for kk, v in checks.items() if kk.startswith('genes.out'))
    checks['gene_p_budget'] = {'gene_p_values_compared': int(n_cmp), 'outside_tolerance': int(n_out), 'allowed_fraction': P_EXCEPTIONS,
                               'strict_pass': bool(n_out == 0), 'pass': bool(n_cmp > 0 and n_out <= P_EXCEPTIONS * n_cmp)}
    equivalence = E.merge_checks(checks)
    equivalence['informational'] = informational
    tot = lambda key, pre: int(sum(v.get(key, 0) for kk, v in checks.items() if kk.startswith(pre)))      # noqa: E731
    equivalence['summary'] = dict(
        traits=len(ref_traits), genes_compared=tot('genes_reference', 'genes.out'),
        gene_p_outside_tolerance=tot('p_outside_tolerance', 'genes.out'),
        genes_reference_p_below_1e8=tot('genes_reference_p_below_1e8', 'genes.out'),
        genes_reference_p_at_floor_5e10=tot('genes_reference_p_at_floor_5e10', 'genes.out'),
        nparam_different=tot('nparam_different', 'genes.out'), nsnps_different=tot('nsnps_different', 'genes.out'),
        correlations_compared=tot('correlations', 'genes.raw'), correlations_outside_tolerance=tot('correlations_outside_tolerance', 'genes.raw'),
        max_abs_diff_correlation=max([v.get('max_abs_diff', 0) for kk, v in checks.items() if kk.startswith('genes.raw')] or [0]),
        gsa_fixed_traits_pass='%d/%d' % (sum(v['pass'] for kk, v in checks.items() if kk.startswith('gsa_fixed')), sum(kk.startswith('gsa_fixed') for kk in checks)),
        gsa_end_to_end_required_pass='%d/%d' % (sum(v['pass'] for kk, v in checks.items() if kk.startswith('gsa.out')), sum(kk.startswith('gsa.out') for kk in checks)),
        gsa_end_to_end_informational_pass='%d/%d' % (sum(v['pass'] for v in informational.values()), len(informational)))

# ---------------------------------------------------------------- Track B
accuracy = None
if os.path.exists(os.path.join(tdir, 'traits.tsv')):
    tt = pd.read_csv(os.path.join(tdir, 'traits.tsv'), sep='\t')
    tg = pd.read_csv(os.path.join(tdir, 'genes.tsv'), sep='\t', dtype={'gene': str}, keep_default_na=False)        # 'null' is a status, not a missing value
    ts = pd.read_csv(os.path.join(tdir, 'sets.tsv'), sep='\t', dtype={'set': str}, keep_default_na=False)
    gp, sp = [], []
    for t, null in zip(tt.trait, tt.null):
        g = genes_out(a.submission, t)
        if g is not None:
            m = tg[tg.trait == t].merge(g[['GENE', 'P']], left_on='gene', right_on='GENE')
            gp.append(m.assign(null_trait=int(null), bonf=0.05 / max(len(g), 1)))
        s = gsa(a.submission, t)
        if s is not None:
            m = ts[ts.trait == t].merge(s[['VARIABLE', 'P']], left_on='set', right_on='VARIABLE')
            sp.append(m.assign(null_trait=int(null), bonf=0.05 / max(len(s), 1)))
    accuracy = dict(headline=dict(complete=bool(len(gp) == len(tt) and len(sp) == len(tt))))
    if gp:
        G = pd.concat(gp)
        nul = G[G.status == 'null']
        full = G[G.null_trait == 1]
        cau = G[G.status == 'causal']
        fpr = lambda x, al: float((x.P < al).mean()) if len(x) else None                                # noqa: E731
        accuracy['genes'] = {
            'null_genes': int(len(nul)), 'fpr_0.05': fpr(nul, 0.05), 'fpr_0.01': fpr(nul, 0.01), 'fpr_0.001': fpr(nul, 0.001),
            'null_trait_genes': int(len(full)), 'null_trait_fpr_0.05': fpr(full, 0.05), 'null_trait_fpr_0.001': fpr(full, 0.001),
            'causal_genes': int(len(cau)), 'power_bonferroni': float((cau.P < cau.bonf).mean()) if len(cau) else None,
            'power_1e-3': fpr(cau, 1e-3), 'near_genes': int((G.status == 'near').sum()),
            'near_fraction_p_below_0.05': fpr(G[G.status == 'near'], 0.05)}
        rd = lambda x, k: round(x, k) if x is not None else None                                       # noqa: E731
        accuracy['headline'].update({'gene_fpr_0.05': rd(accuracy['genes']['fpr_0.05'], 4), 'gene_fpr_0.001': rd(accuracy['genes']['fpr_0.001'], 5),
                                     'gene_power_bonferroni': rd(accuracy['genes']['power_bonferroni'], 4)})
    if sp:
        S = pd.concat(sp)
        rnd, enr = S[S.status == 'random'], S[S.status == 'enriched']
        frac = lambda x, al: float((x.P < al).mean()) if len(x) else None                              # noqa: E731
        accuracy['sets'] = {'random_sets': int(len(rnd)), 'fpr_0.05': frac(rnd, 0.05), 'fpr_0.01': frac(rnd, 0.01),
                            'enriched_sets': int(len(enr)), 'power_bonferroni': float((enr.P < enr.bonf).mean()) if len(enr) else None,
                            'power_0.01': frac(enr, 0.01)}
        rd = lambda x, k: round(x, k) if x is not None else None                                       # noqa: E731
        accuracy['headline'].update({'set_fpr_0.05': rd(accuracy['sets']['fpr_0.05'], 4), 'set_power_0.01': rd(accuracy['sets']['power_0.01'], 4)})
    accuracy['note'] = ('genes: false-positive rate over genes that are exactly null by construction (all genes of null traits and '
                        'genes more than 1 Mb from any causal SNP of the other traits); power over causal genes at 0.05 / number of '
                        'genes.  sets: false-positive rate over the sets of random genes, power over the sets simulated as enriched.')


def step(label):
    return label.split('.')[0]


res = E.finish(a, equivalence=equivalence, accuracy=accuracy, steps=step,
               notes=None if have_ref or self_ref else 'No published-tool recording found: truth-based scoring only.')
# many traits: one call against one call per trait (ours, one thread)
ps = os.path.join(a.submission, 'perf_single.tsv')
if os.path.exists(ps) and a.out:
    import json
    single, one = pd.read_csv(ps, sep='\t'), E.read_perf(a.submission)
    one = one[one.label.str.startswith('genes_gsa')]
    res['performance']['many_traits'] = dict(traits=int(len(single)), one_call_wall_s=round(float(one.wall_s.sum()), 2),
                                             separate_calls_wall_s=round(float(single.wall_s.sum()), 2),
                                             gain=round(float(single.wall_s.sum() / max(one.wall_s.sum(), 1e-9)), 2),
                                             one_call_max_rss_mb=float(one.maxrss_mb.max()), separate_calls_max_rss_mb=float(single.maxrss_mb.max()))
    pe = os.path.join(a.submission, 'perf_extra.tsv')
    if os.path.exists(pe):
        extra = pd.read_csv(pe, sep='\t')
        same = extra[extra.label == 'same_snps.all']
        lst = os.path.join(E.EVAL, 'data', 'magma', a.set, 'traits_same_snps.txt')
        if len(same) and os.path.exists(lst):
            names = ['single.' + x for x in open(lst).read().split()]
            sub = single[single.label.isin(names)]
            res['performance']['many_traits_same_snps'] = dict(
                traits=int(len(sub)), one_call_wall_s=round(float(same.wall_s.sum()), 2), separate_calls_wall_s=round(float(sub.wall_s.sum()), 2),
                gain=round(float(sub.wall_s.sum() / max(same.wall_s.sum(), 1e-9)), 2), one_call_max_rss_mb=float(same.maxrss_mb.max()))
    with open(a.out, 'w') as f:
        f.write(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)) + '\n')
