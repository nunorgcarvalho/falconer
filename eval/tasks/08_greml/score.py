#!/usr/bin/env python3
"""Task 08 (GREML): compare a submission's variance components with MPH's (Track A) and its
heritability estimates and standard errors with the simulated truth (Track B)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lib'))
import evalcore as E  # noqa: E402

TOL_EST = 0.5      # estimates: |submission - published| <= TOL_EST x the published standard error
TOL_SE = 0.10      # standard errors: relative difference
TOL_LL = 0.10      # log-likelihood at the solution: absolute difference
TOL_SE_RG = 0.25   # standard error of a genetic correlation (a ratio: its delta-method standard error moves
                   # with the point estimates, strongly when one trait's h2 is small): relative difference
MODELS = {'one': ['all'], 'two': ['func', 'nonfunc']}

a = E.args('08_greml')
if a.set.startswith('survival'):            # survival traits: truth only (score_survival.py)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import score_survival
    score_survival.run(a)
    sys.exit(0)
truth = pd.read_csv(os.path.join(a.task_dir, 'truth', a.set, 'truth.tsv'), sep='\t')
traits = list(dict.fromkeys(truth.trait))


def read(d, model, trait):
    """rows component (GRM names, 'e', 'h2') -> variance, se, share, share_se; and the final logLL"""
    p = os.path.join(d, '%s.%s.mq.vc.csv' % (model, trait))
    if not os.path.exists(p):
        return None, None
    t = pd.read_csv(p)
    t['component'] = [('e' if v == 'err' else os.path.basename(str(v))) for v in t.vc_name]
    t = t.rename(columns={'var': 'variance', 'seV': 'se', 'pve': 'share', 'seP': 'share_se'})
    t = t[['component', 'variance', 'se', 'share', 'share_se']]
    for c in t.columns[1:]:
        t[c] = pd.to_numeric(t[c], errors='coerce')
    e = t[t.component == 'e'].iloc[0]
    t.loc[len(t)] = ['h2', np.nan, np.nan, 1.0 - e.share, e.share_se]
    ll = np.nan
    p = os.path.join(d, '%s.%s.mq.iter.csv' % (model, trait))
    if os.path.exists(p):
        it = pd.read_csv(p)
        if len(it):
            ll = pd.to_numeric(it.logLL, errors='coerce').iloc[-1]
    return t.set_index('component'), ll


def close(x, y, tol):
    return bool(np.isfinite(x) and np.isfinite(y) and abs(x - y) <= tol) or bool(np.isnan(x) and np.isnan(y))


checks, rows = {}, []
for model, comps in MODELS.items():
    for trait in traits:
        name = '%s.%s' % (model, trait)
        sub, ll_s = read(a.submission, model, trait)
        ref, ll_r = read(a.reference, model, trait)
        if sub is None:
            checks[name] = {'pass': False, 'error': 'missing %s.mq.vc.csv' % name}
            continue
        missing = [c for c in comps + ['e'] if c not in sub.index]
        if missing:
            checks[name] = {'pass': False, 'error': 'components missing: %s' % missing}
            continue
        tr = truth[(truth.model == model) & (truth.trait == trait)].set_index('component')
        for c in comps + ['e', 'h2']:
            rows.append(dict(model=model, trait=trait, component=c, est=sub.share[c], se=sub.share_se[c],
                             truth=tr.share[c], est_var=sub.variance[c], se_var=sub.se[c], truth_var=tr.variance[c]))
        if ref is None:
            checks[name] = {'pass': False, 'error': 'no reference output'}
            continue
        res = dict(max_est_diff_in_se=0.0, max_se_rel_diff=0.0)
        ok = True
        for c in comps + ['e', 'h2']:
            for est, se in (('variance', 'se'), ('share', 'share_se')):
                if c == 'h2' and est == 'variance':
                    continue
                d = abs(sub[est][c] - ref[est][c]) / ref[se][c] if ref[se][c] > 0 else (0.0 if sub[est][c] == ref[est][c] else np.inf)
                r = abs(sub[se][c] - ref[se][c]) / ref[se][c] if ref[se][c] > 0 else np.inf
                if not np.isfinite(d) or not np.isfinite(r):       # a standard error is missing (component at its bound)
                    d = abs(sub[est][c] - ref[est][c]) / max(ref.se['e'] if est == 'variance' else ref.share_se['e'], 1e-300)
                    r = 0.0 if (np.isnan(sub[se][c]) and np.isnan(ref[se][c])) else np.inf
                res['max_est_diff_in_se'] = max(res['max_est_diff_in_se'], float(d))
                res['max_se_rel_diff'] = max(res['max_se_rel_diff'], float(r))
                ok = ok and d <= TOL_EST and r <= TOL_SE
        # the log-likelihood is compared when the submission reports one for its last iteration
        res['logLL_reference'], res['logLL_submission'] = float(ll_r), (float(ll_s) if np.isfinite(ll_s) else None)
        res['logLL_diff'] = float(abs(ll_s - ll_r)) if np.isfinite(ll_s) and np.isfinite(ll_r) else None
        ok = ok and (res['logLL_diff'] is None or res['logLL_diff'] <= TOL_LL)
        res['pass'] = bool(ok)
        checks[name] = res

# ---- multi: bivariate models (genetic covariance and correlation of every pair of traits) ----
rg_path = os.path.join(a.task_dir, 'truth', a.set, 'truth_rg.tsv')
rg_rows = []
if os.path.exists(rg_path):
    rg_truth = pd.read_csv(rg_path, sep='\t')
    for x, y, rg_t in zip(rg_truth.trait_x, rg_truth.trait_y, rg_truth.rg):
        name = 'pair.%s.%s' % (x, y)

        def readp(d):
            pv, pc = os.path.join(d, name + '.mq.vc.csv'), os.path.join(d, name + '.mq.cor.csv')
            if not (os.path.exists(pv) and os.path.exists(pc)):
                return None
            v, c = pd.read_csv(pv), pd.read_csv(pc)
            v['key'] = [tuple(sorted((str(p_), str(q_)))) + ('e' if n_ == 'err' else 'g',)
                        for p_, q_, n_ in zip(v.trait_x, v.trait_y, v.vc_name)]
            for col in ('var', 'seV'):
                v[col] = pd.to_numeric(v[col], errors='coerce')
            g = c[c.vc_name == 'G'].iloc[0]
            ll = np.nan
            pi = os.path.join(d, name + '.mq.iter.csv')
            if os.path.exists(pi):
                it = pd.read_csv(pi)
                ll = pd.to_numeric(it.logLL, errors='coerce').iloc[-1] if len(it) else np.nan
            return v.set_index('key'), float(pd.to_numeric(g['cor'], errors='coerce')), float(pd.to_numeric(g['se'], errors='coerce')), ll
        sub, ref = readp(a.submission), readp(a.reference)
        if sub is None:
            checks[name] = {'pass': False, 'error': 'missing %s.mq.vc.csv / .mq.cor.csv' % name}
            continue
        rg_rows.append(dict(trait_x=x, trait_y=y, est=sub[1], se=sub[2], truth=rg_t))
        if ref is None:
            checks[name] = {'pass': False, 'error': 'no reference output'}
            continue
        res = dict(max_est_diff_in_se=0.0, max_se_rel_diff=0.0)
        ok = len(ref[0]) == 6 and all(k in sub[0].index for k in ref[0].index)
        if ok:
            for k in ref[0].index:
                d = abs(sub[0]['var'][k] - ref[0]['var'][k]) / ref[0].seV[k]
                r = abs(sub[0].seV[k] - ref[0].seV[k]) / ref[0].seV[k]
                res['max_est_diff_in_se'] = max(res['max_est_diff_in_se'], float(d) if np.isfinite(d) else np.inf)
                res['max_se_rel_diff'] = max(res['max_se_rel_diff'], float(r) if np.isfinite(r) else np.inf)
            res['rg_reference'], res['rg_submission'] = ref[1], sub[1]
            res['rg_diff_in_se'] = float(abs(sub[1] - ref[1]) / ref[2]) if ref[2] > 0 else np.inf
            res['rg_se_rel_diff'] = float(abs(sub[2] - ref[2]) / ref[2]) if ref[2] > 0 else np.inf
            ok = (res['max_est_diff_in_se'] <= TOL_EST and res['max_se_rel_diff'] <= TOL_SE and
                  res['rg_diff_in_se'] <= TOL_EST and res['rg_se_rel_diff'] <= TOL_SE_RG)
        res['logLL_diff'] = float(abs(sub[3] - ref[3])) if np.isfinite(sub[3]) and np.isfinite(ref[3]) else None
        ok = ok and (res['logLL_diff'] is None or res['logLL_diff'] <= TOL_LL)
        res['pass'] = bool(ok)
        checks[name] = res

acc = None
if rows:
    r = pd.DataFrame(rows)
    r['z'] = (r.est - r.truth) / r.se

    def summary(t, n_expected):
        zz = t.z[np.isfinite(t.z)]
        return dict(n=int(len(t)), n_expected=int(n_expected), bias=float((t.est - t.truth).mean()),
                    rmse=float(np.sqrt(((t.est - t.truth) ** 2).mean())), mean_se=float(t.se.mean()),
                    sd_error=float((t.est - t.truth).std(ddof=1)) if len(t) > 1 else None,
                    z_mean=float(zz.mean()), z_sd=float(zz.std(ddof=1)) if len(zz) > 1 else None,
                    coverage95=float((np.abs(zz) <= 1.96).mean()) if len(zz) else None)
    h = r[r.component == 'h2']
    comp = r[r.component.isin(['func', 'nonfunc'])]
    nT = len(traits)
    acc = dict(h2=summary(h, 2 * nT), h2_one_grm=summary(h[h.model == 'one'], nT), h2_two_grms=summary(h[h.model == 'two'], nT),
               components_two_grms=summary(comp, 2 * nT) if len(comp) else None,
               estimates=r.round(6).to_dict(orient='records'),
               definition='share = variance component / phenotypic variance; h2 = sum of the genetic shares; truth = '
                          'realised genetic variance of the simulated trait; z = (estimate - truth) / reported standard error')
    s = acc['h2']
    complete = s['n'] == s['n_expected']
    acc['headline'] = dict(h2_bias=s['bias'], h2_rmse=s['rmse'], se_over_sd=(s['mean_se'] / s['sd_error']) if s['sd_error'] else None,
                           coverage95=s['coverage95'], complete=bool(complete))
    if os.path.exists(rg_path):
        g = pd.DataFrame(rg_rows, columns=['trait_x', 'trait_y', 'est', 'se', 'truth'])
        g['z'] = (g.est - g.truth) / g.se
        acc['rg'] = summary(g, len(rg_truth)) if len(g) else None
        acc['rg_estimates'] = g.round(6).to_dict(orient='records')
        if len(g):
            acc['headline'].update(rg_bias=acc['rg']['bias'], rg_rmse=acc['rg']['rmse'], rg_coverage95=acc['rg']['coverage95'])
        acc['headline']['complete'] = bool(complete and len(g) == len(rg_truth))
eq = E.merge_checks(checks)
eq['tolerances'] = dict(estimate_in_reference_se=TOL_EST, se_relative=TOL_SE, logLL_absolute=TOL_LL, rg_se_relative=TOL_SE_RG)
if checks:
    v = [c for c in checks.values() if 'max_est_diff_in_se' in c]
    if v:
        eq['max_est_diff_in_se'] = max(c['max_est_diff_in_se'] for c in v)
        eq['max_se_rel_diff'] = max(c['max_se_rel_diff'] for c in v)
        pr = [c for c in v if 'rg_diff_in_se' in c]
        if pr:
            eq['max_rg_diff_in_se'] = max(c['rg_diff_in_se'] for c in pr)
            eq['max_rg_se_rel_diff'] = max(c['rg_se_rel_diff'] for c in pr)
            eq['pairs_compared'] = len(pr)
        ll = [c['logLL_diff'] for c in v if c['logLL_diff'] is not None]
        eq['max_logLL_diff'] = max(ll) if ll else None
        eq['logLL_compared'] = '%d of %d' % (len(ll), len(v))
E.finish(a, equivalence=eq, accuracy=acc, steps=lambda label: label.split('.')[0])   # one / two, or uni / pair on the multi set
