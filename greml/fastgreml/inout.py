"""Input parsing (MPH conventions) and output files (MPH-compatible layouts)."""
import numpy as np
import pandas as pd
from scipy.linalg import qr


def read_grm_list(grm_list, binary_grm_file):
    names, init = [], []
    if grm_list:
        for line in open(grm_list):
            tok = line.strip().split()
            if not tok:
                continue
            names.append(tok[0])
            init.append(float(tok[1]) if len(tok) > 1 else 1.0)
    if binary_grm_file:
        init.append(float(np.mean(init)) if names else 1.0)
        names.append(binary_grm_file)
    if not names:
        raise ValueError('--grm_list and/or --binary_grm_file must be set.')
    return names, np.array(init)


def read_table(path):
    '''CSV with a header; first column = individual ID; empty cell = missing.'''
    df = pd.read_csv(path, dtype={0: str}, keep_default_na=False, na_values=[''])
    df = df.rename(columns={df.columns[0]: '__id__'})
    df['__id__'] = df['__id__'].astype(str)
    return df.drop_duplicates('__id__', keep='last').set_index('__id__')


def build_design(ids_grm, phen, traits, weight_names, covar, covar_names, log=print):
    '''Individuals = GRM order, restricted to those with every trait and covariate present.
    Returns ids, Y (n x T), error weights (n x T), X (n x c), covariate names.'''
    ok = pd.Series(True, index=ids_grm)
    cols = list(traits) + [w for w in weight_names if w]
    ph = phen.reindex(ids_grm)[cols].apply(pd.to_numeric, errors='coerce')
    for tr, wn in zip(traits, weight_names):
        ok &= ph[tr].notna().values
        if wn:
            ok &= ph[wn].notna().values
    if covar_names:
        cv = covar.reindex(ids_grm)[covar_names].apply(pd.to_numeric, errors='coerce')
        ok &= cv.notna().all(axis=1).values
        names = list(covar_names)
    else:
        present = pd.Series(ids_grm).isin(covar.index).values
        ok &= present
        cv = pd.DataFrame({'intercept': 1.0}, index=ids_grm)
        names = ['intercept']
    keep = ok.values
    ids = [i for i, k in zip(ids_grm, keep) if k]
    Y = ph[list(traits)].values[keep].astype(np.float64)
    R = np.column_stack([ph[w].values[keep] if w else np.ones(len(ids)) for w in weight_names]).astype(np.float64)
    X = cv.values[keep].astype(np.float64)
    return ids, Y, R, X, names


def independent_columns(X, names, log=print):
    '''As MPH: keep a maximal set of linearly independent covariate columns (pivoted QR,
    relative threshold 1e-5).'''
    Rm, piv = qr(X.astype(np.float32), mode='r', pivoting=True)
    d = np.abs(np.diag(Rm))
    rank = int(np.sum(d > 1e-5 * d[0])) if len(d) else 0
    if rank < X.shape[1]:
        log('Warning: the covariate matrix is not of full rank.')
        idx = np.sort(piv[:rank])
        X, names = X[:, idx], [names[i] for i in idx]
        log('Kept only independent columns.\n')
    return X, names


def write_vc(prefix, model, theta, cov, traits, vc_names, pheno_sd):
    '''OUT.mq.vc.csv with MPH's columns: var, seV, pve, seP, enrichment, seE and the
    sampling covariance matrices of enrichments and of all (co)variance components.'''
    nv, K = model.n_vcs, model.K
    per_vc = len(model.blocks)
    npar = model.n_params
    mm = model.grms.wt
    enr, enr_var = np.zeros(npar), np.zeros((npar, npar))
    pve, pve_var = np.zeros(npar), np.zeros((npar, npar))
    for i in range(per_vc):
        s_ = slice(nv * i, nv * i + K)
        v = theta[s_]
        with np.errstate(divide='ignore', invalid='ignore'):
            enr[s_] = mm.sum() / v.sum() * v / mm
            J = mm.sum() / v.sum() * np.diag(1.0 / mm) @ (np.eye(K) - np.outer(v / v.sum(), np.ones(K)))
            if K > 1:
                enr_var[s_, s_] = J @ cov[s_, s_] @ J.T
            s2 = slice(nv * i, nv * (i + 1))
            v2 = theta[s2]
            pve[s2] = v2 / v2.sum()
            J2 = (np.eye(nv) - np.outer(v2 / v2.sum(), np.ones(nv))) / v2.sum()
            pve_var[s2, s2] = J2 @ cov[s2, s2] @ J2.T
    scaling = np.concatenate([np.full(nv, pheno_sd[g] * pheno_sd[k]) for g, k in model.blocks])
    par = theta * scaling
    cov_s = cov * np.outer(scaling, scaling)
    f = lambda x: 'NA' if (x is None or not np.isfinite(x)) else '%.8g' % x  # noqa: E731
    with open(prefix + '.mq.vc.csv', 'w') as o:
        head = ['trait_x', 'trait_y', 'vc_name', 'm', 'var', 'seV', 'pve', 'seP', 'enrichment', 'seE']
        head += list(vc_names)
        for _ in range(per_vc):
            head += list(vc_names) + ['err']
        o.write(','.join(head) + '\n')
        for k_, (g, k) in enumerate(model.blocks):
            for i in range(nv):
                l = i + k_ * nv
                row = [traits[g], traits[k], 'err' if i == K else vc_names[i],
                       'NA' if i == K else '%.8g' % mm[i], f(par[l]), f(np.sqrt(cov_s[l, l])),
                       f(pve[l]), f(np.sqrt(pve_var[l, l]))]
                if enr[l] == 0:
                    row += ['NA', 'NA']
                elif enr_var[l, l] == 0:
                    row += [f(enr[l]), 'NA']
                else:
                    row += [f(enr[l]), f(np.sqrt(enr_var[l, l]))]
                row += ['NA' if enr_var[l, j + k_ * nv] == 0 else f(enr_var[l, j + k_ * nv]) for j in range(K)]
                row += [f(cov_s[l, j]) for j in range(npar)]
                o.write(','.join(row) + '\n')
    return par, cov_s, pve, pve_var


def write_cor(prefix, model, par, cov, traits, vc_names):
    '''OUT.mq.cor.csv: per-component and total genetic correlations with delta-method SEs.'''
    nv, K = model.n_vcs, model.K

    def cor(x1, x2, x12, v1, v2, v12, c12, c1_12, c2_12):
        with np.errstate(divide='ignore', invalid='ignore'):
            r = x12 / np.sqrt(x1 * x2)
            se = np.sqrt(r * r * (v1 / (4 * x1 * x1) + v2 / (4 * x2 * x2) + v12 / (x12 * x12) +
                                  c12 / (2 * x1 * x2) - c1_12 / (x1 * x12) - c2_12 / (x2 * x12)))
        return r, se

    rows = []
    for j in range(nv):
        for i, (g_, k_) in enumerate(model.blocks):
            g, k = model.var_index[g_], model.var_index[k_]
            if g == k:
                continue
            a, b, c = g * nv + j, k * nv + j, i * nv + j
            r, se = cor(par[a], par[b], par[c], cov[a, a], cov[b, b], cov[c, c], cov[a, b], cov[a, c], cov[b, c])
            rows.append(('err' if j == K else vc_names[j], traits[g_], traits[k_], r, se))
    for i, (g_, k_) in enumerate(model.blocks):
        g, k = model.var_index[g_], model.var_index[k_]
        if g == k:
            continue
        sa, sb, sc = slice(g * nv, g * nv + K), slice(k * nv, k * nv + K), slice(i * nv, i * nv + K)
        r, se = cor(par[sa].sum(), par[sb].sum(), par[sc].sum(), cov[sa, sa].sum(), cov[sb, sb].sum(),
                    cov[sc, sc].sum(), cov[sa, sb].sum(), cov[sa, sc].sum(), cov[sb, sc].sum())
        rows.append(('G', traits[g_], traits[k_], r, se))
    pd.DataFrame(rows, columns=['vc_name', 'trait_x', 'trait_y', 'cor', 'se']).to_csv(
        prefix + '.mq.cor.csv', index=False, na_rep='NA')
    return rows
