#!/usr/bin/env python3
"""BEN-2 summary tables and figures from the study's outputs (task BEN-2; simulated data only).

    python3 fam_impute/bench/ben2_report.py --work W --out DIR

W holds the job groups of `ben2_jobs.py`: grid/, s5/, dense/, precise/, large/ (rows_*.csv of
vs_popstatgensim.py) and pc/ (pcdown_*.csv of pc_downstream.py).  Writes DIR/summary.txt (every
table, means over seeds with the SD across seeds where there are several) and DIR/fig_*.png.
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

INK, INK2 = '#1f2328', '#6e7781'
C = ['#257de0', '#e0702a', '#2a9d5c', '#b03aa8', '#c9a227', '#5b6ee1', '#d1495b', '#3aa6b0',
     '#7a7a7a']
CLASSES = ('trio', 'parent', 'sibs2+', 'sib1', 'child', 'deg2', 'deg3', 'deg4')
COMPS = ('v_o', 'v_p', 'c_op')
TRUE_THETA = {'v_o': 0.4, 'v_p': 0.1, 'c_op': 0.0, 'v_e': 0.5}


def _rows(d):
    import pandas as pd
    files = sorted(glob.glob(os.path.join(d, 'rows_*.csv')))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df.drop_duplicates(subset=['scenario', 'pop', 'variant', 'size', 'seed', 'method',
                                      'cls', 'metric'], keep='last')


def _ms(df, index, columns, **sel):
    """mean and SD over seeds of `value`."""
    d = df
    for k, v in sel.items():
        d = d[d[k].isin(v) if isinstance(v, (list, tuple)) else d[k] == v]
    g = d.groupby(list(index) + list(columns))['value']
    m = g.mean().unstack(list(columns))
    s = g.std().unstack(list(columns))
    n = g.count().unstack(list(columns))
    return m, s, n


def _fmt_ms(m, s, fmt='%.3f'):
    out = m.copy().astype(object)
    for i in m.index:
        for j in m.columns:
            v, e = m.loc[i, j], s.loc[i, j] if (i in s.index and j in s.columns) else np.nan
            out.loc[i, j] = '' if not np.isfinite(v) else (
                fmt % v + ('' if not np.isfinite(e) else ' (' + fmt % e + ')'))
    return out


def _order(p, order):
    """Rows in the given method order (by the first index level for a MultiIndex)."""
    lev = p.index.get_level_values(0)
    rank = {m: i for i, m in enumerate(order)}
    key = np.array([rank.get(m, len(order)) for m in lev])
    return p.iloc[np.argsort(key, kind='stable')]


ACC = ['uaf_pop', 'uaf_pc', 'lin_FS[blup]', 'lin_FS[equal]', 'lin_eq2[equal]', 'lin_leq3[blup]',
       'glaive', 'glaive[pc]', 'snipar', 'snipar[phased]', 'snipar_pc', 'best', 'best[pc]',
       'best_pc']


def report(work, out):
    import pandas as pd
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    pd.set_option('display.max_rows', 500)
    os.makedirs(out, exist_ok=True)
    txt = []

    def sec(title, t):
        txt.append('\n## ' + title + '\n')
        txt.append(t.to_string() if hasattr(t, 'to_string') else str(t))

    G = _rows(os.path.join(work, 'grid'))
    if G is not None:
        base = G[G.variant == 'base']
        rm = base[base['pop'] == 'rm']
        m, s, n = _ms(rm, ['method'], ['cls'], metric='r2', cls=['all'] + list(CLASSES))
        sec('S1 medium: pooled r2 by class, mean (SD) over %d seeds' % rm.seed.nunique(),
            _order(_fmt_ms(m, s), ACC).loc[lambda x: x.index.isin(ACC)])
        m, s, n = _ms(rm, ['method'], ['metric'], cls='all',
                      metric=['slope', 'tau2_ratio', 'pcov_ratio', 'mse_rel'])
        sec('S1 medium: calibration, all probands', _order(_fmt_ms(m, s), ACC)
            .loc[lambda x: x.index.isin(ACC)])
        # ancestry bias
        st = base[base['pop'].isin(['bn005', 'bn05', 'mig05'])]
        m, s, n = _ms(st, ['method'], ['pop'], cls='all', metric='anc_bias_snp')
        sec('S2 medium: ancestry bias (share of the true deme difference missed)',
            _order(_fmt_ms(m, s), ACC).loc[lambda x: x.index.isin(ACC)])
        m, s, n = _ms(st, ['method'], ['pop'], cls='all', metric='gv_deme_gap_rms_net')
        sec('S2 medium: genetic-value deme gap (RMS over 20 random effects, SD of truth)',
            _order(_fmt_ms(m, s), ACC).loc[lambda x: x.index.isin(ACC)])
        m, s, n = _ms(st, ['method'], ['pop'], cls='all', metric='r2_snp')
        sec('S2 medium: per-SNP r2', _order(_fmt_ms(m, s), ACC).loc[lambda x: x.index.isin(ACC)])
        # RDR expected bias
        for pop in ('rm', 'bn05', 'mig05'):
            d = base[base['pop'] == pop]
            mets = ['rdr_%s_exp_bias' % c for c in COMPS] + ['rdr_%s_corr_exp_bias' % c for c in COMPS]
            m, s, n = _ms(d, ['method'], ['metric'], cls='all', metric=mets)
            if len(m):
                m = m[[c for c in mets if c in m.columns]]
                sec('%s medium: RDR expected HE bias given the genotypes (v_o, v_p, 2cov; '
                    'uncorrected then R_pp+2P), mean (SD) over seeds' % pop, _fmt_ms(m, s))
        m, s, n = _ms(base, ['method'], ['pop'], cls='all', metric='trio_direct_diff_on_delta')
        sec('Trio GWAS: slope of (direct - oracle direct) on the true parental effect',
            _fmt_ms(m, s))
        # AM
        am = base[base['pop'].isin(['rm', 'am3', 'am6'])]
        m, s, n = _ms(am, ['method', 'metric'], ['pop'], cls='all',
                      metric=['gv_slope_trait', 'gv_var_ratio_trait'],
                      method=['glaive', 'snipar', 'uaf_pop', 'best'])
        sec('S3 medium: genetic values of the trait mated on', _fmt_ms(m, s))
        # nodes
        nd = G[G.method == 'glaive[nodes]']
        if len(nd):
            m, s, n = _ms(nd, ['cls'], ['metric'])
            sec('impute_nodes at medium (precision form, 500 nodes)', _fmt_ms(m, s))
        # sources of best
        src = base[base.cls.str.startswith('source:') & base.method.str.startswith('best')]
        m, s, n = _ms(src, ['pop', 'method'], ['cls'])
        sec('best: probands by source (mean over seeds)', m.round(0))
        # cost
        m, s, n = _ms(base, ['method'], ['pop'], cls='all', metric='seconds')
        sec('Seconds per call at medium (4 threads)', m.round(1))
        G.to_csv(os.path.join(out, '..', 'ben2_grid_table.csv') if False else
                 os.path.join(work, 'grid_table.csv'), index=False)
    S5 = _rows(os.path.join(work, 's5'))
    if S5 is not None:
        m, s, n = _ms(S5, ['method'], ['variant'], cls='affected', metric='mse_rel')
        sec('S5 medium: MSE / Var(T) on the affected probands', _fmt_ms(m, s))
        m, s, n = _ms(S5, ['method'], ['variant'], cls='all', metric='mse_rel')
        sec('S5 medium: MSE / Var(T), all probands', _fmt_ms(m, s))
        m, s, n = _ms(S5, ['method'], ['variant'], cls='all', metric='tau2_ratio')
        sec('S5 medium: realized / reported tau2, all probands', _fmt_ms(m, s))
    D = _rows(os.path.join(work, 'dense'))
    if D is not None:
        mets = ['r2', 'mse_rel', 'tau2_ratio', 'seconds', 'n_probands']
        m, s, n = _ms(D, ['method'], ['metric'], cls='all', metric=mets)
        sec('Dense cohort (S6) medium: neighborhood caps', _fmt_ms(m, s, '%.4f'))
        dg = D[D.cls.str.startswith('diag:')]
        m, s, n = _ms(dg, ['method'], ['metric'])
        sec('Dense cohort: glaive solver diagnostics', m)
        m, s, n = _ms(D, ['method'], ['cls'], metric='r2', cls=['all'] + list(CLASSES))
        sec('Dense cohort: r2 by class', _fmt_ms(m, s, '%.4f'))
    for name in ('precise', 'large'):
        R = _rows(os.path.join(work, name))
        if R is not None:
            m, s, n = _ms(R, ['pop', 'size', 'method'], ['metric'], cls='all',
                          metric=['seconds', 'peak_extra_bytes', 'r2', 'tau2_ratio', 'n_probands'])
            sec('%s: cost and accuracy' % name, m)
    PC = _pc(os.path.join(work, 'pc'))
    if PC is not None:
        _pc_tables(PC, sec)
    with open(os.path.join(out, 'summary.txt'), 'w') as f:
        f.write('\n'.join(txt) + '\n')
    _figures(work, out, G, D, PC)


# ---- the PC-aware downstream check -----------------------------------------------------------------

PCM = ['true', 'snipar', 'snipar_pc', 'glaive', 'glaive[pc]', 'uaf_pc', 'best', 'best[pc]', 'best_pc']


def _pc(d):
    import pandas as pd
    files = sorted(glob.glob(os.path.join(d, 'pcdown_*.csv')))
    files = [f for f in files if not f.endswith('_table.csv')]
    if not files:
        return None
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def _pc_tables(PC, sec):
    import pandas as pd
    e = PC[(PC.estimator == 'he_exp') & PC.metric.isin(COMPS)].copy()
    e['bias'] = e.value - e.metric.map(TRUE_THETA)
    # structure effect: the oracle (true parents) against the simulated truth
    o = e[e.method == 'true']
    g = o.groupby(['pop', 'covar', 'pheno', 'metric'])['bias']
    sec('Structure effect: expected HE bias with the TRUE parents (estimate - truth), '
        'mean (SD) over seeds', _fmt_ms(g.mean().unstack('metric'), g.std().unstack('metric')))
    # imputation effect: method minus the oracle, same seed, covariates and phenotype model
    ref = o.set_index(['pop', 'seed', 'covar', 'pheno', 'metric'])['value']
    e = e[e.method != 'true'].copy()
    e['imp'] = e.value - ref.reindex(pd.MultiIndex.from_frame(
        e[['pop', 'seed', 'covar', 'pheno', 'metric']])).values
    for pop in sorted(e['pop'].unique()):
        d = e[e['pop'] == pop]
        g = d.groupby(['method', 'fit', 'covar', 'pheno', 'metric'])['imp']
        t = g.mean().unstack(['covar', 'pheno', 'metric'])
        sec('%s: imputation effect = expected HE estimate with the method minus with the true '
            'parents, mean over %d seeds' % (pop, d.seed.nunique()), _order(t.round(3), PCM))
    r = PC[PC.estimator.isin(['he', 'reml']) & PC.metric.isin(COMPS)]
    g = r.groupby(['pop', 'method', 'fit', 'covar', 'pheno', 'estimator', 'metric'])['value']
    t = pd.concat({'mean': g.mean(), 'sd': g.std()}, axis=1).unstack('metric')
    sec('HE and REML on phenotype draws: mean and SD over draws and seeds', t.round(3))
    # v_p at a glance: the corrected fit (the oracle has only the uncorrected one), HE | REML
    vg = r[(r.metric == 'v_p') & ((r.fit == 'corr') | (r.method == 'true'))]
    for pop in sorted(vg['pop'].unique()):
        g = vg[vg['pop'] == pop].groupby(['method', 'covar', 'pheno', 'estimator'])['value']
        cell = (g.mean().map('{:.2f}'.format) + ' (' + g.std().map('{:.2f}'.format) + ')')
        t = cell.unstack('estimator')
        t = (t['he'] + ' | ' + t['reml'].fillna('-')).unstack(['covar', 'pheno'])
        sec('%s: v_p on phenotype draws, HE | REML, mean (SD) over draws and seeds; truth 0.1'
            % pop, _order(t, PCM))
    # instability: share of fits with v_p < 0 or v_p > 0.5 (5x the truth); REML failures
    vp = r[r.metric == 'v_p']
    g = vp.groupby(['pop', 'method', 'fit', 'covar', 'pheno', 'estimator'])['value']
    inst = pd.concat({'n': g.count(), 'neg': g.apply(lambda v: np.mean(v < 0)),
                      'gt0.5': g.apply(lambda v: np.mean(v > 0.5)),
                      'abs_err_gt0.2': g.apply(lambda v: np.mean(np.abs(v - 0.1) > 0.2))}, axis=1)
    sec('v_p instability: share of fits with v_p < 0, > 0.5, or off by more than 0.2', inst.round(3))
    rm = PC[(PC.estimator == 'reml') & PC.metric.isin(['timeout', 'converged', 'init_fallback',
                                                       'error', 'seconds'])]
    g = rm.groupby(['pop', 'method', 'fit', 'covar', 'metric'])['value']
    sec('REML: timeouts, convergence, HE-start fallbacks, seconds (means)',
        g.mean().unstack('metric').round(3))
    dg = PC[PC.estimator == 'diag']
    g = dg.groupby(['pop', 'method', 'fit', 'covar', 'metric'])['value']
    sec('Diagnostics (means over seeds)', g.mean().unstack('metric'))


# ---- figures ---------------------------------------------------------------------------------------

def _style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.spines['left'].set_color(INK2)
    ax.spines['bottom'].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.grid(axis='y', color='#e6e8eb', lw=0.6)
    ax.set_axisbelow(True)


def _figures(work, out, G, D, PC):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.labelcolor': INK,
                         'axes.titlesize': 10, 'axes.titleweight': 'bold',
                         'legend.frameon': False, 'legend.fontsize': 8})

    def save(fig, name):
        fig.savefig(os.path.join(out, 'fig_%s.png' % name), dpi=150, bbox_inches='tight',
                    facecolor='white')
        plt.close(fig)

    if PC is not None:
        e = PC[(PC.estimator == 'he_exp') & (PC.metric == 'v_p') & (PC.fit == 'uncorr')]
        pops = [p for p in ('bn05', 'mig05', 'bn05_sparse', 'mig05_sparse') if p in set(e['pop'])]
        meths = [m for m in PCM if m in set(e.method) and m != 'true']
        combos = [('none', 'P0'), ('none', 'P1'), ('pcs', 'P0'), ('pcs', 'P1')]
        labs = ['no PCs, no stratification', 'no PCs, stratified environment',
                '10 PCs, no stratification', '10 PCs, stratified environment']
        # structure effect: the oracle's bias
        fig, ax = plt.subplots(figsize=(6.5, 2.8))
        for k, ((cv, ph), lab) in enumerate(zip(combos, labs)):
            v = [e[(e['pop'] == p) & (e.method == 'true') & (e.covar == cv) & (e.pheno == ph)]
                 .value.mean() - 0.1 for p in pops]
            ax.bar(np.arange(len(pops)) + (k - 1.5) * 0.2, v, 0.2, color=C[k], label=lab)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(len(pops)), pops)
        ax.set_ylabel('bias of $v_p$, true parents')
        ax.set_title('Structure effect: expected HE bias of $v_p$ with the true parents '
                     '(truth 0.1)')
        ax.legend(ncol=2, loc='upper left', bbox_to_anchor=(0, -0.12))
        _style(ax)
        save(fig, 'pc_structure_effect')
        # imputation effect: method minus oracle (symmetric log scale)
        fig, axs = plt.subplots(len(pops), 1, figsize=(8, 2.3 * len(pops)), sharex=True,
                                squeeze=False)
        for ax, pop in zip(axs[:, 0], pops):
            d = e[e['pop'] == pop]
            for k, ((cv, ph), lab) in enumerate(zip(combos, labs)):
                v = []
                for m in meths:
                    x = d[(d.method == m) & (d.covar == cv) & (d.pheno == ph)].set_index('seed').value
                    t = d[(d.method == 'true') & (d.covar == cv) & (d.pheno == ph)].set_index('seed').value
                    v.append((x - t.reindex(x.index)).mean() if len(x) else np.nan)
                ax.bar(np.arange(len(meths)) + (k - 1.5) * 0.2, v, 0.2, color=C[k], label=lab)
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_yscale('symlog', linthresh=0.1)
            ax.set_ylabel('method $-$ true')
            ax.set_title('%s (%d seed%s)' % (pop, d.seed.nunique(), '' if d.seed.nunique() == 1
                                               else 's'), loc='left')
            _style(ax)
        axs[-1, 0].set_xticks(range(len(meths)), meths, rotation=30, ha='right')
        axs[0, 0].legend(ncol=2, loc='lower left', bbox_to_anchor=(0, 1.12))
        fig.suptitle('Imputation effect on the expected HE estimate of $v_p$: imputed minus true '
                     'parents (linear within $\\pm$0.1, log beyond)', y=1.0 + 0.03 * (5 - len(pops)))
        save(fig, 'pc_imputation_effect')
        # REML spread of v_p
        r = PC[(PC.estimator == 'reml') & (PC.metric == 'v_p') & (PC.fit == 'uncorr')
               & (PC.pheno == 'P1')]
        if len(r):
            fig, axs = plt.subplots(1, len(pops), figsize=(3.2 * len(pops), 3.6), sharey=True,
                                    squeeze=False)
            for ax, pop in zip(axs[0], pops):
                d = r[r['pop'] == pop]
                for k, cv in enumerate(('none', 'pcs')):
                    for i, m in enumerate(meths):
                        v = d[(d.method == m) & (d.covar == cv)].value.values
                        x = i + (k - 0.5) * 0.3 + np.random.default_rng(i).uniform(-0.06, 0.06, v.size)
                        ax.plot(x, np.clip(v, -1, 2), 'o', ms=2.5, color=C[k], alpha=0.7,
                                label=('no PCs' if k == 0 else '10 PCs') if i == 0 else None)
                ax.axhline(0.1, color=INK2, lw=0.8, ls='--')
                ax.set_xticks(range(len(meths)), meths, rotation=60, ha='right', fontsize=7)
                ax.set_title(pop, loc='left')
                _style(ax)
            axs[0, 0].set_ylabel('REML $v_p$ (clipped to [-1, 2])')
            axs[0, 0].legend(loc='upper left')
            fig.suptitle('REML parental variance per phenotype draw, stratified environment '
                         '(truth 0.1, dashed)', y=1.03)
            save(fig, 'pc_reml_vp')
    if G is not None:
        base = G[G.variant == 'base']
        st = base[base['pop'].isin(['bn005', 'bn05', 'mig05']) & (base.cls == 'all')
                  & (base.metric == 'anc_bias_snp')]
        meths = [m for m in ['uaf_pop', 'uaf_pc', 'glaive', 'glaive[pc]', 'snipar', 'snipar_pc',
                             'best', 'best[pc]', 'best_pc'] if m in set(st.method)]
        if len(st):
            fig, ax = plt.subplots(figsize=(7.5, 3.2))
            for k, pop in enumerate(('bn005', 'bn05', 'mig05')):
                d = st[st['pop'] == pop]
                v = [d[d.method == m].value.mean() for m in meths]
                e = [d[d.method == m].value.std() for m in meths]
                ax.bar(np.arange(len(meths)) + (k - 1) * 0.27, v, 0.27, yerr=e, color=C[k],
                       label={'bn005': 'S2a demes F=0.005', 'bn05': 'S2b demes F=0.05',
                              'mig05': 'S2x admixed F=0.05'}[pop], error_kw=dict(lw=0.8))
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_xticks(range(len(meths)), meths, rotation=30, ha='right')
            ax.set_ylabel('ancestry bias')
            ax.set_title('Medium size: share of the true deme difference the imputation misses')
            ax.legend()
            _style(ax)
            save(fig, 'ancestry_bias_medium')
        rm = base[(base['pop'] == 'rm') & (base.metric == 'r2')]
        meths = [m for m in ACC if m in set(rm.method)]
        cls = [c for c in CLASSES if c in set(rm.cls)]
        if len(rm):
            M = np.array([[rm[(rm.method == m) & (rm.cls == c)].value.mean() for c in cls]
                          for m in meths])
            from matplotlib.colors import LinearSegmentedColormap
            cmap = LinearSegmentedColormap.from_list('blue', ['#eef4fc', '#257de0', '#0b3a75'])
            fig, ax = plt.subplots(figsize=(7.2, 0.3 * len(meths) + 1.2))
            ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect='auto')
            ax.set_xticks(range(len(cls)), cls)
            ax.set_yticks(range(len(meths)), meths)
            for (i, j), v in np.ndenumerate(M):
                if np.isfinite(v):
                    ax.text(j, i, '%.2f' % v, ha='center', va='center', fontsize=6.5,
                            color='white' if v > 0.6 else INK)
            ax.set_title('S1 medium: pooled $r^2$ by family configuration (mean of seeds)')
            save(fig, 'accuracy_by_class_medium')
        # RDR expected bias, uncorrected and corrected
        d = base[(base['pop'] == 'rm') & (base.cls == 'all')]
        meths = [m for m in ('lin_FS[blup]', 'glaive', 'snipar', 'snipar[phased]', 'best',
                             'best_pc') if m in set(d.method)]
        if len(d) and meths:
            fig, axs = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
            for ax, c in zip(axs, COMPS):
                for k, (suf, lab) in enumerate((('_exp_bias', 'uncorrected'),
                                                ('_corr_exp_bias', '$R_{pp}+2P$'))):
                    q = d[d.metric == 'rdr_%s%s' % (c, suf)]
                    v = [q[q.method == m].value.mean() for m in meths]
                    e = [q[q.method == m].value.std() for m in meths]
                    ax.bar(np.arange(len(meths)) + (k - 0.5) * 0.38, v, 0.38, yerr=e, color=C[k],
                           label=lab, error_kw=dict(lw=0.8))
                ax.axhline(0, color=INK2, lw=0.8)
                ax.set_xticks(range(len(meths)), meths, rotation=40, ha='right', fontsize=7)
                ax.set_title({'v_o': '$v_o$', 'v_p': '$v_p$', 'c_op': '2 cov'}[c])
                _style(ax)
            axs[0].set_ylabel('expected HE bias')
            axs[0].legend()
            fig.suptitle('S1 medium: RDR bias given the genotypes (mean, SD over seeds)', y=1.04)
            save(fig, 'rdr_expected_bias_medium')
    if D is not None:
        d = D[D.cls == 'all']
        meths = [m for m in ('glaive[cap10]', 'glaive[cap20]', 'glaive[cap50]', 'glaive',
                             'glaive[nocap]', 'glaive[deg4]', 'glaive[deg4-nocap]',
                             'glaive[precision]', 'lin_leq3[blup]') if m in set(d.method)]
        if meths:
            fig, ax = plt.subplots(figsize=(5.4, 3.8))
            for i, m in enumerate(meths):
                x = d[(d.method == m) & (d.metric == 'seconds')].value.mean()
                y = d[(d.method == m) & (d.metric == 'mse_rel')].value.mean()
                ax.plot(x, y, 'o', color=C[i % len(C)], ms=6)
                ax.annotate(m, (x, y), textcoords='offset points', xytext=(5, 3), fontsize=7)
            ax.set_xscale('log')
            ax.set_xlabel('seconds per call (log)')
            ax.set_ylabel('MSE / Var(T) (lower is better)')
            ax.set_title('Dense cohort: neighborhood cap, accuracy against cost')
            _style(ax)
            save(fig, 'dense_caps')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--work', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    report(a.work, a.out)


if __name__ == '__main__':
    main()
