"""Tidy table, summary tables and figures of the fam_impute benchmark (vs_popstatgensim.py).

    python3 fam_impute/bench/vs_popstatgensim.py table   --work W   # W/table.csv, W/summary.txt
    python3 fam_impute/bench/vs_popstatgensim.py figures --work W   # W/fig_*.png

The table has one row per scenario x variant x method x class x metric x seed (columns
scenario, pop, variant, size, seed, method, key, cls, metric, value); `summary.txt` holds the
pivots the results note quotes, averaged over seeds."""
import glob
import os

import numpy as np

# light-mode categorical slots, assigned in fixed order (dataviz reference palette)
C = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
INK, INK2, GRID = '#191919', '#666666', '#d9d9d9'
CLASSES = ('trio', 'parent', 'sibs2+', 'sib1', 'child', 'deg2', 'deg3', 'deg4', 'none')
ACC_METHODS = ('uaf_pop', 'uaf_pc', 'lin_FS[blup]', 'lin_FS[equal]', 'lin_eq1[blup]',
               'lin_eq1[equal]', 'lin_eq2[blup]', 'lin_eq2[equal]', 'lin_eq3[blup]',
               'lin_eq3[equal]', 'lin_eq4[blup]', 'lin_eq4[equal]', 'lin_leq3[blup]',
               'lin_leq3[equal]', 'lin_leq4[blup]', 'glaive', 'glaive[precision]', 'glaive[pc]',
               'snipar', 'snipar[backup]', 'snipar_pc', 'best', 'best[pc]')


def load(work):
    import pandas as pd
    files = sorted(glob.glob(os.path.join(work, 'rows_*.csv')))
    if not files:
        raise SystemExit('no rows_*.csv in %s' % work)
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    # the R_pp + 2P correction is defined for BLUP plans only (runs before 2bd982a also
    # wrote it for equal weights, where it is a no-op)
    df = df[~(df.method.str.contains(r'\[equal\]', regex=True)
              & df.metric.str.contains('_corr', regex=False))]
    return df.drop_duplicates(subset=['scenario', 'pop', 'variant', 'size', 'seed', 'method',
                                      'cls', 'metric'], keep='last')


def _piv(df, rows, cols, **sel):
    d = df
    for k, v in sel.items():
        d = d[d[k].isin(v) if isinstance(v, (list, tuple)) else d[k] == v]
    return d.pivot_table(index=rows, columns=cols, values='value', aggfunc='mean')


def _order(p, order):
    keep = [m for m in order if m in p.index] + [m for m in p.index if m not in order]
    return p.loc[keep]


def table(work):
    import pandas as pd
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    pd.set_option('display.max_rows', 400)
    df = load(work)
    df.to_csv(os.path.join(work, 'table.csv'), index=False)
    out = []

    def sec(title, p, fmt='%.3f'):
        out.append('\n## ' + title + '\n')
        out.append(p.to_string(float_format=lambda x: fmt % x))

    for size in sorted(df['size'].unique()):
        d = df[df['size'] == size]
        out.append('\n# size %s: %d rows, seeds %s\n' % (size, len(d), sorted(d.seed.unique())))
        base = d[(d.variant == 'base')]
        s1 = base[base['pop'] == 'rm']
        if len(s1):
            n = _piv(s1, 'cls', 'metric', method='uaf_pop', metric='n_probands')
            sec('S1 probands per class (uaf_pop covers all)', n.reindex(list(CLASSES) + ['all']), '%.0f')
            for met in ('r2', 'slope', 'mse_rel', 'coverage', 'theta_perp_realized', 'tau2_ratio'):
                p = _piv(s1, 'method', 'cls', metric=met)
                p = p[[c for c in ('all',) + CLASSES if c in p.columns]]
                sec('S1 %s by class' % met, _order(p, ACC_METHODS))
            p = _piv(s1, 'method', 'metric', cls='all',
                     metric=['r2', 'r2_row', 'r2_snp', 'theta_reported', 'theta_mse', 'tau2_reported',
                             'tau2_realized', 'gv_r2_trait', 'gv_slope_trait', 'gv_var_ratio_trait',
                             'gv_r2_random', 'seconds', 'peak_extra_bytes'])
            sec('S1 overall', _order(p, ACC_METHODS))
            th = s1[s1.cls.str.startswith('theta_')]
            p = th.pivot_table(index=['method', 'cls'], columns='metric', values='value')
            p = p[[c for c in ('n_probands', 'theta_reported', 'r2', 'theta_mse', 'tau2_reported',
                               'tau2_realized') if c in p.columns]]
            sec('S1 reported theta (binned) vs realized', p.loc[[m for m in ('glaive', 'lin_leq3[blup]',
                                                                          'lin_FS[blup]', 'uaf_pop')
                                                               if m in p.index.get_level_values(0)]])
            cv = s1[s1.metric == 'ci95_coverage']
            sec('S1 coverage of +-1.96 sqrt(tau2) by MAF bin', _order(
                cv.pivot_table(index='method', columns='cls', values='value'), ACC_METHODS))
            r2s = s1[(s1.metric == 'r2_snp') & s1.cls.str.startswith('maf_')]
            sec('S1 per-SNP r2 by MAF bin', _order(
                r2s.pivot_table(index='method', columns='cls', values='value'), ACC_METHODS))
            dn = _piv(s1, 'method', 'metric', cls='all',
                      metric=['rdr_n', 'rdr_v_o', 'rdr_v_p', 'rdr_c_op', 'rdr_v_o_oracle',
                              'rdr_v_p_oracle', 'rdr_c_op_oracle', 'rdr_v_o_diff', 'rdr_v_p_diff',
                              'rdr_c_op_diff', 'rdr_v_o_corr_diff', 'rdr_v_p_corr_diff',
                              'rdr_c_op_corr_diff', 'rdr_v_o_true', 'rdr_v_p_true', 'rdr_c_op_true'])
            if len(dn):
                sec('S1 RDR (HE) with imputed vs true parents', _order(dn, ACC_METHODS))
            tr = _piv(s1, 'method', 'metric', cls='all',
                      metric=['trio_n', 'trio_direct_on_beta', 'trio_direct_on_delta',
                              'trio_direct_on_beta_oracle', 'trio_direct_on_delta_oracle',
                              'trio_direct_diff_on_beta', 'trio_direct_diff_on_delta',
                              'trio_parental_on_delta', 'trio_parental_on_delta_oracle',
                              'trio_direct_rmsd'])
            if len(tr):
                sec('S1 trio GWAS at causal sites', _order(tr, ACC_METHODS))
            nd = s1[s1.method == 'glaive[nodes]']
            if len(nd):
                sec('S1 arbitrary nodes (impute_nodes, precision form)',
                    nd.pivot_table(index='cls', columns='metric', values='value'))
            bs = s1[s1.cls.str.startswith('source:')]
            if len(bs):
                sec('S1 best: probands per source', bs.pivot_table(index='cls', columns='method',
                                                                     values='value'), '%.0f')
        # every base scenario: overall accuracy and slope
        for met in ('r2', 'slope', 'mse_rel', 'coverage'):
            p = _piv(base, 'method', 'scenario', cls='all', metric=met)
            sec('all scenarios (base): %s, all probands' % met, _order(p, ACC_METHODS))
        st = base[base.scenario.isin(['S2a', 'S2b', 'S2x'])]
        if len(st):
            for met in ('anc_bias_snp', 'gv_deme_gap_rms', 'gv_deme_gap_rms_net',
                        'gv_deme_gap_se_rms', 'gv_deme_gap_trait', 'r2', 'r2_snp'):
                p = _piv(st, 'method', 'scenario', cls='all', metric=met)
                sec('S2 %s' % met, _order(p, ACC_METHODS))
            sl = st[st.metric.isin(['rdr_v_p_diff', 'trio_direct_diff_on_beta',
                                    'trio_direct_diff_on_delta']) & (st.cls == 'all')]
            if len(sl):
                sec('S2 downstream (method - oracle)', _order(
                    sl.pivot_table(index='method', columns=['metric', 'scenario'], values='value'),
                    ACC_METHODS))
        am = base[base.scenario.isin(['S1', 'S3a', 'S3b'])]
        if len(am):
            for met in ('r2', 'slope', 'tau2_ratio', 'gv_r2_trait', 'gv_slope_trait',
                        'gv_var_ratio_trait'):
                p = _piv(am, 'method', 'scenario', cls='all', metric=met)
                sec('S1 vs S3 (assortative mating) %s' % met, _order(p, ACC_METHODS))
        s4 = d[(d['pop'] == 'rm') & d.variant.isin(['base', 'miss_r01', 'miss_r05', 'miss_r10',
                                                     'miss_b05'])]
        if s4.variant.nunique() > 1:
            for met in ('mse_rel', 'r2', 'slope', 'bias', 'snp_coverage', 'tau2_ratio'):
                p = _piv(s4, 'method', 'variant', cls='all', metric=met)
                p = p[[c for c in ('base', 'miss_r01', 'miss_r05', 'miss_r10', 'miss_b05')
                       if c in p.columns]]
                sec('S4 missingness: %s' % met, _order(p, ACC_METHODS))
        s5 = d[(d['pop'] == 'rm') & d.variant.str.startswith('ped_')]
        if len(s5):
            for cls in ('affected', 'all'):
                for met in ('mse_rel', 'r2', 'slope'):
                    p = _piv(s5, 'method', 'variant', cls=cls, metric=met)
                    sec('S5 pedigree errors: %s, %s probands' % (met, cls), _order(p, ACC_METHODS))
        if d.seed.nunique() > 1:
            for met in ('anc_bias_snp', 'gv_deme_gap_rms_net', 'rdr_v_o_diff', 'rdr_v_p_diff',
                        'rdr_c_op_diff', 'rdr_v_p_corr_diff', 'trio_direct_diff_on_beta',
                        'trio_direct_diff_on_delta', 'r2'):
                q = base[(base.cls == 'all') & (base.metric == met)]
                if len(q):
                    p = q.pivot_table(index='method', columns='scenario', values='value',
                                      aggfunc='std')
                    sec('SD over seeds (%d): %s' % (d.seed.nunique(), met), _order(p, ACC_METHODS))
        cost = _piv(base, 'method', 'scenario', cls='all', metric='seconds')
        sec('cost: seconds per call', _order(cost, ('setup', 'pc_model') + ACC_METHODS), '%.2f')
        err = d[d.metric == 'error']
        if len(err):
            sec('errors (method failed)', err.pivot_table(index='method', columns=['scenario', 'variant'],
                                                         values='value', aggfunc='sum'), '%.0f')
    text = '\n'.join(out)
    with open(os.path.join(work, 'summary.txt'), 'w') as f:
        f.write(text + '\n')
    print(text)


# ---- figures ------------------------------------------------------------------------------

def _style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def figures(work, size=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'text.color': INK, 'axes.labelcolor': INK,
                         'axes.titlesize': 10, 'axes.titleweight': 'bold',
                         'legend.frameon': False, 'legend.fontsize': 8})
    df = load(work)
    size = size or ('small' if 'small' in set(df['size']) else sorted(df['size'].unique())[0])
    d = df[df['size'] == size]
    base = d[d.variant == 'base']
    s1 = base[base['pop'] == 'rm']
    made = []

    def save(fig, name):
        p = os.path.join(work, 'fig_%s_%s.png' % (name, size))
        fig.savefig(p, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        made.append(p)

    # 1. reported theta against realized r^2
    th = s1[s1.cls.str.startswith('theta_')]
    if len(th):
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        ax.plot([0.5, 1], [0.5, 1], color=INK2, lw=1, ls='--', label='perfect calibration')
        for i, m in enumerate(('glaive', 'lin_leq3[blup]', 'lin_FS[blup]')):
            q = th[th.method == m].pivot_table(index='cls', columns='metric', values='value')
            q = q[q.n_probands >= 20]
            if len(q):
                ax.plot(q.theta_reported, q.r2, '-o', color=C[i], lw=2, ms=5, label=m)
        ax.set_xlabel(r'reported $\theta$ (bin mean)')
        ax.set_ylabel(r'realized $r^2$ with the true parental sum')
        ax.set_title('S1: reported vs realized accuracy')
        ax.legend(loc='upper left')
        _style(ax)
        save(fig, 'theta_calibration')

    # 2. accuracy by configuration class (heatmap, one sequential hue)
    p = _piv(s1, 'method', 'cls', metric='r2')
    if len(p):
        cols = [c for c in CLASSES if c in p.columns]
        rows = [m for m in ACC_METHODS if m in p.index]
        p = p.loc[rows, cols]
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list('blue', ['#eef4fc', '#257de0', '#0b3a75'])
        fig, ax = plt.subplots(figsize=(7.2, 0.28 * len(rows) + 1.2))
        im = ax.imshow(p.values, cmap=cmap, vmin=0, vmax=1, aspect='auto')
        ax.set_xticks(range(len(cols)), cols, fontsize=8)
        ax.set_yticks(range(len(rows)), rows, fontsize=8)
        for (i, j), v in np.ndenumerate(p.values):
            if np.isfinite(v):
                ax.text(j, i, '%.2f' % v, ha='center', va='center', fontsize=6.5,
                        color='white' if v > 0.6 else INK)
        ax.set_title(r'S1: pooled $r^2$ by family configuration (blank = not covered)')
        for s in ax.spines.values():
            s.set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).outline.set_visible(False)
        save(fig, 'accuracy_by_class')

    # 3. Berkson slope by class: BLUP vs equal weights
    sl = s1[s1.metric == 'slope']
    if len(sl):
        ms = ('lin_FS', 'lin_eq2', 'lin_leq3')
        fig, axs = plt.subplots(1, 3, figsize=(9.5, 3.2), sharey=True)
        for ax, m in zip(axs, ms):
            for i, w in enumerate(('blup', 'equal')):
                q = sl[sl.method == '%s[%s]' % (m, w)].groupby('cls')['value'].mean()
                cols = [c for c in CLASSES if c in q.index and np.isfinite(q[c])]
                ax.plot(range(len(cols)), q[cols].values, 'o', color=C[i], ms=6,
                        label='%s weights' % w)
                ax.set_xticks(range(len(cols)), cols, rotation=45, fontsize=7)
            ax.axhline(1, color=INK2, lw=1, ls='--')
            ax.set_title(m)
            _style(ax)
        axs[0].set_ylabel('slope of truth on estimate (1 = calibrated)')
        axs[0].legend(loc='lower left')
        fig.suptitle('S1: calibration of lin by family configuration', fontsize=10, weight='bold',
                     y=1.04)
        save(fig, 'lin_slope_by_class')

    # 4. ancestry bias (S2): pooled vs PC frequencies
    st = base[base.scenario.isin(['S2a', 'S2b', 'S2x']) & (base.cls == 'all')
              & (base.metric == 'anc_bias_snp')]
    if len(st):
        pairs = (('uaf_pop', 'uaf_pc'), ('glaive', 'glaive[pc]'), ('snipar', 'snipar_pc'),
                 ('best', 'best[pc]'))
        scen = [s for s in ('S2a', 'S2b', 'S2x') if s in set(st.scenario)]
        fig, axs = plt.subplots(1, len(scen), figsize=(3.3 * len(scen), 3.2), sharey=True)
        axs = np.atleast_1d(axs)
        for ax, sc in zip(axs, scen):
            q = st[st.scenario == sc].groupby('method')['value'].mean()
            x = np.arange(len(pairs))
            for i, lab in enumerate(('pooled frequency', 'PC frequency')):
                v = [q.get(pr[i], np.nan) for pr in pairs]
                ax.bar(x + (i - 0.5) * 0.38, v, 0.36, color=C[i], label=lab)
            ax.set_xticks(x, [pr[0] for pr in pairs], fontsize=7, rotation=30)
            ax.axhline(0, color=INK2, lw=1)
            ax.set_title({'S2a': 'S2a: F = 0.005', 'S2b': 'S2b: F = 0.05',
                          'S2x': 'S2x: F = 0.05, migration'}[sc])
            _style(ax)
        axs[0].set_ylabel('ancestry bias of the parental sum\n(share of the true deme difference)')
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.18))
        save(fig, 'ancestry_bias')

    # 5. RDR: method minus oracle, with and without the P correction
    rd = s1[(s1.cls == 'all') & s1.metric.isin(['rdr_v_o_diff', 'rdr_v_p_diff', 'rdr_c_op_diff',
                                                'rdr_v_o_corr_diff', 'rdr_v_p_corr_diff',
                                                'rdr_c_op_corr_diff'])]
    if len(rd):
        q = rd.pivot_table(index='method', columns='metric', values='value')
        q = q.loc[[m for m in ACC_METHODS + ('observed',) if m in q.index]]
        fig, axs = plt.subplots(1, 3, figsize=(10, 0.25 * len(q) + 1.4), sharey=True)
        y = np.arange(len(q))
        for ax, comp, lab in zip(axs, ('v_o', 'v_p', 'c_op'),
                                 ('direct variance', 'parental variance', '2 cov(direct, parental)')):
            ax.plot(q['rdr_%s_diff' % comp], y, 'o', color=C[0], ms=5, label='uncorrected')
            if 'rdr_%s_corr_diff' % comp in q:
                ax.plot(q['rdr_%s_corr_diff' % comp], y, 'D', color=C[1], ms=4,
                        label=r'$R_{pp}+2P$ corrected')
            ax.axvline(0, color=INK2, lw=1)
            ax.set_title(lab)
            ax.xaxis.grid(True, color=GRID, lw=0.6)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
            ax.tick_params(labelsize=7, colors=INK2)
        axs[0].set_yticks(y, q.index, fontsize=7)
        axs[0].invert_yaxis()
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.04))
        fig.suptitle('S1: RDR estimate with imputed parents minus estimate with true parents',
                     fontsize=10, weight='bold')
        save(fig, 'rdr_bias')

    # 6. pedigree errors (S5): MSE / Var(T) on the affected probands
    s5 = d[(d['pop'] == 'rm') & d.variant.str.startswith('ped_') & (d.cls == 'affected')
           & (d.metric == 'mse_rel')]
    if len(s5):
        q = s5.pivot_table(index='method', columns='variant', values='value')
        kinds = [k for k in ('po_fs', 'fs_po', 'cousin') if 'ped_' + k in q.columns]
        ms = [m for m in ('lin_FS[blup]', 'lin_leq3[blup]', 'glaive', 'snipar', 'best') if m in q.index]
        if kinds and ms:
            fig, axs = plt.subplots(1, len(kinds), figsize=(3.4 * len(kinds), 3.2), sharey=True)
            axs = np.atleast_1d(axs)
            for ax, k in zip(axs, kinds):
                x = np.arange(len(ms))
                for i, (suf, lab) in enumerate((('', 'expected kinship'), ('_real', 'realized kinship'))):
                    col = 'ped_' + k + suf
                    if col in q.columns:
                        ax.bar(x + (i - 0.5) * 0.38, q.loc[ms, col], 0.36, color=C[i], label=lab)
                ax.set_xticks(x, ms, rotation=35, fontsize=7)
                ax.set_title({'po_fs': 'parent-offspring recorded as sibs',
                              'fs_po': 'sibs recorded as parent-offspring',
                              'cousin': 'spurious cousin link'}[k], fontsize=9)
                _style(ax)
            for ax in axs:
                ax.set_yscale('log')
                ax.axhline(0.5, color=INK2, lw=1, ls='--')
            axs[0].set_ylabel('MSE / Var(T), affected probands (log)\n(dashed: lone proband, 0.5)')
            h, l = axs[0].get_legend_handles_labels()
            fig.legend(h, l, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.18))
            save(fig, 'pedigree_errors')

    # 7. cost
    c = s1[(s1.cls == 'all') & (s1.metric == 'seconds')].groupby('method')['value'].mean()
    c = c.drop(index=[k for k in ('setup',) if k in c.index]).sort_values()
    if len(c):
        fig, ax = plt.subplots(figsize=(5.5, 0.2 * len(c) + 1))
        ax.barh(np.arange(len(c)), c.values, color=C[0], height=0.6)
        ax.set_yticks(np.arange(len(c)), c.index, fontsize=7)
        ax.set_xscale('log')
        ax.set_xlabel('seconds per call (log scale)')
        ax.set_title('S1 (%s): cost per method' % size)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        save(fig, 'cost')

    # 8. interval coverage by MAF
    cv = s1[s1.metric == 'ci95_coverage']
    if len(cv):
        fig, ax = plt.subplots(figsize=(4.6, 3.4))
        for i, m in enumerate(('glaive', 'lin_leq3[blup]', 'uaf_pop')):
            q = cv[cv.method == m].groupby('cls')['value'].mean().sort_index()
            if len(q):
                ax.plot([float(s[4:]) for s in q.index], q.values, '-o', color=C[i], lw=2, ms=5,
                        label=m)
        ax.axhline(0.95, color=INK2, lw=1, ls='--')
        ax.set_xlabel('minor allele frequency bin (lower edge)')
        ax.set_ylabel(r'share of errors within $\pm1.96\sqrt{\tau^2}$')
        ax.set_title('S1: Gaussian interval coverage')
        ax.legend()
        _style(ax)
        save(fig, 'interval_coverage')
    for p in made:
        print(p)
    return made
