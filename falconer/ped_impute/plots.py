"""Static figures for pedImpute's layer 1 (design section 10), Matplotlib only.

Validation figures take the dict of `validate.evaluate`; population and pair figures take a
`pairs.PairResult`.  Each returns the Figure; `save_all` writes the standard set.  Colors are
the Okabe-Ito set (colorblind-safe) for categories and viridis for ordered degrees; every
figure names its units, and nothing relies on color alone (markers, labels and panel titles
carry the same information).

Public names: fig_reliability, fig_confusion, fig_counts, fig_splits, fig_ages,
fig_landscape, fig_population, fig_pairs, fig_em, save_all.
"""
import os

import numpy as np

from . import types as T

__all__ = ['fig_reliability', 'fig_confusion', 'fig_counts', 'fig_splits', 'fig_ages',
           'fig_landscape', 'fig_population', 'fig_pairs', 'fig_em', 'save_all']

OKABE = {'blue': '#0072B2', 'orange': '#E69F00', 'green': '#009E73', 'vermillion': '#D55E00',
         'sky': '#56B4E9', 'purple': '#CC79A7', 'yellow': '#F0E442', 'gray': '#7f7f7f'}
GRAY = '#8c8c8c'


def _plt():
    import matplotlib
    if matplotlib.get_backend().lower() not in ('agg', 'pdf', 'svg', 'cairo'):
        try:
            matplotlib.use('Agg')
        except Exception:                                   # pragma: no cover
            pass
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': 0.25, 'figure.dpi': 110,
                         'savefig.dpi': 150, 'savefig.bbox': 'tight'})
    return plt


def degree_color(label):
    """Viridis for degrees 1 to 9, gray for 'UN'."""
    from matplotlib import cm
    if label == 'UN':
        return GRAY
    try:
        d = int(label)
    except ValueError:
        d = int(label.replace('deg', ''))
    return cm.viridis(min(max(d, 0), 9) / 9.0 * 0.9)


def _dlabels(ev):
    return ev['degree_confusion']['labels']


# ---- validation ---------------------------------------------------------------------------

def fig_reliability(ev, title=''):
    """Reliability by degree: for each degree, the predicted probability that a pair has that
    degree against the observed frequency, binned (marker area ~ number of pairs, log
    scale); the diagonal is perfect calibration.  The first panel pools every degree."""
    plt = _plt()
    labs = [l for l in _dlabels(ev) if l in ev['degree_by_class']]
    n = len(labs) + 1
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 3.0 * nrow), squeeze=False)
    panels = [('all degrees', ev['degree']['reliability'], ev['degree']['ece_all'],
               OKABE['blue'])]
    for l in labs:
        r = ev['degree_by_class'][l]
        panels.append(('degree %s' % l if l != 'UN' else 'unrelated (UN)', r['reliability'],
                       r['ece'], degree_color(l)))
    for ax, (name, rel, ece, col) in zip(axs.ravel(), panels):
        ax.plot([0, 1], [0, 1], color='k', lw=0.8, ls='--')
        if rel:
            p = np.array([b['mean_p'] for b in rel])
            f = np.array([b['freq'] for b in rel])
            nn = np.array([b['n'] for b in rel], float)
            ax.plot(p, f, color=col, lw=1.2)
            ax.scatter(p, f, s=8 + 12 * np.log10(nn + 1) ** 1.5, color=col, edgecolor='white',
                       linewidth=0.6, zorder=3)
        ax.set_title('%s (ECE %.3f)' % (name, ece), fontsize=9)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect('equal')
    for ax in axs.ravel()[len(panels):]:
        ax.axis('off')
    for ax in axs[-1]:
        ax.set_xlabel('predicted probability')
    for ax in axs[:, 0]:
        ax.set_ylabel('observed frequency')
    fig.suptitle(('Reliability by degree. ' + title).strip(), y=1.0)
    fig.tight_layout()
    return fig


def fig_confusion(ev, title=''):
    """Confusion by degree: rows are the true degree, columns the predicted; left the share
    of pairs of the true degree whose most probable degree is the column, right the mean
    posterior probability given to the column.  Counts of true pairs on the row labels."""
    plt = _plt()
    c = ev['degree_confusion']
    labs = c['labels']
    nt = np.array(c['n_true'], float)
    keep = nt > 0
    idx = np.flatnonzero(keep)
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for ax, key, name in ((axs[0], 'hard', 'most probable degree (share of row)'),
                          (axs[1], 'soft', 'mean posterior probability')):
        M = np.asarray(c[key], float)[np.ix_(idx, np.arange(len(labs)))]
        M = M / nt[idx][:, None]
        im = ax.imshow(M, vmin=0, vmax=1, cmap='viridis', aspect='auto')
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if M[i, j] >= 0.005:
                    ax.text(j, i, '%.2f' % M[i, j], ha='center', va='center', fontsize=7,
                            color='white' if M[i, j] < 0.6 else 'black')
        ax.set_xticks(range(len(labs)), labs)
        ax.set_yticks(range(len(idx)), ['%s (n=%d)' % (labs[i], nt[i]) for i in idx])
        ax.set_xlabel('predicted degree')
        ax.set_ylabel('true degree')
        ax.set_title(name, fontsize=9)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.suptitle(('Confusion by degree. ' + title).strip())
    fig.tight_layout()
    return fig


def fig_counts(ev, title=''):
    """Expected (sum of posterior probabilities) against observed number of pairs: by degree
    and by close type (log scale).  Points on the diagonal are calibrated in total."""
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.2))
    d = ev['degree_by_class']
    t = {k: v for k, v in ev['type_by_class'].items()
         if v['observed'] > 0 or v['expected'] > 1}
    for ax, dat, name, colf in ((axs[0], d, 'degree', degree_color),
                                (axs[1], t, 'type', None)):
        lo = min([max(v['observed'], 0.5) for v in dat.values()] +
                 [max(v['expected'], 0.5) for v in dat.values()]) / 2
        hi = max([v['observed'] for v in dat.values()] +
                 [v['expected'] for v in dat.values()]) * 2
        ax.plot([lo, hi], [lo, hi], color='k', lw=0.8, ls='--')
        for k, v in dat.items():
            col = colf(k) if colf else OKABE['blue']
            ax.scatter(max(v['observed'], 0.5), max(v['expected'], 0.5), color=col, s=28,
                       edgecolor='white', zorder=3)
            ax.annotate(k, (max(v['observed'], 0.5), max(v['expected'], 0.5)),
                        xytext=(3, 3), textcoords='offset points', fontsize=7)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel('observed pairs (true class)')
        ax.set_ylabel('expected pairs (sum of probabilities)')
        ax.set_title('by %s' % name, fontsize=9)
    fig.suptitle(('Expected against observed counts. ' + title).strip())
    fig.tight_layout()
    return fig


def fig_splits(ev, title=''):
    """Within-degree split against truth: for second and third degree, the share of each type
    in the posterior, in the prior alone (ages and the family model), and in the truth."""
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8))
    series = (('truth', OKABE['gray'], 'truth'), ('prior', OKABE['orange'], 'prior'),
              ('posterior', OKABE['blue'], 'posterior'))
    for ax, key, name in ((axs[0], 'second_degree_split', 'second degree'),
                          (axs[1], 'third_degree_split', 'third degree')):
        sp = ev[key]
        groups = list(sp)
        w = 0.26
        x = np.arange(len(groups))
        for k, (f, col, lab) in enumerate(series):
            ax.bar(x + (k - 1) * w, [sp[g][f] for g in groups], w * 0.92, color=col,
                   label=lab, hatch=('' if f == 'truth' else ('//' if f == 'prior' else '')))
        ax.set_xticks(x, ['%s\n(n=%d)' % (g, sp[g]['n_true']) for g in groups])
        ax.set_ylabel('share of the degree')
        ax.set_title(name, fontsize=9)
        ax.set_ylim(0, 1)
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle(('Split within a degree. ' + title).strip())
    fig.tight_layout()
    return fig


def fig_ages(designs, title=''):
    """Learned age parameters against the realized ones, the fit from the true pairs
    (oracle) and the default; `designs` is {name: report entry with 'ages'}."""
    plt = _plt()
    keys = ['mother_mean', 'father_mean', 'parent_sd', 'sibling_sd']
    names = ['mother age at birth (mean)', 'father age at birth (mean)', 'parent SD',
             'full-sibling gap SD']
    fig, axs = plt.subplots(1, 4, figsize=(12.5, 3.3))
    for ax, k, nm in zip(axs, keys, names):
        for i, (d, r) in enumerate(designs.items()):
            a = r['ages']
            ax.scatter(i, a['simulated'][k], marker='D', s=48, color='k', zorder=3,
                       label='realized' if i == 0 else None)
            ax.scatter(i, a['oracle'][k], marker='s', s=40, color=OKABE['orange'], zorder=3,
                       label='fit from true pairs' if i == 0 else None)
            ax.scatter(i, a['learned'][k], marker='o', s=44, color=OKABE['blue'], zorder=4,
                       label='learned' if i == 0 else None)
        ax.set_xticks(range(len(designs)), list(designs), rotation=15)
        ax.set_xlim(-0.6, len(designs) - 0.4)
        ax.set_title(nm, fontsize=9)
        ax.set_ylabel('years')
    axs[0].legend(frameon=False, fontsize=7, loc='best')
    fig.suptitle(('Ages: learned against realized. ' + title).strip())
    fig.tight_layout()
    return fig


def fig_em(history, title=''):
    """EM convergence: marginal log likelihood per iteration (left, from iteration 3,
    relative to its final value) and the per-degree rates relative to their final value
    (right)."""
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    ll = np.array([h['loglik'] for h in history])
    k0 = min(3, len(ll) - 1)                       # the first steps dwarf the rest
    axs[0].plot(np.arange(k0, len(ll)), ll[k0:] - ll[-1], color=OKABE['blue'], marker='o', ms=3)
    axs[0].set_xlabel('iteration')
    axs[0].set_ylabel('log likelihood minus its final value')
    axs[0].set_title('marginal log likelihood', fontsize=9)
    groups = [g for g in history[-1]['rates']]
    for g in groups:
        r = np.array([h['rates'][g] for h in history])
        axs[1].plot(r / r[-1], color=degree_color(g[1:]) if g != 'UN' else GRAY, label=g)
    axs[1].set_yscale('log')
    axs[1].axhline(1, color='k', lw=0.6)
    axs[1].set_xlabel('iteration')
    axs[1].set_ylabel('rate / final rate')
    axs[1].set_title('rates per degree', fontsize=9)
    axs[1].legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle(('EM convergence. ' + title).strip())
    fig.tight_layout()
    return fig


# ---- population and pairs -----------------------------------------------------------------

def _top_degree(res):
    D, dl = res.degree_probs()
    return D, dl, D.argmax(axis=1)


def fig_landscape(res, max_points=40000, seed=0, title=''):
    """The relatedness landscape of the listed pairs: segment-sharing statistics of each pair
    colored by its most probable degree.  Left: total IBD1 against the merged segment count
    (log axes); right: IBD1 against the mean merged segment length (long segments mean few
    meioses).  Marker color is
    the most probable degree (viridis), gray for unrelated."""
    plt = _plt()
    D, dl, top = _top_degree(res)
    st = res.data.stats
    n = res.data.n
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(n, min(n, max_points), replace=False))
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4))
    seg = 'ibd1' in st
    xk, yk, zk = ('ibd1', 'n_seg_merged', 'ibd2') if seg else ('kinship', 'ibs0', 'ibs0')
    x = np.asarray(st[xk], float)[sel]
    y = np.asarray(st.get(yk, np.full(n, np.nan)), float)[sel]
    z = np.asarray(st.get(zk, np.zeros(n)), float)[sel]
    order = np.argsort(-top[sel])                  # draw the close ones last, on top
    sel_o = sel[order]
    cols = [degree_color(dl[k]) for k in top[sel_o]]
    ok = np.isfinite(y[order])
    axs[0].scatter(x[order][ok], y[order][ok], c=np.array(cols, dtype=object)[ok].tolist(),
                   s=4, alpha=0.6, linewidths=0)
    axs[0].set_xlabel('IBD1 (fraction of genome)' if seg else 'KING kinship')
    axs[0].set_ylabel('merged segments (count)' if seg else 'IBS0')
    if seg:
        gcm = float(getattr(res.library, 'genome_cm', 3500.0))
        ln = gcm * x / np.where(y > 0, y, np.nan)           # mean merged segment length, cM
        axs[1].scatter(x[order], ln[order], c=cols, s=4, alpha=0.6, linewidths=0)
        for ax in axs:
            ax.set_xscale('log')
            ax.set_yscale('log')
        axs[1].set_xlabel('IBD1 (fraction of genome)')
        axs[1].set_ylabel('mean merged segment length (cM)')
    else:
        axs[1].hist(x, bins=80, color=OKABE['blue'])
        axs[1].set_yscale('log')
        axs[1].set_xlabel('KING kinship')
        axs[1].set_ylabel('listed pairs (shown)')
    from matplotlib.lines import Line2D
    axs[1].legend([Line2D([], [], marker='o', ls='', color=degree_color(l), ms=5) for l in dl],
                  ['degree %s' % l if l != 'UN' else 'unrelated (UN)' for l in dl],
                  frameon=False, fontsize=7, title='most probable', title_fontsize=7)
    fig.suptitle(('Relatedness landscape of the listed pairs (%d of %d shown). ' % (
        sel.size, n) + title).strip())
    fig.tight_layout()
    return fig


def fig_population(res, truth_deg=None, title=''):
    """Population-level summaries: (a) expected number of relatives per person by degree
    (summed posterior over the pairs a person is in, over the people of the cohort), (b) the
    pairs by degree, expected and, if given, true, (c) mean posterior entropy of a pair by its
    most probable degree (bits; how much is resolved), (d) learned rates against the
    starting values."""
    plt = _plt()
    D, dl, top = _top_degree(res)
    npeople = max(res.data.n_people, 1)
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    ds = [l for l in dl if l != 'UN']
    per = [D[:, dl.index(l)].sum() * 2.0 / npeople for l in ds]
    axs[0].bar(ds, per, color=[degree_color(l) for l in ds])
    axs[0].set_yscale('log')
    axs[0].set_xlabel('degree')
    axs[0].set_ylabel('expected relatives per person\n(listed pairs only)')
    ex = [D[:, dl.index(l)].sum() for l in ds]
    x = np.arange(len(ds))
    axs[1].bar(x - 0.2, ex, 0.4, color=OKABE['blue'], label='expected')
    if truth_deg is not None:
        axs[1].bar(x + 0.2, [(truth_deg == l).sum() for l in ds], 0.4, color=OKABE['orange'],
                   label='true')
        axs[1].legend(frameon=False, fontsize=7)
    axs[1].set_xticks(x, ds)
    axs[1].set_yscale('log')
    axs[1].set_xlabel('degree')
    axs[1].set_ylabel('listed pairs')
    ent = -(np.clip(res.post, 1e-300, 1) * np.log2(np.clip(res.post, 1e-300, 1))).sum(axis=1)
    me = [ent[top == dl.index(l)].mean() if (top == dl.index(l)).any() else np.nan for l in dl]
    axs[2].bar(dl, me, color=[degree_color(l) for l in dl])
    axs[2].set_xlabel('most probable degree')
    axs[2].set_ylabel('mean posterior entropy (bits)')
    r0, r1 = res.history[0]['rates'], res.history[-1]['rates']
    gs = list(r1)
    xs = np.arange(len(gs))
    axs[3].scatter(xs, [r0[g] for g in gs], marker='s', color=OKABE['orange'], label='start')
    axs[3].scatter(xs, [r1[g] for g in gs], marker='o', color=OKABE['blue'], label='learned')
    axs[3].set_xticks(xs, gs)
    axs[3].set_yscale('log')
    axs[3].set_ylabel('rate (prior odds scale)')
    axs[3].legend(frameon=False, fontsize=7)
    for ax, t in zip(axs, 'abcd'):
        ax.set_title('(%s)' % t, loc='left', fontsize=9)
    fig.suptitle(('Population summaries. ' + title).strip())
    fig.tight_layout()
    return fig


def _example_rows(res, truth_class, rng, deg_list=(1, 2, 3, 4, 5, 6)):
    """For each true degree, a typical pair (median entropy) and the most uncertain one."""
    ent = -(np.clip(res.post, 1e-300, 1) * np.log2(np.clip(res.post, 1e-300, 1))).sum(axis=1)
    deg_true = np.array([(-1 if c in ('UN', 'CX') else T.get_type(c).degree) for c in truth_class])
    out = []
    for d in deg_list:
        m = np.flatnonzero(deg_true == d)
        if m.size == 0:
            continue
        srt = m[np.argsort(ent[m])]
        out.append((d, 'typical', int(srt[srt.size // 2])))
        out.append((d, 'most uncertain', int(srt[-1])))
    return out


def fig_pairs(res, truth_class, top_k=6, title='', seed=0):
    """Per-pair posterior view: for each true degree, a typical pair (median entropy) and the
    most uncertain one.  Bars are the top posterior types (colored by degree; the true
    type is outlined and marked with a star; types beyond `top_k` are summed as 'rest').
    The statistics of the pair are in the panel title."""
    plt = _plt()
    rng = np.random.default_rng(seed)
    ex = _example_rows(res, truth_class, rng)
    ncol = 4
    nrow = int(np.ceil(len(ex) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 2.5 * nrow), squeeze=False)
    deg = res.degrees
    st = res.data.stats
    for ax, (d, kind, r) in zip(axs.ravel(), ex):
        p = res.post[r]
        o = np.argsort(-p)[:top_k]
        labs = [T.label(res.codes[k]) for k in o] + ['rest']
        vals = list(p[o]) + [max(1 - p[o].sum(), 0)]
        cols = [degree_color(str(deg[k]) if deg[k] >= 0 else 'UN') for k in o] + ['#cccccc']
        tcode = truth_class[r]
        edge = ['black' if res.codes[k] == tcode else 'none' for k in o] + ['none']
        ax.barh(range(len(vals)), vals, color=cols, edgecolor=edge, linewidth=1.6)
        for k, (v, l) in enumerate(zip(vals, labs)):
            ax.text(v + 0.02, k, '%.2f%s' % (v, ' *' if edge[k] == 'black' else ''),
                    va='center', fontsize=7)
        ax.set_yticks(range(len(vals)), labs, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.12)
        info = ('IBD1 %.3f' % st['ibd1'][r]) if 'ibd1' in st else 'kinship %.3f' % st['kinship'][r]
        if 'n_seg_merged' in st:
            info += ', %d seg' % st['n_seg_merged'][r]
        ax.set_title('true degree %d, %s\n%s' % (d, kind, info), fontsize=8)
        ax.grid(axis='y', visible=False)
    for ax in axs.ravel()[len(ex):]:
        ax.axis('off')
    for ax in axs[-1]:
        ax.set_xlabel('posterior probability')
    fig.suptitle(('Pair posteriors (bold outline and * mark the true type). ' + title).strip())
    fig.tight_layout()
    return fig


def save_all(outdir, tag, ev=None, res=None, truth_class=None, truth_deg=None, designs=None,
             fmt='png'):
    """Write the standard figures into `outdir`; returns {name: path}.  `ev` is a
    `validate.evaluate` dict, `res` a PairResult, `truth_class` the scored true class per
    listed pair, `truth_deg` the true degree labels ('1', ..., 'UN') per listed pair."""
    plt = _plt()
    os.makedirs(outdir, exist_ok=True)
    made = {}

    def put(name, fig):
        path = os.path.join(outdir, '%s_%s.%s' % (tag, name, fmt))
        fig.savefig(path)
        plt.close(fig)
        made[name] = path

    if ev is not None:
        put('reliability', fig_reliability(ev, tag))
        put('confusion', fig_confusion(ev, tag))
        put('counts', fig_counts(ev, tag))
        put('splits', fig_splits(ev, tag))
    if res is not None:
        put('landscape', fig_landscape(res, title=tag))
        put('population', fig_population(res, truth_deg, tag))
        put('em', fig_em(res.history, tag))
        if truth_class is not None:
            put('pairs', fig_pairs(res, truth_class, title=tag))
    if designs:
        put('ages', fig_ages(designs))
    return made
