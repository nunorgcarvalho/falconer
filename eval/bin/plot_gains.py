#!/usr/bin/env python3
"""Figure of the recorded gains: speed-up and peak-memory ratio of Falconer against the
published tool, per task.

usage: plot_gains.py [--set test] [--summary results/summary.md | --table results/gains_test.tsv]
                     [--out results/performance_gains.png]
       plot_gains.py --many --summary results/summary.md [--out results/performance_gains_many_traits.png]
With --summary the numbers are read from the table written by summarize.py --write.
--many draws, per task, the speed-up on the held-out set next to the speed-up on the
many-trait set (one panel per thread count).
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

EVAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = {'01_ldscore': 'LD Scores (ldsc)', '02_ldsc_regression': 'LDSC regression (ldsc)',
         '03_mesc': 'Mediated heritability (MESC)', '04_sldp': 'Signed LD profile (SLDP)',
         '05_twas_weights': 'TWAS weights (FUSION)', '06_twas_assoc': 'TWAS association (FUSION)',
         '07_focus': 'Gene fine-mapping (FOCUS)', '08_greml': 'Variance components (MPH)',
         '09_susie': 'Fine-mapping (susieR)', '10_coloc': 'Colocalization (coloc)',
         '11_prscs': 'Polygenic scores (PRS-CS)', '12_impute': 'Sumstats imputation (RAISS)',
         '13_smr': 'SMR / HEIDI (SMR)', '14_magma': 'Gene and set tests (MAGMA)',
         '15_pops': 'Gene prioritisation (PoPS)'}
ap = argparse.ArgumentParser()
ap.add_argument('--set', default='test')
ap.add_argument('--summary', default=None)
ap.add_argument('--table', default=os.path.join(EVAL, 'results', 'gains_test.tsv'))
ap.add_argument('--out', default=None)
ap.add_argument('--many', action='store_true')
a = ap.parse_args()
if a.out is None:
    a.out = os.path.join(EVAL, 'results', 'performance_gains_many_traits.png' if a.many else 'performance_gains.png')

INK, SUB, MUTED, GRID = '#0b0b0b', '#52514e', '#898781', '#e1e0d9'
BLUE, LIGHT = '#2a78d6', '#85b7eb'
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 10, 'axes.edgecolor': GRID,
                     'xtick.color': MUTED, 'ytick.color': SUB, 'axes.labelcolor': SUB})


def read_summary(path):
    """{task: {set: {run: (speed-up, memory ratio)}}} from summary.md"""
    out = {}
    for line in open(path):
        f = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(f) < 9 or not f[2].startswith('ours.t') or '.prev.' in f[2] or not f[7]:
            continue
        out.setdefault(f[0], {}).setdefault(f[1], {})[f[2]] = (float(f[7]), float(f[8]))
    return out


if a.many:
    S = read_summary(a.summary)
    tasks = sorted(S, key=lambda t: max(S[t].get('multi', S[t]['test'])['ours.t1'][0], 0.01))
    fig = plt.figure(figsize=(11, 7.0), dpi=200, facecolor='white')
    fig.text(0.035, 0.955, 'Falconer against the published tools: more traits, larger gains?', fontsize=15,
             color=INK, weight='medium')
    fig.text(0.035, 0.918, 'Speed-up in wall time on the held-out set (open circle) and on the many-trait set (filled).  '
             'Published tool on one thread, once per trait or trait pair.  Log scale.', fontsize=9.5, color=SUB)
    ticks = [0.5, 1, 2, 5, 10, 20, 50, 100, 200]
    y = np.arange(len(tasks))
    for k, (run, title) in enumerate((('ours.t1', 'Ours, 1 thread'), ('ours.t8', 'Ours, 8 threads'))):
        ax = fig.add_axes([0.235 + 0.385 * k, 0.085, 0.33, 0.77])
        ax.set_xscale('log')
        ax.set_xlim(0.5, 400)
        ax.set_xticks(ticks)
        ax.set_xticklabels(['%gx' % t for t in ticks])
        ax.minorticks_off()
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axvline(1, color=MUTED, linewidth=1.4, linestyle=(0, (4, 3)))
        for sp in ('top', 'right', 'left'):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title, loc='left', fontsize=11, color=INK, pad=10)
        for i, t in enumerate(tasks):
            te = S[t]['test'][run][0]
            mu = S[t].get('multi', {}).get(run, (None,))[0]
            if mu is None:
                ax.plot([te], [i], 'o', ms=7, mfc='white', mec=BLUE, mew=1.8)
                ax.text(te * 1.18, i, '%.0fx  (no trait dimension)' % te, va='center', fontsize=8, color=SUB)
                continue
            ax.plot([te, mu], [i, i], '-', color=LIGHT, linewidth=3, solid_capstyle='round', zorder=1)
            ax.plot([te], [i], 'o', ms=7, mfc='white', mec=BLUE, mew=1.8, zorder=2)
            ax.plot([mu], [i], 'o', ms=8, mfc=BLUE, mec='white', mew=1.2, zorder=3)
            fmt = lambda v: ('%.1f' if v < 10 else '%.0f') % v + 'x'      # noqa: E731
            right = max(te, mu)
            ax.text(right * 1.18, i, '%s to %s' % (fmt(te), fmt(mu)), va='center', fontsize=8, color=SUB)
        ax.set_yticks(y)
        ax.set_yticklabels([NAMES.get(t, t) for t in tasks] if k == 0 else [])
        ax.set_ylim(-0.6, len(tasks) - 0.4)
        if k == 0:
            ax.plot([], [], 'o', ms=7, mfc='white', mec=BLUE, mew=1.8, label='held-out set')
            ax.plot([], [], 'o', ms=8, mfc=BLUE, mec='white', mew=1.2, label='many traits')
            ax.legend(loc='lower right', frameon=False, fontsize=9, labelcolor=SUB)
    fig.savefig(a.out, facecolor='white')
    print(a.out)
    raise SystemExit(0)

rows = {}
if a.summary:
    for line in open(a.summary):
        f = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(f) < 9 or f[1] != a.set or not f[2].startswith('ours.t') or '.prev.' in f[2] or not f[7]:
            continue
        r = rows.setdefault(f[0], {})
        r['s' + f[2][6:]] = float(f[7])
        if f[2] == 'ours.t1':
            r['m'] = float(f[8])
    rows = [(t, r['s1'], r.get('s8', r['s1']), r['m']) for t, r in rows.items() if 's1' in r]
else:
    rows = [(f[0], float(f[1]), float(f[2]), float(f[3])) for f in
            (line.split('\t') for line in open(a.table).read().strip().split('\n')[1:])]
rows.sort(key=lambda r: r[1])
lab = [NAMES.get(r[0], r[0]) for r in rows]
s1, s8, mem = [np.array([r[k] for r in rows]) for k in (1, 2, 3)]

fig = plt.figure(figsize=(11, 7.4), dpi=200, facecolor='white')
fig.text(0.035, 0.955, 'Falconer against the published tools: %s sets' % ('held-out test' if a.set == 'test' else a.set),
         fontsize=15, color=INK, weight='medium')
fig.text(0.035, 0.918, 'Published tool on one thread, same node, back to back.  Dashed line = published tool.  Log scale.',
         fontsize=10, color=SUB)
stats = [('Median speed-up, 1 thread', '%.0fx' % np.median(s1)), ('Median speed-up, 8 threads', '%.0fx' % np.median(s8)),
         ('Median memory reduction', '%.1fx' % np.median(mem)), ('Tasks', '%d' % len(rows))]
for k, (name, val) in enumerate(stats):
    x = 0.035 + 0.24 * k
    fig.text(x, 0.862, name, fontsize=9.5, color=SUB)
    fig.text(x, 0.812, val, fontsize=19, color=INK, weight='medium')

y = np.arange(len(rows))
ticks = [0.5, 1, 2, 5, 10, 20, 50]


def style(ax, xmax, title):
    ax.set_xscale('log')
    ax.set_xlim(0.5, xmax)
    ax.set_xticks([t for t in ticks if t <= xmax])
    ax.set_xticklabels(['%gx' % t for t in ticks if t <= xmax])
    ax.minorticks_off()
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axvline(1, color=MUTED, linewidth=1.4, linestyle=(0, (4, 3)))
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(title, loc='left', fontsize=11, color=INK, pad=10)


def bars(ax, pos, v, color, h, label=None):
    ax.barh(pos, v - 1, left=1, height=h, color=color, label=label, linewidth=0)
    for p, x in zip(pos, v):
        ax.text(x * (1.06 if x >= 1 else 0.94), p, ('%.1f' if x < 10 else '%.0f') % x + 'x', va='center',
                ha='left' if x >= 1 else 'right', fontsize=8, color=SUB)


ax = fig.add_axes([0.235, 0.075, 0.40, 0.665])
bars(ax, y + 0.19, s1, BLUE, 0.32, 'Ours, 1 thread')
bars(ax, y - 0.19, s8, LIGHT, 0.32, 'Ours, 8 threads')
ax.set_yticks(y)
ax.set_yticklabels(lab)
style(ax, 110, 'Speed-up in wall time')
ax.legend(loc='lower right', frameon=False, fontsize=9, handlelength=1, handleheight=1, labelcolor=SUB)
ax2 = fig.add_axes([0.70, 0.075, 0.275, 0.665])
bars(ax2, y, mem, BLUE, 0.42)
ax2.set_yticks(y)
ax2.set_yticklabels([])
style(ax2, 30, 'Peak memory: published / ours (1 thread)')
fig.savefig(a.out, facecolor='white')
print(a.out)
