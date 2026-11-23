#!/usr/bin/env python3
"""Tables of the recorded evaluation of falconer magma against MAGMA v1.10 (eval/tasks/14_magma).

usage: summarize.py EVAL_DIR          (the directory that contains tasks/14_magma/expected)
Prints Markdown: run time and memory, equivalence with MAGMA, accuracy against simulated truth,
many-trait cost.  Nothing site-specific is printed."""
import json
import os
import sys

T = os.path.join(sys.argv[1], 'tasks', '14_magma', 'expected')


def load(s, w):
    p = os.path.join(T, s, w, 'score.json')
    return json.load(open(p)) if os.path.exists(p) else None


print('### Run time and memory\n\n| set | run | wall s | CPU s | peak memory MB | speed-up vs MAGMA |\n|---|---|---|---|---|---|')
for s in ('dev', 'test', 'multi'):
    for w in ('reference', 'ours.t1', 'ours.t8'):
        j = load(s, w)
        if j and j.get('performance'):
            p = j['performance']
            print('| %s | %s | %.1f | %.1f | %.0f | %s |' % (s, {'reference': 'MAGMA v1.10'}.get(w, 'falconer, %s thread(s)' % w[-1]), p['wall_s'], p['cpu_s'],
                                                        p['max_rss_mb'], p.get('speedup_vs_reference', '')))
print('\n### Steps (wall s)\n\n| set | run | annotation | gene analysis | gene sets |\n|---|---|---|---|---|')
for s in ('dev', 'test', 'multi'):
    for w in ('reference', 'ours.t1', 'ours.t8'):
        j = load(s, w)
        if j and j.get('performance'):
            st = j['performance'].get('steps', {})
            g = lambda k: ('%.1f' % st[k]['wall_s']) if k in st else ''          # noqa: E731
            print('| %s | %s | %s | %s | %s |' % (s, w, g('annot'), g('genes') or (g('genes_gsa') + ' (genes and sets)'), g('gsa')))
print('\n### Many traits (set multi, one thread)\n')
j = load('multi', 'ours.t1')
if j:
    for k, label in (('many_traits', 'all 24 traits (6 of them each with its own SNP set)'), ('many_traits_same_snps', 'the 18 traits that report the same SNPs')):
        m = j['performance'].get(k)
        if m:
            print('* %s: one call %.1f s, one call per trait %.1f s in total (%.1fx); peak memory of the one call %.0f MB'
                  % (label, m['one_call_wall_s'], m['separate_calls_wall_s'], m['gain'], m['one_call_max_rss_mb']))
print('\n### Equivalence with MAGMA (Track A)\n\n| set | run | pass | genes compared | gene p outside tolerance | reference p < 1e-8 (at the 5e-10 floor) | '
      'NSNPS / NPARAM different | correlations compared | outside 1e-4 | max difference | gene sets on MAGMA gene results | gene sets end to end: required, informational |\n'
      '|---|---|---|---|---|---|---|---|---|---|---|---|')
for s in ('dev', 'test', 'multi'):
    for w in ('ours.t1', 'ours.t8'):
        j = load(s, w)
        if j and j.get('equivalence'):
            e = j['equivalence']
            q = e['summary']
            print('| %s | %s | %s | %d | %d | %d (%d) | %d / %d | %d | %d | %.1e | %s | %s, %s |' % (
                s, w, e['pass'], q['genes_compared'], q['gene_p_outside_tolerance'], q['genes_reference_p_below_1e8'], q['genes_reference_p_at_floor_5e10'],
                q['nsnps_different'], q['nparam_different'], q['correlations_compared'], q['correlations_outside_tolerance'], q['max_abs_diff_correlation'],
                q['gsa_fixed_traits_pass'], q['gsa_end_to_end_required_pass'], q['gsa_end_to_end_informational_pass']))
            bad = [k for k, v in e['files'].items() if not v['pass']]
            if bad:
                print('|  |  | failing: %s |' % ', '.join(bad))
print('\n### Accuracy against the simulation truth (Track B)\n\n| set | run | null genes | FPR 0.05 | FPR 0.001 | causal genes | power (Bonferroni) | random sets | set FPR 0.05 | '
      'enriched sets | set power 0.01 |\n|---|---|---|---|---|---|---|---|---|---|---|')
for s in ('dev', 'test', 'multi'):
    for w in ('reference', 'ours.t1'):
        j = load(s, w)
        if j and j.get('accuracy') and 'genes' in j['accuracy']:
            g, t = j['accuracy']['genes'], j['accuracy'].get('sets', {})
            f = lambda x, k=4: '' if x is None else ('%.' + str(k) + 'f') % x          # noqa: E731
            print('| %s | %s | %d | %s | %s | %d | %s | %s | %s | %s | %s |' % (
                s, w, g['null_genes'], f(g['fpr_0.05']), f(g['fpr_0.001'], 5), g['causal_genes'], f(g['power_bonferroni']),
                t.get('random_sets', ''), f(t.get('fpr_0.05')), t.get('enriched_sets', ''), f(t.get('power_0.01'))))
