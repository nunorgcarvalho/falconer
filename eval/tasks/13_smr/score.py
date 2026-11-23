#!/usr/bin/env python3
"""Task 13 (SMR / HEIDI): compare .smr tables with the published program's (Track A) and
score the simulated analyses against the truth (Track B)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'lib'))
import evalcore as E  # noqa: E402

# Track A tolerances (fixed before any comparison was run; see task.md)
RTOL = 1e-5          # effects, standard errors, frequencies (printed with 6 significant digits) and p-values
RTOL_HEIDI = 1e-4    # p_HEIDI: the program's root search stops at 1e-8 and the result is single precision
P_HEIDI = 0.01       # HEIDI rejection threshold of the headline numbers
KEY = 'probeID'

a = E.args('13_smr')
tdir = os.path.join(a.task_dir, 'truth', a.set)
files = sorted(f[:-4] for f in os.listdir(a.reference) if f.endswith('.smr')) if os.path.isdir(a.reference) else []
subfiles = sorted(f[:-4] for f in os.listdir(a.submission) if f.endswith('.smr'))
is_ref = os.path.abspath(a.reference) == os.path.abspath(a.submission)


def read(d, name):
    p = os.path.join(d, name + '.smr')
    if not os.path.exists(p):
        return None
    return pd.read_csv(p, sep='\t', dtype={'probeID': str, 'Gene': str, 'topSNP': str, 'A1': str, 'A2': str},
                       keep_default_na=False, na_values=['NA'])


def against_reference(subdir, names):
    """per-file comparison with the published program's tables (tolerances above)"""
    checks = {}
    for name in names:
        ref, sub = read(a.reference, name), read(subdir, name)
        if sub is None:
            checks[name] = {'pass': False, 'error': 'missing file'}
            continue
        main = E.compare_tables(ref, sub, KEY, rtol=RTOL, atol=1e-300, ignore=('p_HEIDI',))
        hd = E.compare_tables(ref[[KEY, 'p_HEIDI']], sub[[KEY, 'p_HEIDI']] if 'p_HEIDI' in sub.columns else sub[[KEY]],
                              KEY, rtol=RTOL_HEIDI, atol=1e-300)
        if hd.get('error') == 'every numeric cell is missing in both tables':     # no HEIDI test in either: agreement
            hd['pass'] = hd['rows_missing'] == 0 and hd['rows_extra'] == 0
        checks[name] = {'pass': bool(main['pass'] and hd['pass']), 'rows': main['rows_reference'],
                        'rows_missing': main['rows_missing'], 'rows_extra': main['rows_extra'],
                        'cells_outside_tolerance': main['cells_outside_tolerance'], 'max_rel_diff': main['max_rel_diff'],
                        'worst_column': main['worst_column'], 'heidi_tests': int(ref['p_HEIDI'].notna().sum()),
                        'heidi_outside_tolerance': hd.get('cells_outside_tolerance'), 'heidi_max_rel_diff': hd.get('max_rel_diff')}
    return checks


# ---- Track A
checks = {}
if files and not is_ref:
    checks = against_reference(a.submission, files)
    extra = [f for f in subfiles if f not in files]
    if extra:
        checks['unexpected files'] = {'pass': False, 'files': extra}
notes = None if (files or is_ref) else 'No published-tool recording: truth-based scoring only.'
v143 = os.path.join(a.submission, 'v143')
if is_ref and os.path.isdir(v143):
    # the newer release of the published program against the one the task is defined by, and its cost
    c = against_reference(v143, files)
    pf = pd.read_csv(os.path.join(a.submission, 'perf_v143.tsv'), sep='\t')
    notes = {'smr_1.4.3_vs_1.3.1': {'files': len(c), 'files_within_tolerance': int(sum(v['pass'] for v in c.values())),
                                   'rows': int(sum(v.get('rows', 0) for v in c.values())),
                                   'cells_outside_tolerance': int(sum(v.get('cells_outside_tolerance') or 0 for v in c.values())),
                                   'heidi_outside_tolerance': int(sum(v.get('heidi_outside_tolerance') or 0 for v in c.values())),
                                   'wall_s': round(float(pf.wall_s.sum()), 2), 'cpu_s': round(float((pf.user_s + pf.sys_s).sum()), 2),
                                   'max_rss_mb': round(float(pf.maxrss_mb.max()), 1)}}

# ---- Track B: the simulated analysis ("sim.<trait>.smr") against truth/<set>/pairs.tsv
acc = None
pp = os.path.join(tdir, 'pairs.tsv')
if os.path.exists(pp):
    pairs = pd.read_csv(pp, sep='\t', dtype={'probe': str, 'class': str, 'trait_snp': str}, keep_default_na=False, na_values={'r2': ['']})
    rows = []
    for t, pt in pairs.groupby('trait'):
        sub = read(a.submission, 'sim.%s' % t)
        if sub is None:
            continue
        m = pt.merge(sub[[KEY, 'p_SMR', 'p_HEIDI']], left_on='probe', right_on=KEY, how='left')
        m['tested'] = m.p_SMR.notna()
        m['bonf'] = 0.05 / max(len(sub), 1)                    # the usual practice: Bonferroni over the probes tested
        rows.append(m)
    if rows:
        m = pd.concat(rows)

        def cls(c):
            x = m[m['class'] == c]
            t = x[x.tested]
            det = t[t.p_SMR < t.bonf]
            h = t[t.p_HEIDI.notna()]
            hd = det[det.p_HEIDI.notna()]
            r = lambda v: None if len(v) == 0 else round(float(v.mean()), 4)  # noqa: E731
            return dict(pairs=int(len(x)), tested=int(len(t)), smr_detected=r(x.tested & (x.p_SMR < x.bonf)),
                        smr_p_below_0_05=r(t.p_SMR < 0.05), with_heidi=int(len(h)),
                        heidi_rejected=r(h.p_HEIDI < P_HEIDI), heidi_rejected_at_0_05=r(h.p_HEIDI < 0.05),
                        detected_with_heidi=int(len(hd)), heidi_rejected_among_detected=r(hd.p_HEIDI < P_HEIDI),
                        called=r(x.tested & (x.p_SMR < x.bonf) & ~(x.p_HEIDI < P_HEIDI)))
        per = {c: cls(c) for c in ('causal', 'linkage', 'null', 'near')}
        head = dict(power_causal=per['causal']['smr_detected'], heidi_reject_causal=per['causal']['heidi_rejected'],
                    heidi_reject_linkage=per['linkage']['heidi_rejected'], smr_fpr_null_at_0_05=per['null']['smr_p_below_0_05'],
                    called_causal=per['causal']['called'], called_linkage=per['linkage']['called'],
                    called_null=per['null']['called'], traits=int(m.trait.nunique()),
                    complete=bool(m.trait.nunique() == pairs.trait.nunique()))
        acc = dict(headline=head, classes=per,
                   note='per (trait, probe with a simulated eQTL): smr_detected = p_SMR below 0.05 / number of probes in the '
                        'trait\'s table (pairs whose probe is not in the table count as not detected); heidi_rejected = '
                        'p_HEIDI < %g among pairs with a HEIDI test; called = detected and not rejected by HEIDI (no HEIDI '
                        'test counts as not rejected); null: SMR p < 0.05 should be 5%%' % P_HEIDI)
E.finish(a, equivalence=E.merge_checks(checks) if checks else None, accuracy=acc,
         notes=notes)
