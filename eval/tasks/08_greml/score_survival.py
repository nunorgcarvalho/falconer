"""Scorer of the survival sets of task 08: frailty-variance estimates against simulated truth.

There is no Track A here: the published tool (COXMM) is biased when SNPs outnumber
individuals, so matching it is not the goal.  `accuracy` compares OUTDIR/estimates.tsv
(group, trait, tau, se) with truth/<set>/truth.tsv; `vs_published` in it says how the
submission relates to COXMM's estimates, for information."""
import os

import numpy as np
import pandas as pd

import evalcore as E


def summarise(d):
    err = d.tau - d.tau_true
    out = dict(traits=int(len(d)), estimated=int(d.tau.notna().sum()), tau_true_mean=float(d.tau_true.mean()),
               tau_mean=float(d.tau.mean()), bias=float(err.mean()), relative_bias=float(err.mean() / d.tau_true.mean()),
               rmse=float(np.sqrt((err ** 2).mean())))
    if d.se.notna().any():
        z = err / d.se
        out.update(se_mean=float(d.se.mean()), sd_error=float(err.std(ddof=1)) if len(d) > 1 else None,
                   coverage95=float((z.abs() < 1.96).mean()))
    return out


def run(a):
    truth = pd.read_csv(os.path.join(a.task_dir, 'truth', a.set, 'truth.tsv'), sep='\t')
    p = os.path.join(a.submission, 'estimates.tsv')
    if not os.path.exists(p):
        return E.finish(a, equivalence=None, accuracy={'error': 'estimates.tsv not found', 'headline': {'complete': False}},
                        steps=lambda label: label.split('.')[0])
    est = pd.read_csv(p, sep='\t')
    d = truth.merge(est, on=['group', 'trait'], how='left')
    groups = {g: summarise(x) for g, x in d.groupby('group', sort=False)}
    head = {'relative_bias_' + g: round(v['relative_bias'], 4) for g, v in groups.items()}
    head.update({'rmse_' + g: round(v['rmse'], 4) for g, v in groups.items()})
    if d.se.notna().any():
        head['coverage95'] = round(float((((d.tau - d.tau_true) / d.se).abs() < 1.96).mean()), 3)
    head['complete'] = bool(d.tau.notna().all())
    acc = dict(headline=head, groups=groups,
               note='tau = variance of the genetic part of the log-hazard; truth is its realised value in the simulated '
                    'individuals. Groups differ in the number of individuals per SNP (see task.md).')
    rp = os.path.join(a.reference, 'estimates.tsv')
    if os.path.exists(rp) and os.path.abspath(a.reference) != os.path.abspath(a.submission):
        m = est.merge(pd.read_csv(rp, sep='\t'), on=['group', 'trait'], suffixes=('', '_published'))
        acc['vs_published'] = {g: dict(mean_ratio=float(x.tau.mean() / x.tau_published.mean()),
                                       correlation=float(np.corrcoef(x.tau, x.tau_published)[0, 1]) if len(x) > 2 else None)
                               for g, x in m.groupby('group', sort=False)}
    return E.finish(a, equivalence=None, accuracy=acc, steps=lambda label: label.split('.')[0],
                    notes='No Track A on the survival sets: scored against simulated truth only.')
