#!/usr/bin/env python3
"""Per-cell table of pc_error_check.py's results (pcerr_*.csv in a directory): for each method
and correction, pc_direct in P0 (the offset; truth 0), the leak P1 - P0 and P3 - P2 in
pc_direct, the direct biases in P2 and P3, the SD of pc_direct over draws and the reported SE
(median and rms) in P1 and P3, and the Hausman-style comparison with within_n (mean and SD of
the per-draw difference, rms of the Hausman SE, rejection rate at 5% in P1 and P3, share of
draws where the Hausman variance is not positive).

    python fam_impute/bench/pc_error_summary.py DIR [corr,corr,...]

Simulated data only."""
import glob
import os
import sys

import pandas as pd

CORRS = ('none', 'mendel:sibs', 'within', 'within_n', 'cal', 'cal+het', 'cal+roh')
DIRECT = 0.4
DIRSTRAT = 0.05


def table(d, corrs=CORRS):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, 'pcerr_*.csv'))):
        cell = os.path.basename(f)[len('pcerr_'):-len('.csv')].replace('_medium_s1', '')
        df = pd.read_csv(f)
        for (m, c), g in df.groupby(['method', 'corr'], sort=False):
            if c not in corrs or (m == 'true' and c != 'none'):
                continue
            p = {r.pheno: r for r in g.itertuples()}

            def h(ph, k):
                return getattr(p[ph], k, float('nan'))
            rows.append(dict(cell=cell, method=m, corr=c, P0pcd=p['P0'].pc_direct,
                             leak1=p['P1'].pc_direct - p['P0'].pc_direct,
                             leak3=p['P3'].pc_direct - p['P2'].pc_direct,
                             dirP2=p['P2'].direct - DIRECT - DIRSTRAT,
                             dirP3=p['P3'].direct - DIRECT - DIRSTRAT,
                             sd1=p['P1'].pcd_sd, se1=p['P1'].pcd_se_med, se1r=p['P1'].pcd_se_rms,
                             sd3=p['P3'].pcd_sd, se3r=p['P3'].pcd_se_rms,
                             hz_d1=h('P1', 'hz_d_mean'), hz_sd1=h('P1', 'hz_d_sd'),
                             hz_se1=h('P1', 'hz_se_rms'), hz_rej1=h('P1', 'hz_rej'),
                             hz_rej3=h('P3', 'hz_rej'), hz_neg1=h('P1', 'hz_neg'),
                             n_trios=h('P0', 'n_trios'), n_sib_pairs=h('P0', 'n_sib_pairs'), n=p['P0'].n))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    t = table(sys.argv[1], sys.argv[2].split(',') if len(sys.argv) > 2 else CORRS)
    pd.set_option('display.width', 320)
    pd.set_option('display.max_rows', 1000)
    print(t.to_string(index=False, float_format=lambda x: '%.3f' % x))
