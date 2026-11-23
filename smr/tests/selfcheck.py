#!/usr/bin/env python3
"""Self-contained check of `falconer smr` (no external files, no published binary).

A reference panel (one LD block per probe), eQTL summary statistics of 40 probes and GWAS of four traits are
simulated with known causal structure (the trait acts through the eQTL variant; a
different variant in LD drives the trait; no trait effect), written as BESD (sparse and
dense), .ma and suite-format files, and the command is run on them.

Checks: the command against a literal, loop-by-loop transcription of the published
program's procedure kept in this file; sparse BESD == dense BESD == native layout; traits
run together == one by one; 1 == 2 worker processes; .ma == suite format with BETA / SE;
allele swaps; the C kernel against its NumPy transcription; the saddle-point tail
probability against simulation; and that HEIDI separates the simulated classes.

usage: python3 smr/tests/selfcheck.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from falconer import smr as S  # noqa: E402

OK = True


def check(cond, what):
    global OK
    print('%-86s %s' % (what, 'ok' if cond else 'FAILED'))
    OK &= bool(cond)


def genotypes(rng, n, m, thr, rho=0.985, block=60):
    """two haplotypes per person; LD decays within blocks of `block` SNPs, none between blocks"""
    H = rng.randn(2, n, m)
    for h in H:
        for j in range(1, m):
            if j % block:
                h[:, j] = rho * h[:, j - 1] + np.sqrt(1 - rho ** 2) * h[:, j]
    return (H[0] > thr).astype(float) + (H[1] > thr)


def write_bed(prefix, G, bp, a1, a2, miss):
    """G: n x m dosages of a1; miss: boolean n x m, calls written as missing"""
    n, m = G.shape
    code = np.array([3, 2, 0], dtype=np.uint8)[G.astype(int)]
    code[miss] = 1
    pad = np.zeros(((n + 3) // 4 * 4, m), dtype=np.uint8)
    pad[:n] = code
    by = (pad[0::4] | (pad[1::4] << 2) | (pad[2::4] << 4) | (pad[3::4] << 6)).T
    with open(prefix + '.bed', 'wb') as f:
        f.write(bytes([0x6c, 0x1b, 1]))
        f.write(np.ascontiguousarray(by).tobytes())
    with open(prefix + '.bim', 'w') as f:
        for j in range(m):
            f.write('7\trs%d\t0\t%d\t%s\t%s\n' % (j + 1, bp[j], a1[j], a2[j]))
    with open(prefix + '.fam', 'w') as f:
        for i in range(n):
            f.write('f%d i%d 0 0 0 -9\n' % (i, i))


# --------------------------------------------------------------------------
# literal transcription of the published procedure (loops; no code shared with the fast path
# except the transcription of the saddle-point formula)
# --------------------------------------------------------------------------
def lit_max_abs_id(z):
    k, c = 0, abs(z[0])
    for i in range(1, len(z)):
        t = abs(z[i])
        if c - t < 1e-6:
            c, k = t, i
    return k


def lit_top(ids, z, k):
    return [i for _, i in sorted(((abs(z[i]), i) for i in ids), reverse=True)[:k]]


def lit_heidi_set(z, X, thresh, ld_top=0.9, ld_min=0.05, m_het=3, max_m=20):
    """z: eQTL z of the probe's SNPs; X: n x len(z) dosages (missing = mean)"""
    sn = [i for i in range(len(z)) if z[i] * z[i] - thresh > 1e-6]
    if len(sn) < m_het:
        return None
    if len(sn) > 500:
        sn = lit_top(sn, z, 500)
    zz, XX = [z[i] for i in sn], X[:, sn]
    top = lit_max_abs_id(zz)
    n = XX.shape[0]
    keep = []
    for i in range(len(sn)):
        if i == top:
            keep.append(i)
            continue
        x, y = XX[:, i], XX[:, top]
        sy, syy = float(np.float32(y.sum())), float(np.float32(y @ y))
        with np.errstate(all='ignore'):
            r = (x @ y * n - x.sum() * sy) / np.sqrt((x @ x * n - x.sum() ** 2) * (syy * n - sy * sy))
        if r * r < ld_top and r * r > ld_min:
            keep.append(i)
    if len(keep) < m_het:
        return None
    sn, zz, XX = [sn[i] for i in keep], [zz[i] for i in keep], XX[:, keep]
    with np.errstate(all='ignore'):
        C = np.corrcoef(XX.T)
    m = len(sn)
    r1, r2 = [], []
    for i in range(m):
        for j in range(i):
            if abs(C[i, j]) > np.sqrt(ld_top):
                r1.append(j)
                r2.append(i)
    cnt = {u: r1.count(u) + r2.count(u) for u in set(r1) | set(r2)}
    for k in range(len(r1)):
        if cnt[r1[k]] < cnt[r2[k]]:
            r1[k], r2[k] = r2[k], r1[k]
    rm = set(r1)
    if m - len(rm) < m_het:
        return None
    left = [i for i in range(m) if i not in rm]
    if len(left) > max_m:
        left = lit_top(left, zz, max_m)
    return [sn[i] for i in left], C[np.ix_(left, left)]


def literal_smr(eq, panel_G, panel_snp, panel_a1, panel_a2, ma, dense, cis=2000000, p_smr=5e-8):
    """rows (probe, topSNP, b_SMR, se_SMR, p_SMR, p_HEIDI, nsnp) for one .ma table"""
    es, ep = eq.esi, eq.epi
    thresh = S.chi_val(1, 1.5654e-3)
    prow = {s: i for i, s in enumerate(panel_snp)}
    grow = {}
    for i, s in enumerate(ma.SNP.values):
        grow.setdefault(s, i)
    inc, by, sy, flipb = {}, {}, {}, {}
    n = panel_G.shape[0]
    for j in range(len(es)):                                    # allele check, in the panel's order below
        s = es.SNP.values[j]
        if s not in prow or s not in grow:
            continue
        e1, e2 = es.A1.values[j], es.A2.values[j]
        b1, b2 = panel_a1[prow[s]], panel_a2[prow[s]]
        g = ma.iloc[grow[s]]
        if (e1, e2) == (b1, b2):
            fl = False
        elif (e1, e2) == (b2, b1):
            fl = True
        else:
            continue
        if (e1, e2) == (g.A1.upper(), g.A2.upper()):
            sgn, gf = 1.0, g.freq
        elif (e1, e2) == (g.A2.upper(), g.A1.upper()):
            sgn, gf = -1.0, (1 - g.freq if g.freq > 0 else g.freq)
        else:
            continue
        x = panel_G[:, prow[s]].copy()
        obs = ~np.isnan(x)
        if fl:
            x[obs] = 2 - x[obs]
        mu = x[obs].mean()
        if abs(mu / 2 - gf) > 0.2:                               # frequency check (the .esi has no frequency)
            continue
        x[~obs] = mu
        if not g.se + 9 > 1e-6:
            continue
        inc[j], by[j], sy[j], flipb[j] = x, sgn * g.b, g.se, mu / 2
    out = []
    for i in range(len(ep)):
        idx, b, se = eq.probe(i)
        ent = [(int(k), float(bb), float(ss)) for k, bb, ss in zip(idx, b, se)
               if int(k) in inc and es.chr.values[k] == ep.chr.values[i] and abs(ep.bp.values[i] - es.bp.values[k]) <= cis]
        if dense:
            ent.sort(key=lambda e: prow[es.SNP.values[e[0]]])
        if not ent:
            continue
        z = [bb / ss for _, bb, ss in ent]
        top = lit_max_abs_id(z)
        if S.pchisq1(z[top] ** 2) > p_smr:
            continue
        k, bx, sx = ent[top]
        bxy = by[k] / bx
        sexy = np.sqrt((sy[k] ** 2 * bx ** 2 + sx ** 2 * by[k] ** 2) / bx ** 4)
        ph, nh = np.nan, 0
        hs = lit_heidi_set(z, np.stack([inc[e[0]] for e in ent], axis=1), thresh)
        if hs is not None:
            ids, C = hs
            ph = S._py_heidi(C, np.array([ent[q][1] for q in ids]), np.array([z[q] for q in ids]),
                             np.array([by[ent[q][0]] for q in ids]), np.array([sy[ent[q][0]] for q in ids]))
            ph, nh = float(np.float32(ph)), len(ids)
        out.append((ep.probe.values[i], es.SNP.values[k], flipb[k], bxy, sexy, float(S.pchisq1(bxy ** 2 / sexy ** 2)), ph, nh))
    return pd.DataFrame(out, columns=['probeID', 'topSNP', 'Freq', 'b_SMR', 'se_SMR', 'p_SMR', 'p_HEIDI', 'nsnp_HEIDI'])


def run(args):
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'smr', 'smr.py')] + args,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    return r.returncode, r.stdout


def close(a, b, cols, rtol):
    if len(a) != len(b) or not (a.probeID.values == b.probeID.values).all() or not (a.topSNP.values == b.topSNP.values).all():
        return False
    for c in cols:
        x, y = a[c].values.astype(float), b[c].values.astype(float)
        if not (np.isnan(x) == np.isnan(y)).all() or not np.allclose(x, y, rtol=rtol, atol=0, equal_nan=True):
            return False
    return True


def main():
    rng = np.random.RandomState(7)
    lib = S._lib()
    check(lib is not None, 'C kernel compiled and loaded')
    # ---- kernel pieces
    worst = 0.0
    for m in (2, 3, 7, 19):
        A = rng.randn(m + 30, m)
        C = np.corrcoef(A.T)
        a, d, e = np.ascontiguousarray(C.copy()), np.empty(m), np.empty(m)
        lib.fsg_smr_eigvals(S.build.ptr(a), m, S.build.ptr(d), S.build.ptr(e))
        worst = max(worst, np.abs(d - np.linalg.eigvalsh(C)).max())
    check(worst < 1e-12, 'eigenvalues of the kernel == LAPACK (%.1e)' % worst)
    lam = np.array([0.05, 0.3, 0.9, 1.4, 2.6])
    draws = (rng.randn(400000, 5) ** 2) @ lam
    ok = True
    for x in (2.0, 6.0, 15.0, 30.0):
        p, pp, emp = S.pchisqsum(x, lam), S._py_pchisqsum(x, lam), (draws > x).mean()
        ok &= abs(p - pp) < 1e-12 * max(p, 1e-300) + 1e-15 and abs(p - emp) < 0.02 * emp + 4 * np.sqrt(emp / 4e5)
    check(ok, 'weighted chi-square tail: kernel == transcription, and close to simulation')
    z = rng.randn(500)
    z[[40, 300]] = [9.0000001, -9.0000004]
    check(S.max_abs_id(z) == 300 == lit_max_abs_id(z) == S._py_max_abs_id(z), 'top SNP: the last of values tied within 1e-6')
    check(abs(S.chi_val(1, 1.5654e-3) - 10.0) < 1e-4, '--peqtl-heidi threshold on the chi-square scale = %.6f' % S.chi_val(1, 1.5654e-3))

    # ---- simulated data
    m, n_ref, n_probe = 2400, 320, 40
    thr = rng.uniform(-0.9, 0.9, m)
    G = genotypes(rng, n_ref, m, thr)
    poly = G.std(0) > 0
    bp = 1000000 + np.cumsum(rng.randint(100, 900, m))
    pairs = [('A', 'G'), ('C', 'T'), ('A', 'C'), ('G', 'T'), ('A', 'T')]
    a1 = np.array([pairs[j % 5][0] for j in range(m)], dtype=object)
    a2 = np.array([pairs[j % 5][1] for j in range(m)], dtype=object)
    miss = rng.rand(n_ref, m) < 0.003
    Gm = G.copy()
    Gm[miss] = np.nan
    X = (G - G.mean(0)) / np.where(poly, G.std(0), 1.0)
    f = G.mean(0) / 2
    sdg = np.sqrt(2 * f * (1 - f))
    T = 4
    n_e, n_g = 800.0, 60000.0

    blk = np.arange(m) // 60

    def zsim(bstd, N):
        """z-scores with the panel's LD: noise X'e / sqrt(n); the signal of a causal SNP is spread
        over its own LD block only (the panel's chance correlations between blocks would carry a
        strong trait signal to every probe)"""
        z = X.T @ rng.randn(n_ref) / np.sqrt(n_ref)
        for j in np.flatnonzero(bstd):
            own = blk == blk[j]
            z[own] += np.sqrt(N) * bstd[j] * (X[:, own].T @ X[:, j]) / n_ref
        return z
    centres = 30 + 60 * np.arange(n_probe)                       # one probe per LD block
    kinds = np.array(['causal', 'linkage', 'null', 'weak'])[np.arange(n_probe) % 4]
    entries, gb = [], np.zeros((T, m))
    for c, kind in zip(centres, kinds):
        lo, hi = c - 30, c + 30
        be = np.zeros(m)
        j = c + rng.randint(-10, 10)
        while not poly[j]:
            j += 1
        be[j] = 0.02 if kind == 'weak' else rng.uniform(0.35, 0.6)
        ze = zsim(be, n_e)
        idx = np.flatnonzero(poly & (np.arange(m) >= lo) & (np.arange(m) < hi))
        idx = idx[rng.rand(len(idx)) < 0.97]
        se = 1 / (sdg[idx] * np.sqrt(n_e + ze[idx] ** 2))
        b = ze[idx] * se
        sw = (idx % 7 == 0)                                      # eQTL effect allele = second panel allele
        entries.append((idx, np.where(sw, -b, b), se))
        for t in range(T):
            if kind == 'causal':
                gb[t, j] += 0.03 * np.sign(rng.randn())
            elif kind == 'linkage':
                r2 = (X[:, j] @ X) ** 2 / n_ref ** 2
                cand = np.flatnonzero((r2 > 0.25) & (r2 < 0.7) & poly)
                if len(cand):
                    gb[t, rng.choice(cand)] += 0.06
    esi = pd.DataFrame({'chr': 7, 'SNP': ['rs%d' % (j + 1) for j in range(m)], 'bp': bp,
                        'A1': np.where(np.arange(m) % 7 == 0, a2, a1), 'A2': np.where(np.arange(m) % 7 == 0, a1, a2)})
    epi = pd.DataFrame({'chr': 7, 'probe': ['probe%d' % k for k in range(n_probe)], 'bp': bp[centres],
                        'gene': ['GENE%d' % k for k in range(n_probe)], 'orient': '+'})
    with tempfile.TemporaryDirectory() as d:
        P = lambda x: os.path.join(d, x)  # noqa: E731
        write_bed(P('ref'), G, bp, a1, a2, miss)
        S.write_besd(P('sp'), esi, epi, entries)
        S.write_besd(P('de'), esi, epi, entries, dense=True)
        eq = S.Eqtl(P('sp'))
        eqd = S.Eqtl(P('de'))
        same = all(np.array_equal(eq.probe(i)[0], eqd.probe(i)[0]) and np.array_equal(eq.probe(i)[1], eqd.probe(i)[1])
                   and np.array_equal(eq.probe(i)[2], eqd.probe(i)[2]) for i in range(n_probe))
        check(eq.kind == 'sparse' and eqd.kind == 'dense' and same, 'BESD written and read back: sparse == dense')
        mas = []
        for t in range(T):
            zg = zsim(gb[t], n_g)
            use = poly & (rng.rand(m) < (1.0 if t < 2 else 0.9))          # traits 0 and 1 report the same SNPs
            if t == 1:
                use = mas[0]['use']
            se = 1 / (sdg * np.sqrt(n_g + zg ** 2))
            b = zg * se
            swg = (np.arange(m) + t) % 3 == 0
            tab = pd.DataFrame({'SNP': esi.SNP.values, 'A1': np.where(swg, a2, a1), 'A2': np.where(swg, a1, a2),
                                'freq': np.where(swg, 1 - f, f), 'b': np.where(swg, -b, b), 'se': se,
                                'p': S.pchisq1(zg ** 2), 'n': int(n_g)})[use]
            if t == 3:                                                    # wrong alleles, lower case, a missing se
                tab.iloc[5, 1] = 'NNN'
                tab['A2'] = tab['A2'].str.lower()
                tab.iloc[9, 5] = np.nan
            tab.to_csv(P('t%d.ma' % t), sep='\t', index=False, na_rep='NA', float_format='%.10g')
            tab.rename(columns={'freq': 'FRQ', 'b': 'BETA', 'se': 'SE', 'p': 'P', 'n': 'N'}).assign(
                Z=tab.b / tab.se).to_csv(P('t%d.sumstats' % t), sep='\t', index=False, na_rep='NA', float_format='%.10g')
            tab.assign(Z=tab.b / tab.se, N=tab.n)[['SNP', 'A1', 'A2', 'Z', 'N']].to_csv(
                P('z%d.sumstats' % t), sep='\t', index=False, na_rep='NA', float_format='%.10g')
            mas.append(dict(use=use, tab=tab))
        files = [P('t%d.ma' % t) for t in range(T)]
        base = ['--bfile', P('ref')]
        rc, log = run(['--beqtl-summary', P('sp'), '--sumstats'] + files + base + ['--out', P('all')])
        check(rc == 0, 'falconer smr runs (4 traits, sparse BESD)')
        if rc:
            print(log)
        check('in 3 group(s)' in log, 'traits that report the same SNPs are grouped (4 traits, 3 groups)')
        rd = lambda tag, t: pd.read_csv(P('%s.t%d.smr' % (tag, t)), sep='\t')  # noqa: E731
        res = [rd('all', t) for t in range(T)]
        num = ['Freq', 'b_SMR', 'se_SMR', 'p_SMR', 'p_HEIDI']
        Gp = Gm.copy()
        okl = okd = True
        for t in range(T):
            ma = pd.read_csv(files[t], sep='\t')
            ma['se'] = ma['se'].fillna(-9.0)
            lit = literal_smr(eq, Gp, esi.SNP.values, a1, a2, ma, dense=False)
            okl &= close(res[t].assign(nsnp_HEIDI=res[t].nsnp_HEIDI.fillna(0)), lit, num, 2e-5) and \
                (res[t].nsnp_HEIDI.fillna(0).values == lit.nsnp_HEIDI.values).all()
        check(okl, 'command == literal transcription of the published procedure (all columns, 4 traits)')
        check(sum(len(r) for r in res) > 80 and sum(r.p_HEIDI.notna().sum() for r in res) > 60,
              '... on %d probe-trait pairs, %d with a HEIDI test' % (sum(len(r) for r in res), sum(r.p_HEIDI.notna().sum() for r in res)))
        rc, _ = run(['--beqtl-summary', P('de'), '--sumstats'] + files + base + ['--out', P('den')])
        ma = pd.read_csv(files[2], sep='\t')
        lit = literal_smr(eqd, Gp, esi.SNP.values, a1, a2, ma, dense=True)
        r2 = rd('den', 2)
        check(rc == 0 and close(r2.assign(nsnp_HEIDI=r2.nsnp_HEIDI.fillna(0)), lit, num, 2e-5), 'dense BESD: command == literal transcription')
        rc, log = run(['prep', '--beqtl-summary', P('de'), '--out', P('nat')])
        rc2, _ = run(['--beqtl-summary', P('nat.npz'), '--sumstats'] + files + base + ['--out', P('natr'), '--threads', '2'])
        txt = lambda tag, t: open(P('%s.t%d.smr' % (tag, t))).read()  # noqa: E731
        check(rc == 0 and rc2 == 0 and all(txt('natr', t) == txt('den', t) for t in range(T)),
              'native layout (prep) and 2 worker processes: identical files')
        h = m // 2                                                # the panel as two files, addressed with @
        write_bed(P('split.1'), G[:, :h], bp[:h], a1[:h], a2[:h], miss[:, :h])
        write_bed(P('split.2'), G[:, h:], bp[h:], a1[h:], a2[h:], miss[:, h:])
        for k in (1, 2):                                          # SNP names continue across the files
            bim = pd.read_csv(P('split.%d.bim' % k), sep='\t', header=None)
            bim[1] = esi.SNP.values[:h] if k == 1 else esi.SNP.values[h:]
            bim.to_csv(P('split.%d.bim' % k), sep='\t', header=False, index=False)
        rc, _ = run(['--beqtl-summary', P('sp'), '--sumstats'] + files + ['--bfile', P('split.@'), '--out', P('spl')])
        check(rc == 0 and all(txt('spl', t) == txt('all', t) for t in range(T)), 'panel in one file per chromosome (@): identical files')
        okone = True
        for t in (1, 3):
            rc, _ = run(['--beqtl-summary', P('sp'), '--sumstats', files[t]] + base + ['--out', P('one')])
            okone &= rc == 0 and txt('one', t) == txt('all', t)
        check(okone, 'a trait analysed with others == the same trait alone (identical files)')
        rc, _ = run(['--beqtl-summary', P('sp'), '--sumstats', ','.join(P('t%d.sumstats' % t) for t in range(T))] + base +
                    ['--names', 't0,t1,t2,t3', '--out', P('ss')])
        check(rc == 0 and all(close(rd('ss', t), res[t], num + ['b_GWAS', 'se_GWAS'], 1e-5) for t in range(T)),
              'suite format with BETA / SE == .ma')
        rc, _ = run(['--beqtl-summary', P('sp'), '--sumstats'] + [P('z%d.sumstats' % t) for t in range(T)] + base +
                    ['--names', 't0', 't1', 't2', 't3', '--out', P('zz')])
        zz = [rd('zz', t) for t in range(T)]
        check(rc == 0 and all(close(zz[t], res[t], ['p_SMR'], 1e-5) and close(zz[t], res[t], ['b_SMR', 'p_HEIDI'], 0.05)
                              for t in range(T)),
              'suite format with Z and N only: same SMR p-value; effects from the panel frequency within 5%')
        rc, log = run(['--beqtl-summary', P('sp'), '--sumstats', files[0]] + base + ['--out', P('fq'), '--diff-freq', '0.0001'])
        check(rc != 0 and 'differ in allele frequency' in log, 'too many SNPs failing the frequency check stops the trait')
        sub = mas[0]['tab'].iloc[::6]
        sub.to_csv(P('few.ma'), sep='\t', index=False, float_format='%.10g')
        rc, log = run(['--beqtl-summary', P('sp'), '--sumstats', P('few.ma')] + base + ['--out', P('few')])
        check(rc == 0 and 'impute the summary statistics first' in log, 'a GWAS with few of the eQTL SNPs gets the imputation note')
        # ---- the simulated classes
        allr = pd.concat([r.assign(kind=kinds[[int(p[5:]) for p in r.probeID]]) for r in res])
        cz = allr[allr.kind == 'causal']
        lk = allr[allr.kind == 'linkage']
        nl = allr[allr.kind == 'null']
        check((allr.kind != 'weak').all(), 'probes without a cis-eQTL at p < 5e-8 are not tested')
        check((cz.p_SMR < 1e-3).mean() > 0.8 and (cz.p_HEIDI.dropna() < 0.01).mean() < 0.1,
              'shared causal variant: SMR detects %.0f%%, HEIDI rejects %.0f%% (p < 0.01)' % (
                  100 * (cz.p_SMR < 1e-3).mean(), 100 * (cz.p_HEIDI.dropna() < 0.01).mean()))
        check((lk.p_HEIDI.dropna() < 0.01).mean() > 0.5,
              'distinct variants in LD: HEIDI rejects %.0f%% (p < 0.01)' % (100 * (lk.p_HEIDI.dropna() < 0.01).mean()))
        check((nl.p_SMR < 1e-3).mean() < 0.1, 'no trait effect: SMR p < 0.001 in %.0f%%' % (100 * (nl.p_SMR < 1e-3).mean()))
    print('ALL CHECKS PASSED' if OK else 'SOME CHECKS FAILED')
    return 0 if OK else 1


if __name__ == '__main__':
    sys.exit(main())
