"""MAGMA gene and gene-set analysis (de Leeuw et al. 2015), after the program magma v1.10.

  annotate()            SNPs -> genes (gene boundaries plus a window)
  gene_analysis()       SNP-wise mean gene test from GWAS summary statistics and a reference
                        panel, for one or many traits; gene-gene correlations
  write_genes_out(), write_genes_raw(), read_genes_raw()     MAGMA's file formats
  gene_set_analysis()   competitive gene-set regression, many traits and sets at once
  wchisq_sf()           tail probability of a weighted sum of chi-square(1) variables

What the published program computes (read from its source, confirmed against the binary):

  SNP-wise mean.  The statistic of a gene is the sum of the squared Z-scores of its SNPs.
  Under the null it is distributed as sum_j lambda_j chi2_1 with lambda the eigenvalues of
  the correlation matrix R of the SNPs in the reference panel (eigenvalues below 1e-4 times
  the mean eigenvalue are dropped).  A gene with more SNPs than min(n / 2, 1000) (n = panel
  size) is cut into equal blocks of consecutive SNPs; each block is tested as above and the
  block p-values are combined by Brown's method, with the correlation between two block
  statistics estimated as sum(r^2) between their SNPs divided by the two within-block sums.
  NPARAM is a function of sum(lambda^2).  ZSTAT is the normal quantile of the p-value.

  Gene-gene correlations (.genes.raw): for two genes within 5 Mb, sum(r^2) between their SNPs
  divided by the square roots of the within-gene sums.  For speed MAGMA uses only every s-th
  SNP of a gene (or block) with 100 or more SNPs, s = min(k / 50, 5), and rescales.

  Gene-set analysis: generalised least squares of the gene Z-scores (truncated at -3 and at
  6 standard deviations above their mean) on set membership, with the gene-gene correlation
  matrix (raised to the power 1.1, eigenvalues below 0.1 dropped per block of linked genes) as
  the residual covariance; the Z-scores are first residualised on gene size, gene density,
  inverse minor allele count, sample size (when it varies) and the logs of these; one-sided
  t test with (effective number of genes - 2) degrees of freedom.

What is done differently here (the results are the same, see magma/README.md):

  * The tail probability is computed by one quadrature along the line through the saddle
    point (C kernel _magma.c), which keeps its relative accuracy at any p-value.  MAGMA uses
    Imhof's formula and, when that fails, a simulation of up to 1e9 draws with a floor of
    5e-10; its p-values below about 1e-9 are not reliable (and are where it spends its time).
  * The panel is decoded once per gene; correlations with all genes of the 5 Mb neighbourhood
    come from one matrix product per gene.
  * Many traits: everything above except the sums of squared Z-scores depends only on which
    SNPs a GWAS reports.  Traits are grouped, gene by gene, by the SNPs they report in that
    gene; a group shares the decomposition, the block structure and the correlations.
  * Gene-set analysis factorises each block of linked genes once for all traits and all sets.
"""
import ctypes
import os

import numpy as np
from scipy import special

from . import build

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_magma.c')
DBL_MIN = 2.2250738585072014e-308
P_MAX = 1.0 - 2.220446049250313e-16
CHI_MAX = 1414.6                       # chi-square(1) quantile of the smallest p-value MAGMA accepts (1e-308)
CORR_RANGE = 5000000                   # genes this close have their correlation computed
MIN_SNPS, MAX_STEP = 50, 5             # SNP subsampling of the correlations
EIGEN_THRESH = 1e-4
MAX_MISS = 0.05
MIN_VAR = 1e-8
MIN_N = 50
TOL = 1e-9                             # relative accuracy asked of the tail probability


# --------------------------------------------------------------------------
# tail probability of a weighted chi-square sum
# --------------------------------------------------------------------------
def _lib():
    lib = build.load(_SRC)
    if lib is not None and not getattr(lib, '_fm_ready', False):
        p, d, ci = ctypes.c_void_p, ctypes.c_double, ctypes.c_int
        lib.fm_wchisq_sf.argtypes = [p, ci, p, ci, d, p, p]
        lib.fm_wchisq_sf.restype = ci
        lib._fm_ready = True
    return lib


_GLX, _GLW = np.polynomial.legendre.leggauss(16)


def _wchisq_sf_py(lam, q, tol):
    """the algorithm of _magma.c in NumPy (used when no C compiler is available)"""
    if q <= 0 or (len(lam) >= 2 and q <= 1e-30 * lam.min()):
        return 1.0
    lmax, mu, v2 = lam.max(), lam.sum(), 2.0 * (lam * lam).sum()
    sigma = np.sqrt(v2)
    f = lambda s: (lam / (1.0 - 2.0 * lam * s)).sum() - q          # noqa: E731
    if q > mu:
        lo, hi = 0.0, 0.5 / lmax
    else:
        lo, hi = -1.0 / sigma, 0.0
        while f(lo) > 0:
            lo *= 2.0
    for _ in range(200):                                           # bisection: this path is not the fast one
        s = 0.5 * (lo + hi)
        if f(s) > 0:
            hi = s
        else:
            lo = s
        if hi - lo <= 1e-15 * max(abs(hi), abs(lo)):
            break
    c, cmin = s, 0.5 / sigma
    if abs(c) < cmin:
        c = cmin if q >= mu else -cmin
    d = 1.0 - 2.0 * lam * c
    Kc = -0.5 * np.log(d).sum()
    a = 2.0 * lam / d
    tau = 1.0 / np.sqrt(0.5 * (a * a).sum())
    w0 = min(1.5 / a.max(), 3.0 * tau, 1.5 * abs(c))
    dth = lambda t: -q + 0.5 * (a / (1.0 + (a * t) ** 2)).sum()   # noqa: E731
    T, I, tail, prev, n = 0.0, 0.0, 0.0, abs(dth(0.0)), len(lam)
    for _ in range(4000000):
        w = max(w0, 0.7 * T)
        for _k in range(3):
            m = max(prev, abs(dth(T + w)))
            if m * w <= 8.0:
                break
            w = 8.0 / m
        t = T + 0.5 * w + 0.5 * w * _GLX
        u = a[:, None] * t[None, :]
        rho = np.exp(-0.25 * np.log1p(u * u).sum(axis=0))
        th = 0.5 * np.arctan(u).sum(axis=0) - q * t
        I += 0.5 * w * (_GLW * rho * (c * np.cos(th) + t * np.sin(th)) / (c * c + t * t)).sum()
        T += w
        prev = abs(dth(T))
        if T * prev > 10.0 and T > 6.0 * tau:
            u = a * T
            v = 1.0 / (1.0 + u * u)
            rho = np.exp(-0.25 * np.log1p(u * u).sum())
            if rho == 0.0:
                tail = 0.0
                break
            th, d1 = 0.5 * np.arctan(u).sum() - q * T, -q + 0.5 * (a * v).sum()
            d2, dl = -(a * a * u * v * v).sum(), -0.5 * (a * u * v).sum()
            A = rho / complex(c, T)
            Ap = A * (dl - 1j / complex(c, T))
            tail = (np.exp(1j * th) * (1j * A / d1 - (Ap * d1 - A * d2) / d1 ** 3)).real
            g = (1.0 + 0.5 * n) / (T * abs(d1))
            if rho / (T * abs(d1)) * g * g <= tol * abs(I + tail):
                break
    p = np.exp(Kc - c * q) * (I + tail) / np.pi + (1.0 if c < 0 else 0.0)
    return float(min(max(p, 0.0), 1.0))


def wchisq_sf(lam, q, tol=TOL):
    """P(sum_j lam_j X_j^2 > q) for independent standard normal X_j; lam positive (any
    order), q a number or an array.  Relative accuracy `tol` at any probability."""
    lam = np.ascontiguousarray(lam, dtype=np.float64)
    qa = np.ascontiguousarray(np.atleast_1d(q), dtype=np.float64)
    if len(lam) == 1:
        out = special.chdtrc(1.0, np.maximum(qa, 0.0) / lam[0])
    else:
        lib = _lib()
        out = np.empty(len(qa))
        if lib is not None:
            work = np.empty(len(lam))
            lib.fm_wchisq_sf(build.ptr(lam), len(lam), build.ptr(qa), len(qa), float(tol), build.ptr(work), build.ptr(out))
        else:
            for k in range(len(qa)):
                out[k] = _wchisq_sf_py(lam, qa[k], tol)
    return out if np.ndim(q) else float(out[0])


def _round_half_away(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def p_to_z(p):
    """MAGMA's ZSTAT: upper normal quantile of the p-value (clamped as MAGMA does)"""
    return -special.ndtri(np.clip(p, DBL_MIN, P_MAX))


# --------------------------------------------------------------------------
# annotation
# --------------------------------------------------------------------------
_CHR = {'X': 23, 'Y': 24, 'x': 23, 'y': 24}


def chr_code(s):
    s = str(s)
    if s.lower().startswith('chr'):
        s = s[3:]
    if s in _CHR:
        return _CHR[s]
    try:
        v = int(s)
    except ValueError:
        return -1
    return v if 1 <= v <= 24 else -1


def chr_name(c):
    return {23: 'X', 24: 'Y'}.get(int(c), str(int(c)))


def annotate(gene_loc, snp_loc, out, window_up=0, window_down=0, ignore_strand=False, log=print):
    """Write <out>.genes.annot in MAGMA's format: a SNP belongs to a gene when
    start - up <= position <= stop + down, the windows being swapped for genes on the minus
    strand (when the windows differ and the file has a strand column).
    gene_loc: gene id, chromosome, start, stop[, strand, ...] per line; snp_loc: a PLINK
    .bim file, or lines of SNP id, chromosome, position.  Returns the number of genes written."""
    import pandas as pd
    g = pd.read_csv(gene_loc, sep=r'\s+', header=None, dtype=str, comment=None, keep_default_na=False)
    use_strand = (window_up != window_down) and not ignore_strand and g.shape[1] >= 5 and \
        g.iloc[0, 4] in ('+', '-')
    gc = np.array([chr_code(c) for c in g[1].values])
    gb, ge = g[2].values.astype(np.int64), g[3].values.astype(np.int64)
    ok = (gc > 0) & (ge > gb)
    up = np.full(len(g), window_up, dtype=np.int64)
    dn = np.full(len(g), window_down, dtype=np.int64)
    if use_strand:
        minus = g[4].values == '-'
        up[minus], dn[minus] = window_down, window_up
        ok &= np.isin(g[4].values, ['+', '-'])
    gb, ge = np.maximum(gb - up, 0), ge + dn
    is_bim = str(snp_loc).endswith('.bim')
    s = pd.read_csv(snp_loc, sep=r'\s+', header=None, dtype=str, usecols=[0, 1, 3] if is_bim else [0, 1, 2],
                    keep_default_na=False)
    if is_bim:
        sid, sc, sp = s[1].values, s[0].values, s[3].values.astype(np.int64)
    else:
        sid, sc, sp = s[0].values, s[1].values, s[2].values.astype(np.int64)
    scode = np.array([chr_code(c) for c in pd.unique(sc)])
    scode = pd.Series(scode, index=pd.unique(sc)).reindex(sc).values
    names = g[0].values
    n_out = 0
    with open(out + '.genes.annot', 'w') as fo:
        fo.write('# window_up = %d\n# window_down = %d\n' % (window_up, window_down))
        for c in sorted(set(gc[ok])):
            gi = np.flatnonzero(ok & (gc == c))
            gi = gi[np.lexsort((ge[gi], gb[gi]))]                 # by start, then stop (stable)
            si = np.flatnonzero(scode == c)
            if len(si) == 0:
                continue
            order = np.argsort(sp[si], kind='stable')
            pos = sp[si][order]
            lo, hi = np.searchsorted(pos, gb[gi], 'left'), np.searchsorted(pos, ge[gi], 'right')
            for k, j in enumerate(gi):
                if hi[k] <= lo[k]:
                    continue
                members = np.sort(order[lo[k]:hi[k]])              # in the order of the SNP file
                fo.write('%s\t%s:%d:%d\t%s\n' % (names[j], chr_name(c), gb[j], ge[j], '\t'.join(sid[si[members]])))
                n_out += 1
    log('%d gene locations read, %d SNP locations read, %d genes with at least one SNP written to %s.genes.annot'
        % (int(ok.sum()), len(sid), n_out, out))
    return n_out


def read_annot(path, pidx=None):
    """-> list of (gene, chromosome code, start, stop, SNPs) in the order of analysis: by location,
    genes at the same location by gene id as text.  SNPs: the list of ids, or with pidx (from
    panel_index) the sorted positions of the gene's SNPs in the panel."""
    genes, ids, lens = [], [], []
    with open(path) as f:
        for line in f:
            if not line.strip() or line[0] == '#':
                continue
            x = line.split()
            loc = x[1].split(':')
            if pidx is None:
                genes.append((x[0], chr_code(loc[0]), int(loc[1]), int(loc[2]), x[2:]))
            else:
                genes.append([x[0], chr_code(loc[0]), int(loc[1]), int(loc[2]), None])
                ids.extend(x[2:])
                lens.append(len(x) - 2)
    if pidx is not None:
        pos = pidx[0].get_indexer(ids)
        del ids
        b = np.concatenate([[0], np.cumsum(lens)])
        for k, g in enumerate(genes):
            q = pos[b[k]:b[k + 1]]
            g[4] = np.unique(q[q >= 0])
        genes = [tuple(g) for g in genes]
    genes.sort(key=lambda r: (r[1], r[2], r[3], r[0]))
    return genes


def panel_index(beds):
    """(index of the SNP ids of all panel files, first position of every file); a SNP id that
    occurs twice keeps its first occurrence"""
    import pandas as pd
    names = np.concatenate([bed.bim['SNP'].values for bed in beds]) if len(beds) > 1 else beds[0].bim['SNP'].values
    idx = pd.Index(names)
    if not idx.is_unique:
        idx = pd.Index(np.where(idx.duplicated(), np.char.add('\0dup', np.arange(len(idx)).astype(str)), idx.values))
    return idx, np.concatenate([[0], np.cumsum([bed.m for bed in beds])])


def index_trait(tr, pidx):
    """replace the SNP ids of a trait by positions in the panel (SNPs not in the panel are dropped)"""
    pos = pidx[0].get_indexer(tr.pop('snp'))
    ok = np.flatnonzero(pos >= 0)
    ok = ok[np.argsort(pos[ok], kind='stable')]
    tr['pos'], tr['chi2'], tr['n'] = pos[ok], np.asarray(tr['chi2'])[ok], np.asarray(tr['n'])[ok]
    return tr


# --------------------------------------------------------------------------
# reference panel
# --------------------------------------------------------------------------
_CNT = np.zeros((256, 4), dtype=np.uint8)                          # per byte: number of codes 00, 01, 10, 11
for _b in range(256):
    for _k in range(4):
        _CNT[_b, (_b >> (2 * _k)) & 3] += 1


def panel_qc(bed, cols):
    """MAGMA's SNP quality control on the reference panel, from the packed genotypes:
    returns (keep, minor allele count, number of missing calls) for the SNPs `cols`.
    A SNP is dropped when more than 5% of its calls are missing, when it is monomorphic,
    or when its variance is below 1e-8."""
    n = bed.n
    pad = (4 - n % 4) % 4
    m = len(cols)
    mac, miss, keep = np.zeros(m), np.zeros(m), np.zeros(m, dtype=bool)
    for a in range(0, m, 20000):
        c = _CNT[bed.packed[cols[a:a + 20000]]].sum(axis=1, dtype=np.int64)
        n2, ms, n1 = c[:, 0] - pad, c[:, 1], c[:, 2]
        obs = n - ms
        s, ss = 2.0 * n2 + n1, 4.0 * n2 + n1
        minor = np.minimum(s, 2.0 * obs - s)
        with np.errstate(divide='ignore', invalid='ignore'):
            mean = s / obs
            var = (ss / obs - mean * mean) * n / (n - 1.0)
        keep[a:a + 20000] = (ms <= MAX_MISS * n) & (minor > 0) & (var > MIN_VAR) & (obs > 0)
        mac[a:a + 20000], miss[a:a + 20000] = minor, ms
    return keep, mac, miss


def _blocks(k, bmax):
    """MAGMA's partition of k SNPs into blocks of at most bmax consecutive SNPs"""
    if k <= bmax:
        return [k]
    nb = k // bmax + (k % bmax > 0)
    base, add = k // nb, k % nb
    return [base + 1 if i < add else base for i in range(nb)]


def _step(k):
    return 1 if k < 2 * MIN_SNPS else min(k // MIN_SNPS, MAX_STEP)


def _brown(C):
    """Brown's approximation as MAGMA applies it to a correlation matrix of -2 log p terms:
    (degrees of freedom, scale) of the scaled chi-square"""
    nb = C.shape[0]
    r = C[np.tril_indices(nb, -1)]
    v = np.where(r >= 0, r * (3.25 + 0.75 * r), r * (3.27 + 0.71 * r)).sum()
    mean, var = 2.0 * nb, 4.0 * nb + 2.0 * v
    return 2.0 * mean * mean / var, var / (2.0 * mean)


class _Variant(object):
    """One set of SNPs of a gene (the SNPs that a group of traits reports)"""
    __slots__ = ('idx', 'traits', 'tset')


def _in_range(a, b, rng=CORR_RANGE):
    """a, b: (start, stop) on one chromosome"""
    if a[1] < b[0]:
        return b[0] - a[1] <= rng
    if a[0] > b[1]:
        return a[0] - b[1] <= rng
    return True


_W = {}                                # state shared with forked workers


def _decode(bed, cols, miss):
    """rows = SNPs, centred, missing calls 0, scaled so that the dot product of two rows is
    their correlation as MAGMA computes it for pairs with at most one incomplete SNP"""
    X = bed.standardized(cols, mode=1)
    nrm = np.sqrt(np.einsum('ij,ij->i', X, X))
    if miss.any():
        nrm = nrm / np.sqrt(bed.n / (bed.n - miss))
    X /= nrm[:, None]
    return X


def _fix_missing(R, bed, cols, miss):
    """exact MAGMA scaling for pairs of SNPs that both have missing calls"""
    w = np.flatnonzero(miss > 0)
    if len(w) < 2:
        return
    raw = bed.standardized(cols[w], mode=-1)
    M = (raw < 0).astype(np.float64)
    both = M @ M.T
    n = float(bed.n)
    union = miss[w][:, None] + miss[w][None, :] - both
    resc = n / (n - miss[w])
    F = (n / (n - union)) / (resc[:, None] * resc[None, :])
    R[np.ix_(w, w)] *= F


def _chunk(job):
    """Genes [c0, c1) of the current chromosome (genes [h0, c0) only as neighbours).
    Returns {gene: [(traits, nsnps, nparam, mac, N, p, [(trait positions, first neighbours, correlations)])]}

    Rows kept for later genes ("live" rows of buf): for every gene the rows of the SNPs that any
    of its variants uses as a neighbour (after MAGMA's subsampling); a segment = one block of
    one variant = a set of those rows with a weight; an entry = one (gene, variant).  With one
    variant per gene (`simple`) the segments are consecutive runs of rows."""
    h0, c0, c1 = job
    S = _W
    bed, cols, miss, mac, gv = S['bed'], S['cols'], S['miss'], S['mac'], S['gv']
    chi2, Nmat, front, grp, T = S['chi2'], S['N'], S['front'], S['grp'], S['T']
    need = S['need']
    simple, bmax, n = S['simple'], S['bmax'], bed.n
    cap = 4096
    buf = np.empty((cap, n), dtype=np.float32)
    r0 = r1 = 0                                    # rows [r0, r1) of buf are live
    segs = []                                      # live segments: (number of rows | row numbers in buf, weight)
    ents = []                                      # live entries: (gene, variant, 1 / sd, blocks, trait mask)
    glive = []                                     # live genes: [gene, rows, entries, segments]
    out = {}
    for g in range(h0, c1):
        variants = gv[g]
        if not variants:
            continue
        allidx = variants[0].idx if len(variants) == 1 else np.unique(np.concatenate([v.idx for v in variants]))
        X = _decode(bed, cols[allidx], miss[allidx])
        anymiss = miss[allidx].max() > 0
        do_stats = g >= c0
        # drop neighbours that no trait needs any more
        fmin = int(need[g])
        while glive and glive[0][0] < fmin:
            _, nr, ne, ns = glive.pop(0)
            r0 += nr
            del ents[:ne], segs[:ns]
        res_g, pend, new_seg, new_ent = [], [], [], []
        for vi, v in enumerate(variants):
            upos = None if len(variants) == 1 else np.searchsorted(allidx, v.idx)      # rows of X of this variant
            U = X if upos is None else X[upos]
            k = len(v.idx)
            sizes = _blocks(k, bmax)
            nb = len(sizes)
            offs = np.concatenate([[0], np.cumsum(sizes)])
            sds, lam, npar = np.empty(nb), [], []
            for b in range(nb):
                Ub = U[offs[b]:offs[b + 1]]
                R = Ub @ Ub.T
                if anymiss:
                    _fix_missing(R, bed, cols[v.idx[offs[b]:offs[b + 1]]], miss[v.idx[offs[b]:offs[b + 1]]])
                np.fill_diagonal(R, 1.0)
                sds[b] = np.sqrt(np.einsum('ij,ij->', R, R))
                if do_stats:
                    kb = sizes[b]
                    ev = np.linalg.eigvalsh(np.clip(R, -1.0, 1.0)) if kb > 1 else np.ones(1)
                    tot = ev[ev > 0].sum()
                    lb = ev[ev > EIGEN_THRESH * tot / kb]
                    lam.append(lb)
                    sdi = 1.0 / np.sqrt(2.0 * (lb * lb).sum())
                    prop = min(max((sdi - np.sqrt(0.5) / kb) / np.sqrt(0.5 / kb), 0.0), 1.0)
                    npar.append(int(_round_half_away(1.0 + prop * (kb - 1))))
            steps = [_step(s) for s in sizes]
            # MAGMA's subsampling: the earlier gene (or block) of a pair ends on its last SNP, the later one starts on its first
            a_rows = [np.arange(offs[b] + (sizes[b] - 1) % steps[b], offs[b + 1], steps[b]) for b in range(nb)]
            b_rows = [np.arange(offs[b], offs[b + 1], steps[b]) for b in range(nb)]
            if nb > 1:
                Cb = np.eye(nb)
                for i in range(nb):
                    for j in range(i + 1, nb):
                        P = U[a_rows[i]] @ U[b_rows[j]].T
                        cov = np.einsum('ij,ij->', P, P) * (sizes[i] / len(a_rows[i])) * (sizes[j] / len(b_rows[j]))
                        Cb[i, j] = Cb[j, i] = min(max(cov / (sds[i] * sds[j]), -1.0), 1.0)
                inv = 1.0 / np.sqrt(Cb.sum())
            else:
                Cb = None
                inv = 1.0 / sds[0]             # as MAGMA: also applied when the other gene has blocks
            pats = []
            colw = [sizes[b] / len(b_rows[b]) / sds[b] for b in range(nb)]
            if do_stats:
                pend.append((v, nb, inv, b_rows if upos is None else [upos[r] for r in b_rows], colw, pats))
                tv = v.traits
                c2 = chi2[v.idx][:, tv] if len(tv) < T else chi2[v.idx]
                stat = np.add.reduceat(c2, offs[:-1], axis=0)                  # blocks x traits
                pb = np.empty_like(stat)
                for b in range(nb):
                    qb = np.maximum(stat[b], 0.0)        # a zero statistic has p = 1
                    if sizes[b] == 1 or len(lam[b]) == 1:
                        pb[b] = special.chdtrc(1.0, qb / (1.0 if sizes[b] == 1 else lam[b][0]))
                    else:
                        pb[b] = wchisq_sf(lam[b], qb)
                if nb == 1:
                    p, nparam = pb[0], npar[0]
                else:
                    df, scale = _brown(Cb)
                    p = special.chdtrc(df, (-2.0 * np.log(np.clip(pb, DBL_MIN, P_MAX))).sum(axis=0) / scale)
                    nparam = max(max(npar), int(np.ceil(sum(npar) * nb / Cb.sum())))
                Nv = Nmat[v.idx][:, tv] if len(tv) < T else Nmat[v.idx]
                res_g.append((tv, k, nparam, float(mac[v.idx].mean()),
                              _round_half_away(Nv.mean(axis=0, dtype=np.float64)), p, pats))
            new_ent.append((g, vi, inv, nb, None if simple else v.tset))
            for b in range(nb):
                new_seg.append((a_rows[b] if upos is None else upos[a_rows[b]], sizes[b] / len(a_rows[b]) / sds[b]))
        # ---- correlations with the live neighbours: one product for all variants of the gene
        if pend and ents:
            ccols = pend[0][3] if len(pend) == 1 else [c for q in pend for c in q[3]]
            call = np.concatenate(ccols)
            cuni = call if len(pend) == 1 else np.unique(call)
            P = buf[r0:r1] @ np.ascontiguousarray(X[cuni], dtype=np.float32).T
            P *= P
            enb = np.fromiter((e[3] for e in ents), dtype=np.int64, count=len(ents))
            einv = np.fromiter((e[2] for e in ents), dtype=np.float64, count=len(ents))
            eg = np.fromiter((e[0] for e in ents), dtype=np.int64, count=len(ents))
            seg_wt = np.fromiter((sg[1] for sg in segs), dtype=np.float64, count=len(segs))
            estart = np.concatenate([[0], np.cumsum(enb)[:-1]])
            if simple:
                v, nb, inv, _, colw, pats = pend[0]
                seg_rows = np.fromiter((sg[0] for sg in segs), dtype=np.int64, count=len(segs))
                if nb > 1:
                    cs = np.concatenate([[0], np.cumsum([len(c) for c in ccols])])[:-1]
                    P2 = np.add.reduceat(P, cs, axis=1, dtype=np.float64)
                else:
                    P2 = P.sum(axis=1, dtype=np.float64)[:, None]
                Msum = (np.add.reduceat(P2, np.concatenate([[0], np.cumsum(seg_rows)[:-1]]), axis=0) @ np.asarray(colw)) * seg_wt
                fac = inv * einv
                if nb == 1:
                    fac = np.where(enb == 1, 1.0, fac)
                E = np.clip(np.add.reduceat(Msum, estart) * fac, 0.0, 1.0)
                # one variant per gene and one set of genes for all traits: entries are the genes
                pats.append((np.arange(len(v.traits)), np.full(len(v.traits), front[0][g]), E[np.searchsorted(eg, front[0][g]):]))
            else:
                from scipy import sparse
                # columns: one per (variant, block) of this gene, with its weight; rows: one per live segment
                ncb = sum(q[1] for q in pend)
                Rm = np.zeros((len(cuni), ncb))
                j = 0
                for q in pend:
                    for b in range(q[1]):
                        Rm[np.searchsorted(cuni, q[3][b]), j] = q[4][b]
                        j += 1
                PR = P.astype(np.float64) @ Rm                               # live rows x column blocks
                ln = np.fromiter((len(sg[0]) for sg in segs), dtype=np.int64, count=len(segs))
                L = sparse.csr_matrix((np.repeat(seg_wt, ln), np.concatenate([sg[0] for sg in segs]) - r0,
                                       np.concatenate([[0], np.cumsum(ln)])), shape=(len(segs), r1 - r0))
                EC = np.add.reduceat(L @ PR, estart, axis=0)                 # entries x column blocks
                ET = np.array([e[4] for e in ents])                          # entries x traits
                j = 0
                for v, nb, inv, _, colw, pats in pend:
                    fac = inv * einv
                    if nb == 1:
                        fac = np.where(enb == 1, 1.0, fac)
                    E = np.clip(EC[:, j:j + nb].sum(axis=1) * fac, 0.0, 1.0)
                    j += nb
                    fr = np.array([front[grp[t]][g] for t in v.traits])
                    Mt = ET[:, v.traits] & (eg[:, None] >= fr[None, :])     # per trait: the entries of its neighbours
                    u, uinv = np.unique(Mt, axis=1, return_inverse=True)
                    uinv = np.asarray(uinv).ravel()
                    for q in range(u.shape[1]):
                        poss = np.flatnonzero(uinv == q)
                        pats.append((poss, fr[poss], E[u[:, q]]))
        elif pend:
            for v, nb, inv, _, colw, pats in pend:
                pats.append((np.arange(len(v.traits)), np.full(len(v.traits), g), np.zeros(0)))
        # ---- the rows this gene contributes as a neighbour of later genes
        rall = np.concatenate([sg[0] for sg in new_seg])
        runi = rall if simple else np.unique(rall)
        add = len(runi)
        if r1 + add > cap:
            live = r1 - r0
            if live + add > cap // 2:
                cap = max(2 * cap, 2 * (live + add))
            nbuf = np.empty((cap, n), dtype=np.float32)
            nbuf[:live] = buf[r0:r1]
            if not simple:
                segs = [(sg[0] - r0, sg[1]) for sg in segs]
            buf, r0, r1 = nbuf, 0, live
        buf[r1:r1 + add] = X[runi]
        if simple:
            segs.extend((len(sg[0]), sg[1]) for sg in new_seg)
        else:
            segs.extend((r1 + np.searchsorted(runi, sg[0]), sg[1]) for sg in new_seg)
        r1 += add
        ents.extend(new_ent)
        glive.append([g, add, len(new_ent), len(new_seg)])
        if res_g:
            out[g] = res_g
    return out


class GeneResults(object):
    """Gene analysis of one trait: arrays over its genes, in genomic order.
    gene, chr, start, stop, nsnps, nparam, n, mac, p, z; corr[i] = correlations of gene i with
    the genes i - len(corr[i]) .. i - 1 (the layout of MAGMA's .genes.raw); corr_text[i] the
    same already formatted (shared between traits when equal), or None."""

    def __init__(self, name):
        self.name = name
        self.gene, self.chr, self.start, self.stop = [], [], [], []
        self.nsnps, self.nparam, self.n, self.mac, self.p = [], [], [], [], []
        self.corr, self.corr_text = [], []

    def finish(self):
        for k in ('chr', 'start', 'stop', 'nsnps', 'nparam'):
            setattr(self, k, np.asarray(getattr(self, k), dtype=np.int64))
        for k in ('n', 'mac', 'p'):
            setattr(self, k, np.asarray(getattr(self, k), dtype=np.float64))
        self.z = p_to_z(self.p)
        return self


def gene_analysis(beds, genes, traits, threads=1, log=print, pidx=None):
    """SNP-wise mean gene analysis.

    beds     list of falconer.geno.Bed (one file, or one per chromosome)
    genes    output of read_annot() (SNP ids, or panel positions with the same pidx)
    traits   list of dicts: name, chi2 (squared Z per SNP), n (sample size per SNP), and snp
             (ids) or, after index_trait(), pos
    Returns a list of GeneResults (one per trait) and a dict of counts."""
    T = len(traits)
    if pidx is None:
        pidx = panel_index(beds)
    offs = pidx[1]
    for tr in traits:
        if 'pos' not in tr:
            index_trait(tr, pidx)
    res = [GeneResults(tr['name']) for tr in traits]
    info = dict(panel_snps=int(offs[-1]), gene_snps=0, snps_failing_qc=0, found=np.zeros(T, dtype=np.int64),
                genes_in_annotation=len(genes), kernel=_lib() is not None)
    by_chr = {}
    for gi, gr in enumerate(genes):
        by_chr.setdefault(gr[1], []).append(gi)
    small_n = all(len(tr['n']) == 0 or tr['n'].max() < 1.6e7 for tr in traits)
    for c in sorted(by_chr):
        gl = by_chr[c]
        gpos = []
        for gi in gl:
            q = genes[gi][4]
            if not isinstance(q, np.ndarray):
                q = pidx[0].get_indexer(q)
                q = np.unique(q[q >= 0])
            gpos.append(q)
        allpos = np.unique(np.concatenate(gpos)) if gpos else np.zeros(0, dtype=np.int64)
        if len(allpos) == 0:
            continue
        # the panel file that holds this chromosome
        which = np.searchsorted(offs, allpos, 'right') - 1
        best = np.bincount(which).argmax()
        allpos = allpos[which == best]
        bed = beds[best]
        cols = allpos - offs[best]                           # panel columns of the SNPs in genes, sorted
        info['gene_snps'] += len(cols)
        keep, mac, miss = panel_qc(bed, cols)
        info['snps_failing_qc'] += int((~keep).sum())
        chi2 = np.full((len(cols), T), np.nan)
        Nmat = np.zeros((len(cols), T), dtype=np.float32 if small_n else np.float64)
        for t, tr in enumerate(traits):
            j = np.searchsorted(tr['pos'], allpos)
            j[j >= len(tr['pos'])] = 0
            ok = keep & (tr['pos'][j] == allpos) if len(tr['pos']) else np.zeros(len(cols), dtype=bool)
            chi2[ok, t] = tr['chi2'][j[ok]]
            Nmat[ok, t] = tr['n'][j[ok]]
        have = ~np.isnan(chi2)
        info['found'] += have.sum(axis=0)
        chi2[~have] = 0.0
        # genes -> variants
        gv = []
        all_have = have.all(axis=1)
        present = np.zeros((len(gl), T), dtype=bool)
        alltr = np.arange(T)
        for k in range(len(gl)):
            q = gpos[k]
            idx = np.searchsorted(allpos, q)
            idx = idx[(idx < len(allpos)) & (allpos[np.minimum(idx, len(allpos) - 1)] == q)]
            vs = []
            if len(idx):
                if all_have[idx].all():
                    groups = [(idx, alltr)]
                else:
                    H = have[idx]
                    groups = []
                    if T == 1:
                        if H.any():
                            groups = [(idx[H[:, 0]], alltr)]
                    else:
                        u, inv = np.unique(H, axis=1, return_inverse=True)
                        inv = np.asarray(inv).ravel()
                        for q in range(u.shape[1]):
                            if u[:, q].any():
                                groups.append((idx[u[:, q]], np.flatnonzero(inv == q)))
                for ix, tv in groups:
                    v = _Variant()
                    v.idx, v.traits = ix, tv
                    vs.append(v)
                    present[k, tv] = True
            gv.append(vs)
        simple = all(len(v) <= 1 for v in gv) and all(len(v[0].traits) == T for v in gv if v)
        if not simple:
            for vs in gv:
                for v in vs:
                    v.tset = np.zeros(T, dtype=bool)                 # the traits of the variant, as a mask
                    v.tset[v.traits] = True
        # per group of traits with the same genes: first neighbour of every gene (MAGMA's queue)
        loc = [(genes[gi][2], genes[gi][3]) for gi in gl]
        pu, pinv = np.unique(present, axis=1, return_inverse=True)
        pinv = np.asarray(pinv).ravel()
        front = []
        for q in range(pu.shape[1]):
            fr = np.full(len(gl), -1, dtype=np.int64)
            pl = np.flatnonzero(pu[:, q])
            f = 0
            for k, g in enumerate(pl):
                while f < k and not _in_range(loc[g], loc[pl[f]]):
                    f += 1
                fr[g] = pl[f] if f < k else g
            front.append(fr)
        # first neighbour still needed at or after each gene, by any trait group: a group that
        # lacks gene g may still need an earlier neighbour for one of its later genes
        need = np.arange(len(gl), dtype=np.int64)
        for fr in front:
            f = np.where(fr >= 0, fr, np.iinfo(np.int64).max)
            need = np.minimum(need, np.minimum.accumulate(f[::-1])[::-1])
        _W.clear()
        _W.update(bed=bed, cols=cols, miss=miss, mac=mac, gv=gv, loc=loc, chi2=chi2, N=Nmat, front=front, need=need, grp=pinv,
                  T=T, simple=simple, bmax=max(min(int(0.5 * bed.n), 1000), 1))
        # chunks of consecutive genes with about equal work; each starts with the neighbours it needs
        work = np.array([sum(len(v.idx) for v in vs) + 20.0 for vs in gv])
        nchunk = 1 if threads <= 1 else min(len(gl), threads * 4)
        edges = np.searchsorted(np.cumsum(work), np.linspace(0, work.sum(), nchunk + 1)[1:-1]).tolist()
        edges = sorted(set([0] + edges + [len(gl)]))
        jobs = []
        for a, b in zip(edges[:-1], edges[1:]):
            h = min([a] + [int(fr[a:b][fr[a:b] >= 0].min()) for fr in front if (fr[a:b] >= 0).any()])
            jobs.append((h, a, b))
        if threads > 1 and len(jobs) > 1:
            import multiprocessing as mp
            with mp.get_context('fork').Pool(min(threads, len(jobs))) as pool:
                parts = pool.map(_chunk, jobs, chunksize=1)
        else:
            parts = [_chunk(j) for j in jobs]
        # collect: per trait, rows in genomic order
        rank = np.cumsum(present, axis=0) - 1                 # position of gene k in the trait's own list
        base = [len(r.gene) for r in res]
        for part in parts:
            for k in sorted(part):
                name, cc, st, en, _ = genes[gl[k]]
                for tv, nsnps, nparam, mc, Nv, p, pats in part[k]:
                    for pos, t in enumerate(tv):
                        r = res[t]
                        r.gene.append(name); r.chr.append(cc); r.start.append(st); r.stop.append(en)   # noqa: E702
                        r.nsnps.append(nsnps); r.nparam.append(nparam); r.mac.append(mc)              # noqa: E702
                        r.n.append(Nv[pos]); r.p.append(p[pos])                                       # noqa: E702
                        r.corr.append(None); r.corr_text.append(None)                                 # noqa: E702
                    for poss, fs, vals in pats:
                        txt = ' '.join(['%g' % x for x in vals])
                        for pos, f in zip(poss, fs):
                            t = tv[pos]
                            row = base[t] + rank[k, t]
                            want = rank[k, t] - rank[f, t] if f != k else 0
                            if len(vals) != want:
                                raise RuntimeError('internal error: neighbour list of gene %s' % name)
                            res[t].corr[row] = vals
                            res[t].corr_text[row] = txt
        log('chromosome %s: %d genes, %d SNPs in genes (%d failed the panel QC)%s'
            % (chr_name(c), int(present.any(axis=1).sum()), len(cols), int((~keep).sum()),
               '' if simple else '; traits differ in the SNPs they report'))
    _W.clear()
    return [r.finish() for r in res], info


# --------------------------------------------------------------------------
# MAGMA's files
# --------------------------------------------------------------------------
def _g5(x):
    return '%.5g' % x


def write_genes_out(path, r):
    """<prefix>.genes.out as MAGMA lays it out: first column left-aligned, the others right-aligned"""
    cols = [('GENE', list(r.gene)), ('CHR', [chr_name(c) for c in r.chr]), ('START', ['%d' % x for x in r.start]),
            ('STOP', ['%d' % x for x in r.stop]), ('NSNPS', ['%d' % x for x in r.nsnps]),
            ('NPARAM', ['%d' % x for x in r.nparam]), ('N', ['%d' % x for x in r.n]),
            ('ZSTAT', [_g5(x) for x in r.z]), ('P', [_g5(x) for x in r.p])]
    width = []
    for k, (h, v) in enumerate(cols):
        w = max([len(h)] + [len(x) for x in v]) if k < 7 else 11
        width.append(w)
    with open(path, 'w') as f:
        fmt = '%-' + str(width[0]) + 's ' + ' '.join('%' + str(w + 1) + 's' for w in width[1:]) + '\n'
        f.write(fmt % tuple(h for h, _ in cols))
        f.write(''.join([fmt % row for row in zip(*[v for _, v in cols])]))


def write_genes_raw(path, r):
    """<prefix>.genes.raw: gene, chromosome, start, stop, NSNPS, NPARAM, N, MAC, ZSTAT, then the
    correlations with the preceding genes"""
    with open(path, 'w') as f:
        f.write('# VERSION = 110\n# COVAR = NSAMP MAC\n')
        lines = []
        for i in range(len(r.gene)):
            txt = r.corr_text[i]
            if txt is None:
                txt = ' '.join(['%g' % x for x in r.corr[i]])
            lines.append('%s %s %d %d %d %d %d %g %g%s\n' % (r.gene[i], chr_name(r.chr[i]), r.start[i], r.stop[i], r.nsnps[i],
                                                           r.nparam[i], r.n[i], r.mac[i], r.z[i], ' ' + txt if txt else ''))
        f.write(''.join(lines))


def read_genes_raw(path, name=None):
    r = GeneResults(name or os.path.basename(path))
    covar = ['NSAMP', 'MAC']
    z = []
    with open(path) as f:
        for line in f:
            if line[0] == '#':
                if 'COVAR' in line:
                    covar = line.split('=')[1].split()
                continue
            x = line.split()
            if not x:
                continue
            r.gene.append(x[0]); r.chr.append(chr_code(x[1])); r.start.append(int(x[2])); r.stop.append(int(x[3]))   # noqa: E702
            r.nsnps.append(int(x[4])); r.nparam.append(int(x[5]))                                                 # noqa: E702
            k = 6
            r.n.append(float(x[k]) if 'NSAMP' in covar else np.nan)
            k += 'NSAMP' in covar
            r.mac.append(float(x[k]) if 'MAC' in covar else np.nan)
            k += 'MAC' in covar
            z.append(float(x[k]))
            r.corr.append(np.array(x[k + 1:], dtype=np.float64))
            r.corr_text.append(None)
    r.p = special.ndtr(-np.asarray(z))
    r.finish()
    r.z = np.asarray(z, dtype=np.float64)
    return r


# --------------------------------------------------------------------------
# gene-set analysis
# --------------------------------------------------------------------------
GC_POWER = 1.1
PRUNE_EVAL = 0.1
Z_LOW, Z_HIGH, COV_TRUNC = 3.0, 6.0, 5.0
MIN_RATIO = 0.025                      # a set whose indicator is this collinear with the intercept is skipped


def read_sets(path, col=None):
    """MAGMA --set-annot: one set per line (name, gene ids), or with col=(gene column, set column)
    one gene-set pair per line.  -> ordered dict name -> list of gene ids"""
    sets = {}
    with open(path) as f:
        for line in f:
            x = line.split()
            if not x:
                continue
            if col is None:
                if x[0] in sets:
                    raise ValueError('duplicate gene-set name %s in %s' % (x[0], path))
                sets[x[0]] = x[1:]
            else:
                sets.setdefault(x[col[1] - 1], []).append(x[col[0] - 1])
    return sets


def _sd(x):
    return np.sqrt(((x - x.mean()) ** 2).sum() / (len(x) - 1))


def _mono(x):
    """MAGMA's 'almost constant' rule: at most two distinct values, one of them only once"""
    u, cnt = np.unique(x, return_counts=True)
    return len(u) == 1 or (len(u) == 2 and cnt.min() <= 1)


def _covariates(r):
    """internal covariates as MAGMA builds them -> (names, G x p matrix standardised)"""
    names, cols = [], []
    src = [('gene size', r.nsnps.astype(float), False), ('gene density', r.nparam.astype(float), False),
           ('sample size', r.n, False), ('inverse mac', r.mac, True)]
    valid = {}
    for log in (False, True):
        for nm, v, inv in src:
            if np.isnan(v).any():
                continue
            x = np.maximum(v, 0.001)
            if inv:
                x = 1.0 / x
            if log:
                x = np.log(x)
            x = x.astype(np.float32).astype(np.float64)        # MAGMA stores these in single precision
            mean, sd = x.mean(), _sd(x)
            x = np.clip(x, mean - COV_TRUNC * sd, mean + COV_TRUNC * sd)
            ok = not _mono(x)
            if ok:
                mean, sd = x.mean(), _sd(x)
                ok = sd >= 1e-10
            valid[(nm, log)] = (x - mean) / sd if ok else None
    for log in (False, True):
        for nm, _, _ in src:
            # a variable and its log are used together or not at all
            if valid.get((nm, False)) is not None and valid.get((nm, True)) is not None:
                names.append('log(%s)' % nm if log else nm)
                cols.append(valid[(nm, log)])
    return names, (np.column_stack(cols) if cols else np.zeros((len(r.gene), 0)))


class _Weights(object):
    """Inverse of the gene-gene correlation matrix: blocks of linked genes (a block ends where a
    gene has no correlation with any earlier gene), correlations to the power 1.1, eigenvalues
    <= 0.1 dropped."""

    def __init__(self, corr):
        G = len(corr)
        self.G, self.blocks, self.rank = G, [], 0
        ln = np.fromiter((len(c) for c in corr), dtype=np.int64, count=G)
        starts = np.flatnonzero(ln == 0)
        for a, b in zip(starts, np.append(starts[1:], G)):
            m = b - a
            if m == 1:
                self.rank += 1
                continue
            C = np.eye(m)
            for i in range(1, m):
                v = corr[a + i]
                if len(v) > i:
                    raise ValueError('gene correlations reach across an uncorrelated gene')
                C[i, i - len(v):i] = np.power(v, GC_POWER)
            C = np.tril(C) + np.tril(C, -1).T
            ev, V = np.linalg.eigh(C)
            keep = ev > max(PRUNE_EVAL, 1e-10)
            self.rank += int(keep.sum())
            self.blocks.append((a, b, (V[:, keep] / ev[keep]) @ V[:, keep].T))

    def apply(self, Y):
        out = np.array(Y, dtype=np.float64, copy=True)
        for a, b, W in self.blocks:
            out[a:b] = W @ Y[a:b]
        return out

    def set_quadratic(self, ind):
        """diag(ind' W ind) for a sparse 0/1 matrix ind (genes x sets, CSR)"""
        d = np.asarray(ind.sum(axis=0)).ravel().astype(np.float64)       # independent genes: identity
        for a, b, W in self.blocks:
            sub = ind[a:b]
            cols = np.unique(sub.indices)
            if len(cols) == 0:
                continue
            D = sub[:, cols].toarray()
            d[cols] += np.einsum('ij,ij->j', D, W @ D) - D.sum(axis=0)
        return d


def gene_set_analysis(results, sets, log=print):
    """Competitive gene-set analysis as MAGMA's default (--gene-results x.genes.raw --set-annot ...).

    results   list of GeneResults (from gene_analysis or read_genes_raw)
    sets      dict name -> gene ids
    Returns one dict per trait: names, ngenes, beta, beta_std, se, p (arrays over the sets that
    could be analysed), total_genes, mean_n, covariates.  Traits whose genes, correlations
    and covariates are the same share every factorisation."""
    from scipy import sparse
    out = [None] * len(results)
    groups = {}
    for t, r in enumerate(results):
        key = (tuple(r.gene), r.nsnps.tobytes(), r.nparam.tobytes(), r.mac.tobytes(),
               r.n.tobytes() if not _mono(r.n) else b'',
               hash(tuple(x if x is not None else c.tobytes() for x, c in zip(r.corr_text, r.corr))))
        groups.setdefault(key, []).append(t)
    for ts in groups.values():
        r = results[ts[0]]
        G = len(r.gene)
        gidx = {g: i for i, g in enumerate(r.gene)}
        rows, cols, names = [], [], []
        for nm, members in sets.items():
            mem = sorted({gidx[g] for g in members if g in gidx})
            if len(mem) <= 1 or len(mem) >= G - 1:                       # no variance (or a single gene)
                continue
            rows.extend(mem)
            cols.extend([len(names)] * len(mem))
            names.append(nm)
        ind = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(G, len(names)))
        ng = np.asarray(ind.sum(axis=0)).ravel()
        W = _Weights(r.corr)
        cnames, X = _covariates(r)
        X0 = np.column_stack([np.ones(G), X])
        WX0 = W.apply(X0)
        A = X0.T @ WX0
        ev, V = np.linalg.eigh(A)
        keep = ev > 1e-5 * ev.sum() / len(ev)
        Ainv = (V[:, keep] / ev[keep]) @ V[:, keep].T
        w1 = WX0[:, 0]
        x00 = w1.sum()
        x01 = ind.T @ w1
        x11 = W.set_quadratic(ind)
        M = x11 - x01 * x01 / x00
        with np.errstate(divide='ignore', invalid='ignore'):
            okset = M / x11 >= MIN_RATIO
        df = W.rank - 2
        Z = np.column_stack([results[t].z for t in ts])
        mean, sd = Z.mean(axis=0), np.sqrt(((Z - Z.mean(axis=0)) ** 2).sum(axis=0) / (G - 1))
        Z = np.clip(Z, -Z_LOW, mean + Z_HIGH * sd)
        Zr = Z - X0 @ (Ainv @ (WX0.T @ Z))                               # residualised on the covariates
        WZ = W.apply(Zr)
        y0 = WZ.sum(axis=0)
        y1 = ind.T @ WZ                                                  # sets x traits
        zz = np.einsum('ij,ij->j', Zr, WZ)
        with np.errstate(divide='ignore', invalid='ignore'):
            b1 = (y1 - x01[:, None] * y0[None, :] / x00) / M[:, None]
            b0 = (y0[None, :] - x01[:, None] * b1) / x00
            ssr = zz[None, :] - b0 * y0[None, :] - b1 * y1
            se = np.sqrt(np.maximum(ssr, 0.0) / df / M[:, None])
            p = special.stdtr(df, -b1 / se)                           # upper tail of Student's t
        sdset = np.sqrt(ng * (1.0 - ng / G) / (G - 1.0))
        for k, t in enumerate(ts):
            out[t] = dict(name=results[t].name, names=[nm for nm, o in zip(names, okset) if o], ngenes=ng[okset].astype(int),
                          beta=b1[okset, k], beta_std=b1[okset, k] * sdset[okset], se=se[okset, k], p=p[okset, k],
                          total_genes=G, mean_n=int(_round_half_away(np.nanmean(results[t].n))) if not np.isnan(results[t].n).all() else None,
                          covariates=cnames, skipped=[nm for nm, o in zip(names, okset) if not o], df=df)
        log('gene sets: %d trait(s) on %d genes (%d effective), %d sets, covariates: %s'
            % (len(ts), G, W.rank, int(okset.sum()), ', '.join(cnames) or 'none'))
    return out


def write_gsa(path, g):
    """<prefix>.gsa.out in MAGMA's layout (set names of 30 or more characters are abbreviated
    in VARIABLE and given in full in FULL_NAME, as MAGMA does)"""
    names = g['names']
    long = any(len(x) >= 30 for x in names)
    short = [x if len(x) < 30 else x[:28] + '...' for x in names] if long else names
    cols = [('VARIABLE', short), ('TYPE', ['SET'] * len(names)), ('NGENES', ['%d' % x for x in g['ngenes']]),
            ('BETA', [_g5(x) for x in g['beta']]), ('BETA_STD', [_g5(x) for x in g['beta_std']]),
            ('SE', [_g5(x) for x in g['se']]), ('P', [_g5(x) for x in g['p']])]
    if long:
        cols.append(('FULL_NAME', names))
    width = [max([len(h)] + [len(x) for x in v]) for h, v in cols]
    for k in (3, 4, 5, 6):
        width[k] = 11
    width[0] += 4                                   # as observed in MAGMA's files
    with open(path, 'w') as f:
        if g['mean_n'] is not None:
            f.write('# MEAN_SAMPLE_SIZE = %d\n' % g['mean_n'])
        f.write('# TOTAL_GENES = %d\n# TEST_DIRECTION = one-sided, positive (set), two-sided (covar)\n' % g['total_genes'])
        if g['covariates']:
            f.write('# CONDITIONED_INTERNAL = %s\n' % ', '.join(g['covariates']))
        last = len(cols) - 1
        fmt = '%-' + str(width[0]) + 's ' + ' '.join(('%' + str(w + 1) + 's') if (k + 1 < last or not long) else ' %s'
                                                      for k, w in enumerate(width[1:])) + '\n'
        f.write(fmt % tuple(h for h, _ in cols))
        f.write(''.join([fmt % row for row in zip(*[v for _, v in cols])]))
