r"""Posterior variance of snipar's imputed parental sums (task F5; derivation in
fam_impute/methods/snipar.md, "Posterior variance").

snipar's core (`impute_from_sibs.pyx` of the fork) imputes each family at each SNP from a list
of sib pairs in one IBD state (IBD0 pairs if any, else IBD1, else IBD2, a sib whose partner's
call is missing counting as an IBD2 pair with itself), or from all sibs at once (the backup).
For every pair, its value is the exact posterior mean of the parental sum (no parent
genotyped) or of the missing parent (one parent genotyped) given the pair's genotypes, the
genotyped parent, the pair's IBD state and Hardy-Weinberg alleles at the family's frequency
$f$; with several pairs it averages them.  This module recomputes those pair posteriors, with
their variances, by enumerating the parental alleles and the inheritance patterns of the
state, and returns per family and SNP

    h      the core's imputed value, recomputed (checked against the core by the caller)
    V      $\bar V=\frac1K\sum_k \mathrm{Var}(S\mid D_k)$, the mean posterior variance of the parental
           sum $S$ over the K pairs used (0..4 dosage scale)
    D      $\frac1K\sum_k(\hat S_k-\bar S)^2$, the spread of the pair estimates

With true IBD and no genotyping error every pair of one list gives the same estimate (D = 0),
and then $\bar V$ is the posterior variance of the family's estimate.  Otherwise the realized
error variance is $\bar V-D$ in expectation and $\mathrm{Var}(S)-\mathrm{Var}(\hat S)$ (what RDR's
$R_{pp}$ misses) is $\bar V+D$.

The branch logic follows the core line by line, including its edge cases: an IBD1 or IBD2
pair inconsistent with Mendel's rules makes the cell NaN; in a one-parent family any child
with a missing or impossible call makes the cell NaN; the phased branches use haplotype IBD
from the core's sliding-window rule (`get_IBD`), evaluated on the same extended block.
Frequencies enter as the core sees them: the mean over the family's children of the per-row
frequencies, rounded to float32 where the core passes a C float; the missing parent's
frequency in a one-parent family is `mate_freqs` or $\mathrm{clip}(2\bar f_o-f_p)$, and the
one-parent backup's prior is HWE at $\bar f_o$, as in the core."""
import functools
import itertools

import numpy as np

NAN_INT = -11                      # snipar.config.nan_integer
_HAPS = ((0, 0), (0, 1), (1, 0), (1, 1))          # the core's haplotype pair order h00..h11
# prob_offspring_on_parent[i, j, k] of the core
_TRANS = np.array([[[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 1.0, 0.0]],
                   [[0.5, 0.5, 0.0], [0.25, 0.5, 0.25], [0.0, 0.5, 0.5]],
                   [[0.0, 1.0, 0.0], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]]])


# ---- pair posteriors by enumeration ------------------------------------------------------------

def _binom_poly(k, n):
    """Power-basis coefficients (length 5) of $f^k(1-f)^{n-k}$."""
    P = np.polynomial.polynomial
    c = P.polymul(P.polypow([0.0, 1.0], k), P.polypow([1.0, -1.0], n - k))
    out = np.zeros(5)
    out[:c.size] = c
    return out


@functools.lru_cache(maxsize=None)
def pair_tables():
    """Polynomials in f of P(data), E[X; data] and E[X^2; data] for one pair in one IBD state:
    {('sib', s): (3, 9, 5) arrays indexed by code g1*3 + g2, X = the parental sum;
     ('par', s): (3, 27, 5) arrays indexed by code gp*9 + g1*3 + g2, X = the missing parent}.
    The four (sib) or two (par) unknown parental alleles are iid Bernoulli(f); a genotyped
    parent of genotype gp has its two alleles in either order with equal weight; the
    inheritance patterns of a state (child 1 takes allele a1 of one parent and b1 of the
    other, child 2 a2 and b2; the state is [a1 == a2] + [b1 == b2]) are equally likely."""
    out = {}
    pats = list(itertools.product((0, 1), repeat=4))
    for s in (0, 1, 2):
        T = np.zeros((3, 9, 5))
        for x in itertools.product((0, 1), repeat=4):
            w, S = _binom_poly(sum(x), 4), sum(x)
            for a1, b1, a2, b2 in pats:
                if (a1 == a2) + (b1 == b2) != s:
                    continue
                c = (x[a1] + x[2 + b1]) * 3 + x[a2] + x[2 + b2]
                T[0, c] += w
                T[1, c] += S * w
                T[2, c] += S * S * w
        out[('sib', s)] = T
        T = np.zeros((3, 27, 5))
        for gp, orders in ((0, ((0, 0),)), (1, ((0, 1), (1, 0))), (2, ((1, 1),))):
            for p in orders:
                for mm in itertools.product((0, 1), repeat=2):
                    w, M = _binom_poly(sum(mm), 2) / len(orders), sum(mm)
                    for a1, b1, a2, b2 in pats:
                        if (a1 == a2) + (b1 == b2) != s:
                            continue
                        c = gp * 9 + (p[a1] + mm[b1]) * 3 + p[a2] + mm[b2]
                        T[0, c] += w
                        T[1, c] += M * w
                        T[2, c] += M * M * w
        out[('par', s)] = T
    return out


def _evaluate(T, code, f):
    """(B, A1, A2) of table T at integer `code` and frequency `f` (broadcastable)."""
    out = []
    for j in range(3):
        c = T[j]
        v = c[code, 4]
        for d in (3, 2, 1, 0):
            v = v * f + c[code, d]
        out.append(v)
    return out


# one-parent cases the core writes as a constant (no ratio in f): gp=0 with children (0,1);
# gp=1 with (0,0) or (2,2); gp=2 with (1,2), at IBD1.  Its other IBD1 and IBD2 formulas are
# ratios, which are 0/0 (NaN) at a frequency of exactly 0 or 1 where the data are impossible.
_PAR1_CONST = frozenset([0 * 9 + 0 * 3 + 1, 0 * 9 + 1 * 3 + 0, 1 * 9 + 0, 1 * 9 + 2 * 3 + 2,
                         2 * 9 + 1 * 3 + 2, 2 * 9 + 2 * 3 + 1])


def _ratio_mask(kind, state):
    """(n_codes,) bool: the core's formula for the code is a ratio in f."""
    if kind == 'sib' or state == 0:
        return np.zeros(27 if kind == 'par' else 9, dtype=bool)
    r = np.ones(27, dtype=bool)
    if state == 1:
        r[list(_PAR1_CONST)] = False
    return r


def pair_posterior(T, code, f, ratio=None):
    """(mean, variance, ok) of the pair posterior; ok False where the data are impossible
    whatever f.  f is kept inside (0, 1): at f = 0 or 1 the core's closed forms give their
    limits, which this reproduces, where the enumeration at the bound would call the data
    impossible; except the core's ratio formulas (`ratio`, by code), which give NaN there."""
    f = np.asarray(f, dtype=np.float64)
    if f.ndim and f.size == f.shape[-1] and np.ndim(code) == f.ndim and f.size > 1:
        # one frequency per SNP (the pooled case): tabulate every code over the SNPs, then gather
        nc = T.shape[1]
        fv = f.reshape(-1)
        mu_t, var_t, ok_t = _posterior(T, np.arange(nc)[:, None], fv[None, :], ratio)
        j = np.broadcast_to(np.arange(fv.size), np.shape(code))
        return mu_t[code, j], var_t[code, j], ok_t[code, j]
    return _posterior(T, code, f, ratio)


def _posterior(T, code, f, ratio):
    B, A1, A2 = _evaluate(T, code, np.clip(f, 1e-6, 1 - 1e-6))
    ok = B > 0
    if ratio is not None:
        edge = (f <= 0) | (f >= 1)
        if np.any(edge):
            B0 = _evaluate(T, code, f)[0]
            ok = ok & ~(edge & ratio[code] & ~(B0 > 0))
    Bs = np.where(B > 0, B, 1.0)
    mu = A1 / Bs
    return mu, np.maximum(A2 / Bs - mu * mu, 0.0), ok


def _hwe(f):
    return np.stack([(1 - f) ** 2, 2 * f * (1 - f), f * f])


# ---- haplotype IBD (the core's get_IBD) --------------------------------------------------------

def hap_ibd(h1, h2, half_window, threshold):
    """The core's haplotype IBD along the last axis: the share of agreeing sites in the window
    [i - half_window, i + half_window] (clipped to the array) above `threshold`, and the two
    alleles equal at i.  Missing codes compare like values, as in the core."""
    eq = (h1 == h2)
    L = eq.shape[-1]
    cum = np.concatenate([np.zeros(eq.shape[:-1] + (1,), dtype=np.int64),
                          np.cumsum(eq, axis=-1, dtype=np.int64)], axis=-1)
    i = np.arange(L)
    lo, hi = np.maximum(0, i - half_window), np.minimum(L, i + half_window + 1)
    pct = (cum[..., hi] - cum[..., lo]) / (hi - lo).astype(np.float64)
    return (pct > threshold) & eq


# ---- the families --------------------------------------------------------------------------------

class SniparFamilies:
    """The core's families grouped by number of children and kind, from `impute_arrays`'
    output: `offspring[f]` the local rows of family f's children (the core's order), `parent[f]`
    the local row of its genotyped parent (-1 none).  `iid` labels the local rows (the ids in
    the IBD dictionary)."""

    def __init__(self, offspring, parent, iid):
        parent = np.asarray(parent, dtype=np.int64)
        self.n = parent.size
        self.iid = np.asarray(iid).astype(str)
        self.groups = []
        k_of = np.array([len(o) for o in offspring], dtype=np.int64)
        keys = []
        for k in np.unique(k_of):
            for single in (False, True):
                fams = np.flatnonzero((k_of == k) & ((parent >= 0) == single))
                if not fams.size:
                    continue
                kids = np.array([offspring[f] for f in fams], dtype=np.int64).reshape(fams.size, k)
                I, J = [], []
                for i in range(1, k):
                    for j in range(i):
                        I.append(i)
                        J.append(j)
                I, J = np.array(I, dtype=np.int64), np.array(J, dtype=np.int64)
                pid = np.arange(len(keys), len(keys) + fams.size * I.size).reshape(fams.size, I.size)
                for r in range(fams.size):
                    for i, j in zip(I, J):
                        keys.append((self.iid[kids[r, i]], self.iid[kids[r, j]]))
                self.groups.append(dict(k=int(k), single=single, fam=fams, kids=kids,
                                        parent=parent[fams], I=I, J=J, pid=pid))
        self.pair_keys = keys
        self._seg_key, self._seg = None, None

    # ---- IBD states of the pairs at the block's positions ----

    def _segments(self, ibd):
        """Flattened (start, end, state) of every pair's segments, sorted by start, with the
        pair's offset, from the core's dictionary (key (id1, id2), either order)."""
        if self._seg_key is ibd:
            return self._seg
        st, en, sv, ptr = [], [], [], [0]
        for a, b in self.pair_keys:
            s = ibd.get((a, b))
            if s is None:
                s = ibd.get((b, a))
            if s:
                s = np.asarray(s, dtype=np.int64).reshape(-1, 3)
                o = np.argsort(s[:, 0], kind='stable')
                st.append(s[o, 0])
                en.append(s[o, 1])
                sv.append(s[o, 2])
                ptr.append(ptr[-1] + s.shape[0])
            else:
                ptr.append(ptr[-1])
        cat = (lambda x: np.concatenate(x) if x else np.zeros(0, dtype=np.int64))
        self._seg = (cat(st), cat(en), cat(sv), np.asarray(ptr, dtype=np.int64))
        self._seg_key = ibd
        return self._seg

    def states(self, ibd, pos):
        """(n_pairs, b) int8 IBD state of each pair at `pos`, -1 where no segment covers it."""
        npair = len(self.pair_keys)
        pos = np.asarray(pos, dtype=np.int64)
        out = np.full((npair, pos.size), -1, dtype=np.int8)
        if not npair or not pos.size or not ibd:
            return out
        st, en, sv, ptr = self._segments(ibd)
        if not st.size:
            return out
        base = int(max(st.max(), en.max(), pos.max())) + 2
        key = np.repeat(np.arange(npair, dtype=np.int64), np.diff(ptr)) * base + st
        step = max(1, (1 << 21) // max(pos.size, 1))
        for a in range(0, npair, step):
            p = np.arange(a, min(npair, a + step), dtype=np.int64)
            q = p[:, None] * base + pos[None, :]
            g = np.searchsorted(key, q, side='right') - 1
            ok = (g >= ptr[p][:, None]) & (g >= 0)
            gs = np.maximum(g, 0)
            ok &= en[gs] >= pos[None, :]
            out[p] = np.where(ok, sv[gs], -1).astype(np.int8)
        return out


def _agg(mask, mu, V):
    """(mean, mean V, spread, K) over the axis-1 entries selected by `mask`."""
    K = mask.sum(1)
    Ks = np.maximum(K, 1)
    m = np.where(mask, mu, 0.0).sum(1) / Ks
    v = np.where(mask, V, 0.0).sum(1) / Ks
    d = np.where(mask, (mu - m[:, None]) ** 2, 0.0).sum(1) / Ks
    return m, v, d, K


def _possible(child, parent):
    """The core's is_possible_child (False where either call is missing)."""
    return (((parent == 2) & (child >= 1) & (child <= 2)) | ((parent == 1) & (child >= 0) & (child <= 2))
            | ((parent == 0) & (child >= 0) & (child <= 1)))


def _sib_branch(gI, gJ, in0, in1, in2, selfs, f32, fdbl, gk, mk, use_backup, phased):
    """No-parent (offspring-only) imputation of S = 2h: (S, V, D), each (F, b), NaN = none.
    `selfs` is a list of (mask, g) of IBD2 self pairs; `phased` (flags, ph1, ph2) or None."""
    F, b = gk.shape[0], gk.shape[2]
    S = np.full((F, b), np.nan)
    V = np.full((F, b), np.nan)
    D = np.zeros((F, b))
    n0, n1 = in0.sum(1), in1.sum(1)
    n2 = in2.sum(1) + sum(m.sum(1) for m, _ in selfs)
    done = np.zeros((F, b), dtype=bool)
    tabs = pair_tables()
    f3 = f32[:, None, :]
    if phased is not None and in1.shape[1]:
        flags, ph1, ph2 = phased                         # (F, P, 4, b), (F, P, b, 2) x2
        cons = in1 & (flags.sum(2) == 1)
        bsh = flags[:, :, 1] | flags[:, :, 3]            # sib2's shared haplotype
        other = np.where(bsh, ph2[..., 0], ph2[..., 1]).astype(np.float64)
        mu = ph1[..., 0].astype(np.float64) + ph1[..., 1] + other + f3
        m, v, d, K = _agg(cons, mu, np.broadcast_to(f3 * (1 - f3), mu.shape))
        sel = (n0 == 0) & (n1 > 0) & (K > 0)
        S[sel], V[sel], D[sel] = m[sel], v[sel], d[sel]
        done |= sel
    # backup: no IBD information at all
    if use_backup:
        sel = ~done & (n0 == 0) & (n1 == 0) & (n2 == 0)
        if sel.any():
            pr = _hwe(fdbl)                                # (3, F, b)
            called = ~mk                                   # (F, k, b)
            num = np.zeros((F, b))
            s0 = np.zeros((F, b))
            s1 = np.zeros((F, b))
            s2 = np.zeros((F, b))
            g0 = np.where(called, gk, 0)
            for a in range(3):
                for c in range(3):
                    lik = pr[a] * pr[c] * np.prod(np.where(called, _TRANS[a, c][g0], 1.0), axis=1)
                    num += lik
                    # the core adds (gp1 + gp2) / 2 in C integer division (a floor): its value
                    # is not the posterior mean, so V is its posterior mean squared error
                    s0 += 2 * ((a + c) // 2) * lik
                    s1 += (a + c) * lik
                    s2 += (a + c) ** 2 * lik
            anyc = called.any(1)
            with np.errstate(invalid='ignore', divide='ignore'):
                m = s0 / num
                e = s1 / num
                v = np.maximum(s2 / num - e * e, 0.0) + (e - m) ** 2
            ok = sel & anyc & (num > 0) & (m >= 0) & (m <= 4)
            S[ok], V[ok] = m[ok], v[ok]
            done |= sel
    # IBD0: all four parental alleles observed
    sel = ~done & (n0 > 0)
    if sel.any():
        mu = (gI + gJ).astype(np.float64)
        m, v, d, _ = _agg(in0, mu, np.zeros_like(mu))
        S[sel], V[sel], D[sel] = m[sel], v[sel], d[sel]
        done |= sel
    sel = ~done & (n1 > 0)
    if sel.any():
        mu, var, ok = pair_posterior(tabs[('sib', 1)], gI * 3 + gJ, f3)
        bad = (in1 & ~ok).any(1)
        m, v, d, _ = _agg(in1, mu, var)
        s = sel & ~bad
        S[s], V[s], D[s] = m[s], v[s], d[s]
        done |= sel
    sel = ~done & (n2 > 0)
    if sel.any():
        masks = [in2] + [ms for ms, _ in selfs]
        codes = [gI * 3 + gJ] + [g * 3 + g for _, g in selfs]
        mask = np.concatenate(masks, axis=1)
        code = np.concatenate(codes, axis=1)
        mu, var, ok = pair_posterior(tabs[('sib', 2)], code, f3)
        bad = (mask & ~ok).any(1)
        m, v, d, _ = _agg(mask, mu, var)
        s = sel & ~bad
        S[s], V[s], D[s] = m[s], v[s], d[s]
    return S, V, D


def _par_branch(gp, gI, gJ, in0, in1, in2, selfs, fm32, fdbl, gk, mk, use_backup, phased):
    """One-parent imputation of the missing parent M where the parent's call is present:
    (M, V, D), (F, b), NaN = none.  `selfs` list of (mask, g, kid index array or int);
    `phased` (sib flags (F,P,4,b), po flags (F,k,4,b), ph (F,k,b,2), I, J) or None."""
    F, b = gk.shape[0], gk.shape[2]
    M = np.full((F, b), np.nan)
    V = np.full((F, b), np.nan)
    D = np.zeros((F, b))
    err = (~_possible(gk, gp[:, None, :])).any(1)
    gp = np.clip(gp, 0, 2)                      # uncalled cells are `err` and never selected
    n0, n1 = in0.sum(1), in1.sum(1)
    n2 = in2.sum(1) + sum(s[0].sum(1) for s in selfs)
    done = err.copy()
    tabs = pair_tables()
    f3 = fm32[:, None, :]
    if phased is not None:
        sflags, pflags, ph, I, J = phased
        pcons = pflags.sum(2) == 1                                     # (F, k, b)
        po_off = (pflags[:, :, 1] | pflags[:, :, 3])                    # offspring hap shared with the parent
        if in1.shape[1]:
            scons = sflags.sum(2) == 1
            sh1 = sflags[:, :, 2] | sflags[:, :, 3]                     # sib1's hap shared with sib2
            sh2 = sflags[:, :, 1] | sflags[:, :, 3]
            pc1, pc2 = pcons[:, I], pcons[:, J]
            o1, o2 = po_off[:, I], po_off[:, J]
            ok = in1 & scons & pc1 & pc2
            caseA = ok & (o1 == sh1) & (o2 == sh2)
            caseB = ok & (o1 != sh1) & (o2 != sh2)
            ph1, ph2 = ph[:, I], ph[:, J]                               # (F, P, b, 2)
            a_val = (np.where(o1, ph1[..., 0], ph1[..., 1]).astype(np.float64)
                     + np.where(o2, ph2[..., 0], ph2[..., 1]))
            b_val = np.where(sh1, ph2[..., 1], ph2[..., 0]).astype(np.float64) + f3
            use = caseA | caseB
            mu = np.where(caseA, a_val, b_val)
            var = np.where(caseA, 0.0, f3 * (1 - f3))
            m, v, d, K = _agg(use, mu, var)
            sel = ~done & (n0 == 0) & (n1 > 0) & (K > 0)
            M[sel], V[sel], D[sel] = m[sel], v[sel], d[sel]
            done |= sel
        # IBD2 only (with the self pairs)
        masks = [in2] + [s[0] for s in selfs]
        sib1 = [np.broadcast_to(I[None, :, None], in2.shape)] + [
            np.broadcast_to(np.asarray(s[2]).reshape((1, -1, 1)) if np.ndim(s[2]) else
                            np.full((1, 1, 1), int(s[2])), s[0].shape) for s in selfs]
        mask = np.concatenate(masks, axis=1)
        kid = np.concatenate(sib1, axis=1)                              # (F, Q, b) sib1 index
        Fi = np.arange(F)[:, None, None]
        Bi = np.arange(b)[None, None, :]
        pc = pcons[Fi, kid, Bi]
        off = po_off[Fi, kid, Bi]
        h0, h1 = ph[Fi, kid, Bi, 0], ph[Fi, kid, Bi, 1]
        use = mask & pc
        mu = np.where(off, h0, h1).astype(np.float64) + f3
        m, v, d, K = _agg(use, mu, np.broadcast_to(f3 * (1 - f3), mu.shape))
        sel = ~done & (n0 == 0) & (n1 == 0) & (n2 > 0) & (K > 0)
        good = sel & (m >= 0) & (m <= 2)
        M[good], V[good], D[good] = m[good], v[good], d[good]
        done |= sel
    if use_backup:
        sel = ~done & (n0 == 0) & (n1 == 0) & (n2 == 0)
        if sel.any():
            pr = _hwe(fdbl)                                   # the children's f (the core's prior)
            g0 = np.where(mk, 0, gk)
            gp0 = gp
            num = np.zeros((F, b))
            s1 = np.zeros((F, b))
            s2 = np.zeros((F, b))
            for a in range(3):
                lik = pr[a] * np.prod(_TRANS[gp0[:, None, :], a, g0], axis=1)
                num += lik
                s1 += a * lik
                s2 += a * a * lik
            with np.errstate(invalid='ignore', divide='ignore'):
                m = s1 / num
                v = np.maximum(s2 / num - m * m, 0.0)
            ok = sel & (num > 0)
            M[ok], V[ok] = m[ok], v[ok]
            done |= sel
    sel = ~done & (n0 > 0)
    if sel.any():
        mu = (gI + gJ - gp[:, None, :]).astype(np.float64)
        bad = (in0 & ((mu < 0) | (mu > 2))).any(1)
        m, v, d, _ = _agg(in0, mu, np.zeros_like(mu))
        s = sel & ~bad
        M[s], V[s], D[s] = m[s], v[s], d[s]
        done |= sel
    sel = ~done & (n1 > 0)
    if sel.any():
        mu, var, ok = pair_posterior(tabs[('par', 1)], gp[:, None, :] * 9 + gI * 3 + gJ, f3,
                                      _ratio_mask('par', 1))
        bad = (in1 & ~ok).any(1)
        m, v, d, _ = _agg(in1, mu, var)
        s = sel & ~bad
        M[s], V[s], D[s] = m[s], v[s], d[s]
        done |= sel
    sel = ~done & (n2 > 0)
    if sel.any():
        mask = np.concatenate([in2] + [s[0] for s in selfs], axis=1)
        code = np.concatenate([gp[:, None, :] * 9 + gI * 3 + gJ]
                              + [gp[:, None, :] * 9 + s[1] * 3 + s[1] for s in selfs], axis=1)
        mu, var, ok = pair_posterior(tabs[('par', 2)], code, f3, _ratio_mask('par', 2))
        bad = (mask & ~ok).any(1)
        m, v, d, _ = _agg(mask, mu, var)
        s = sel & ~bad
        M[s], V[s], D[s] = m[s], v[s], d[s]
    return M, V, D


def block_posterior(fams, G, freqs, ibd, pos, *, core=None, PH=None, mate=None,
                    use_backup=False, half_window=50, ibd_threshold=0.999):
    """Recompute the core's imputation of one block, with its posterior variance.

    fams    SniparFamilies of the call
    G       (n_loc, b_ext) genotypes as the core sees them (int8, NAN_INT missing)
    freqs   (b_ext,) or (n_loc, b_ext) frequencies passed to the core
    ibd     the core's IBD dictionary; pos (b_ext,) positions
    core    slice of the block's own SNPs within b_ext (default all)
    PH      (n_loc, b_ext, 2) int8 phased haplotypes (NAN_INT missing) or None
    mate    None, (b_ext,) or (n_loc, b_ext) mate_freqs
    Returns (h, V, D), each (n_families, b_core) float64: h the core's per-parent value
    (imputed_par_gts), V and D on the parental-sum scale (0..4): S = 2h with no genotyped
    parent (or her call missing), S = g_p + h otherwise, and Var(S) = Var(h) there."""
    G = np.asarray(G)
    b_ext = G.shape[1]
    core = slice(0, b_ext) if core is None else core
    b = len(range(*core.indices(b_ext)))
    freqs = np.asarray(freqs, dtype=np.float64)
    st_all = fams.states(ibd, np.asarray(pos)[core])
    thr = float(np.float32(ibd_threshold))
    h = np.full((fams.n, b), np.nan)
    V = np.full((fams.n, b), np.nan)
    D = np.zeros((fams.n, b))
    Gc = G[:, core].astype(np.int16)
    for gr in fams.groups:
        k, kids, I, J = gr['k'], gr['kids'], gr['I'], gr['J']
        Fk = kids.shape[0]
        gk = Gc[kids]                                            # (F, k, b)
        mk = gk == NAN_INT
        g0 = np.where(mk, 0, gk)
        # one row (broadcast over the families) when the frequency is one per SNP
        fk = freqs[core][None, :] if freqs.ndim == 1 else freqs[kids][:, :, core].mean(1)
        fk32 = fk.astype(np.float32).astype(np.float64)
        st = st_all[gr['pid']] if I.size else np.zeros((Fk, 0, b), dtype=np.int8)
        gI, gJ = g0[:, I], g0[:, J]
        mI, mJ = mk[:, I], mk[:, J]
        both = ~mI & ~mJ
        in0, in1, in2 = both & (st == 0), both & (st == 1), both & (st == 2)
        if k == 1:
            selfs = [(~mk[:, :1], g0[:, :1], 0)]
        else:
            selfs = [(~mI & mJ, gI, I), (mI & ~mJ, gJ, J)]
        sflags = pflags = phk = None
        if PH is not None:
            phk = PH[kids][:, :, core]                            # (F, k, b, 2)
            if I.size:
                hk = PH[kids]                                     # (F, k, b_ext, 2)
                hI, hJ = hk[:, I], hk[:, J]                       # (F, P, b_ext, 2)
                sflags = np.stack([hap_ibd(hI[..., a], hJ[..., c], half_window, thr)
                                   for a, c in _HAPS], axis=2)[..., core]
        ph_sib = None
        if sflags is not None:
            ph_sib = (sflags, phk[:, I], phk[:, J])
        Ss, Vs, Ds = _sib_branch(gI, gJ, in0, in1, in2, [s[:2] for s in selfs], fk32, fk, g0, mk,
                                 use_backup, ph_sib)
        if not gr['single']:
            rows = gr['fam']
            h[rows], V[rows], D[rows] = Ss / 2.0, Vs, Ds
            continue
        prow = gr['parent']
        gp = Gc[prow]                                            # (F, b)
        pcall = gp != NAN_INT
        if mate is None:
            fm = np.full(fk.shape, np.nan)
        else:
            mate = np.asarray(mate, dtype=np.float64)
            fm = mate[core][None, :] if mate.ndim == 1 else mate[prow][:, core]
        fp = freqs[core][None, :] if freqs.ndim == 1 else freqs[prow][:, core]
        fm = np.where(np.isfinite(fm), fm, 2 * fk - fp)
        fm = np.clip(fm, 0.0, 1.0)
        ph_par = None
        if PH is not None:
            hp = PH[prow]                                        # (F, b_ext, 2)
            hk = PH[kids]
            pflags = np.stack([hap_ibd(hp[:, None, :, a], hk[..., c], half_window, thr)
                               for a, c in _HAPS], axis=2)[..., core]
            ph_par = (sflags if sflags is not None else np.zeros((Fk, 0, 4, b), dtype=bool),
                      pflags, phk, I, J)
        Mp, Vp, Dp = _par_branch(np.where(pcall, gp, NAN_INT), gI, gJ, in0, in1, in2, selfs,
                                 fm.astype(np.float32).astype(np.float64), fk, gk, mk,
                                 use_backup, ph_par)
        rows = gr['fam']
        h[rows] = np.where(pcall, Mp, Ss / 2.0)
        V[rows] = np.where(pcall, Vp, Vs)
        D[rows] = np.where(pcall, Dp, Ds)
    return h, V, D
