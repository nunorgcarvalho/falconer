"""
MESC step 2: mediated heritability (run_mesc.py --h2med), same estimator and outputs as
MESC (mesc/sumstats.py + mesc/regressions_mesc.py).

Where the time goes in MESC and what is done instead
----------------------------------------------------
The regression is  chi^2 ~ [baseline LD Scores | expression scores | 1]  with LDSC
weights and a 200-block jackknife.  The weights are computed from the *baseline* LD
Scores only, so they are the same for the main (cis-heritability-bin) model and for
every gene-set model, and all models share the response and the baseline + cis-bin
columns.  MESC nevertheless rebuilds and re-multiplies the whole weighted design
(~80 columns x ~1M SNPs) for every gene set.  Here the per-block cross-products of the
shared columns are computed once; a gene set only contributes the cross-products of
its own (few) columns with the shared ones -- "bordering" the shared matrices.  The
normal equations that are finally solved are the same ones MESC solves, so the result
is the same up to floating-point rounding; the cost per gene set drops from
O(n p^2) to O(n p k) with p ~ 80 shared columns and k = 3 gene-set columns.
"""
import copy
import os
import re

import numpy as np
import pandas as pd

from . import fastio
from . import regressions as reg
from . import sumstats as ss
from .util import TIMER

_N_CHR = 22


# --------------------------------------------------------------------------
# file reading (MESC conventions: all 22 chromosomes, column selection)
# --------------------------------------------------------------------------
def _header(fh):
    return pd.read_csv(fh, sep=r'\s+', nrows=0, compression=ss.get_compression(fh)).columns.tolist()


def sub_chr(s, chrom):
    """MESC's rule (unlike LDSC's): substitute the chromosome for '@'; without an '@'
    append it, preceded by a '.' unless the prefix already ends with one."""
    if '@' not in s:
        s += '@' if s[-1] == '.' else '.@'
    return s.replace('@', str(chrom))


def filter_columns(fh, fsuffix, args):
    '''Column selection of LD Score / expression score files (mesc.parse.filter_columns).'''
    cnames = [x for x in _header(fh) if x not in ['MAF', 'CM']][3:]
    if fsuffix == 'ldscore':
        if args.ref_ld_keep_annot:
            indices = [i for i, x in enumerate(cnames) if x in args.ref_ld_keep_annot.split(',')]
        elif args.ref_ld_remove_annot:
            indices = [i for i, x in enumerate(cnames) if x not in args.ref_ld_remove_annot.split(',')]
        else:
            indices = list(range(0, len(cnames)))
        cgroups = [None]
    elif fsuffix == 'expscore':
        cg = [re.sub('(Cis_herit_bin)(_?[0-9]+(L2)?$)', '\\1', x) for x in cnames]
        if args.exp_keep_annot:
            tokeep = ['Cis_herit_bin'] + ['{}_Cis_herit_bin'.format(x) for x in args.exp_keep_annot.split(',')]
            indices = [i for i, x in enumerate(cg) if x in tokeep]
        elif args.exp_remove_annot:
            # (MESC reads the list from --exp-keep-annot here, which is None: it fails)
            toremove = ['{}_Cis_herit_bin'.format(x) for x in args.exp_remove_annot.split(',')]
            indices = [i for i, x in enumerate(cg) if x not in toremove]
        else:
            indices = list(range(0, len(cnames)))
        cgroups = [cg[i] for i in indices]
    else:
        raise ValueError('This shouldnt happen')
    cnames = [cnames[i] for i in indices]
    return indices, cnames, cgroups


def _files(fh, suffix, num):
    if num is not None:
        s, _ = ss.which_compression(sub_chr(fh, 1) + suffix)
        return [sub_chr(fh, i) + suffix + s for i in range(1, num + 1)]
    s, _ = ss.which_compression(fh + suffix)
    return [fh + suffix + s]


def _read_cols(f, cols, with_pos):
    '''SNP ids (+ CHR, BP) and the float matrix of the named columns of one file.'''
    if fastio.available():
        sc = fastio.Scan(f)
        if sc.ok and 'SNP' in sc.names and all(c in sc.names for c in cols) and \
                (not with_pos or ('CHR' in sc.names and 'BP' in sc.names)):
            want = set(cols)
            kinds = [2 if c == 'SNP' else (3 if (with_pos and c in ('CHR', 'BP')) else (1 if c in want else 0))
                     for c in sc.names]
            ok, _, strings = sc.parse(kinds)
            if ok:
                order = [c for c in sc.names if c in want]
                vals = sc.values if order == list(cols) else sc.values[:, [order.index(c) for c in cols]]
                aux = None
                if with_pos:
                    an = [c for c in sc.names if c in ('CHR', 'BP')]
                    aux = (sc.aux[:, an.index('CHR')], sc.aux[:, an.index('BP')])
                return strings[0], aux, np.ascontiguousarray(vals)
    use = ['SNP'] + list(cols) + (['CHR', 'BP'] if with_pos else [])
    x = pd.read_csv(f, sep=r'\s+', na_values='.', usecols=use, compression=ss.get_compression(f))
    aux = (x['CHR'].to_numpy(), x['BP'].to_numpy()) if with_pos else None
    return x['SNP'].to_numpy(), aux, x[list(cols)].to_numpy(dtype=np.float64)


def read_ldscore(fh, fsuffix, args, num, nthreads):
    '''One LD Score fileset -> (snp, column names, values, column indices): sorted by
    (CHR, BP), first occurrence of each SNP kept.'''
    suffix = '.l2.ldscore'
    files = _files(fh, suffix, num)
    if fsuffix == 'weight':
        cols = [c for c in _header(files[0]) if c not in ('CHR', 'SNP', 'BP', 'MAF', 'CM')] \
            if set(['MAF', 'CM']) <= set(_header(files[0])) else \
            [c for c in _header(files[0]) if c not in ('CHR', 'SNP', 'BP')]
        indices = None
    else:
        indices, cols, _ = filter_columns(files[0], fsuffix, args)
    parts = ss._pmap(lambda f: _read_cols(f, cols, True), files, nthreads)
    snp = np.concatenate([p[0] for p in parts])
    chrom = np.concatenate([p[1][0] for p in parts])
    bp = np.concatenate([p[1][1] for p in parts])
    vals = np.concatenate([p[2] for p in parts]) if len(parts) > 1 else parts[0][2]
    order = np.lexsort((bp, chrom))
    if not np.array_equal(order, np.arange(len(order))):
        snp, vals = snp[order], vals[order]
    dup = pd.Series(snp).duplicated().to_numpy()
    if dup.any():
        snp, vals = snp[~dup], vals[~dup]
    return snp, cols, np.ascontiguousarray(vals), indices


def read_expscore(fh, cols, num, nthreads):
    '''Expression score columns across chromosomes (file order, first occurrence kept).'''
    parts = ss._pmap(lambda f: _read_cols(f, cols, False), _files(fh, '.expscore', num), nthreads)
    snp = np.concatenate([p[0] for p in parts])
    vals = np.concatenate([p[2] for p in parts]) if len(parts) > 1 else parts[0][2]
    dup = pd.Series(snp).duplicated().to_numpy()
    if dup.any():
        snp, vals = snp[~dup], vals[~dup]
    return snp, vals


def read_M(fh, indices, num):
    parsefunc = lambda y: [float(z) for z in open(y, 'r').readline().split()]  # noqa: E731
    suffix = '.l2.M_5_50'
    if num is not None:
        x = np.sum([parsefunc(sub_chr(fh, i) + suffix) for i in range(1, num + 1)], axis=0)
    else:
        x = parsefunc(fh + suffix)
    x = [x[i] for i in indices]
    return np.array(x).reshape((1, len(x)))


def read_G_and_ave_h2_cis(fh, g_indices, num):
    parsefunc = lambda y: [float(z) for z in open(y, 'r').readline().split()]  # noqa: E731
    if num is not None:
        all_G = [parsefunc(sub_chr(fh, i) + '.G') for i in range(1, num + 1)]
        G_annot = np.sum(all_G, axis=0)
        all_h2cis = [parsefunc(sub_chr(fh, i) + '.ave_h2cis') for i in range(1, num + 1)]
        h2_cis_annot = np.divide(np.sum(np.multiply(all_G, all_h2cis), axis=0), G_annot,
                                 out=np.zeros_like(G_annot), where=G_annot != 0)
    else:
        G_annot = np.array(parsefunc(fh + '.G'))
        h2_cis_annot = np.array(parsefunc(fh + '.ave_h2cis'))
    G_annot = G_annot[g_indices]
    h2_cis_annot = h2_cis_annot[g_indices]
    return G_annot.reshape((1, len(G_annot))), h2_cis_annot.reshape((1, len(h2_cis_annot)))


def g_annot_overlap(fh, col_idx, num, nthreads):
    '''gannot' gannot over the selected gene-annotation columns, and the number of genes.'''
    def one(f):
        hdr = _header(f)
        df = pd.read_csv(f, sep=r'\s+', na_values='.', usecols=[hdr[i] for i in col_idx],
                         compression=ss.get_compression(f))
        A = df[[hdr[i] for i in col_idx]].to_numpy(dtype=np.float64)
        return np.dot(A.T, A), len(A)
    res = ss._pmap(one, _files(fh, '.gannot', num), nthreads)
    return sum(r[0] for r in res), sum(r[1] for r in res)


# --------------------------------------------------------------------------
# the regression
# --------------------------------------------------------------------------
class H2med(object):
    '''MESC.__init__ / H2med of mesc/regressions_mesc.py, given the per-block
    cross-products of the weighted design [baseline LD | expression scores | 1].'''

    def __init__(self, xty, xtx, separators, Nbar, M, G, ave_h2_cis, n_only_annot, n_blocks, y):
        self.n_only_annot = n_only_annot
        self.n_g_annot = G.shape[1]
        self.n_annot = n_only_annot + self.n_g_annot
        self.n_blocks = n_blocks
        n_a, n_o = self.n_annot, n_only_annot
        M_tot = float(np.sum(M))
        G_tot = float(np.sum(G))
        G_mult = np.multiply(G, ave_h2_cis).reshape((1, self.n_g_annot))
        M_combined = np.hstack((M, G_mult)).reshape((1, n_a))
        jknife = reg.jknife_from_blocks(xty, xtx, separators)
        self.coef = jknife.est[0, 0:n_a] / Nbar
        self.coef_cov = jknife.jknife_cov[0:n_a, 0:n_a] / Nbar ** 2
        self.coef_se = np.sqrt(np.diag(self.coef_cov))
        self.coef_dir, self.coef_dir_cov, self.coef_dir_se = self.coef[:n_o], self.coef_cov[:n_o, :n_o], self.coef_se[:n_o]
        self.coef_g, self.coef_g_cov, self.coef_g_se = self.coef[n_o:], self.coef_cov[n_o:, n_o:], self.coef_se[n_o:]
        self.cat = np.multiply(M_combined, self.coef)
        self.cat_cov = np.multiply(np.dot(M_combined.T, M_combined), self.coef_cov)
        self.cat_se = np.sqrt(np.diag(self.cat_cov))
        self.cat_dir, self.cat_dir_cov, self.cat_dir_se = self.cat[:, :n_o], self.cat_cov[:n_o, :n_o], self.cat_se[:n_o]
        self.cat_g, self.cat_g_cov, self.cat_g_se = self.cat[:, n_o:], self.cat_cov[n_o:, n_o:], self.cat_se[n_o:]
        self.tot, self.tot_cov, self.tot_se = self._tot(self.cat, self.cat_cov)
        self.tot_dir, self.tot_dir_cov, self.tot_dir_se = self._tot(self.cat_dir, self.cat_dir_cov)
        self.tot_g, self.tot_g_cov, self.tot_g_se = self._tot(self.cat_g, self.cat_g_cov)
        self.prop, self.prop_cov, self.prop_se = self._prop(jknife, M_combined, Nbar, self.cat, self.tot, n_a)
        self.prop_dir, self.prop_dir_cov, self.prop_dir_se = self._prop(jknife, M, Nbar, self.cat_dir, self.tot_dir, n_o)
        self.prop_g, self.prop_g_cov, self.prop_g_se = self._prop(jknife, G_mult, Nbar, self.cat_g, self.tot_g, n_o, g_annot=True)
        self.tot_dir_prop, self.tot_dir_prop_cov, self.tot_dir_prop_se = self._tot(self.prop[:, :n_o], self.prop_cov[:n_o, :n_o])
        self.tot_g_prop, self.tot_g_prop_cov, self.tot_g_prop_se = self._tot(self.prop[:, n_o:], self.prop_cov[n_o:, n_o:])
        self.intercept, self.intercept_se = jknife.est[0, n_a], jknife.jknife_se[0, n_a]
        self.jknife = jknife
        self.M = M
        self.mean_chisq = np.mean(y)
        self.lambda_gc = np.median(y) / 0.4549

    @staticmethod
    def _tot(cat, cat_cov):
        tot = np.sum(cat)
        tot_cov = np.sum(cat_cov)
        tot_se = 0 if tot_cov < 0 else np.sqrt(tot_cov)
        return tot, tot_cov, tot_se

    def _prop(self, jknife, M, Nbar, cat, tot, n_annot, g_annot=False):
        n_blocks = jknife.delete_values.shape[0]
        if g_annot:
            numer = np.multiply(M, jknife.delete_values[:, n_annot:self.n_annot]) / Nbar
            denom = np.sum(numer, axis=1).reshape((n_blocks, 1))
            denom = np.dot(denom, np.ones((1, self.n_annot - n_annot)))
        else:
            numer = np.multiply(M, jknife.delete_values[:, 0:n_annot]) / Nbar
            denom = np.sum(numer, axis=1).reshape((n_blocks, 1))
            denom = np.dot(denom, np.ones((1, n_annot)))
        est, _, _, jse, jcov = reg.ratio_jackknife(cat / tot, numer, denom)
        return est, jcov, jse

    @staticmethod
    def _enrichment(M, M_tot, prop, prop_se):
        M_prop = M / M_tot
        return np.divide(prop, M_prop), np.divide(prop_se, M_prop), M_prop

    def g_overlap_output(self, category_names, g_overlap_matrix, G_annot, G_tot, ave_h2_cis_annot, g_groups):
        '''Per gene category results table (H2med._g_overlap_output).'''
        from scipy.stats import t as tdist
        one_d = lambda x: np.array(x).reshape(np.prod(x.shape))  # noqa: E731
        coef_g, coef_g_se = self.coef_g, self.coef_g_se
        g_groups = pd.Series(g_groups, dtype='category')
        cats = g_groups.cat.categories
        category_names = np.append(category_names, cats[cats != 'Cis_herit_bin'])
        cis_indices = [i for i, x in enumerate(g_groups == 'Cis_herit_bin') if x]
        n_g = self.n_g_annot
        prop_mat = np.zeros([n_g, n_g])
        for i in range(n_g):
            prop_mat[i, :] = g_overlap_matrix[i, :] / G_annot
        hsq = np.dot(prop_mat, self.cat_g.T).reshape((1, n_g))
        hsq_cov = np.dot(np.dot(prop_mat, self.cat_g_cov), prop_mat.T)
        hsq_se = np.sqrt(np.maximum(0, np.diag(hsq_cov))).reshape((1, n_g))
        hsq_overlap = np.dot(prop_mat, self.prop_g.T).reshape((1, n_g))
        hsq_overlap_cov = np.dot(np.dot(prop_mat, self.prop_g_cov), prop_mat.T)
        hsq_overlap_se = np.sqrt(np.maximum(0, np.diag(hsq_overlap_cov))).reshape((1, n_g))
        per_tot_herit = self.tot_g / G_tot
        per_tot_herit_cov = self.tot_g_cov / np.square(G_tot)
        g_enr, g_enr_se, _ = self._enrichment(G_annot, G_tot, hsq_overlap, hsq_overlap_se)
        diff_mat = np.zeros([n_g, n_g])
        for i in range(n_g):
            if not G_tot == G_annot[0, i]:
                diff_mat[i, :] = g_overlap_matrix[i, :] / (G_annot * G_annot[0, i]) - 1.0 / G_tot
        diff_est = np.dot(diff_mat, self.cat_g.T).T
        diff_cov = np.dot(np.dot(diff_mat, self.cat_g_cov), diff_mat.T)
        diff_se = np.sqrt(np.diag(diff_cov))
        diff_p = ['NA' if diff_se[i] == 0 else 2 * tdist.sf(abs(diff_est[0, i] / diff_se[i]), self.n_blocks)
                  for i in range(n_g)]
        for i in cats:
            if i == 'Cis_herit_bin':
                continue
            ti = [j for j, x in enumerate(g_groups == i) if x]
            lo, hi = min(ti), max(ti) + 1
            temp_G = np.sum(G_annot[:, ti])
            temp_ave = np.sum(np.multiply(G_annot[:, ti], ave_h2_cis_annot[:, ti])) / temp_G
            G_annot = np.c_[G_annot, temp_G]
            ave_h2_cis_annot = np.c_[ave_h2_cis_annot, temp_ave]
            tc, _, tc_se = self._tot(coef_g[ti], self.coef_g_cov[lo:hi, lo:hi])
            coef_g = np.append(coef_g, tc)
            coef_g_se = np.append(coef_g_se, tc_se)
            c_ov, _, c_ov_se = self._tot(hsq_overlap[:, ti], hsq_overlap_cov[lo:hi, lo:hi])
            hsq_overlap = np.c_[hsq_overlap, c_ov]
            hsq_overlap_se = np.c_[hsq_overlap_se, c_ov_se]
            c_hsq, _, c_hsq_se = self._tot(hsq[:, ti], hsq_cov[lo:hi, lo:hi])
            hsq = np.c_[hsq, c_hsq]
            hsq_se = np.c_[hsq_se, c_hsq_se]
            c_per, c_per_se = c_hsq / temp_G, c_hsq_se / temp_G
            c_enr, c_enr_se, _ = self._enrichment(temp_G, G_tot, c_ov, c_ov_se)
            g_enr = np.c_[g_enr, c_enr]
            g_enr_se = np.c_[g_enr_se, c_enr_se]
            d_est = c_per - per_tot_herit
            d_se = np.sqrt(np.maximum(0, np.square(c_per_se) + per_tot_herit_cov - 2.0 / (temp_G * G_tot) *
                                      np.sum(hsq_cov[lo:hi, min(cis_indices):max(cis_indices) + 1])))
            diff_p.append(2 * tdist.sf(abs(d_est / d_se), self.n_blocks))
        return pd.DataFrame({
            'Gene_category': category_names,
            'Num_genes': one_d(G_annot),
            'Prop_genes': one_d(G_annot / G_tot),
            'Ave_h2cis': one_d(ave_h2_cis_annot),
            'h2med': one_d(hsq),
            'SE(h2med)': one_d(hsq_se),
            'h2med_over_h2med(tot)': one_d(hsq_overlap),
            'SE(h2med_over_h2med(tot))': one_d(hsq_overlap_se),
            'h2med_enrichment': one_d(g_enr),
            'SE(h2med_enrichment)': one_d(g_enr_se),
            'h2med_enrichment_pvalue': diff_p,
            'Coefficient': one_d(coef_g),
            'SE(Coefficient)': one_d(coef_g_se),
        }, columns=['Gene_category', 'Num_genes', 'Prop_genes', 'Ave_h2cis', 'h2med', 'SE(h2med)',
                    'h2med_over_h2med(tot)', 'SE(h2med_over_h2med(tot))', 'h2med_enrichment',
                    'SE(h2med_enrichment)', 'h2med_enrichment_pvalue', 'Coefficient', 'SE(Coefficient)'])


class Design(object):
    '''The weighted regression of one trait, kept as per-block cross-products.

    base: the shared columns [baseline LD Scores | cis-bin expression scores]; the
    intercept is the last column of every model.  `border(Z)` returns the cross-products
    needed to add columns Z to the shared model.'''

    def __init__(self, y, ref_ld, w, N, M, n_blocks):
        n = len(y)
        M_tot = float(np.sum(M))
        x_tot = np.sum(ref_ld, axis=1)
        with np.errstate(divide='raise', invalid='raise'):
            tot_agg = M_tot * (np.mean(y) - 1) / np.mean(np.multiply(x_tot, N))
            initial_w = reg.hsq_weights(x_tot, w, N, M_tot, tot_agg, 1)
            self.Nbar = np.mean(N)
            self.wn = reg._wnorm(np.sqrt(initial_w))
        self.rs = (N / self.Nbar) * self.wn      # row scale of the LD / expression score columns
        self.yw = y * self.wn
        self.y = y
        self.N = N
        self.sep = reg.get_separators(n, n_blocks)
        self.n_blocks = n_blocks

    def _scaled(self, parts, a, b):
        '''rows a:b of [parts...] * N/Nbar * wn (same operation order as MESC).'''
        k = sum(p.shape[1] for p in parts)
        xb = np.empty((b - a, k))
        c = 0
        for p in parts:
            xb[:, c:c + p.shape[1]] = p[a:b]
            c += p.shape[1]
        np.multiply(self.N[a:b, None], xb, out=xb)
        xb /= self.Nbar
        xb *= self.wn[a:b, None]
        return xb

    def base(self, parts):
        '''Cross-products of the shared columns (+ intercept): (xty, xtx) per block.'''
        self.parts = parts
        p = sum(q.shape[1] for q in parts) + 1
        nb = len(self.sep) - 1
        xtx = np.zeros((nb, p, p))
        xty = np.zeros((nb, p))
        for i in range(nb):
            a, b = self.sep[i], self.sep[i + 1]
            xb = np.empty((b - a, p))
            xb[:, :p - 1] = self._scaled(parts, a, b)
            xb[:, p - 1] = self.wn[a:b]
            xty[i] = np.dot(xb.T, self.yw[a:b])
            xtx[i] = np.dot(xb.T, xb)
        self.xty, self.xtx = xty, xtx
        return xty, xtx

    def border(self, Z):
        '''For extra columns Z (n x q): Z'y (nb, q), Z'[shared] (nb, q, p), Z'Z (nb, q, q).'''
        p = self.xtx.shape[1]
        q = Z.shape[1]
        nb = len(self.sep) - 1
        zy = np.zeros((nb, q))
        zx = np.zeros((nb, q, p))
        zz = np.zeros((nb, q, q))
        for i in range(nb):
            a, b = self.sep[i], self.sep[i + 1]
            xb = np.empty((b - a, p))
            xb[:, :p - 1] = self._scaled(self.parts, a, b)
            xb[:, p - 1] = self.wn[a:b]
            zb = self._scaled([Z], a, b)
            zy[i] = np.dot(zb.T, self.yw[a:b])
            zx[i] = np.dot(zb.T, xb)
            zz[i] = np.dot(zb.T, zb)
        return zy, zx, zz

    def bordered(self, zy, zx, zz, cols):
        '''Normal equations of the model [shared (w/o intercept) | Z[:, cols] | intercept].'''
        p = self.xtx.shape[1]
        q = len(cols)
        nb = self.xtx.shape[0]
        ix = np.arange(p - 1)
        xtx = np.empty((nb, p + q, p + q))
        xty = np.empty((nb, p + q))
        # shared block (without its intercept), gene-set block, intercept
        xtx[:, :p - 1, :p - 1] = self.xtx[:, :p - 1, :p - 1]
        xtx[:, :p - 1, p + q - 1] = self.xtx[:, :p - 1, p - 1]
        xtx[:, p + q - 1, :p - 1] = self.xtx[:, p - 1, :p - 1]
        xtx[:, p + q - 1, p + q - 1] = self.xtx[:, p - 1, p - 1]
        zxc = zx[:, cols, :]
        xtx[:, p - 1:p - 1 + q, :p - 1] = zxc[:, :, ix]
        xtx[:, :p - 1, p - 1:p - 1 + q] = np.transpose(zxc[:, :, ix], (0, 2, 1))
        xtx[:, p - 1:p - 1 + q, p + q - 1] = zxc[:, :, p - 1]
        xtx[:, p + q - 1, p - 1:p - 1 + q] = zxc[:, :, p - 1]
        xtx[:, p - 1:p - 1 + q, p - 1:p - 1 + q] = zz[:, cols][:, :, cols]
        xty[:, :p - 1] = self.xty[:, :p - 1]
        xty[:, p - 1:p - 1 + q] = zy[:, cols]
        xty[:, p + q - 1] = self.xty[:, p - 1]
        return xty, xtx


# --------------------------------------------------------------------------
# orchestration (mesc/sumstats.py: estimate_h2med)
# --------------------------------------------------------------------------
def estimate_h2med(args, log):
    args = copy.deepcopy(args)
    nthreads = max(1, getattr(args, 'n_threads', 1) or 1)
    num = _N_CHR
    # summary statistics
    log.log('Reading summary statistics from {S} ...'.format(S=args.h2med))
    x = ss._read_sumstats(args.h2med, False)
    keep = ~x['na']
    log.log('Read summary statistics for {N} SNPs.'.format(N=int(keep.sum())))
    if 'tok' in x:
        raise RuntimeError('internal: unexpected raw tokens')
    snp_s = x['SNP'][keep]
    Z_s, N_s = x['Z'][keep], x['N'][keep]
    dup = pd.Series(snp_s).duplicated().to_numpy()
    if dup.any():
        log.log('Dropped {M} SNPs with duplicated rs numbers.'.format(M=int(dup.sum())))
        snp_s, Z_s, N_s = snp_s[~dup], Z_s[~dup], N_s[~dup]
    # baseline LD Scores
    flist = ss._splitp(args.ref_ld) if args.ref_ld else ss._splitp(args.ref_ld_chr)
    rnum = None if args.ref_ld else num
    log.log('Reading LD Scores from {F} ...'.format(
        F=args.ref_ld if args.ref_ld else sub_chr(args.ref_ld_chr, '[1-22]')))
    with TIMER('read LD scores'):
        snp0, names, blocks, ref_indices = None, [], [], []
        for i, fh in enumerate(flist):
            snp, cols, vals, idx = read_ldscore(fh, 'ldscore', args, rnum, nthreads)
            if i == 0:
                snp0 = snp
            elif len(snp) != len(snp0) or not (snp == snp0).all():
                raise ValueError('LD Scores for concatenation must have identical SNP columns.')
            names += [c + '_' + str(i) for c in cols]
            blocks.append(vals)
            ref_indices.append(idx)
        ref_all = blocks[0] if len(blocks) == 1 else np.hstack(blocks)
    log.log('Read LD Scores for {N} SNPs.'.format(N=len(snp0)))
    # expression score header, M, G
    exp_fh = args.exp_chr if args.exp_chr else args.exp
    enum_ = num if args.exp_chr else None
    g_indices, g_ld_cnames, g_groups = filter_columns(_files(exp_fh, '.expscore', enum_)[0], 'expscore', args)
    n_annot = len(names)
    try:
        M_annot = np.hstack([read_M(flist[i], ref_indices[i], rnum) for i in range(len(flist))]).reshape((1, n_annot))
    except ValueError as e:
        raise ValueError('# terms in --M must match # of LD Scores in --ref-ld.\n' + str(e.args))
    G_annot, ave_h2_cis_annot = read_G_and_ave_h2_cis(exp_fh, g_indices, enum_)
    # zero-variance LD Scores
    const = ref_all.min(axis=0) == ref_all.max(axis=0)
    ii = np.zeros(n_annot, dtype=bool)
    for k in np.nonzero(const)[0]:
        ii[k] = pd.Series(ref_all[:, k]).var() == 0
    if ii.all():
        raise ValueError('All LD Scores have zero variance.')
    log.log('Removing partitioned LD Scores with zero variance.')
    if ii.any():
        ref_all = np.ascontiguousarray(ref_all[:, ~ii])
        M_annot = M_annot[:, ~ii]
        names = [c for c, d in zip(names, ii) if not d]
    # weights
    if (args.w_ld and ',' in args.w_ld) or (args.w_ld_chr and ',' in args.w_ld_chr):
        raise ValueError('--w-ld must point to a single fileset (no commas allowed).')
    log.log('Reading regression weight LD Scores from {F} ...'.format(
        F=args.w_ld if args.w_ld else sub_chr(args.w_ld_chr, '[1-22]')))
    wsnp, wcols, wvals, _ = read_ldscore(args.w_ld if args.w_ld else args.w_ld_chr, 'weight', args,
                                         None if args.w_ld else num, nthreads)
    if len(wcols) != 1:
        raise ValueError('--w-ld may only have one LD Score column.')
    log.log('Read regression weight LD Scores for {N} SNPs.'.format(N=len(wsnp)))
    # merges (inner joins that keep the order of the LD Score file)
    msg = 'After merging GWAS summary statistics with {F}, {N} SNPs remain.'
    si = pd.Index(snp_s).get_indexer(snp0)
    rows = np.nonzero(si >= 0)[0]
    if len(rows) == 0:
        raise ValueError(msg.format(N=0, F='LD scores'))
    log.log(msg.format(N=len(rows), F='LD scores'))
    wi = pd.Index(wsnp).get_indexer(snp0[rows])
    rows = rows[wi >= 0]
    wi = wi[wi >= 0]
    if len(rows) == 0:
        raise ValueError(msg.format(N=0, F='LD weights'))
    log.log(msg.format(N=len(rows), F='LD weights'))
    from falconer import sumstats as _gss
    note = _gss.overlap_note(len(rows), int((pd.Index(snp0).get_indexer(wsnp) >= 0).sum()), '', 'regression SNPs')
    if note:
        log.log(note)
    # cis-heritability-bin expression scores
    g_list = np.array(g_groups)
    cis_indices = [i for i, g in enumerate(g_groups) if g == 'Cis_herit_bin']
    cis_names = [g_ld_cnames[i] for i in cis_indices]
    log.log('Reading expression scores from {F} ...'.format(
        F=args.exp if args.exp else sub_chr(args.exp_chr, '[1-22]')))
    # the first batch of gene-set columns is read in the same pass over the files
    cats = pd.Series(g_groups, dtype='category').cat.categories
    remaining = [c for c in cats if c != 'Cis_herit_bin']
    first_idx = np.where(np.isin(g_list, remaining[:args.batch_size]))[0].tolist()
    first_names = [g_ld_cnames[k] for k in first_idx]
    with TIMER('read expression scores'):
        esnp, evals = read_expscore(exp_fh, cis_names + first_names, enum_, nthreads)
    first_cache = (esnp, evals[:, len(cis_names):]) if first_names else None
    evals = evals[:, :len(cis_names)]
    log.log('Read expression scores for {N} SNPs.'.format(N=len(esnp)))
    eidx_all = pd.Index(esnp)
    ei = eidx_all.get_indexer(snp0[rows])
    ok = ei >= 0
    rows, wi, ei = rows[ok], wi[ok], ei[ok]
    if len(rows) == 0:
        raise ValueError(msg.format(N=0, F='expression scores'))
    log.log(msg.format(N=len(rows), F='expression scores'))
    if len(rows) < 200000:
        log.log('WARNING: number of SNPs less than 200k; this is almost always bad.')
    snp_f = snp0[rows]
    Z = Z_s[si[rows]]
    N = N_s[si[rows]]
    n_snp = len(rows)
    n_blocks = min(n_snp, 200)
    chisq_max = args.chisq_max
    if args.chisq_max is None:
        chisq_max = max(0.001 * N.max(), 80)
    chisq = Z ** 2
    ii = chisq < chisq_max
    log.log('Removed {M} SNPs with chi^2 > {C} ({N} SNPs remain)'.format(
        C=chisq_max, N=np.sum(ii), M=n_snp - np.sum(ii)))
    rows, wi, ei, snp_f, N, chisq = rows[ii], wi[ii], ei[ii], snp_f[ii], N[ii], chisq[ii]
    ref_ld = np.ascontiguousarray(ref_all[rows])
    del ref_all
    w = wvals[wi, 0]
    cis_ld = np.ascontiguousarray(evals[ei])
    del evals

    with TIMER('shared cross-products'):
        D = Design(chisq, ref_ld, w, N, M_annot, n_blocks)
        xty, xtx = D.base([ref_ld, cis_ld])
    n_o = ref_ld.shape[1]
    cis_G = G_annot[:, cis_indices]
    cis_ave = ave_h2_cis_annot[:, cis_indices]
    with np.errstate(divide='raise', invalid='raise'):
        cis_hsq = H2med(xty, xtx, D.sep, D.Nbar, M_annot, cis_G, cis_ave, n_o, n_blocks, chisq)
    cis_groups = g_list[cis_indices]
    cis_gcol = (np.array(g_indices)[cis_indices] + 1).tolist()
    log.log('Reading annot matrix from {F} ...'.format(
        F=args.exp if args.exp else sub_chr(args.exp_chr, '[1-22]')))
    cis_overlap, G_tot = g_annot_overlap(exp_fh, cis_gcol, enum_, nthreads)
    cis_results = cis_hsq.g_overlap_output(cis_groups.tolist(), cis_overlap, cis_G, G_tot, cis_ave, cis_groups)
    cis_results['Gene_category'] = ['h2cis_bin_{}'.format(i + 1) for i in range(cis_results.shape[0])]
    frames = [cis_results]

    if len(remaining) > 0:
        total = len(remaining)
        for i in range(0, total, args.batch_size):
            log.log('Analyzing gene sets {} to {} (out of {} total)'.format(
                i + 1, min(total, i + args.batch_size), total))
            gsets = remaining[i:i + args.batch_size]
            temp_indices = np.where(np.isin(g_list, gsets))[0].tolist()
            temp_names = [g_ld_cnames[k] for k in temp_indices]
            if i == 0 and first_cache is not None:
                tsnp, tvals = first_cache
                first_cache = None
            else:
                with TIMER('read expression scores'):
                    tsnp, tvals = read_expscore(exp_fh, temp_names, enum_, nthreads)
            ti = pd.Index(tsnp).get_indexer(snp_f)
            if (ti < 0).any():
                raise ValueError('gene-set expression scores are missing SNPs of the main model')
            Zg = np.ascontiguousarray(tvals[ti])
            del tvals
            temp_gcol = (np.array(g_indices)[temp_indices] + 1).tolist()
            t_overlap, _ = g_annot_overlap(exp_fh, cis_gcol + temp_gcol, enum_, nthreads)
            temp_g_list = g_list[cis_indices + temp_indices]
            with TIMER('gene-set cross-products'):
                zy, zx, zz = D.border(Zg)      # all gene sets of the batch in one pass
            pos = {k: j for j, k in enumerate(temp_indices)}
            with TIMER('gene-set solves'):
                for j in gsets:
                    t_indices = np.where(g_list == j)[0].tolist()
                    sub = np.where(np.isin(temp_g_list, ['Cis_herit_bin', j]))[0].tolist()
                    t_G = G_annot[:, cis_indices + t_indices]
                    if 0 in t_G:
                        continue
                    t_ave = ave_h2_cis_annot[:, cis_indices + t_indices]
                    t_groups = g_list[cis_indices + t_indices]
                    bxty, bxtx = D.bordered(zy, zx, zz, [pos[k] for k in t_indices])
                    with np.errstate(divide='raise', invalid='raise'):
                        h = H2med(bxty, bxtx, D.sep, D.Nbar, M_annot, t_G, t_ave, n_o, n_blocks, chisq)
                    res = h.g_overlap_output(t_groups.tolist(), t_overlap[np.ix_(sub, sub)], t_G, G_tot,
                                             t_ave, t_groups)
                    res = res.iloc[-1:, :].copy()
                    res['Gene_category'] = re.sub('_Cis_herit_bin', '', res['Gene_category'].values[0])
                    frames.append(res)
    cis_results = pd.concat(frames)
    df_all = pd.DataFrame({
        'Quantity': ['h2med', 'h2nonmed', 'h2'],
        'Estimate': np.array([cis_hsq.tot_g, cis_hsq.tot_dir, cis_hsq.tot]),
        'SE(Estimate)': np.array([cis_hsq.tot_g_se, cis_hsq.tot_dir_se, cis_hsq.tot_se]),
        'Estimate_over_h2': np.array([cis_hsq.tot_g_prop, cis_hsq.tot_dir_prop, 1]),
        'SE(Estimate_over_h2)': np.array([cis_hsq.tot_g_prop_se, cis_hsq.tot_dir_prop_se, 0])
    }, columns=['Quantity', 'Estimate', 'SE(Estimate)', 'Estimate_over_h2', 'SE(Estimate_over_h2)'])
    cis_results = cis_results.fillna('NA')
    df_all = df_all.fillna('NA')
    cis_results.to_csv(args.out + '.categories.h2med', sep='\t', index=False)
    df_all.to_csv(args.out + '.all.h2med', sep='\t', index=False)
    return cis_hsq
