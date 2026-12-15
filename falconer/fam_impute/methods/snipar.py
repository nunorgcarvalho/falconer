"""`snipar`: parental imputation by snipar's sibling/parent model, through the in-memory API of the
user's fork (design 5.5).

snipar infers the IBD state of full sibs along the genome (or takes it from segments) and, with
the sibs' genotypes, the genotyped parent's (if any), the allele frequency and Mendel's rules,
returns the expected genotype of the parents that are not genotyped.  The method is nonlinear in
the genotypes, so it is a block method: the engine decodes SNP blocks of the rows involved and
this module calls `snipar.imputation.arrays.impute_arrays` on each.

Install.  The module that the method needs, `snipar.imputation.arrays`, exists only in the fork,
https://github.com/nunorgcarvalho/snipar, branch `arrays`; upstream snipar does not have it:

    pip install "snipar @ git+https://github.com/nunorgcarvalho/snipar@460b8847030f7bdf01f1f68b9260f33fe2556250"

(the Falconer extra `snipar` is the same pinned install; the commit is the head of the fork's
`arrays` branch, with `mate_freqs`).  The import is lazy, at the start
of a run that uses the method, and checks for that module specifically.

Coverage (per proband, from the family graph, both parents known):
  * one parent genotyped and the other not: covered;
  * no parent genotyped and at least two genotyped full sibs (nodes: an MZ twin group is one
    node, represented by its smallest row): covered;
  * a family with more than one genotyped child (the sibships, and one-parent families with
    sibs) is covered only when the run gives IBD (`ibd=` segments or 'infer'), as the fork
    requires; without it those probands are left to the next method;
  * both parents genotyped, or one child and no genotyped parent: not covered.

Per-SNP semantics (design 5.5; verified on the fork by test_single_parent_missing_call_...).
With `h` the fork's `imputed_par_gts` (per-parent scale, 0..2), `g_p` the genotyped parent:
  * no parent genotyped:                     S = 2 h                (h is the mean parent E[T])
  * one parent genotyped, call present:      S = g_p + h            (h is the missing parent)
  * one parent genotyped, her call missing:  S = 2 h                (the core's offspring-only
                                              branch returns the mean parent, not the missing one)
S is the parental sum on 0..4, A1 counted (Falconer's dosages go in, no flip).  NaN where the
core does not impute (no IBD at the SNP and no backup).  `theta`, `theta_perp` and `tau2` are
NaN: a nonlinear estimator has no closed form; `pcov` holds each target's posterior variance
averaged over SNPs (parameter `pcov`).

Per-parent values (`per_parent=True`): the genotyped parent's own call (the mean parent where
her call is missing), and `h` for the other; with no genotyped parent both are `h`.

One target per family (a couple of the graph, target id 'c<couple>'), shared by all its probands.
All genotyped sibs of a covered couple enter the call, probands or not.

Run inputs (`impute(...)` keywords):
  ibd     None; segments, as arrays or a DataFrame/dict, (row1, row2, chrom, start_bp, end_bp,
          state) with genotype rows and the chromosome labels of `chrom` (ignored when the run
          has no `chrom`); or 'infer' (snipar's HMM, `infer_ibd_arrays`, per chromosome; needs
          `cm`, reads every sib row's genotypes over the chromosome at once)
  phased  (n_rows, m, 2) haplotypes (0/1, A1 counted), NaN or negative = missing, indexed like
          the genotypes (an ndarray or np.memmap); used for the haplotype-level imputation unless
          the key says `phased=false`
  chrom, pos, cm  per SNP of geno (a Bed supplies chrom and pos from its .bim); `pos` is in the
          coordinates of the IBD segments; without `pos`, SNP j is at position j + 1
Parameters (`snipar:backup=true,phased=false,half_window=30`):
  backup        the core's backup imputation where IBD is uninformative (default False,
                decision 5); NaN SNPs then stay NaN for the cascade to fill
  phased        use the run's phased input (default True)
  half_window   haplotype IBD window (default 50); the engine decodes this many SNPs of
                context on each side of a block, so results do not depend on `block_snps`
  ibd_threshold the core's haplotype-IBD threshold (default 0.999)
  pcov          each target's posterior variance in the result's `pcov` (default True; the
                SNP average of the per-cell variance, `_snipar_pcov`, explainer "Posterior
                variance"); false skips the recomputation it needs
  mate_freqs    array, not a string: (m,) frequency of the missing parent in one-parent
                families, one entry per SNP of geno (NaN falls back to the core's default
                formula, which for pooled frequencies is the pooled frequency itself)
The frequencies are the run's mean model (pooled, in-sample or `freq=`).  The result's
diagnostics[<label>] holds the core's per-SNP statistics (`ratio_ibd0` is approximate with more
than one thread; the imputed values are deterministic).

`snipar_pc` (end of this module) is the same core on PC frequencies (task FI-8).  In a cascade
(`best`) the SNPs this method leaves NaN are filled by the next method that covers the proband
(`fill_nan`; see the engine and `best`).

Limitations.  A genotyped parent who is an MZ group is represented by her smallest row.  A
parent with children by several partners is one row in several families (mate_freqs is one
value per SNP).  The per-SNP `n_obs_alleles` is not returned.
"""
import importlib
import importlib.util

import numpy as np

from .._registry import Method, register

_FORK = 'https://github.com/nunorgcarvalho/snipar'
# pinned to a commit of the fork's `arrays` branch (head at the time of FI-11, with mate_freqs), so
# installs are reproducible; the same pin is the `snipar` extra in pyproject.toml
_FORK_COMMIT = '460b8847030f7bdf01f1f68b9260f33fe2556250'
_INSTALL = 'pip install "snipar @ git+%s@%s"' % (_FORK, _FORK_COMMIT)
_SIB, _ONE = 1, 2                                  # family kinds of `_classify`
_DIAG = ('ratio_ibd0', 'mendelian_error_ratio', 'estimated_genotyping_error',
         'sib_ratio_backup', 'parent_ratio_backup')


def _import_fork():
    """snipar.imputation.arrays, or an ImportError that names the fork."""
    try:
        arrays = importlib.import_module('snipar.imputation.arrays')
    except ImportError as e:
        if importlib.util.find_spec('snipar') is not None:
            what = ('the installed snipar has no snipar.imputation.arrays (upstream snipar '
                    'does not have it; it is only in the fork)')
        else:
            what = 'snipar is not installed'
        raise ImportError("the 'snipar' method needs the in-memory API of the snipar fork "
                          "(module snipar.imputation.arrays, branch 'arrays' of %s): %s. "
                          "Install it with: %s  [original error: %s]"
                          % (_FORK, what, _INSTALL, e)) from e
    return arrays


def _bool(s):
    v = str(s).strip().lower()
    if v in ('1', 'true', 'yes', 'on'):
        return True
    if v in ('0', 'false', 'no', 'off'):
        return False
    raise ValueError('expected true or false, got %r' % (s,))


def _ibd_kind(ibd):
    """What kind of IBD input `ibd` is: None, 'infer', 'states' (snipar's IBD state table in
    bp: row1, row2, chrom, start_bp, end_bp, state, or a 6-tuple), 'segments' (haplotype-level
    segments in cM, the transmission method's input: a SegmentIndex or a table with start_cm,
    end_cm), or 'unknown'.  A cascade uses it to skip the members that cannot read the run's
    IBD (`best`: transmission reads segments, snipar and snipar_rel read states)."""
    if ibd is None:
        return None
    if isinstance(ibd, str):
        return 'infer' if ibd == 'infer' else 'unknown'
    if type(ibd).__name__ == 'SegmentIndex':
        return 'segments'
    cols = (list(ibd.columns) if hasattr(ibd, 'columns')
            else list(ibd.keys()) if isinstance(ibd, dict) else None)
    if cols is None:
        return 'states' if isinstance(ibd, (tuple, list)) and len(ibd) == 6 else 'unknown'
    if 'start_cm' in cols and 'end_cm' in cols:
        return 'segments'
    if 'start_bp' in cols and 'end_bp' in cols and 'state' in cols:
        return 'states'
    return 'unknown'


def _array_only(s):
    raise ValueError("mate_freqs takes an array, not a string: build the method as "
                     "Snipar('snipar', mate_freqs=array) and pass the object as `method`")


def _classify(fam, probands):
    """(ProbandParents, kind, needs_ibd): kind 0 not covered, _SIB a sibship with no genotyped
    parent and at least two genotyped child nodes, _ONE exactly one genotyped parent (the other
    latent); needs_ibd is True where the family has more than one genotyped child (the fork
    raises without IBD for those)."""
    pp = fam.parents_of(probands)
    kind = np.zeros(pp.node.size, dtype=np.int8)
    needs = np.zeros(pp.node.size, dtype=bool)
    known = pp.couple >= 0                              # both parents are in the graph
    mat, pat = pp.status[:, 0] == 0, pp.status[:, 1] == 0
    if known.any():
        cp = fam.couples()
        n_kids = np.add.reduceat(fam.genotyped[cp.children].astype(np.int64), cp.indptr[:-1])
        multi = n_kids[np.maximum(pp.couple, 0)] >= 2
        one = known & (mat ^ pat)
        sib = known & ~mat & ~pat & multi
        kind[one], kind[sib] = _ONE, _SIB
        needs = (one | sib) & multi
    return pp, kind, needs


class _State:
    """What `impute_block` needs, built by `prepare`."""
    pass


@register('snipar')
class Snipar(Method):
    kind = 'block'
    fill_nan = True                  # a cascade fills the SNPs snipar leaves NaN (no backup)
    requires = frozenset()
    targets = frozenset({'par_sum', 'parents'})
    params = {'backup': (_bool, False), 'phased': (_bool, True), 'half_window': (int, 50),
              'ibd_threshold': (float, 0.999), 'mate_freqs': (_array_only, None),
              'pcov': (_bool, True)}

    # ---- coverage ------------------------------------------------------------------------

    def unavailable(self, ctx):
        """The fork is not installed, or the run's IBD is haplotype segments in cM (the
        transmission method's input, which snipar does not read): a cascade, `best`, then skips
        snipar with this note."""
        try:
            _import_fork()
        except ImportError:
            return 'the snipar fork (snipar.imputation.arrays) is not installed: ' + _INSTALL
        if ctx is not None and _ibd_kind(ctx.ibd) == 'segments':
            return ('the run\'s IBD is haplotype segments in cM (transmission\'s input); '
                    'snipar reads IBD states in bp (row1, row2, chrom, start_bp, end_bp, state)')
        return None

    def covers(self, fam, probands):
        """Graph coverage: a one-parent family, or sibs with no genotyped parent (IBD assumed)."""
        return _classify(fam, np.asarray(probands, dtype=np.int64))[1] > 0

    def run_covers(self, fam, probands, ctx):
        """As `covers`, but families with more than one genotyped child need IBD in the run
        (`ibd=` segments or 'infer')."""
        probands = np.asarray(probands, dtype=np.int64)
        _, kind, needs = _classify(fam, probands)
        ok = kind > 0
        if ctx is not None and ctx.ibd is None and (ok & needs).any():
            ctx.say('snipar: %d proband(s) in families with several genotyped children are '
                    "skipped: the run gives no IBD (ibd=segments or 'infer')"
                    % int((ok & needs).sum()))
            ok &= ~needs
        return ok

    # ---- the plan ------------------------------------------------------------------------

    def prepare(self, ctx):
        from .._plan import BlockPlan
        if ctx.sites is not None:
            _import_fork()                                   # fail before the pass
        fam, probands = ctx.fam, ctx.probands
        pp, kind, needs = _classify(fam, probands)
        if probands.size and not np.all(kind > 0):
            raise ValueError('snipar needs probands that covers() selects (one genotyped parent, '
                             'or sibs with no genotyped parent); use a cascade for the rest')
        if probands.size and ctx.ibd is None and np.any(needs):
            raise ValueError("snipar: families with several genotyped children need IBD: pass ibd= "
                             "(segments) or ibd='infer'")
        cp = fam.couples()
        ucouple, target = np.unique(pp.couple, return_inverse=True)
        target = target.ravel().astype(np.int64)
        T = int(ucouple.size)
        # the genotyped children of each couple (an MZ group is represented by its smallest row)
        cnt = np.diff(cp.indptr)[ucouple]
        first = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64)
        idx = np.repeat(cp.indptr[ucouple] - first, cnt) + np.arange(int(cnt.sum()))
        kid_node, kid_t = cp.children[idx], np.repeat(np.arange(T), cnt)
        keep = fam.genotyped[kid_node]
        kid_node, kid_t = kid_node[keep], kid_t[keep]
        kid_row = fam.row[kid_node]
        mo_row, fa_row = fam.row[cp.mother[ucouple]], fam.row[cp.father[ucouple]]
        rows = np.unique(np.concatenate([kid_row, mo_row[mo_row >= 0], fa_row[fa_row >= 0]]))
        # labels for the fork: 'r<row>' (never '0', the fork's unknown-parent label, which the
        # genotype row 0 would otherwise become), placeholders '~c<couple>.M/F' for latent parents,
        # fid 'c<couple>'; genotyped parents are not offspring here ('0' parents)
        n_loc = rows.size
        iid = np.array(['r%d' % r for r in rows], dtype=object)
        father = np.full(n_loc, '0', dtype=object)
        mother = np.full(n_loc, '0', dtype=object)
        fid = np.array(['p%d' % r for r in rows], dtype=object)
        loc = np.searchsorted(rows, kid_row)
        cid = ucouple[kid_t]
        fid[loc] = ['c%d' % c for c in cid]
        father[loc] = ['r%d' % fa_row[t] if fa_row[t] >= 0 else '~c%d.F' % c
                       for t, c in zip(kid_t, cid)]
        mother[loc] = ['r%d' % mo_row[t] if mo_row[t] >= 0 else '~c%d.M' % c
                       for t, c in zip(kid_t, cid)]
        st = _State()
        st.rows, st.iid, st.father, st.mother, st.fid = rows, iid.astype(str), father.astype(str), \
            mother.astype(str), fid.astype(str)
        st.n_targets, st.couple_ids = T, ucouple
        st.kid_loc, st.kid_t, st.mo_row, st.fa_row = loc, kid_t, mo_row, fa_row
        st.target_of = {'c%d' % c: t for t, c in enumerate(ucouple)}
        st.obs_is_mother = mo_row >= 0
        st.options = dict(self.options)
        st.n_threads = int(ctx.options.get('n_threads', 1) or 1)
        st.mean, st.sites = ctx.mean, ctx.sites
        st.chrom = None if ctx.chrom is None else np.asarray(ctx.chrom).astype(str)
        st.pos = None if ctx.pos is None else np.asarray(ctx.pos, dtype=np.int64)
        st.cm = None if ctx.cm is None else np.asarray(ctx.cm, dtype=np.float64)
        use_phased = bool(self.options['phased']) and ctx.phased is not None
        st.phased = None
        if use_phased:
            ph = ctx.phased
            if np.ndim(ph) != 3 or np.shape(ph)[2] != 2:
                raise ValueError('phased must have shape (n_rows, m, 2)')
            st.phased = ph if isinstance(ph, np.ndarray) else np.asarray(ph)
        mf = self.options.get('mate_freqs')
        st.mate = None if mf is None else np.asarray(mf, dtype=np.float64).reshape(-1)
        st.ibd_mode, st.segs = None, None
        if ctx.ibd is not None:
            if isinstance(ctx.ibd, str):
                if ctx.ibd != 'infer':
                    raise ValueError("ibd must be segments or 'infer', got %r" % ctx.ibd)
                if ctx.cm is None:
                    raise ValueError("ibd='infer' needs cm (the genetic position of each SNP)")
                st.ibd_mode = 'infer'
            else:
                st.ibd_mode = 'segments'
                st.segs = self._segments(ctx.ibd, rows, st.chrom is not None)
        if st.pos is None and st.ibd_mode == 'segments' and ctx.sites is not None:
            raise ValueError('IBD segments are in base pairs: pass pos= (one position per SNP)')
        st.cache_key, st.cache_ibd, st.pairs, st.fam_t = None, None, None, None
        st.core_loc = None                                  # the core's rows within plan.rows
        st.per_snp = None
        st.var = None                                       # SniparFamilies, at the first block
        pcov_sums = None
        if bool(self.options['pcov']):
            pcov_sums = {'v': np.zeros(T), 'nan': np.zeros(T, dtype=np.int64), 'n': 0,
                         'd': np.zeros(T), 'mismatch': 0}
        diag = {'phased': use_phased, 'backup': bool(self.options['backup']),
                'ibd': st.ibd_mode, 'half_window': int(self.options['half_window']),
                'n_families': {'sibship': int(np.sum(~(fa_row >= 0) & ~(mo_row >= 0))),
                               'one_parent': int(np.sum((fa_row >= 0) | (mo_row >= 0)))}}
        hw = int(self.options['half_window'])
        return BlockPlan(key=self.label, rows=rows, n_targets=T, probands=probands,
                         target=target, status=pp.status,
                         target_ids=np.array(['c%d' % c for c in ucouple]), state=st,
                         diagnostics=diag, halo=hw if use_phased else 0, split_chrom=True,
                         min_snps=4 * hw if use_phased else 0, pcov_sums=pcov_sums)

    def profile_inputs(self, plan):
        """What the information profile's theory needs per target (`_profile`): the number of
        genotyped children (an MZ group counts once), whether a parent is genotyped, whether the
        run is phased, and per side [mother, father] the relatives' message (none for snipar:
        r2 0, s 0) and the share of the nuclear family's unobserved alleles (a sibship: half
        each; a one-parent family: all the missing parent's)."""
        st = plan.state
        T = int(st.n_targets)
        n_kids = np.bincount(np.asarray(st.kid_t, dtype=np.int64), minlength=T)
        mo, fa = np.asarray(st.mo_row) >= 0, np.asarray(st.fa_row) >= 0
        one = mo | fa
        share = np.full((T, 2), 0.5)
        share[mo & ~fa] = (0.0, 1.0)
        share[fa & ~mo] = (1.0, 0.0)
        return {'n_kids': n_kids, 'one_parent': one, 'phased': st.phased is not None,
                'r2': np.zeros((T, 2)), 's': np.zeros((T, 2)), 'kappa': 0.0, 'share': share}

    @staticmethod
    def _segments(ibd, rows, has_chrom):
        """{chromosome label or '*': (id1, id2, start, end, state)} of the segments between
        rows of the plan, ids as 'r<row>'."""
        if isinstance(ibd, dict):
            cols = [ibd[k] for k in ('row1', 'row2', 'chrom', 'start_bp', 'end_bp', 'state')]
        elif hasattr(ibd, 'columns'):
            cols = [ibd[k].to_numpy() for k in ('row1', 'row2', 'chrom', 'start_bp', 'end_bp',
                                                'state')]
        else:
            if len(ibd) != 6:
                raise ValueError('ibd segments: (row1, row2, chrom, start_bp, end_bp, state)')
            cols = list(ibd)
        r1, r2, ch, s, e, stt = (np.asarray(c) for c in cols)
        r1, r2 = r1.astype(np.int64), r2.astype(np.int64)
        ok = np.isin(r1, rows) & np.isin(r2, rows)
        ch = ch.astype(str) if has_chrom else np.full(r1.size, '*')
        out = {}
        for c in np.unique(ch[ok]):
            sel = ok & (ch == c)
            out[str(c)] = (np.char.add('r', r1[sel].astype(str)), np.char.add('r', r2[sel].astype(str)),
                           s[sel].astype(np.int64),
                           e[sel].astype(np.int64), stt[sel].astype(np.int64))
        return out

    # ---- IBD for a chromosome run ----------------------------------------------------------

    def _ibd_for(self, plan, block, arrays):
        st = plan.state
        if st.ibd_mode is None:
            return {}
        key = (block.run.start, block.run.stop)
        if st.cache_key == key:
            return st.cache_ibd
        if st.ibd_mode == 'segments':
            seg = st.segs.get(block.chrom if st.chrom is not None else '*')
            ibd = {} if seg is None else arrays.ibd_dict_from_segments(*seg)
        else:
            ibd = self._infer(plan, block, arrays)
        st.cache_key, st.cache_ibd = key, ibd
        return ibd

    def _infer(self, plan, block, arrays):
        st = plan.state
        if st.pairs is None:
            sibs = arrays.sibships_from_arrays(st.iid, st.father, st.mother, fid=st.fid)
            st.pairs = arrays.sibpairs_from_sibships(sibs, st.iid)
        if st.pairs.shape[0] == 0:
            return {}
        used = np.unique(st.pairs)
        run = block.run
        run_cols = st.sites[run]
        gts = block.read(st.rows[used], run)
        freqs = np.where(st.mean.valid[run], st.mean.freq[run], 0.5)
        pos = st.pos[run_cols] if st.pos is not None else run_cols + 1
        seg = arrays.infer_ibd_arrays(gts, np.searchsorted(used, st.pairs), st.cm[run_cols],
                                      pos, freqs=freqs, threads=st.n_threads, seed=0,
                                      iid=st.iid[used])
        return arrays.ibd_dict_from_segments(seg['id1'], seg['id2'], seg['start_bp'],
                                             seg['end_bp'], seg['state'])

    # ---- one block ---------------------------------------------------------------------------

    def _freq_arrays(self, plan, block):
        """(freqs, mate_freqs) passed to the core for the block's SNPs (with the halo): `freqs`
        (b_ext,) or (n_rows_of_plan, b_ext), `mate_freqs` None or the same shapes.  Here the
        run's pooled frequency and the `mate_freqs` parameter; `SniparPC` overrides this."""
        st = plan.state
        freqs = np.where(np.isfinite(block.ext_mu), block.ext_mu / 2.0, 0.5)
        mate = None if st.mate is None else st.mate[block.ext_cols]
        return freqs, mate

    def _pcov_block(self, plan, block, c):
        r"""snipar's per-cell posterior (F5's recomputation, `_snipar_pcov`) added to
        `plan.pcov_sums`: see `_pcov_add`."""
        from .._snipar_pcov import SniparFamilies, block_posterior, NAN_INT
        st = plan.state
        opt = st.options
        if st.var is None:
            st.var = SniparFamilies(c.res['offspring'], c.res['parent'], st.iid)
        G8 = np.where((c.g >= 0) & (c.g <= 2), c.g, NAN_INT).astype(np.int8)
        PH8 = None
        if c.ph is not None:
            pa = np.asarray(c.ph)
            PH8 = np.where((pa >= 0) & (pa <= 1), pa, NAN_INT).astype(np.int8)
        hm, V, D = block_posterior(st.var, G8, c.freqs, c.ibd, c.pos, core=block.core, PH=PH8,
                                   mate=c.mate, use_backup=bool(opt['backup']),
                                   half_window=int(opt['half_window']),
                                   ibd_threshold=float(opt['ibd_threshold']))
        Sm = np.where(c.called, c.gp + hm, 2.0 * hm)
        self._pcov_add(plan, block, c.S, Sm, V, D)

    _v_freq32 = True       # V (`_snipar_pcov`) uses the core's float32 frequency

    def _pcov_add(self, plan, block, S, Sm, V, D, check=None):
        r"""Add the block's posterior variances to `plan.pcov_sums` (see `_snipar_pcov` and the
        explainer): per target, the sum over valid SNPs of $\bar V/(4\sigma^2)$ (the mean-parent
        scale, sigma^2 = 2p(1-p) of the run's mean) where the method imputed, the count of valid
        cells it left NaN, and the number of valid SNPs.  S (F, b) is the method's value, Sm the
        recomputed posterior mean with variance V and spread D; a cell where the two differ
        (`check` (F,) bool selects the families compared, default all) is counted as a
        mismatch.  With `block.betas` (b, k) it also adds, per target, $\sum_j\beta_j^2V_j$
        (the error variance of the imputed genetic value, parental-sum scale) over the imputed
        cells and $\sum_j\beta_j^2\,4\sigma_j^2$ over the NaN cells ('gv', 'gv_nan')."""
        st, acc = plan.state, plan.pcov_sums
        fin = np.isfinite(S)
        mism = (fin != np.isfinite(Sm)) | (fin & (np.abs(S - Sm) > 1e-4))
        if check is not None:
            mism &= np.asarray(check, dtype=bool)[:, None]
        if mism.any():
            # a cell the recomputation does not reproduce (none in the tests): the posterior
            # mean squared error of the method's value about the recomputed posterior, or the
            # prior where only the method imputed
            V = np.where(mism & fin & np.isfinite(Sm), V + (S - Sm) ** 2, V)
            V = np.where(mism & fin & ~np.isfinite(Sm), np.nan, V)
            acc['mismatch'] += int(mism.sum())
        # the scale at the frequency V was computed at (`_v_freq32`): the core's C float for
        # snipar, the double for snipar_rel's posterior.  At near-monomorphic SNPs the float32
        # rounding of 1 - p is ~1e-3 relative, enough to put a proband with no information (an
        # MZ-twin sibship, V = 2p(1-p) exactly) at tau2 > tau2_self when the two differ.  On
        # the PC mean the family frequencies differ from this one anyway.
        p = np.asarray(block.mu, dtype=np.float64) / 2.0
        if self._v_freq32:
            p = p.astype(np.float32).astype(np.float64)
        s2 = 2.0 * p * (1.0 - p)
        valid = ~np.asarray(block.invalid, dtype=bool) & (s2 > 0)
        with np.errstate(invalid='ignore', divide='ignore'):
            v = V / (4.0 * s2[None, :])
        v = np.where(fin & np.isfinite(v), v, 0.5)            # NaN: the prior Var(T) = 1/2
        v = np.where(valid[None, :], v, 0.0)
        nanc = (~fin & valid[None, :]).sum(1)
        np.add.at(acc['v'], st.fam_t, np.where(fin, v, 0.0).sum(1))
        np.add.at(acc['nan'], st.fam_t, nanc)
        with np.errstate(invalid='ignore', divide='ignore'):
            dd = np.where(fin & valid[None, :] & np.isfinite(D), D / (4.0 * s2[None, :]), 0.0)
        np.add.at(acc['d'], st.fam_t, dd.sum(1))
        acc['n'] += int(valid.sum())
        if acc.get('snp_w') is not None:
            # the engine's stage-5 N_eff: per SNP, the probands' sum of the per-cell theta_perp
            # (1 - tau2_cell / tau2_self) where the method imputed, and their number
            from .._plan import accuracy
            c = fin & valid[None, :]
            wf = np.asarray(acc['snp_w'], dtype=np.float64)[st.fam_t][:, None]
            _, tpc = accuracy(v, 1.0, np.asarray(acc['snp_t2s'])[st.fam_t][:, None])
            acc['snp_theta'][block.pos] += np.where(c, wf * tpc, 0.0).sum(axis=0)
            acc['snp_n'][block.pos] += np.where(c, wf, 0.0).sum(axis=0)
        B = getattr(block, 'betas', None)
        if B is not None:
            b2 = np.where(valid[:, None], np.asarray(B, dtype=np.float64) ** 2, 0.0)   # (b, k)
            if 'gv' not in acc:
                acc['gv'] = np.zeros((st.n_targets, b2.shape[1]))
                acc['gv_nan'] = np.zeros((st.n_targets, b2.shape[1]))
            Vs = np.where(fin & valid[None, :], 4.0 * s2[None, :] * v, 0.0)    # V, capped NaN
            np.add.at(acc['gv'], st.fam_t, Vs @ b2)
            np.add.at(acc['gv_nan'], st.fam_t,
                      np.where(~fin & valid[None, :], 4.0 * s2[None, :], 0.0) @ b2)
        n = max(acc['n'], 1)
        P = (acc['v'] + 0.5 * acc['nan']) / n
        plan.diagnostics['pcov'] = {'mean': float(P.mean()) if P.size else float('nan'),
                                    'spread_mean': float(acc['d'].sum() / (n * max(P.size, 1))),
                                    'nan_cells': int(acc['nan'].sum()),
                                    'mismatch_cells': int(acc['mismatch'])}

    def _call_core(self, plan, block):
        """Run the fork's core on a block.  Returns a `_State`-like record: g (the rows of the
        core, with the halo), ph, freqs, mate, ibd, pos, res (the core's output), h (F, b) its
        per-parent value at the block's own SNPs, gp (F, b) the genotyped parent's call (NaN
        where none or missing), called = ~isnan(gp), single (F,) one-parent families and S
        (F, b) the parental sum, families in the core's order (`state.fam_t` maps them to
        targets)."""
        st = plan.state
        arrays = _import_fork()
        opt = st.options
        g = np.asarray(block.g)                                  # (r, b_ext), NaN = missing
        if getattr(st, 'core_loc', None) is not None:
            g = g[st.core_loc]                                   # the core's rows of plan.rows
        freqs, mate = self._freq_arrays(plan, block)
        pos = st.pos[block.ext_cols] if st.pos is not None else block.ext_cols + 1
        ph = None
        if st.phased is not None:
            ph = st.phased[st.rows[:, None], block.ext_cols[None, :]]
        ibd = self._ibd_for(plan, block, arrays)
        res = arrays.impute_arrays(
            g, st.iid, st.father, st.mother, ibd, pos, phased=ph,
            freqs=freqs, fid=st.fid, threads=st.n_threads, use_backup=bool(opt['backup']),
            half_window=int(opt['half_window']), ibd_threshold=float(opt['ibd_threshold']),
            block_snps=None, chromosome=block.chrom or '1', dtype=np.float32, mate_freqs=mate)
        if st.fam_t is None:
            fams = [str(f) for f in res['families']]
            if sorted(fams) != sorted(st.target_of):
                raise RuntimeError('snipar returned families %d that differ from the planned %d '
                                   'couples' % (len(fams), st.n_targets))
            st.fam_t = np.array([st.target_of[f] for f in fams], dtype=np.int64)
            st.parent = np.asarray(res['parent'], dtype=np.int64)
        core = block.core
        c = _State()
        c.g, c.ph, c.freqs, c.mate, c.ibd, c.pos, c.res = g, ph, freqs, mate, ibd, pos, res
        c.h = np.asarray(res['imputed_par_gts'])[:, core]
        gc = g[:, core]
        c.single = st.parent >= 0
        c.gp = np.where(c.single[:, None], gc[np.maximum(st.parent, 0)], np.nan)
        c.called = ~np.isnan(c.gp)
        c.S = np.where(c.called, c.gp + c.h, 2.0 * c.h)           # per family, (F, b)
        # per-SNP diagnostics of the core
        if st.sites is not None:
            if st.per_snp is None:
                st.per_snp = {k: np.full(st.sites.size, np.nan) for k in _DIAG}
                plan.diagnostics['per_snp'] = st.per_snp
            for k in _DIAG:
                st.per_snp[k][block.pos] = np.asarray(res[k])[core]
        return c

    def _per_parent(self, plan, c):
        """(mother, father) per family (F, b): the genotyped parent's call (the mean parent
        where her call is missing) and `h` for the other; both `h` with no genotyped parent."""
        st = plan.state
        obs_m = st.obs_is_mother[st.fam_t]                     # the genotyped parent is the mother
        own = np.where(c.called, c.gp, c.h)                    # her call, the mean where missing
        sm = c.single[:, None]
        return (np.where(sm & obs_m[:, None], own, c.h),
                np.where(sm & ~obs_m[:, None], own, c.h))

    @staticmethod
    def _to_targets(plan, S, mo=None, fa=None):
        """Per-family (F, b) arrays to the engine's (b, n_targets) blocks."""
        st = plan.state
        b, T = S.shape[1], st.n_targets
        out = np.full((b, T), np.nan, dtype=np.float32)
        out[:, st.fam_t] = S.T
        if mo is None:
            return out
        M = np.full((b, T), np.nan, dtype=np.float32)
        Fa = np.full((b, T), np.nan, dtype=np.float32)
        M[:, st.fam_t], Fa[:, st.fam_t] = mo.T, fa.T
        return out, M, Fa

    def impute_block(self, plan, block):
        c = self._call_core(plan, block)
        if plan.pcov_sums is not None:
            self._pcov_block(plan, block, c)
        if not block.per_parent:
            return self._to_targets(plan, c.S)
        return self._to_targets(plan, c.S, *self._per_parent(plan, c))


# ---- snipar_pc ------------------------------------------------------------------------------

@register('snipar_pc')
class SniparPC(Snipar):
    """snipar's core on ancestry-specific frequencies (design 5.6; task FI-8).

    The frequencies come from the PC mean (`PCMeanModel`, falconer.fam_impute._pcfreq; the
    engine fits it when the run does not give one: `mean_options=`, `pcs=`, `mean=MeanModel.pc`):

    * every row gets its own frequency, $f_i = $ `freq_block(design_i)` (the core uses the mean of
      a family's genotyped children where it needs a family frequency);
    * a one-parent family's missing parent gets the frequency at the latent mate's shrunk
      ancestry score (the one-parent model of design 5.6 item 4), through the core's
      `mate_freqs` (indexed by the genotyped parent's row), so the core's
      $\\mathrm{clip}(2\\bar f_o - f_p)$ is not used;
    * a family with no genotyped parent gets the latent parents' frequency at their shrunk
      scores (the no-parent model, review S3): the children's frequencies are replaced by it,
      so the core's mean over the children is that value ($\\tfrac12(f_m + f_f)$ at the two
      latent parents' designs);
    * backup is on by default (D-0048 decision 5): SNPs without IBD information get the
      HWE($f$) posterior instead of NaN.  `snipar_pc:backup=false` leaves them NaN, for a
      cascade to fill.

    Coverage and everything else are `snipar`'s.  With a PC model that has no PCs (all
    frequencies pooled) and backup off, the result equals `snipar`'s up to float rounding of the
    fitted intercept.  A parent with several families of one-parent kind has one mate frequency
    per SNP (the first family's); the `mate_freqs` parameter does not exist here."""
    requires = frozenset({'pcs'})
    params = {k: v for k, v in Snipar.params.items() if k != 'mate_freqs'}
    params['backup'] = (_bool, True)

    def prepare(self, ctx):
        plan = super().prepare(ctx)
        _pc_setup(plan, ctx, 'snipar_pc')
        return plan

    def _freq_arrays(self, plan, block):
        return _pc_freq_arrays(plan.state, block)


def _pc_setup(plan, ctx, who):
    """The PC-mean state of a snipar-core plan (`snipar_pc`, `snipar_rel:mean=pc`): the row
    designs, the latent parents' designs of families with no genotyped parent, and the latent
    mates' designs of one-parent families, on `plan.state`."""
    model = ctx.mean
    if getattr(model, 'kind', None) != 'pc':
        raise ValueError("%s needs the PC mean (mean='pc', or MeanModel.pc(...)); the "
                         "run's mean is %r" % (who, getattr(model, 'kind', None)))
    st, fam = plan.state, ctx.fam
    cp = fam.couples()
    nd = model.node_design()
    mo_node, fa_node = cp.mother[st.couple_ids], cp.father[st.couple_ids]
    st.pc = model
    st.row_design = model.row_design(st.rows)
    # families with no genotyped parent: the latent parents' designs
    nop = (st.mo_row < 0) & (st.fa_row < 0)
    st.nop_fam = np.flatnonzero(nop)
    st.nop_Dm, st.nop_Df = nd[mo_node[nop]], nd[fa_node[nop]]
    in_nop = nop[st.kid_t]
    st.nop_kid_loc = st.kid_loc[in_nop]
    st.nop_kid_row = np.searchsorted(st.nop_fam, st.kid_t[in_nop])
    # one-parent families: the genotyped parent's local row and the latent mate's design
    one = ~nop
    par_row = np.where(st.mo_row >= 0, st.mo_row, st.fa_row)[one]
    mate_node = np.where(st.mo_row >= 0, fa_node, mo_node)[one]
    par_loc, first = np.unique(np.searchsorted(st.rows, par_row), return_index=True)
    st.mate_loc, st.mate_D = par_loc, nd[mate_node[first]]
    plan.diagnostics['n_pcs'] = int(model.n_pcs)


def _pc_freq_arrays(st, block):
    """(freqs, mate_freqs) of the core under the PC mean (see `SniparPC`)."""
    M = st.pc
    ext = block.ext
    F = M.freq_block(st.row_design, ext)                          # (n_rows, b_ext)
    if st.nop_fam.size:
        lat = 0.5 * (M.freq_block(st.nop_Dm, ext) + M.freq_block(st.nop_Df, ext))
        F[st.nop_kid_loc] = lat[st.nop_kid_row]
    mate = None
    if st.mate_loc.size:
        mate = np.full(F.shape, np.nan)
        mate[st.mate_loc] = M.freq_block(st.mate_D, ext)
    bad = ~M.valid[ext]
    if bad.any():                                                  # as snipar: 0.5 at invalid SNPs
        F[:, bad] = 0.5
        if mate is not None:
            mate[:, bad] = np.nan
    F = np.where(np.isfinite(F), F, 0.5)
    return np.ascontiguousarray(F), mate
