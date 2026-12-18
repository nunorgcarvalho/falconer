r"""`snipar_rel`: snipar's posterior with a prior from the latent parents' other genotyped relatives
(the snipar+glaive hybrid; design notes/fam_impute/hybrid_design.md, decisions D-0062, D-0065;
task HB-3; named `snipar_lin` until D-0112).  With the exact Mendelian prior it is `best`'s
imputation of missing parents when the run gives no IBD segments in cM (D-0112; since D-0167
`best` runs transmission first when it does).

At one locus the genotyped children of a nuclear family are independent of the relatives outside
it given the two parents' genotypes, so the posterior of the latent parents factorizes:
$$\Pr(G_M,G_F\mid D_{\rm sib},D_{\rm rel})\ \propto\ L(G_M,G_F)\,\pi(G_M,G_F),$$
with $L$ snipar's likelihood of what its core uses (the children's genotypes, their IBD states,
a genotyped parent, shared haplotypes in phased mode) and $\pi$ the relatives' prior.  snipar is
the case $\pi=\mathrm{HWE}(f)^{\otimes2}$.  `snipar_rel` keeps $L$ and replaces $\pi$ with the
relatives' prior: on a pedigree the exact Mendelian prior (the single-locus law of the two
parents given the relatives' calls, `prior='mendelian'`), else the damped tilt of glaive's
relatives-only BLUP of each latent parent (`prior='linear'`: linear prediction from
relatives).  So, SNP by SNP and allele by allele:

* alleles the genotyped children reveal come from snipar exactly (where $L$ pins an allele the
  prior cannot move it);
* alleles they do not reveal (an IBD2 locus, a one-child family, no usable IBD) follow the
  relatives' prior, given the revealed ones;
* with no eligible relative the prior is Hardy-Weinberg and the value is snipar's.

The pieces: `_messages.message_plan` (HB-2) builds the relatives' messages once per run (a
genotyped child and her descendants are never relatives: they are in $L$ already);
`_snipar_lik.block_posterior` (HB-1) contracts snipar's pair likelihoods with the prior, branch by
branch as the core does (pair lists of one IBD state averaged, self pairs, backup, phased
branches with parent-of-origin sums, Mendelian checks).  The fork's core still runs on every
block: it infers IBD (`ibd='infer'`), and a couple with no eligible relative keeps the core's
value cell for cell (the posterior equals it there; `diagnostics['pcov']['mismatch_cells']`
counts any cell where the two differ).

Coverage, run inputs and the per-SNP semantics are snipar's (`methods/snipar.py`): a one-parent
family, or two or more genotyped sibs with no genotyped parent (with IBD in the run).  A lone
child with no genotyped parent is not covered (decision D-0062: glaive serves it; the Gaussian
prior gains nothing over glaive there, design 6.2).

Parameters (`snipar_rel:kappa=0.7,degree=3`):
  backup        the no-IBD branch (default True, D-0062): with the relatives' prior it is the
                exact single-locus posterior given the children and the relatives
  kappa         tempering of the Gaussian message (default 0.7, design 2.4; HB-4)
  degree        relatives within this degree of a latent parent enter the message (default 3;
                'none': the pedigree component)
  form          'covariance' (default, any family input) or 'precision' (a pedigree known as
                a whole; `_messages`)
  max_relatives cap on one couple's conditioning set (default 200)
  missing       'fill' (default): a relative whose call is missing at a SNP counts as the mean
                2p (glaive's convention); 'exact': she is left out of the message there
  prior         'auto' (default): 'mendelian' when the input is a pedigree, else 'linear'
                (moment tables, ensembles; no error); 'linear': the tempered Gaussian message
                above; 'mendelian': the exact single-locus prior of the relatives given a
                pedigree, by variable elimination on each couple's relatives' subpedigree
                (`_peel`, design 2.5, task HB-5; no kappa; missing calls exact).  Explicit
                'mendelian' needs a pedigree (not moment tables or an ensemble; it raises
                there); couples wider than `max_width` keep the linear prior
  max_width     prior='mendelian': the widest elimination table, in variables (default 7)
  ancestors     prior='mendelian': the subpedigree's ancestry, 'degree' (default; nodes within
                `degree` of a latent parent), 'all', or 'auto' (see `_peel`)
  mean          'pop' (default): the run's pooled frequency everywhere; 'pc': the PC mean's
                per-individual frequencies (`MeanModel.pc`; the run must have it, as for
                `glaive:mean=pc`; label `snipar_rel[pc]`): the core runs on `snipar_pc`'s
                frequencies, each latent parent's Hardy-Weinberg base is at her own frequency
                (her node's design, a latent parent's shrunk ancestry score), the linear prior
                centers each relative at her own frequency, and the Mendelian prior puts each
                founder of the subpedigree at her own and the unknown parent of a one-parent
                node at that parent's, where a latent node with no genotyped child (whose PC
                score is the population mean) takes the mean design of its informed children
                (`_upward_design`).  Not on an ensemble
  phased, half_window, ibd_threshold, pcov   as `snipar`
`mate_freqs` does not exist here: a one-parent family's missing parent gets her own prior.

Outputs.  `par_sum` (the posterior mean of the parental sum), per-parent values from the
posterior's two margins (side-specific: $E[G_M]\neq E[G_F]$ once the sides' priors differ;
mother + father = par_sum), `pcov` (the SNP average of the per-cell posterior variance of the
mean parent, as snipar's), and, from it, `tau2`, `theta` and `theta_perp` per target (the
engine fills them for every block method after the pass), and `gv_var` per cell.
`diagnostics['snipar_rel']['relatives']`: per target the messages' $R^2$ of each side
(`r2`, NaN for a genotyped side) and the number of relatives used (`n_relatives`), with counts.
With the Mendelian prior, `diagnostics['snipar_rel']['mendelian']`: couples with the exact
prior, without connected relatives, falling back to the linear prior, the widths, the
distinct shapes, and the cells where the relatives' calls are Mendelian-inconsistent
(Hardy-Weinberg there).  Under mean='pc', `pcov.mismatch_cells` also counts the cells of
one-parent families without relatives where the genotyped parent's call is missing: the core's
no-parent branch reads the children's frequencies there, the prior each side's own (the value
is the core's either way).

Approximations (design 2.3): the linear prior is Gaussian (tempered) and kinship-mode (expected
kinship, no local IBD with the relatives); with mean='pop' the Hardy-Weinberg base is at the
run's pooled frequency (with mean='pc', at each parent's own, and the linear prior's variance at
the mean of the two parents' frequencies).  In a
one-parent family, at a SNP where the genotyped parent's call is missing, the core falls back to
the no-parent branch; her side's prior there is Hardy-Weinberg (her own relatives are not in
the message), the missing parent's is her message.
"""
import numpy as np

from .._registry import register
from .snipar import Snipar, _bool, _pc_freq_arrays, _pc_setup

_R2_EPS = 1e-12                  # a side whose message explains less than this has no relatives


def _degree(s):
    v = str(s).strip().lower()
    return None if v in ('none', 'all') else int(v)


def _choice(*opts):
    def conv(s):
        v = str(s).strip().lower()
        if v not in opts:
            raise ValueError('expected one of %s, got %r' % (opts, s))
        return v
    return conv


def _relatives(mp):
    """(r2 (t, 2), n_relatives (t,), informative (t,) bool) of a message plan; for a mixture of
    pedigrees the largest over its members, and a side genotyped in a member (a point mass)
    counts as informative."""
    t = mp.n_targets
    if hasattr(mp, 'members'):
        r2 = np.full((t, 2), np.nan)
        nrel = np.zeros(t)
        info = np.zeros(t, dtype=bool)
        for plan, w, tgt in mp.members:
            r2[tgt] = np.fmax(r2[tgt], plan.r2)
            nrel[tgt] = np.maximum(nrel[tgt], plan.n_relatives)
            info[tgt] |= (np.nan_to_num(plan.r2) > _R2_EPS).any(axis=1)
            info[tgt] |= (plan.side == 3).any(axis=1)                    # SIDE_OBSERVED
        return r2, nrel, info
    r2 = np.asarray(mp.r2, dtype=np.float64)
    return r2, np.asarray(mp.n_relatives, dtype=np.float64), (np.nan_to_num(r2) > _R2_EPS).any(1)


def _upward_design(fam, nd):
    """(N, K+1) node designs for the Mendelian prior's founders under the PC mean: a latent node
    the PC mean has no information on (no genotyped child: its score is the population mean)
    takes the mean design of its children that have one, from the youngest generation up.  A
    latent grandparent then carries her child's ancestry, which the children of that child
    inform, instead of the population mean."""
    from .._messages import _children_csr
    D = np.array(nd, dtype=np.float64, copy=True)
    indptr, kids = _children_csr(fam)
    gen = np.asarray(fam.genotyped, dtype=bool)
    nk = np.diff(indptr)
    owner = np.repeat(np.arange(nk.size), nk)
    ngk = np.bincount(owner, weights=gen[kids].astype(np.float64), minlength=nk.size)
    informed = gen | (ngk > 0)
    for v in np.asarray(fam.order)[::-1].tolist():           # children before parents
        if informed[v] or nk[v] == 0:
            continue
        ch = kids[indptr[v]:indptr[v + 1]]
        ok = ch[informed[ch]]
        if ok.size:
            D[v] = D[ok].mean(axis=0)
            informed[v] = True
    return D


@register('snipar_rel')
class SniparRel(Snipar):
    params = {k: v for k, v in Snipar.params.items() if k != 'mate_freqs'}
    params.update({'backup': (_bool, True), 'kappa': (float, 0.7), 'degree': (_degree, 3),
                   'form': (_choice('covariance', 'precision'), 'covariance'),
                   'max_relatives': (int, 200), 'missing': (_choice('exact', 'fill'), 'fill')})
    # the relatives' prior: the tempered Gaussian message ('linear'), or the exact Mendelian
    # prior on a pedigree ('mendelian', HB-5)
    params.update({'prior': (_choice('auto', 'linear', 'mendelian'), 'auto'),
                   'max_width': (int, 7),
                   'ancestors': (_choice('degree', 'auto', 'all'), 'degree')})
    # the mean model: the run's pooled frequency ('pop'), or the PC mean's per-individual
    # frequencies ('pc') in the core, the Hardy-Weinberg bases and the relatives' priors
    params['mean'] = (_choice('pop', 'pc'), 'pop')

    def __init__(self, key=None, **params):
        super().__init__(key, **params)
        if self.options['mean'] == 'pc':
            # the engine builds the PC mean when a method asks for the 'pcs' token
            self.requires = frozenset(self.requires | {'pcs'})

    @property
    def label(self):
        return self.key if self.options['mean'] == 'pop' else '%s[pc]' % self.key

    # ---- the plan ----------------------------------------------------------------------------

    def prepare(self, ctx):
        from .._messages import message_plan
        plan = super().prepare(ctx)
        st, opt = plan.state, self.options
        deg = opt['degree']
        mp = message_plan(ctx.fam, st.couple_ids, form=opt['form'],
                          degree=None if deg is None else int(deg),
                          max_relatives=int(opt['max_relatives']), kappa=float(opt['kappa']),
                          missing=opt['missing'])
        r2, nrel, info = _relatives(mp)
        # 'auto': the exact prior whenever a single pedigree is given; moment tables and
        # ensembles carry none and keep the Gaussian prior, silently
        prior = opt['prior']
        if prior == 'auto':
            from .._ensemble import FamilyEnsemble
            prior = ('linear' if isinstance(ctx.fam, FamilyEnsemble)
                     or getattr(ctx.fam, 'moments', None) is not None else 'mendelian')
        st.mp = mp
        st.pp = None
        st.gauss_t = np.flatnonzero(info)                   # targets with the Gaussian prior
        rows = np.union1d(st.rows, mp.rows).astype(np.int64)
        st.use_pc = opt['mean'] == 'pc'
        if st.use_pc:
            if hasattr(mp, 'members'):
                raise NotImplementedError('%s:mean=pc on a FamilyEnsemble (the parents differ '
                                          'between member pedigrees)' % self.key)
            _pc_setup(plan, ctx, '%s:mean=pc' % self.key)
            nd = st.pc.node_design()
            cp = ctx.fam.couples()
            # each target's two parents' designs, and the message nodes'
            st.side_D = (nd[cp.mother[st.couple_ids]], nd[cp.father[st.couple_ids]])
            st.msg_D = nd[np.asarray(mp.nodes, dtype=np.int64)]
        if prior == 'mendelian':
            from .._peel import peel_plan
            pp = peel_plan(ctx.fam, st.couple_ids, degree=None if deg is None else int(deg),
                           max_relatives=int(opt['max_relatives']),
                           max_width=int(opt['max_width']), ancestors=opt['ancestors'])
            st.pp = pp
            # couples too wide for the exact prior keep the linear one
            st.gauss_t = np.intersect1d(st.gauss_t, pp.fallback_t)
            rows = np.union1d(rows, pp.rows).astype(np.int64)
            st.peel_loc = np.searchsorted(rows, pp.rows)
            if st.use_pc:
                st.peel_D = _upward_design(ctx.fam, nd)[pp.freq_nodes]
            plan.diagnostics['mendelian'] = dict(pp.diagnostics, inconsistent_cells=0)
        # targets whose prior is not HWE
        st.rel_t = (st.gauss_t if st.pp is None
                    else np.union1d(st.gauss_t, st.pp.peel_t).astype(np.int64))
        st.core_loc = np.searchsorted(rows, st.rows)
        st.msg_loc = np.searchsorted(rows, mp.rows)
        plan.rows = rows
        st.fam_of_t = None                                   # target -> core family, block 1
        st.lin = None                                        # SniparFamilies, block 1
        kinds = np.asarray(mp.kind)
        plan.diagnostics['relatives'] = {
            'n_targets': int(st.n_targets), 'n_with_relatives': int(st.rel_t.size),
            'n_sides_with_relatives': int(np.sum(np.nan_to_num(r2) > _R2_EPS)),
            'r2_mean': float(np.nanmean(r2[np.nan_to_num(r2) > _R2_EPS]))
            if (np.nan_to_num(r2) > _R2_EPS).any() else float('nan'),
            'kind': {k: int(np.sum(kinds == k)) for k in ('pair', 'single', 'none')},
            'r2': r2, 'n_relatives': nrel, 'messages': mp.diagnostics}
        plan.diagnostics['prior'] = prior
        plan.diagnostics['mean'] = opt['mean']
        plan.diagnostics.update({'kappa': float(opt['kappa']),
                                 'degree': None if deg is None else int(deg),
                                 'form': opt['form'], 'missing': opt['missing']})
        return plan

    def profile_inputs(self, plan):
        """As `Snipar.profile_inputs`, with each latent parent's relatives' message: its R^2
        and the summed weights s of its relatives-only predictor (for a mixture of pedigrees,
        the members' weighted means), and the run's kappa."""
        out = super().profile_inputs(plan)
        mp = plan.state.mp
        T = out['n_kids'].size
        r2, s = np.zeros((T, 2)), np.zeros((T, 2))
        members = mp.members if hasattr(mp, 'members') else [(mp, 1.0, np.arange(T))]
        for m, w, tgt in members:
            rs = np.asarray(m.W.sum(axis=1), dtype=np.float64).reshape(-1, 2)
            r2[tgt] += w * np.nan_to_num(np.asarray(m.r2, dtype=np.float64))
            s[tgt] += w * np.where(np.isfinite(np.asarray(m.r2, dtype=np.float64)), rs, 0.0)
        out.update(r2=r2, s=s, kappa=float(self.options['kappa']))
        return out

    # ---- one block -----------------------------------------------------------------------------

    def _prior(self, plan, block):
        """The `ParentPrior` of the block's core SNPs, families in the core's order:
        Hardy-Weinberg at the run's frequency on both sides (shared by every family), and a
        joint 3x3 law for the couples with relatives: the relatives' tilted message over
        (G_M, G_F) with no genotyped parent; in a one-parent family the genotyped side's
        Hardy-Weinberg law times the missing parent's message (conditioned on the parent's call
        it is that message; where her call is missing the no-parent branch reads both sides).
        Memory: 9 floats per SNP for each couple with relatives only."""
        from .._snipar_lik import ParentPrior, hwe
        st = plan.state
        mu = np.asarray(block.mu, dtype=np.float64)
        mu = np.where(np.isfinite(mu), mu, 1.0)              # invalid SNPs: NaN in the output
        if st.use_pc:
            return self._prior_pc(plan, block, mu)
        H = hwe(0.5 * mu)[None]                              # (1, b, 3)
        if not st.rel_t.size:
            return ParentPrior(H, H)
        joints, tgts = [], []
        if st.gauss_t.size:
            g = np.asarray(block.g)[st.msg_loc][:, block.core].astype(np.float64)
            pr = st.mp.priors(g, mu, targets=st.gauss_t)
            joint = np.where(np.isnan(pr.pair), 0.0, pr.pair)    # (t_gauss, b, 3, 3)
            isg = np.flatnonzero(pr.kind == 'single')
            if isg.size:
                fm = pr.free_side[isg] == 0                  # the mother is the missing parent
                q = pr.single[isg]                           # (k, b, 3)
                joint[isg] = np.where(fm[:, None, None, None],
                                      q[:, :, :, None] * H[0][None, :, None, :],
                                      H[0][None, :, :, None] * q[:, :, None, :])
            joints.append(joint)
            tgts.append(st.gauss_t)
        if st.pp is not None and st.pp.peel_t.size:
            # the exact prior: the joint law of both parents given the relatives (a genotyped
            # parent's call conditions it in the posterior; where it is missing the joint is used)
            g = np.asarray(block.g)[st.peel_loc][:, block.core].astype(np.float64)
            joint, n_bad = st.pp.priors(g, mu)
            plan.diagnostics['mendelian']['inconsistent_cells'] += int(n_bad)
            joints.append(joint)
            tgts.append(st.pp.peel_t)
        t = np.concatenate(tgts)
        return ParentPrior(H, H, joint=np.concatenate(joints, axis=0),
                           joint_rows=st.fam_of_t[t])

    def _prior_pc(self, plan, block, mu):
        """`_prior` under the PC mean.  Each latent parent's Hardy-Weinberg base is at her own
        frequency (her node's design: a latent parent's shrunk ancestry score), each relative
        in the Gaussian message is centered at her own frequency, and each founder of the exact
        prior's subpedigree is at her own.  A couple without relatives keeps the core's
        frequencies (`snipar_pc`'s): with no genotyped parent both sides at the mean of the two
        parents' frequencies, in a one-parent family each side at its own."""
        from .._snipar_lik import ParentPrior, hwe
        st = plan.state
        M = st.pc
        pos = block.pos
        bad = ~np.asarray(M.valid[pos], dtype=bool)

        def freq(D):
            f = M.freq_block(D, pos)
            if bad.any():
                f[:, bad] = 0.5
            return f
        fs = np.stack([freq(st.side_D[0]), freq(st.side_D[1])], axis=2)   # (T, b, 2)
        nop = (st.mo_row < 0) & (st.fa_row < 0)
        fc = fs.copy()                                       # the core's: nop at the mean
        fc[nop] = fc[nop].mean(axis=2, keepdims=True)
        ft = fc[st.fam_t]                                    # core families' order
        Hm, Hf = hwe(ft[:, :, 0]), hwe(ft[:, :, 1])          # (F, b, 3)
        if not st.rel_t.size:
            return ParentPrior(Hm, Hf)
        joints, tgts = [], []
        if st.gauss_t.size:
            gt = st.gauss_t
            g = np.asarray(block.g)[st.msg_loc][:, block.core].astype(np.float64)
            node_mu = 2.0 * freq(st.msg_D) if st.msg_D.shape[0] else np.zeros((0, mu.size))
            pr = st.mp.priors(g, mu, targets=gt, pc=(node_mu, 2.0 * fs[gt]))
            joint = np.where(np.isnan(pr.pair), 0.0, pr.pair)    # (t_gauss, b, 3, 3)
            isg = np.flatnonzero(pr.kind == 'single')
            if isg.size:
                fm = pr.free_side[isg] == 0                  # the mother is the missing parent
                q = pr.single[isg]                           # (k, b, 3)
                Hg = hwe(fs[gt[isg]])                        # (k, b, 2, 3) each side's own
                joint[isg] = np.where(fm[:, None, None, None],
                                      q[:, :, :, None] * Hg[:, :, 1, None, :],
                                      Hg[:, :, 0, :, None] * q[:, :, None, :])
            joints.append(joint)
            tgts.append(gt)
        if st.pp is not None and st.pp.peel_t.size:
            pt = st.pp.peel_t
            g = np.asarray(block.g)[st.peel_loc][:, block.core].astype(np.float64)
            node_p = freq(st.peel_D) if st.peel_D.shape[0] else np.zeros((0, mu.size))
            joint, n_bad = st.pp.priors(g, mu, pc=(node_p, fs[pt]))
            plan.diagnostics['mendelian']['inconsistent_cells'] += int(n_bad)
            joints.append(joint)
            tgts.append(pt)
        t = np.concatenate(tgts)
        return ParentPrior(Hm, Hf, joint=np.concatenate(joints, axis=0),
                           joint_rows=st.fam_of_t[t])

    _v_freq32 = False      # V (`_snipar_lik`) is at the run's double-precision frequency

    def _freq_arrays(self, plan, block):
        if plan.state.use_pc:
            return _pc_freq_arrays(plan.state, block)
        return super()._freq_arrays(plan, block)

    @staticmethod
    def _ibd_direct(plan, block):
        """Build/cache the IBD dictionary for a chromosome run directly from `st.segs`
        without invoking snipar's Cython core."""
        st = plan.state
        if st.ibd_mode is None:
            return {}
        key = (block.run.start, block.run.stop)
        if st.cache_key == key:
            return st.cache_ibd
        seg = st.segs.get(block.chrom if st.chrom is not None else '*')
        ibd = {}
        if seg is not None:
            id1, id2, s0, e0, v0 = seg
            for a, b, ss, ee, vv in zip(id1.tolist(), id2.tolist(),
                                        s0.tolist(), e0.tolist(), v0.tolist()):
                k = (a, b) if a <= b else (b, a)
                ibd.setdefault(k, []).append((ss, ee, vv))
        st.cache_key, st.cache_ibd = key, ibd
        return ibd

    def impute_block(self, plan, block):
        from .._snipar_lik import block_posterior
        from .._snipar_pcov import SniparFamilies, NAN_INT
        st, opt = plan.state, plan.state.options
        if st.ibd_mode != 'infer':
            if st.lin is None:
                offspring = [[] for _ in range(st.n_targets)]
                for loc, t in zip(st.kid_loc.tolist(), st.kid_t.tolist()):
                    offspring[t].append(loc)
                parent = np.full(st.n_targets, -1, dtype=np.int64)
                mo_ok = st.mo_row >= 0
                fa_ok = (~mo_ok) & (st.fa_row >= 0)
                if mo_ok.any():
                    parent[mo_ok] = np.searchsorted(st.rows, st.mo_row[mo_ok])
                if fa_ok.any():
                    parent[fa_ok] = np.searchsorted(st.rows, st.fa_row[fa_ok])
                st.fam_t = np.arange(st.n_targets, dtype=np.int64)
                st.parent = parent
                st.fam_of_t = st.fam_t
                st.rel_f = np.zeros(st.n_targets, dtype=bool)
                st.rel_f[st.rel_t] = True
                st.lin = SniparFamilies(offspring, parent, st.iid)
            g = np.asarray(block.g)[st.core_loc]
            ph = (None if st.phased is None
                  else st.phased[st.rows[:, None], block.ext_cols[None, :]])
            freqs, _ = self._freq_arrays(plan, block)
            pos = st.pos[block.ext_cols] if st.pos is not None else block.ext_cols + 1
            ibd = self._ibd_direct(plan, block)
            G8 = np.where((g >= 0) & (g <= 2), g, NAN_INT).astype(np.int8)
            PH8 = None
            if ph is not None:
                pa = np.asarray(ph)
                PH8 = np.where((pa >= 0) & (pa <= 1), pa, NAN_INT).astype(np.int8)
            post = block_posterior(st.lin, G8, freqs, ibd, pos, prior=self._prior(plan, block),
                                   core=block.core, PH=PH8, use_backup=bool(opt['backup']),
                                   half_window=int(opt['half_window']),
                                   ibd_threshold=float(opt['ibd_threshold']),
                                   obs_is_mother=st.obs_is_mother[st.fam_t])
            if plan.pcov_sums is not None:
                self._pcov_add(plan, block, post.S, post.S, post.V, post.D)
            if not block.per_parent:
                return self._to_targets(plan, post.S)
            return self._to_targets(plan, post.S, post.mother, post.father)
        c = self._call_core(plan, block)
        if st.lin is None:
            st.lin = SniparFamilies(c.res['offspring'], c.res['parent'], st.iid)
            st.fam_of_t = np.full(st.n_targets, -1, dtype=np.int64)
            st.fam_of_t[st.fam_t] = np.arange(st.fam_t.size)
            st.rel_f = np.zeros(st.fam_t.size, dtype=bool)
            st.rel_f[st.fam_of_t[st.rel_t]] = True
        if not st.rel_t.size and plan.pcov_sums is None:
            # nobody has relatives and no variance is wanted: snipar with backup
            if not block.per_parent:
                return self._to_targets(plan, c.S)
            return self._to_targets(plan, c.S, *self._per_parent(plan, c))
        G8 = np.where((c.g >= 0) & (c.g <= 2), c.g, NAN_INT).astype(np.int8)
        PH8 = None
        if c.ph is not None:
            pa = np.asarray(c.ph)
            PH8 = np.where((pa >= 0) & (pa <= 1), pa, NAN_INT).astype(np.int8)
        post = block_posterior(st.lin, G8, c.freqs, c.ibd, c.pos, prior=self._prior(plan, block),
                               core=block.core, PH=PH8, use_backup=bool(opt['backup']),
                               half_window=int(opt['half_window']),
                               ibd_threshold=float(opt['ibd_threshold']),
                               obs_is_mother=st.obs_is_mother[st.fam_t])
        rel = st.rel_f[:, None]
        S = np.where(rel, post.S, c.S)
        if plan.pcov_sums is not None:
            # couples without relatives are checked against the core (the parity of HB-1)
            self._pcov_add(plan, block, S, post.S, post.V, post.D, check=~st.rel_f)
        if not block.per_parent:
            return self._to_targets(plan, S)
        mo, fa = self._per_parent(plan, c)
        return self._to_targets(plan, S, np.where(rel, post.mother, mo),
                                np.where(rel, post.father, fa))
