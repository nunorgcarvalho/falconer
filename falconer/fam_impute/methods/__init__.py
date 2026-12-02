"""Methods of fam_impute.  Every module here (not starting with an underscore) is imported when
fam_impute is imported and registers its methods with `falconer.fam_impute.register`, so a new
method is a new file and touches no shared one.

Writing a linear method (tasks FI-2, FI-3a, FI-4: the engine does the rest)
---------------------------------------------------------------------------
    import numpy as np
    from falconer.fam_impute import (Method, register, LinearPlan, assemble, node_entries,
                                     parent_moments, accuracy)

    @register(['my_a', 'my_b'])                     # keys; `key:name=value` carries parameters
    class MyMethod(Method):
        kind = 'linear'
        requires = frozenset({'trio'})              # coverage tokens (see _registry.py)
        targets = frozenset({'par_sum'})
        params = {'weights': (str, 'blup')}         # optional: parameters the key may set

        @property
        def label(self):                            # `source` and the manifest name
            return '%s[%s]' % (self.key, self.options['weights'])

        def covers(self, fam, probands):            # optional: the default is the AND of the
            ...                                     # graph tokens in `requires`

        def plan(self, ctx):                        # once per run, for ctx.probands only
            fam, probands = ctx.fam, ctx.probands   # every proband here is covered
            pp = fam.parents_of(probands)           # status, couple, parent rows ...
            ...                                     # one W row per target (a couple, a proband)
            rows, W = assemble(n_targets, target_idx, genotype_rows, weights)
            return LinearPlan(key=self.label, rows=rows, W=W, probands=probands,
                              target=target_of_each_proband, theta=..., theta_perp=...,
                              tau2=..., status=status, weights='blup')

The plan is on the mean-parent scale T = (G_m + G_f) / 2 (0..2): the engine returns
2 (mu_T + W (g - mu)) as the parental sum (`LinearPlan.scale`), with mu = 2 p from the run's
mean model, so a missing genotype call is filled with 2 p (centered value 0) and W needs no
special case for it.  Weights, theta, theta_perp and tau2 are in sigma^2 units; `parent_moments`
and `accuracy` give Var(T) and the reference variance for them.  `mode='renormalized'` is the
exact-missingness variant (equal weights: a mean over the called members).  Build the plan from
the graph only: `fam_impute.plan(fam, 'my_a')` runs it without genotypes.

Writing a block method (FI-5; see snipar.py): `kind = 'block'`, `prepare(ctx)` returns a
`BlockPlan` (rows, targets, status, `state`, and optionally `halo`, `split_chrom`, `min_snps`) and
`impute_block(plan, block)` returns the (b, n_targets) values of the parental sum for the block,
NaN where not imputed, or a tuple (par_sum, mother, father) when `block.per_parent` is set.  The
engine decodes `plan.rows` as float32 dosages (NaN missing) for the block plus `halo` SNPs on
each side (clamped to the chromosome run, which `split_chrom` makes the block lie in); `block`
(see `_engine.Block`) carries `g`, `core`, the SNP indices, 2 p, `chrom`, `invalid` and
`read(rows, sl)` for whole-run reads.  A method whose coverage depends on the run's inputs
overrides `run_covers(fam, probands, ctx)`.

Under the PC mean (`MeanModel.pc`, `_pcfreq.py`) no linear method needs to change: the mean of a
target is the mean of its probands' parents, taken from the graph, and mu_l of every genotype
row from the model.  A method whose targets are not the parents of its probands (or that wants
other parents' ancestry, as uaf_pc does) sets `plan.mean_design = (D_mother, D_father)`, two
(n_targets, K+1) design arrays (`PCMeanModel.parent_design`, `lone_design`).  A method that
needs the PC mean lists the run token 'pcs' in `requires`; the engine then builds it when the
run's mean is not set.  See freq_pc.py.

Examples: observed.py, freq.py and freq_pc.py in this directory.
"""
