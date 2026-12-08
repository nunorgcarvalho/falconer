"""`af_pc` and `uaf_pc`: the frequency-only methods under the PC mean (design 5.2 and 5.6).

    af_pc    T_hat = mu_T                     theta = 0, the reference floor
    uaf_pc   T_hat = mu_T + (g - mu_i) / 2    the lone-proband BLUP: theta = 1/2, theta_perp = 0

with mu_i = 2 f_i the proband's own expected dosage and mu_T = 2 f_lat the mean of the parents,
f_lat the frequency at the ancestry of a *latent* parent of the proband alone: the shrunk
no-parent model with the proband as its one child (`PCMeanModel.lone_design`; review S3).  Both
are strictly lone-proband methods, so a genotyped parent's genotype and score are not used.
`uaf_pc = af_pc + (g - mu_i) / 2` exactly, as `uaf_pop = af_pop + (g - mu) / 2`.  A missing
proband call contributes mu_i, so T_hat = mu_T there.

They require the PC mean: the engine builds it (`mean='pc'`) when the run's mean is not set;
options of the model go in `impute(..., mean_options={...})`, or pass `mean=MeanModel.pc(...)`.
One target per proband.  Accuracies are the lone-proband ones of the pooled covariance
(design 3.3, review S7): `uaf_pc` has tau2 = (1 + F)/4, `af_pc` tau2 = Var(T).
"""
import numpy as np
import scipy.sparse as sp

from .._plan import LinearPlan, accuracy, parent_moments
from .._registry import Method, register


def _pc_model(ctx, key):
    mean = ctx.mean
    if mean is None or getattr(mean, 'kind', None) != 'pc':
        raise ValueError("%s needs the PC mean (mean='pc', or MeanModel.pc(...)); the run's "
                         "mean is %r" % (key, getattr(mean, 'kind', None)))
    return mean


@register('af_pc')
class AFPC(Method):
    kind = 'linear'
    requires = frozenset({'proband', 'pcs'})
    targets = frozenset({'par_sum'})

    def plan(self, ctx):
        model = _pc_model(ctx, self.key)
        fam, probands = ctx.fam, ctx.probands
        p = probands.size
        pp = fam.parents_of(probands)
        var_t, tau2_self, _ = parent_moments(fam, pp.mother, pp.father)
        # the shared af_pop target reports the outbred values; here Var(T) per proband
        tau2 = var_t.copy()
        theta, theta_perp = accuracy(tau2, var_t, tau2_self)
        D = model.lone_design(probands)
        plan = LinearPlan(
            key=self.label, rows=np.zeros(0, dtype=np.int64), W=sp.csr_matrix((p, 0)),
            probands=probands, target=np.arange(p, dtype=np.int64), theta=theta,
            theta_perp=theta_perp, tau2=tau2, var_target=var_t,
            status=np.ones((p, 2), dtype=np.int8), n_relatives=np.zeros(p),
            eff_n_relatives=np.zeros(p), target_ids=np.array(['p%d' % r for r in probands]),
            info_split=np.zeros((p, 4)))
        plan.mean_design = (D, D)
        return plan


@register('uaf_pc')
class UAFPC(Method):
    kind = 'linear'
    requires = frozenset({'proband', 'pcs'})
    targets = frozenset({'par_sum'})

    def plan(self, ctx):
        model = _pc_model(ctx, self.key)
        fam, probands = ctx.fam, ctx.probands
        p = probands.size
        pp = fam.parents_of(probands)
        var_t, tau2_self, f_child = parent_moments(fam, pp.mother, pp.father)
        tau2 = 0.25 * (1.0 + f_child)
        theta, theta_perp = accuracy(tau2, var_t, tau2_self)
        D = model.lone_design(probands)
        plan = LinearPlan(
            key=self.label, rows=probands, W=0.5 * sp.identity(p, format='csr'),
            probands=probands, target=np.arange(p, dtype=np.int64), theta=theta,
            theta_perp=theta_perp, tau2=tau2, var_target=var_t,
            status=np.ones((p, 2), dtype=np.int8), n_relatives=np.zeros(p),
            eff_n_relatives=np.zeros(p), target_ids=np.array(['p%d' % r for r in probands]),
            info_split=np.zeros((p, 4)))
        plan.mean_design = (D, D)
        return plan
