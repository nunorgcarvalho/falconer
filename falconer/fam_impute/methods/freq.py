"""`af_pop` and `uaf_pop`: the frequency-only methods (design 5.2).

    af_pop    T_hat = mu_T = 2 p         the theta = 0 reference floor; one target for all
                                         probands (the estimate does not depend on them)
    uaf_pop   T_hat = 2 p + (g - 2 p)/2  the lone-proband BLUP: theta = 1/2, theta_perp = 0

(S_hat = 2 T_hat.)  A missing proband call contributes its expectation, so T_hat = 2 p there.
`uaf_pop` has one target per proband.  Both take the population frequencies from the run's
mean model (in-sample, or `freq=`); they refuse a PC mean (`uaf_pc` and `af_pc` come with
FI-4).  Accuracies are in sigma^2 units: uaf has tau2 = (1 + F)/4 for a proband of inbreeding
F (1/4 outbred), af has tau2 = Var(T) (1/2 outbred; the shared af target reports the outbred
values).
"""
import numpy as np
import scipy.sparse as sp

from .._plan import LinearPlan, accuracy, parent_moments
from .._registry import Method, register


def _require_pop_mean(ctx, key):
    if ctx.mean is not None and getattr(ctx.mean, 'kind', None) == 'pc':
        raise ValueError("%s uses the population mean; for a PC mean use the *_pc method" % key)


@register('af_pop')
class AFPop(Method):
    kind = 'linear'
    requires = frozenset({'proband'})
    targets = frozenset({'par_sum'})

    def plan(self, ctx):
        _require_pop_mean(ctx, self.key)
        p = ctx.probands.size
        var_t, tau2_self, _ = parent_moments(None, [-1], [-1])
        tau2 = var_t.copy()
        theta, theta_perp = accuracy(tau2, var_t, tau2_self)
        return LinearPlan(
            key=self.label, rows=np.zeros(0, dtype=np.int64), W=sp.csr_matrix((1, 0)),
            probands=ctx.probands, target=np.zeros(p, dtype=np.int64), theta=theta,
            theta_perp=theta_perp, tau2=tau2, var_target=var_t,
            status=np.ones((p, 2), dtype=np.int8), n_relatives=[0.0], eff_n_relatives=[0.0],
            target_ids=np.array(['pop']), info_split=np.zeros((1, 4)))


@register('uaf_pop')
class UAFPop(Method):
    kind = 'linear'
    requires = frozenset({'proband'})
    targets = frozenset({'par_sum'})

    def plan(self, ctx):
        _require_pop_mean(ctx, self.key)
        fam, probands = ctx.fam, ctx.probands
        p = probands.size
        pp = fam.parents_of(probands)
        var_t, tau2_self, f_child = parent_moments(fam, pp.mother, pp.father)
        tau2 = 0.25 * (1.0 + f_child)               # Var(T - T_hat) with weight 1/2
        theta, theta_perp = accuracy(tau2, var_t, tau2_self)
        return LinearPlan(
            key=self.label, rows=probands, W=0.5 * sp.identity(p, format='csr'),
            probands=probands, target=np.arange(p, dtype=np.int64), theta=theta,
            theta_perp=theta_perp, tau2=tau2, var_target=var_t,
            status=np.ones((p, 2), dtype=np.int8), n_relatives=np.zeros(p),
            eff_n_relatives=np.zeros(p), target_ids=np.array(['p%d' % r for r in probands]),
            info_split=np.zeros((p, 4)))
