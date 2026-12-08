"""`observed`: the parental sum of probands whose two parents are both genotyped (design 5.1).

    S_hat = G_m + G_f,   a missing call filled with mu = 2 p (never p)

It covers a proband when both parents are genotyped (token 'trio').  One target per couple,
shared by full sibs.  theta = theta_perp = 1 and tau2 = 0, except at missing calls (the
engine reports how many target cells had one in `diagnostics['filled_cells']`).  An MZ group
used as a parent is one node: its members share the weight (their mean).
"""
import numpy as np

from .._plan import LinearPlan, accuracy, assemble, node_entries, parent_moments
from .._registry import Method, register


@register('observed')
class Observed(Method):
    kind = 'linear'
    requires = frozenset({'trio'})
    targets = frozenset({'par_sum'})

    def plan(self, ctx):
        fam, probands = ctx.fam, ctx.probands
        pp = fam.parents_of(probands)
        if probands.size and not np.all((pp.status[:, 0] == 0) & (pp.status[:, 1] == 0)):
            raise ValueError("observed needs both parents genotyped for every proband; give "
                             "the probands covers() selects, or use a cascade")
        couples = fam.couples()
        uc, target = np.unique(pp.couple, return_inverse=True)
        mo, fa = couples.mother[uc], couples.father[uc]
        t = uc.size
        i1, r1, w1 = node_entries(fam, mo, 0.5)
        i2, r2, w2 = node_entries(fam, fa, 0.5)
        rows, W = assemble(t, np.concatenate([i1, i2]), np.concatenate([r1, r2]),
                           np.concatenate([w1, w2]))
        var_t, tau2_self, _ = parent_moments(fam, mo, fa)
        tau2 = np.zeros(t)
        theta, theta_perp = accuracy(tau2, var_t, tau2_self)
        return LinearPlan(
            key=self.label, rows=rows, W=W, probands=probands, target=target.ravel(),
            theta=theta, theta_perp=theta_perp, tau2=tau2, var_target=var_t,
            status=np.zeros((probands.size, 2), dtype=np.int8),
            n_relatives=np.full(t, 2.0), eff_n_relatives=np.full(t, 2.0),
            target_ids=np.array(['c%d' % c for c in uc]), count_filled=True,
            info_split=np.column_stack([theta_perp, np.zeros((t, 3))]))
