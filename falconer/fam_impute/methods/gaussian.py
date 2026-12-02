"""`glaive`: the conditional-Gaussian engine, covariance form (design 5.4; task FI-3a).

    glaive                      degree 3 (relationships of degree <= 3 link a group), population
                                mean; the BLUP of the mean parent from every genotyped node of
                                the proband's group (falconer.fam_impute._gaussian)
    glaive:degree=K             a different cap; degree=none: the whole pedigree component
    glaive:mean=pc              the same weights on the PC mean of task FI-4 (the run's
                                `mean=` model; the former glaive_PC); label 'glaive[pc]'
    glaive:max_component=N      groups larger than N genotyped nodes are solved per target
                                on neighborhoods (default 2000)
    glaive:decompose=0          skip the theta_perp decomposition (it is on the plan:
                                `fam_impute.plan(fam, 'glaive').theta_perp_by`)
    glaive:form=precision       the precision form (task FI-3b, falconer.fam_impute._precision):
                                the same BLUP on the whole pedigree component (degree none,
                                which it implies) through Henderson's Q_LL, for pedigrees known
                                as a whole; tau2 from the selected inverse, no decomposition

Coverage: a proband with at least one genotyped relative within the degree cap (any genotyped
relative when degree is none), glaive's rule that a lone proband gets no glaive row; the
cascade then falls through to uaf_pop, whose estimate is the same lone-proband BLUP.  On a
`FamilyEnsemble` the plan is the mixture over its members (`_ensemble.mixture_plan`).

Weights and accuracies are in sigma^2 units and do not depend on the mean model: the plan is
on centered genotypes, and the engine adds the run's means (uniform, or a non-uniform model
through `MeanModel.apply_centered`, which reads the plan's `slots` and `rep_row`).
"""
import numpy as np

from .._ensemble import FamilyEnsemble, mixture_plan
from .._gaussian import MAX_COMPONENT, covariance_plan
from .._registry import Coverage, Method, register


def _degree(v):
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in ('none', 'all', 'inf', '0', ''):
        return None
    d = int(s)
    if d < 1:
        raise ValueError('degree must be a positive integer or none')
    return d


def _bool(v):
    if isinstance(v, str):
        return v.strip().lower() not in ('0', 'false', 'no', 'off')
    return bool(v)


def _form(v):
    v = str(v).strip().lower()
    if v not in ('covariance', 'precision'):
        raise ValueError("glaive: form must be 'covariance' or 'precision'")
    return v


def _mean(v):
    v = str(v).strip().lower()
    if v not in ('pop', 'pc'):
        raise ValueError("glaive: mean must be 'pop' or 'pc'")
    return v


@register('glaive')
class Glaive(Method):
    kind = 'linear'
    requires = frozenset({'any_relative'})
    targets = frozenset({'par_sum'})
    params = {'degree': (_degree, 3), 'mean': (_mean, 'pop'),
              'max_component': (int, MAX_COMPONENT), 'decompose': (_bool, True),
              'form': (_form, 'covariance')}

    def __init__(self, key=None, **params):
        super().__init__(key, **params)
        self.options['degree'] = _degree(self.options['degree'])
        if self.options['form'] == 'precision':
            if 'degree' in params and self.options['degree'] is not None:
                raise ValueError('glaive:form=precision conditions on the whole pedigree '
                                 'component: it takes no degree cap')
            self.options['degree'] = None

    @property
    def label(self):
        return self.key if self.options['mean'] == 'pop' else '%s[pc]' % self.key

    def covers(self, fam, probands):
        d = self.options['degree']
        cov = Coverage.of(fam, probands)
        if d is None:
            return cov.token('any_relative')
        if d <= 4:
            return cov.token('deg_leq%d' % d)
        pp = cov._parents()
        out = np.zeros(probands.size if hasattr(probands, 'size') else len(probands), bool)
        inn = pp.node >= 0
        if inn.any():
            rel = fam.relatives(pp.node[inn], d, min_degree=1, genotyped_only=True)
            out[inn] = np.diff(rel.indptr) > 0
        return out

    def plan(self, ctx):
        pcm = getattr(ctx.mean, 'n_pcs', 0) > 0 if ctx.mean is not None else None
        if self.options['mean'] == 'pc' and pcm is False:
            raise ValueError("glaive:mean=pc needs the run's PC mean model (impute(..., "
                             "mean='pc'), task FI-4)")
        if self.options['mean'] == 'pop' and pcm:
            raise ValueError("glaive uses the population mean; for the PC mean use "
                             "'glaive:mean=pc'")
        kw = dict(degree=self.options['degree'], max_component=self.options['max_component'])
        if self.options['form'] == 'precision':
            from .._precision import precision_plan
            if isinstance(ctx.fam, FamilyEnsemble):
                raise NotImplementedError('glaive:form=precision on a FamilyEnsemble')
            return precision_plan(ctx.fam, ctx.probands, key=self.label)
        if isinstance(ctx.fam, FamilyEnsemble):
            return mixture_plan(ctx.fam, ctx.probands, key=self.label, **kw)
        return covariance_plan(ctx.fam, ctx.probands, key=self.label,
                               decompose=self.options['decompose'], **kw)
