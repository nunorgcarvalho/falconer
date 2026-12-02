"""`glaive`: the conditional-Gaussian engine, covariance form (design 5.4; task FI-3a).

    glaive                      degree 3 (relationships of degree <= 3 link a group), population
                                mean; the BLUP of the mean parent from every genotyped node of
                                the proband's group (falconer.fam_impute._gaussian)
    glaive:degree=K             a different cap; degree=none: the whole pedigree component
    glaive:mean=pc              the same weights on the PC mean of task FI-4 (the run's
                                `mean=` model; the former glaive_PC); label 'glaive[pc]'
    glaive:max_component=N      groups larger than N genotyped nodes are solved per target
                                on neighborhoods (default 2000): the dense-cohort path of
                                design 8.6, with the two-set P between neighbors
    glaive:max_relatives=N      cap on a neighborhood's conditioning set, keeping the members
                                of highest s (default 200; none: no cap)
    glaive:decompose=0          skip the theta_perp decomposition (it is on the plan:
                                `fam_impute.plan(fam, 'glaive').theta_perp_by`)
    glaive:form=precision       the precision form (task FI-3b, falconer.fam_impute._precision):
                                the same BLUP on the whole pedigree component (degree none,
                                which it implies) through Henderson's Q_LL, for pedigrees known
                                as a whole; tau2 from the selected inverse, no decomposition.
                                Expected kinship on a pedigree only: not on a FamilyEnsemble
                                or a from_structure graph (moment tables have no A^-1)

Coverage: a proband with at least one genotyped relative within the degree cap (any genotyped
relative when degree is none), glaive's rule that a lone proband gets no glaive row; the
cascade then falls through to uaf_pop, whose estimate is the same lone-proband BLUP.  On a
`FamilyEnsemble` the plan is the mixture over its members (`_ensemble.mixture_plan`).  On a
`FamilyGraph.from_structure` graph it is the moment-table path (`_structure.structure_plan`), in
the run's kinship mode (`impute(..., kinship='expected'|'realized')`).

Weights and accuracies are in sigma^2 units and do not depend on the mean model: the plan is
on centered genotypes, and the engine adds the run's means (uniform, or a non-uniform model
through `MeanModel.apply_centered`, which reads the plan's `slots` and `rep_row`).
"""
import numpy as np

from .._ensemble import FamilyEnsemble, mixture_plan
from .._gaussian import MAX_COMPONENT, MAX_RELATIVES, covariance_plan
from .._precision import precision_plan
from .._registry import Coverage, Method, register
from .._structure import structure_plan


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


def _cap(v):
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in ('none', 'inf', ''):
        return None
    d = int(s)
    if d < 1:
        raise ValueError('max_relatives must be a positive integer or none')
    return d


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
              'form': (_form, 'covariance'),
              'max_relatives': (_cap, MAX_RELATIVES)}

    def __init__(self, key=None, **params):
        super().__init__(key, **params)
        self.options['degree'] = _degree(self.options['degree'])
        if self.options['form'] == 'precision':
            if 'degree' in params and self.options['degree'] is not None:
                raise ValueError('glaive:form=precision conditions on the whole pedigree '
                                 'component: it takes no degree cap')
            self.options['degree'] = None
        self.options['max_relatives'] = _cap(self.options['max_relatives'])
        if self.options['mean'] == 'pc':
            # the engine builds the PC mean (FI-4) when a method asks for the 'pcs' token
            self.requires = frozenset(self.requires | {'pcs'})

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
        pcm = getattr(ctx.mean, 'kind', None) == 'pc' if ctx.mean is not None else None
        if self.options['mean'] == 'pc' and pcm is False:
            raise ValueError("glaive:mean=pc needs the run's PC mean model (impute(..., "
                             "mean='pc'), task FI-4)")
        if self.options['mean'] == 'pop' and pcm:
            raise ValueError("glaive uses the population mean; for the PC mean use "
                             "'glaive:mean=pc'")
        kw = dict(degree=self.options['degree'], max_component=self.options['max_component'],
                  max_relatives=self.options['max_relatives'])
        mode = (ctx.options or {}).get('kinship', 'expected')
        if self.options['form'] == 'precision':
            # Henderson's A^-1 needs one pedigree known as a whole, in expected kinship
            if isinstance(ctx.fam, FamilyEnsemble):
                raise NotImplementedError('glaive:form=precision on a FamilyEnsemble')
            if getattr(ctx.fam, 'moments', None) is not None:
                raise NotImplementedError('glaive:form=precision needs a pedigree (from_pedigree, '
                                          'from_parents, from_table): a from_structure graph '
                                          'holds moment tables, which have no A^-1; use '
                                          'glaive (the moment-table path)')
            if mode != 'expected':
                raise NotImplementedError("glaive:form=precision is in expected kinship only, "
                                          "not kinship=%r" % mode)
            return precision_plan(ctx.fam, ctx.probands, key=self.label)
        if isinstance(ctx.fam, FamilyEnsemble):
            if self.options['mean'] == 'pc':
                raise NotImplementedError("glaive:mean=pc on a FamilyEnsemble (the mean parent "
                                          "differs between member pedigrees)")
            return mixture_plan(ctx.fam, ctx.probands, key=self.label, **kw)
        if getattr(ctx.fam, 'moments', None) is not None or mode != 'expected':
            # FamilyGraph.from_structure: the moment-table path, expected or realized (FI-6)
            return structure_plan(ctx.fam, ctx.probands, key=self.label, kinship=mode,
                                  decompose=self.options['decompose'], **kw)
        return covariance_plan(ctx.fam, ctx.probands, key=self.label,
                               decompose=self.options['decompose'], **kw)
