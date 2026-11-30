"""Result records of the suite's in-memory API (`falconer.greml`, and the ldsc / prscs
modules built the same way).

Every in-memory entry point returns a dataclass derived from `Result`.  The conventions are
the same for all tools:

* scalar estimates and standard errors are Python floats, NaN where a value is undefined
  (never the string 'NA' the file formats use);
* vectors and matrices are NumPy arrays;
* `messages`: the lines the command-line tool would print for this analysis;
* `timing`: seconds spent per stage, {stage: seconds};
* `diagnostics`: anything else worth keeping (solver, iteration counts, warnings, ...).

Named estimates
---------------
`table()` returns one `Estimate` per reported quantity.  Each carries its parts:

* `param`: the quantity, a name fixed by the tool ('var', 'h2', 'rg', 'enrichment',
  'intercept', ...);
* `label`: the user-facing component the quantity refers to (a GRM, an annotation, an LD
  panel, a covariate, ...), as a string, or None;
* `traits`: a tuple of trait names, empty, one or two;

and a display name derived from them in one place, `estimate_name`:

    name   := param [ "[" label "]" ] [ "(" trait { "," trait } ")" ]

for example 'h2', 'h2_liab', 'var_e', 'var[snp]', 'h2[coding]', 'rg[snp](edu,income)'.
Quantities that are not about a user label have no label and keep plain names ('var_e',
'rg_g', 'intercept', 'mean_chisq', ...); a label is always in brackets, so any string is a
legal label and cannot collide with them.  Use `get(param, label, traits)` to look up an
estimate by its parts rather than parsing names.

Generic views
-------------
A record has two generic views, so that a caller can log any tool's result the same way:

* `table()`: [Estimate(name, estimate, se, param, label, traits), ...]; se is NaN when the
  tool reports none.
* `to_dict()`: a flat, JSON-safe dict: the record's fields (floats, ints, bools, strings,
  None and (nested) lists; NaN is kept), plus every row of `table()` as
  "estimate.<name>" and "se.<name>".  Dict fields (timing, diagnostics, ...) are flattened
  with dotted keys ("timing.fit"), nested records likewise ("h2_1.h2").  Fields a subclass
  names in `_dict_exclude` (large per-individual or per-SNP arrays, live objects) and values
  that have no JSON form are left out.

A tool's record adds its own fields and overrides `_params()`, which yields
(param, label, traits, estimate, se) for every reported quantity.
"""
import math
from dataclasses import dataclass, field, fields
from typing import NamedTuple

import numpy as np

__all__ = ['Estimate', 'Result', 'estimate_name']


class Estimate(NamedTuple):
    """One row of `Result.table()` (see the module docstring).

    name      display name, estimate_name(param, label, traits)
    estimate  float, NaN where undefined
    se        float, NaN when the tool reports none
    param     the quantity ('var', 'h2', 'rg', 'enrichment', 'intercept', ...)
    label     the user-facing component it refers to (str), or None
    traits    tuple of trait names (empty, one or two)

    The first three fields are those of the earlier (name, estimate, se) rows, so e.name,
    e[0], e[:3] and `name, est, se, *_ = e` read the same."""
    name: str
    estimate: float
    se: float
    param: str
    label: object
    traits: tuple


def _traits(traits):
    if traits is None:
        return ()
    if isinstance(traits, str):
        return (traits,)
    return tuple(str(t) for t in traits)


def estimate_name(param, label=None, traits=()):
    """The display name of an estimate: param, then [label] when there is one, then
    (t1) or (t1,t2) when there are traits.  traits: a sequence of names, or one name."""
    name = str(param)
    if label is not None:
        name += '[%s]' % label
    traits = _traits(traits)
    if traits:
        name += '(%s)' % ','.join(traits)
    return name


def as_float(x):
    """float(x), with None and the file formats' 'NA' as NaN."""
    if x is None or (isinstance(x, str) and x.strip().upper() in ('NA', 'NAN', '')):
        return math.nan
    return float(x)


_SKIP = object()


def _jsonable(v):
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    if isinstance(v, np.ndarray):
        if v.dtype.kind in 'biuf':
            return v.tolist()
        if v.dtype.kind in 'US':
            return v.astype(str).tolist()
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        out = [_jsonable(x) for x in v]
        return _SKIP if any(x is _SKIP for x in out) else out
    return _SKIP


def _flatten(prefix, v, out):
    if isinstance(v, Result):
        for k, x in v.to_dict().items():
            out[prefix + '.' + k] = x
    elif isinstance(v, dict):
        for k, x in v.items():
            _flatten(prefix + '.' + str(k), x, out)
    else:
        j = _jsonable(v)
        if j is not _SKIP:
            out[prefix] = j


@dataclass
class Result:
    """Base of every result record (see the module docstring)."""
    messages: list = field(default_factory=list, kw_only=True, repr=False)
    timing: dict = field(default_factory=dict, kw_only=True, repr=False)
    diagnostics: dict = field(default_factory=dict, kw_only=True, repr=False)

    # field names that to_dict() leaves out (a class attribute, not a field)
    _dict_exclude = ()

    def _params(self):
        """(param, label, traits, estimate, se) for every reported quantity; overridden by
        each tool.  label: str or None; traits: a tuple of trait names."""
        return ()

    def table(self):
        """[Estimate(name, estimate, se, param, label, traits), ...]: one row per reported
        quantity (see the module docstring)."""
        out = []
        for param, label, traits, est, se in self._params():
            label = None if label is None else str(label)
            traits = _traits(traits)
            out.append(Estimate(estimate_name(param, label, traits), as_float(est), as_float(se),
                                str(param), label, traits))
        return out

    def get(self, param, label=None, traits=()):
        """The Estimate of quantity `param` for `label` (None: none) and `traits` (a tuple
        of names, or one name; empty: none).  Raises KeyError if the record has none."""
        label = None if label is None else str(label)
        traits = _traits(traits)
        rows = self.table()
        for e in rows:
            if e.param == param and e.label == label and e.traits == traits:
                return e
        raise KeyError('%s: no such estimate; this result has %s'
                       % (estimate_name(param, label, traits), ', '.join(e.name for e in rows) or 'none'))

    def to_dict(self):
        """Flat, JSON-safe dict of the record's fields and estimates (see the module
        docstring)."""
        out = {}
        for f in fields(self):
            if f.name not in self._dict_exclude:
                v = getattr(self, f.name)
                if isinstance(v, (dict, Result)):
                    _flatten(f.name, v, out)
                else:
                    j = _jsonable(v)
                    if j is not _SKIP:
                        out[f.name] = j
        for e in self.table():
            out['estimate.' + e.name] = e.estimate
            out['se.' + e.name] = e.se
        return out
