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

A record has two generic views, so that a caller can log any tool's result the same way:

* `table()`: one `Estimate(name, estimate, se)` row per reported parameter.  The names are
  stable and documented by each subclass (for example "var_1", "h2", "intercept"); se is NaN
  when the tool reports none.
* `to_dict()`: a flat, JSON-safe dict of the record's fields: floats, ints, bools, strings,
  None and (nested) lists; NaN is kept.  Dict fields (timing, diagnostics, ...) are flattened
  with dotted keys ("timing.fit"), nested records likewise ("h2_1.h2").  Fields a subclass
  names in `_dict_exclude` (large per-individual or per-SNP arrays, live objects) and values
  that have no JSON form are left out.

A tool's record adds its own fields and overrides `_params()`, which yields the
(name, estimate, se) triples behind `table()`.
"""
import math
from dataclasses import dataclass, field, fields
from typing import NamedTuple

import numpy as np

__all__ = ['Estimate', 'Result']


class Estimate(NamedTuple):
    """One row of `Result.table()`."""
    name: str
    estimate: float
    se: float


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
        """(name, estimate, se) for every reported parameter; overridden by each tool."""
        return ()

    def table(self):
        """[Estimate(name, estimate, se), ...]: one row per reported parameter."""
        return [Estimate(str(n), as_float(e), as_float(s)) for n, e, s in self._params()]

    def to_dict(self):
        """Flat, JSON-safe dict of the record's fields (see the module docstring)."""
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
        return out
