"""The method registry, coverage tokens and the cascade (design sections 3.4 and 5.8).

A method is a small class derived from `Method`, registered under one or several keys:

    from falconer.fam_impute import Method, register, LinearPlan

    @register('my_method')                        # or register(['lin_eq1', 'lin_eq2'], Lin)
    class MyMethod(Method):
        kind = 'linear'
        requires = frozenset({'trio'})            # coverage tokens (below)
        targets = frozenset({'par_sum'})
        def plan(self, ctx):                      # -> LinearPlan, once per run
            ...

Put the module in falconer/fam_impute/methods/: every module there is imported on first use of
the registry (`_load_builtin`), so adding a method touches no shared file.

Keys.  `register(keys, factory)`: `keys` is a string or a sequence of strings and `factory`
a callable (usually the class) called as `factory(key, **params)` for each use.  A key resolves
as `'lin_eq2'` or with parameters riding on it, `'lin_eq2:weights=equal'`,
`'glaive:degree=3,mean=pc'`: the parameters arrive as strings in `**params` and the method
converts them (`Method._params` helps).  Objects work too: pass a `Method` instance where a
key is expected.  Registering a key twice is an error unless `replace=True`.  `methods()` lists
the registry.

Coverage tokens (`Method.requires`).  A method is available for a proband when every token
holds for it in the family graph:

    trio          both parents genotyped
    mat, pat      the mother / the father genotyped
    par           at least one parent genotyped
    FS            at least one other genotyped child of the same couple (a full sib)
    deg_eqK       a genotyped relative of degree exactly K (K = 1..4)
    deg_leqK      a genotyped relative of degree 1..K (K = 1..4)
    any_relative  any genotyped relative (kinship > 0)
    proband       always true (the proband's own genotype; the h2est 'proband_genotype')

The graph tokens are decided by `Coverage` from the graph alone.  `Method.covers(fam,
probands)` is the AND of the method's tokens unless the method overrides it.  The run tokens

    ibd, phased, pcs, map

are properties of the run, not of a proband: a method requiring one is unusable when the run
lacks it (an error for a single method, skipped in a cascade).  Degrees are those of
FamilyGraph (kinship: parent, child, full sib = 1; half sib, grandparent, aunt = 2; ...).

Cascade.  `method=[...]` (or a key made with `register_cascade`) gives each proband the first
listed method whose `covers()` includes it; `source` records which.  Probands nothing covers
are NaN with `source == ''`.  `register_cascade('best', [...])` names a cascade; `best` itself
is registered in methods/best.py (task FI-8; transmission first since D-0167).  A named cascade
may pass parameters through to one member (`passthrough=`: `best:tilt=false` reaches its
transmission member).  The members a run skips (a missing run token, `Method.unavailable`) and
why are in the result's `diagnostics['cascade_skipped']`.

In a cascade, a block method's NaN SNPs (snipar without backup, at SNPs the IBD does not cover)
are filled per SNP by the next method that covers the proband; `source` then reads
'snipar+glaive' for the probands whose estimate mixes the two (see the engine).  Under a PC
mean (`mean='pc'`) a member that does not ask for it (no 'pcs' token) uses the population mean
of the same model: only the members with the 'pcs' token (uaf_pc, af_pc, snipar_pc and the
`:mean=pc` forms of glaive, snipar_rel and lin_*) use the ancestry-specific means.  A cascade
registered with a PC form (`pc_keys`, `best`) runs that form when the run has a PC mean
(`Cascade.for_mean`, decision D-0115).
"""
import hashlib
import importlib
import pkgutil
from dataclasses import dataclass, field, replace

import numpy as np

__all__ = ['Method', 'Context', 'Coverage', 'register', 'register_cascade', 'methods',
           'resolve', 'GRAPH_TOKENS', 'RUN_TOKENS', 'Cascade']

GRAPH_TOKENS = ('proband', 'trio', 'mat', 'pat', 'par', 'FS', 'any_relative',
                'deg_eq1', 'deg_eq2', 'deg_eq3', 'deg_eq4',
                'deg_leq1', 'deg_leq2', 'deg_leq3', 'deg_leq4')
RUN_TOKENS = ('ibd', 'phased', 'pcs', 'map')
_MAX_DEGREE = 4
_ANY_DEGREE = 40        # any_relative: kinship down to 2^-41

_REGISTRY = {}          # key -> factory
_CASCADES = {}          # key -> list of keys
_CASCADE_OPTS = {}      # key -> dict of Cascade options
_loaded = False


# ---- context ----------------------------------------------------------------------------------

@dataclass
class Context:
    """What a method's `plan` / `prepare` gets.

    fam        the FamilyGraph
    probands   (p,) int64 sorted distinct genotype rows the method serves (the probands the
               cascade assigned to it)
    mean       the MeanModel (None when a plan is built without genotypes)
    n_rows     number of genotype rows of the input (None when unknown)
    sites      (m,) int64 SNP indices of the run
    options    dict of the run's options (kinship='expected', ...)
    ibd, phased, pcs, chrom, pos, cm
               inputs of the block methods and of the PC mean (None when not given)
    log        callable taking one line, or None"""
    fam: object
    probands: np.ndarray
    mean: object = None
    n_rows: int = None
    sites: np.ndarray = None
    options: dict = field(default_factory=dict)
    ibd: object = None
    phased: object = None
    pcs: object = None
    chrom: object = None
    pos: object = None
    cm: object = None
    log: object = None

    def has(self, token):
        """True when the run supplies the run token `token` (ibd, phased, pcs, map)."""
        if token == 'ibd':
            return self.ibd is not None
        if token == 'phased':
            return self.phased is not None
        if token == 'pcs':
            return self.pcs is not None or getattr(self.mean, 'kind', None) == 'pc'
        if token == 'map':
            return self.pos is not None or self.cm is not None
        raise ValueError('unknown run token %r' % (token,))

    def sub(self, probands):
        """The context for a subset of the probands."""
        return replace(self, probands=np.asarray(probands, dtype=np.int64))

    def say(self, *a):
        if self.log is not None:
            self.log(' '.join(str(x) for x in a))


# ---- coverage -----------------------------------------------------------------------------------

class Coverage:
    """Graph coverage tokens of probands (genotype rows), computed lazily and cached, so a
    cascade and its methods share the work.  `Coverage(fam, probands).token('trio')` is a (p,)
    bool array; a proband that is not in the graph has every token False except 'proband'."""

    def __init__(self, fam, probands):
        self.fam = fam
        self.probands = np.asarray(probands, dtype=np.int64).reshape(-1)
        self._cache = {}
        self._pp = None

    @classmethod
    def of(cls, fam, probands):
        """A shared Coverage of (fam, probands), kept on the graph (the last four): `Method.
        covers` and the cascade reach the same cached tokens through it, so each token is
        computed once per run."""
        probands = np.ascontiguousarray(np.asarray(probands, dtype=np.int64).reshape(-1))
        key = (probands.size, hashlib.blake2b(probands.tobytes(), digest_size=16).digest())
        store = fam.__dict__.setdefault('_coverage_cache', {})
        if key not in store:
            if len(store) >= 4:
                store.pop(next(iter(store)))
            store[key] = cls(fam, probands)
        return store[key]

    def _parents(self):
        if self._pp is None:
            self._pp = self.fam.parents_of(self.probands)
        return self._pp

    def _rel_counts(self, k, any_rel=False):
        """(p,) number of genotyped relatives of degree exactly k (or in any degree)."""
        key = ('rel', 'any') if any_rel else ('rel', k)
        if key not in self._cache:
            node = self._parents().node
            cnt = np.zeros(node.size, dtype=np.int64)
            inn = node >= 0
            if inn.any():
                rel = self.fam.relatives(node[inn], _ANY_DEGREE if any_rel else _MAX_DEGREE,
                                         min_degree=1, genotyped_only=True)
                per = np.diff(rel.indptr)
                if any_rel:
                    cnt[inn] = per
                else:
                    owner = np.repeat(np.arange(per.size), per)
                    sel = rel.degree == k
                    cnt[np.flatnonzero(inn)] = np.bincount(owner[sel], minlength=per.size)
            self._cache[key] = cnt
        return self._cache[key]

    def token(self, name):
        """(p,) bool: does the graph token `name` hold for each proband."""
        if name in self._cache:
            return self._cache[name]
        pp = self._parents()
        n = self.probands.size
        if name == 'proband':
            out = np.ones(n, dtype=bool)
        elif name == 'mat':
            out = pp.status[:, 0] == 0
        elif name == 'pat':
            out = pp.status[:, 1] == 0
        elif name == 'trio':
            out = (pp.status[:, 0] == 0) & (pp.status[:, 1] == 0)
        elif name == 'par':
            out = (pp.status[:, 0] == 0) | (pp.status[:, 1] == 0)
        elif name == 'FS':
            cp = self.fam.couples()
            out = np.zeros(n, dtype=bool)
            ok = pp.couple >= 0
            if ok.any():
                kid_gen = self.fam.genotyped[cp.children]
                per_couple = np.add.reduceat(kid_gen.astype(np.int64), cp.indptr[:-1])
                own = self.fam.genotyped[pp.node[ok]].astype(np.int64)
                out[ok] = (per_couple[pp.couple[ok]] - own) > 0
        elif name == 'any_relative':
            out = self._rel_counts(0, any_rel=True) > 0
        elif name.startswith('deg_eq') and name[6:].isdigit() and 1 <= int(name[6:]) <= _MAX_DEGREE:
            out = self._rel_counts(int(name[6:])) > 0
        elif name.startswith('deg_leq') and name[7:].isdigit() and 1 <= int(name[7:]) <= _MAX_DEGREE:
            out = np.zeros(n, dtype=bool)
            for k in range(1, int(name[7:]) + 1):
                out |= self._rel_counts(k) > 0
        else:
            raise ValueError('unknown coverage token %r (graph tokens: %s; run tokens %s)'
                             % (name, ', '.join(GRAPH_TOKENS), ', '.join(RUN_TOKENS)))
        self._cache[name] = out
        return out

    def all(self, tokens):
        """(p,) bool: every graph token in `tokens` holds (run tokens are ignored here)."""
        out = np.ones(self.probands.size, dtype=bool)
        for t in sorted(tokens):
            if t not in RUN_TOKENS:
                out &= self.token(t)
        return out


# ---- the method base class ---------------------------------------------------------------------

class Method:
    """Base class of a method (see the module docstring).

    Class attributes
      kind       'linear' (returns a LinearPlan) or 'block' (decoded SNP blocks in, imputed
                 blocks out)
      requires   frozenset of coverage tokens (graph tokens and run tokens)
      targets    frozenset of what it can impute: 'par_sum', 'parents', 'nodes'
      params     {name: (converter, default)} of the parameters `key:name=value,...` may set;
                 `self.options` holds them converted

    Methods
      covers(fam, probands)  (p,) bool, from the graph alone; the default is the AND of the
                 graph tokens in `requires`.  A method with a rule tokens cannot express
                 overrides it (use `Coverage.of(fam, probands).token(name)` for the tokens)
      unavailable(ctx)  a reason the method cannot run here (a missing optional package) or None;
                 a cascade skips it with a note
      run_covers(fam, probands, ctx)  the same for this run (default: `covers`); override it
                 when the run's inputs matter, e.g. a method that needs IBD for some probands
      plan(ctx)      kind == 'linear': a LinearPlan for ctx.probands (all of them covered)
      prepare(ctx)   kind == 'block': a BlockPlan, once per run
      impute_block(plan, block)  kind == 'block': (b, n_targets) float32 for the block
                 (a `Block`: see _engine.Block), NaN where not imputed
      fill_nan       a block method that leaves SNPs NaN (snipar without backup) sets this True: in
                 a cascade the next method that covers the proband then fills those SNPs
      label          the key with its weights mode, e.g. 'lin_eq2[blup]'; used as `source`"""
    key = ''
    kind = 'linear'
    requires = frozenset()
    targets = frozenset({'par_sum'})
    params = {}
    fill_nan = False

    def __init__(self, key=None, **params):
        if key is not None:
            self.key = key
        self.options = self._parse_params(params)

    @classmethod
    def _parse_params(cls, params):
        out = {}
        for name, (conv, default) in cls.params.items():
            out[name] = default
        for name, val in params.items():
            if name not in cls.params:
                raise ValueError('%s takes no parameter %r (it takes: %s)'
                                 % (cls.__name__, name, ', '.join(cls.params) or 'none'))
            conv = cls.params[name][0]
            out[name] = conv(val) if isinstance(val, str) and conv is not str else val
        return out

    @property
    def label(self):
        return self.key

    def covers(self, fam, probands):
        return Coverage.of(fam, probands).all(self.requires)

    def run_covers(self, fam, probands, ctx):
        """`covers` for this run (ctx: the Context, or None): a method whose coverage depends
        on the run's inputs (snipar: sibships need IBD) overrides this; the cascade and the
        engine call it, not `covers`.  The default is `covers`."""
        return self.covers(fam, probands)

    def unavailable(self, ctx):
        """A reason (str) why this method cannot run here at all (an optional dependency that
        is not installed), or None.  A single method then raises its own error; a cascade skips
        the method and says why."""
        return None

    def run_tokens_missing(self, ctx):
        """The run tokens `requires` names that the run does not supply."""
        return sorted(t for t in self.requires if t in RUN_TOKENS and not ctx.has(t))

    def plan(self, ctx):
        raise NotImplementedError('%s is not a linear method' % self.key)

    def prepare(self, ctx):
        raise NotImplementedError('%s is not a block method' % self.key)

    def impute_block(self, plan, block):
        raise NotImplementedError('%s is not a block method' % self.key)


@dataclass
class Cascade:
    """A list of methods tried in order (design 5.8): each proband takes the first whose
    covers() includes it.  `key` names it in results ('best' for the registered cascade).
    `pcs_on_request`: the PC mean is built only when the run asks for it (`pcs=` or
    `mean='pc'`); otherwise the members that need it (uaf_pc, af_pc) are skipped, as they are when
    the run has no PC token.  Without it, a member that requires 'pcs' makes the engine fit
    the PC mean itself.

    `mean` and `pc_methods`: a cascade registered with a PC form (`register_cascade(...,
    pc_keys=...)`, `best`, decision D-0115) has `mean` 'auto' (the default: the PC form when the
    run has a PC mean, see `for_mean`), 'pop' (the opt-out `best:mean=pop`: the population-mean
    members whatever the run's mean) or 'pc' (`best:mean=pc`: the PC form, which asks the engine
    for the PC mean).  '' for a cascade without a PC form."""
    methods: list
    key: str = ''
    pcs_on_request: bool = False
    pc_methods: list = None
    mean: str = ''

    def for_mean(self, ctx):
        """The cascade to run under the context's mean model: for `mean='auto'`, the PC form
        when the run's mean is the PC mean (`pcs=`, `mean='pc'` or a `MeanModel.pc`), except on a
        FamilyEnsemble (the PC forms of glaive and snipar_rel are not defined there; the
        population-mean form runs, with a note).  `mean='pc'` without a PC mean is an error."""
        kind = getattr(ctx.mean, 'kind', None)
        if self.mean == 'pc' and kind != 'pc':
            raise ValueError("%s:mean=pc needs the run's PC mean (pcs=, mean='pc' or "
                             "MeanModel.pc); the run's mean is %r" % (self.key, kind))
        if self.mean != 'auto' or kind != 'pc' or not self.pc_methods:
            return self
        from ._ensemble import FamilyEnsemble
        if isinstance(ctx.fam, FamilyEnsemble):
            ctx.say('%s: the PC forms are not defined on a FamilyEnsemble; the population-mean '
                    'members run (the PC mean serves uaf_pc and af_pc only)' % self.key)
            return self
        return replace(self, methods=list(self.pc_methods), mean='pc')

    @property
    def label(self):
        return self.key or 'cascade(%s)' % '+'.join(m.label for m in self.methods)

    def coverage(self, fam, probands, ctx=None, skip_unavailable=True):
        """(K, p) bool: which methods cover which probands (a method whose run tokens the run
        lacks never does, nor, with `skip_unavailable`, one that is `unavailable`)."""
        out = np.zeros((len(self.methods), len(probands)), dtype=bool)
        skipped = None if ctx is None else ctx.options.setdefault('cascade_skipped', {})
        for k, m in enumerate(self.methods):
            if ctx is not None and m.run_tokens_missing(ctx):
                skipped[m.label] = 'the run does not supply %s' % ', '.join(
                    m.run_tokens_missing(ctx))
                continue
            why = m.unavailable(ctx) if skip_unavailable and ctx is not None else None
            if why:
                ctx.say('%s is skipped: %s' % (m.label, why))
                skipped[m.label] = why
                continue
            out[k] = np.asarray(m.run_covers(fam, probands, ctx), dtype=bool)
        return out

    def assign(self, fam, probands, ctx=None, cov=None):
        """(p,) int64: index of the first method covering each proband, -1 when none.  A
        method whose run tokens the run lacks (ctx) never covers.  `cov` is a `coverage` the
        caller already has."""
        cov = self.coverage(fam, probands, ctx) if cov is None else cov
        out = np.full(len(probands), -1, dtype=np.int64)
        for k in range(cov.shape[0]):
            out[(out < 0) & cov[k]] = k
        return out


# ---- registry -------------------------------------------------------------------------------------

def _load_builtin():
    """Import every module of falconer.fam_impute.methods once, which registers its methods."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    pkg = importlib.import_module(__package__ + '.methods')    # the module, not fi.methods()
    for info in pkgutil.iter_modules(pkg.__path__):
        if not info.name.startswith('_'):
            importlib.import_module('%s.%s' % (pkg.__name__, info.name))


def register(keys, factory=None, *, replace=False):
    """Register a method under one or several keys (see the module docstring).  With no
    `factory` it is a class decorator: `@register('observed') class Observed(Method)`."""
    ks = [keys] if isinstance(keys, str) else list(keys)
    if not ks or any(not isinstance(k, str) or not k or ':' in k or ',' in k for k in ks):
        raise ValueError('keys must be non-empty strings without ":" or ","')

    def add(f):
        for k in ks:
            if (k in _REGISTRY or k in _CASCADES) and not replace:
                raise ValueError('method key %r is already registered' % k)
            _REGISTRY[k] = f
            _CASCADES.pop(k, None)
        return f
    return add if factory is None else add(factory)


def register_cascade(key, keys, *, replace=False, pcs_on_request=False, pc_keys=None,
                     passthrough=None):
    """Register a named cascade of method keys (tried in order).  `pcs_on_request`: see
    `Cascade`.  `pc_keys`: the cascade's PC form, run in place of `keys` when the run has a PC
    mean (`Cascade.for_mean`); the key then takes `mean=auto|pop|pc` (`'best:mean=pop'`).
    `passthrough`: {parameter: member base key}, parameters the cascade key takes and hands to
    that member unchanged (`best:tilt=true` sets `tilt=true` on its transmission member,
    D-0167); a member's own default holds when the parameter is not given."""
    if (key in _REGISTRY or key in _CASCADES) and not replace:
        raise ValueError('method key %r is already registered' % key)
    pt = dict(passthrough or {})
    if 'mean' in pt:
        raise ValueError("'mean' is the cascade's own parameter, not a pass-through")
    _CASCADES[key] = [str(k) for k in keys]
    _CASCADE_OPTS[key] = {'pcs_on_request': bool(pcs_on_request),
                          'pc_keys': None if pc_keys is None else [str(k) for k in pc_keys],
                          'passthrough': pt}
    _REGISTRY.pop(key, None)


def _with_params(keys, extra):
    """The member keys with the pass-through parameters `extra` ({member base: {name: value}})
    added to the members they name (`'transmission:require_relative=true'` with
    {'transmission': {'tilt': 'true'}} -> `'transmission:require_relative=true,tilt=true'`)."""
    out = []
    for k in keys:
        base, params = _split_key(k)
        if base in extra:
            params.update(extra[base])
            k = base + (':' + ','.join('%s=%s' % kv for kv in params.items()) if params else '')
        out.append(k)
    return out


def _split_key(spec):
    base, _, rest = spec.partition(':')
    params = {}
    if rest:
        for item in rest.split(','):
            name, eq, val = item.partition('=')
            if not eq or not name:
                raise ValueError("bad parameter %r in method key %r (use 'key:name=value,...')"
                                 % (item, spec))
            params[name.strip()] = val.strip()
    return base.strip(), params


def resolve(spec):
    """A Method, or a Cascade, from a key string, a Method instance, a Cascade, or a list of
    those (-> Cascade)."""
    _load_builtin()
    if isinstance(spec, (Method, Cascade)):
        return spec
    if isinstance(spec, (list, tuple)):
        if not spec:
            raise ValueError('an empty method list')
        ms = []
        for s in spec:
            r = resolve(s)
            ms.extend(r.methods if isinstance(r, Cascade) else [r])
        return Cascade(ms)
    if not isinstance(spec, str):
        raise TypeError('method must be a key, a Method, or a list of those, got %r' % (spec,))
    base, params = _split_key(spec)
    if base in _CASCADES:
        opts = _CASCADE_OPTS.get(base, {})
        pc_keys = opts.get('pc_keys')
        pt = opts.get('passthrough') or {}
        mean = 'auto' if pc_keys else ''
        allowed = set(pt) | ({'mean'} if pc_keys else set())
        if params:
            bad = sorted(set(params) - allowed)
            if bad:
                raise ValueError('a cascade key takes no parameters: %r' % spec if not allowed
                                 else 'cascade %r takes only %s: %r (not %s)'
                                 % (base, ', '.join(sorted(allowed)), spec, ', '.join(bad)))
            if 'mean' in params:
                mean = params['mean'].strip().lower()
                if mean not in ('auto', 'pop', 'pc'):
                    raise ValueError("%s: mean must be 'auto', 'pop' or 'pc', got %r"
                                     % (base, params['mean']))
        extra = {}
        for name, val in params.items():
            if name != 'mean':
                extra.setdefault(pt[name], {})[name] = val
        keys = _CASCADES[base]
        if extra:
            keys, pc_keys = _with_params(keys, extra), (None if pc_keys is None
                                                        else _with_params(pc_keys, extra))
        c = resolve(pc_keys if mean == 'pc' else keys)
        c.key = base
        c.pcs_on_request = opts.get('pcs_on_request', False) and mean != 'pc'
        c.mean = mean
        if pc_keys and mean == 'auto':
            c.pc_methods = resolve(pc_keys).methods
        return c
    if base not in _REGISTRY:
        raise KeyError('unknown method %r (registered: %s)' % (base, ', '.join(sorted(
            list(_REGISTRY) + list(_CASCADES)))))
    return _REGISTRY[base](base, **params)


def methods():
    """The registry as a list of dicts, sorted by key: key, kind, requires (sorted list),
    targets (sorted list) and, for a cascade, members."""
    _load_builtin()
    rows = []
    for k in sorted(_REGISTRY):
        m = _REGISTRY[k](k)
        rows.append({'key': k, 'kind': m.kind, 'requires': sorted(m.requires),
                     'targets': sorted(m.targets), 'label': m.label})
    for k in sorted(_CASCADES):
        rows.append({'key': k, 'kind': 'cascade', 'requires': [], 'targets': ['par_sum'],
                     'members': list(_CASCADES[k]), 'label': k,
                     'passthrough': dict(_CASCADE_OPTS.get(k, {}).get('passthrough') or {})})
    return sorted(rows, key=lambda r: r['key'])
