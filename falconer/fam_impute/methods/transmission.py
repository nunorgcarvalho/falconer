r"""`transmission`: parental imputation from transmission states, the generalized snipar (design
notes/fam_impute/descent_design.md; explainer fam_impute/methods/transmission.md; D-0076).

Per couple with a latent member and a genotyped child, stage B (`transmission.trace_couple`)
traces the couple's window (degree cap `degree`, default 3) chromosome by chromosome over the
IBD segments, and stage C (`transmission.read_configs`) reads the parents' alleles out SNP by
SNP from the genotypes.  Stage B runs once, in `prepare`; stage C runs on every block.

Coverage (per proband, from the family graph): both parents are nodes of the graph and at least
one is latent.  That is every family configuration snipar and snipar_rel cover, plus lone
children (decision 6); with `require_relative`, only the probands with a genotyped relative.
A proband without a known couple (no pedigree) is not covered: in a cascade the next method
takes it.  `best` runs transmission first (D-0167) as `transmission:require_relative=true`, and
skips it (`unavailable`) when the run has no segments in cM, no map, segments without haplotype
indices under the phased reading, or a FamilyEnsemble (methods/best.py).

Run inputs (`impute(...)` keywords):
  ibd     the IBD segments, haplotype-level, in cM: a `SegmentIndex`, or a table (dict or
          DataFrame) with id1, id2 (or row1, row2), hap1, hap2, chrom, start_cm, end_cm.  Ids are
          genotype rows (an MZ group's smallest row; `segment_ids='rows'`, the default) or the
          graph's labels (`segment_ids='labels'`).  Chromosome names are those of `chrom`
          (as strings).  For simulations: the simulator's exact segments
          (popstatgensim `ibd_segments_among`); called segments go through the same path, with
          the stage-B options of the transmission explainer (`opts=ChainOptions(soft=...)`,
          `masked_regions`, `called`)
  chrom, cm   per SNP of geno: chromosome label and sex-averaged cM from the chromosome's start
          (the SNPs' positions for stage C, and the map when `maps` is not given)
  phased  (n_rows, m, 2) haplotypes in the haplotype order of the segments' hap1/hap2, for the
          phased readout; without it the readout uses unphased calls

Parameters (`transmission:degree=3,labels=unphased,error=0`; objects through
`Transmission('transmission', maps=..., ...)`):
  degree, fallback_degree, fallback_scope, lumped   stage B's window and fallback
                (`trace_couple`; defaults 3, 2, 'chromosome', True)
  labels        'phased' (default, D-0159) or 'unphased': how stage B reads the segments
  switch_per_cm label-switch rate per cM of the phased reading (default `SWITCH_PER_CM`, the
                J-3 caller census's; 0 for exact segments with perfect phase)
  error         per-call genotyping-error rate of the readout (default `ERROR_RATE`; 0 gives
                snipar's cells, NaN where impossible)
  site_error    per-site phase error eta of labeled people in the readout (default 0)
  min_weight    configurations below this weight are left out of the map (default 1e-9)
  per_allele    False (default), True (the four parental alleles relative to each proband:
                `result.alleles`), or 'var' (also their variances: `result.allele_var`)
  origin        True: the parent-of-origin table of each labeled proband (`result.origin`)
  nodes         None (default), 'all', or graph node indices: other latent people of the
                windows imputed too (`result.nodes`, a `NodeImputeResult`)
  pcov          each target's posterior variance in the result's `pcov` (default True; the
                SNP average of the per-cell variance, on snipar's scale)
  tilt          the kinship tilt of the relatives the chain does not trace (TM-4b,
                `transmission._tilt`): per couple and window cap, the genotyped relatives of the
                couple's pedigree component outside the window (`tier3_relatives`, at most
                `tilt_max_relatives`, default 200, the closest kept), conditioned on the
                window's genotyped people, multiplied into the readout of traced SNPs.  Default
                `TILT_DEFAULT`: off (D-0177, an option; floored at MAF 0.05 when on); the
                fallback readouts keep their own prior; pooled frequencies only
  tilt_kappa    its tempering (default `KAPPA_TILT` = 1, D-0165)
  require_relative  cover only probands with a genotyped relative (default False; `best` sets it,
                D-0167: a lone child with no genotyped relative goes to uaf_pc / uaf_pop)
  tilt_maf_floor  the floor of its variance scale (default `TILT_MAF_FLOOR` = 0.05; the
                Gaussian message overshoots at rare SNPs without it, `transmission._tilt`)
  mask_rule, mask_min_piece_cm  how calls reaching into `masked_regions` are treated
                (D-0164: 'piece' by default, its threshold from `opts.soft.min_cm` unless given;
                'midpoint', 'clip'); clip the call table with `mask_calls` before building it
  objects:      maps (`SexMaps`; default sex-averaged from chrom and cm), segments (instead of
                ibd), called (ids with IBD calls), opts (`ChainOptions`), masked_regions,
                unoriented (couple indices whose orientation is unknown), pedigrees (the
                pedImpute mixture: not built yet, see `_candidates`)

Fallbacks, per couple and chromosome (counts in `diagnostics['transmission']`):
  * stage B: the exact chain at cap `degree`; over a limit, the lumped chain (TM-2b); over its
    limit too, cap `fallback_degree` (per chromosome by default, D-0086);
  * a chromosome still without a map ('failed'), and the SNPs of a traced chromosome that no
    interval covers (spans dropped as impossible, the chromosome's ends): the single-locus
    readout on the couple's window at `fallback_degree` with only the children's IBD
    constrained, which is `snipar_rel` with the exact Mendelian prior (design 2.4,
    `single_locus_weights`); when that enumeration is over its limit, the same on the nuclear
    family alone, which is snipar;
  * a cell no fallback could read stays NaN (`fill_nan`: a cascade's next method fills it).

Outputs (design 6.2): `par_sum`, `target_mother` / `target_father` (per_parent), `pcov`, and
from it `tau2`, `theta`, `theta_perp` (engine) and `gv_var`; on request the per-allele arrays,
the origin table, `couple_orientation` (with sex-specific maps) and the `NodeImputeResult` of
other latent people, set on the result by `finish`.  `diagnostics['transmission']['traces']`
keeps stage B's per couple and chromosome figures (status, cap, chain, log Z, discarded mass);
`plan.state.traces` (and `result.transmission['traces']`) the `CoupleTrace` objects themselves.
Provenance (D-0167): `result.transmission['targets']`, per couple, the chromosomes traced, lumped,
at the fallback cap and without a map, and the SNP cells read from the chain, from each
single-locus readout and left NaN; `result.transmission['path']`, per proband of the result,
'chain', 'fallback', 'chain+fallback' or '' (another method served it) (`_provenance`).
"""
import numpy as np

from .._registry import Coverage, Method, register  # noqa: F401
from .snipar import Snipar, _bool, _ibd_kind

_FALLBACK_MAX_STATES = 200000
_RESCUE_ERROR = 1e-9

# the kinship tilt's default: off, available as an option (D-0177, which supersedes D-0168)
TILT_DEFAULT = False
_FALLBACK_MAX_STEPS = 5_000_000


def _obj(s):
    raise ValueError('this parameter takes an object, not a string: build the method as '
                     "Transmission('transmission', name=object) and pass it as `method`")


def _opt_int(s):
    v = str(s).strip().lower()
    return None if v in ('none', 'null', '') else int(v)


def _opt_float(s):
    v = str(s).strip().lower()
    return None if v in ('none', 'null', '') else float(v)


def _opt_bool(s):
    v = str(s).strip().lower()
    return None if v in ('none', 'null', '') else _bool(v)


def _choice(*opts):
    def conv(s):
        v = str(s).strip().lower()
        if v not in opts:
            raise ValueError('expected one of %s, got %r' % (', '.join(opts), s))
        return v
    return conv


def _opt_choice(*opts):
    base = _choice(*opts)

    def conv(s):
        v = str(s).strip().lower()
        return None if v in ('none', 'null', '') else base(s)
    return conv


def _per_allele(s):
    v = str(s).strip().lower()
    if v == 'var':
        return 'var'
    return _bool(v)


def _nodes(s):
    v = str(s).strip().lower()
    if v in ('none', ''):
        return None
    if v == 'all':
        return 'all'
    raise ValueError("nodes takes 'all', 'none', or graph node indices (an object)")


def _candidates(ctx, pedigrees):
    """The candidate pedigrees of the run with their weights: [(FamilyGraph, weight)].

    The hook for pedImpute's mixture (design 5; TM-4 leaves it unbuilt): with candidates, each
    couple would be traced under each distinct local subpedigree (deduplicated by the window it
    sees, with the summed weight) and stage C's moments mixed over them (mean: weighted mean;
    variance: weighted variance plus the between-candidate spread).  Today: the run's graph."""
    if pedigrees is not None:
        raise NotImplementedError('transmission: a mixture over candidate pedigrees is not built '
                                  'yet (design 5); pass the pedigree as `fam`')
    return [(ctx.fam, 1.0)]


class _State:
    pass


def _segment_index(ibd, fam, rows_ids):
    """A `SegmentIndex` from the run's `ibd` (module notes)."""
    from ...ped_impute.segments import SegmentIndex
    if isinstance(ibd, SegmentIndex):
        return ibd
    if isinstance(ibd, str):
        raise ValueError("transmission needs IBD segments (a SegmentIndex or a table); "
                         "ibd='infer' is snipar's")
    cols = list(ibd.columns) if hasattr(ibd, 'columns') else list(ibd.keys()) \
        if isinstance(ibd, dict) else None
    if cols is None:
        raise ValueError('transmission: ibd must be a SegmentIndex or a table with id1, id2 '
                         '(or row1, row2), hap1, hap2, chrom, start_cm, end_cm')

    def col(k):
        x = ibd[k]
        return x.to_numpy() if hasattr(x, 'to_numpy') else np.asarray(x)
    if 'start_cm' not in cols or 'end_cm' not in cols:
        raise ValueError('transmission reads segments in cM (start_cm, end_cm); a snipar IBD '
                         'state table in bp is not enough')
    tab = {k: col(k) for k in ('chrom', 'start_cm', 'end_cm', 'hap1', 'hap2') if k in cols}
    if 'row1' in cols:
        tab['id1'] = np.asarray(col('row1'), dtype=np.int64)
        tab['id2'] = np.asarray(col('row2'), dtype=np.int64)
    else:
        tab['id1'], tab['id2'] = col('id1'), col('id2')
    return SegmentIndex(tab)


def _maps_from_run(ctx, names, segs):
    """Sex-averaged `SexMaps` from the run's chrom and cm (lengths: the last SNP or segment
    end on each chromosome)."""
    from ..transmission import SexMaps
    if ctx.cm is None:
        raise ValueError('transmission needs a genetic map: cm= (cM per SNP) or the maps '
                         'parameter (a SexMaps)')
    cm = np.asarray(ctx.cm, dtype=np.float64)
    lab = (np.full(cm.size, names[0]) if ctx.chrom is None
           else np.asarray(ctx.chrom).astype(str))
    ci = np.array([names.index(x) for x in lab.tolist()], np.int64)
    L = np.array([cm[ci == c].max() if (ci == c).any() else 0.0 for c in range(len(names))])
    for c, nm in enumerate(names):
        k = np.flatnonzero(segs.chroms == nm)
        if k.size:
            L[c] = max(L[c], float(segs._e[segs._c == k[0]].max(initial=0.0)))
    L = L + 1e-6
    return SexMaps.from_arrays(ci, cm, L, names=names)


@register('transmission')
class Transmission(Method):
    kind = 'block'
    fill_nan = True                 # cells no fallback could read stay NaN for a cascade
    requires = frozenset({'ibd'})
    targets = frozenset({'par_sum', 'parents', 'nodes'})
    params = {'degree': (int, 3), 'fallback_degree': (_opt_int, 2),
              'fallback_scope': (_choice('chromosome', 'couple'), 'chromosome'),
              'lumped': (_bool, True), 'labels': (_choice('phased', 'unphased'), 'phased'),
              'switch_per_cm': (float, None), 'error': (float, None),
              'site_error': (float, 0.0), 'min_weight': (float, 1e-9),
              'max_cum_mass': (_opt_float, 1.0), 'renormalize_weights': (_bool, False),
              'mode': (_choice('exact', 'fast', 'phase2'), 'exact'),
              'preset': (_opt_choice('exact', 'fast', 'phase2'), None),
              'max_genotyped_relatives': (_opt_int, None),
              'static_route': (_opt_bool, False),
              'merge_tol_cm': (_opt_float, None), 'tol_cm': (_opt_float, None),
              'uexp_tail': (_opt_float, None), 'beam_k': (_opt_int, None),
              'lump_samples': (_opt_int, None), 'lump_enum': (_opt_int, None),
              'per_allele': (_per_allele, False), 'origin': (_bool, False),
              'nodes': (_nodes, None), 'pcov': (_bool, True), 'tilt': (_bool, TILT_DEFAULT),
              'require_relative': (_bool, False),
              'tilt_kappa': (float, None), 'tilt_maf_floor': (float, None),
              'tilt_max_relatives': (_opt_int, 200),
              'segment_ids': (_choice('rows', 'labels'), 'rows'),
              'maps': (_obj, None), 'segments': (_obj, None), 'called': (_obj, None),
              'opts': (_obj, None), 'masked_regions': (_obj, None),
              'mask_rule': (_choice('piece', 'midpoint', 'clip'), 'piece'),
              'mask_min_piece_cm': (float, None), 'unoriented': (_obj, None),
              'pedigrees': (_obj, None)}
    _v_freq32 = False               # the readout's frequencies are float64 (`Snipar._pcov_add`)

    def __init__(self, key=None, **params):
        super().__init__(key, **params)
        self._explicit = frozenset(params.keys())

    def _resolve_phase2(self):
        """Resolve `mode`/`preset` and explicit Phase 2A overrides (FALC-A1..A4) without
        altering exact defaults when `mode='exact'`."""
        from dataclasses import replace
        from ..transmission import ChainOptions, transmission_preset
        opt = self.options
        expl = getattr(self, '_explicit', frozenset())
        if 'mode' in expl and 'preset' in expl and opt['preset'] is not None:
            if str(opt['mode']).strip().lower() != str(opt['preset']).strip().lower():
                raise ValueError('pass either mode or preset, not conflicting values (%r vs %r)'
                                 % (opt['mode'], opt['preset']))
        mode_name = opt['preset'] if opt['preset'] is not None else opt['mode']
        ps = transmission_preset(mode_name)
        eff = {}
        for k in ('max_genotyped_relatives', 'static_route', 'min_weight', 'max_cum_mass',
                  'renormalize_weights', 'uexp_tail', 'beam_k', 'lump_samples', 'lump_enum'):
            eff[k] = opt[k] if k in expl else ps[k]
        # merge_tol_cm / tol_cm alias resolution
        has_mt = 'merge_tol_cm' in expl and opt['merge_tol_cm'] is not None
        has_tc = 'tol_cm' in expl and opt['tol_cm'] is not None
        if has_mt and has_tc and abs(float(opt['merge_tol_cm']) - float(opt['tol_cm'])) > 1e-15:
            raise ValueError('pass either merge_tol_cm or tol_cm, not conflicting values')
        if has_mt:
            eff['merge_tol_cm'] = float(opt['merge_tol_cm'])
        elif has_tc:
            eff['merge_tol_cm'] = float(opt['tol_cm'])
        else:
            eff['merge_tol_cm'] = float(ps['merge_tol_cm'])
        # ChainOptions resolution
        base_opts = opt['opts']
        exact_co = ChainOptions()
        if base_opts is None:
            if (eff['uexp_tail'] != exact_co.uexp_tail or eff['beam_k'] != exact_co.beam_k
                    or eff['lump_samples'] != exact_co.lump_samples
                    or eff['lump_enum'] != exact_co.lump_enum):
                eff['opts'] = ChainOptions(
                    uexp_tail=eff['uexp_tail'], beam_k=eff['beam_k'],
                    lump_samples=eff['lump_samples'], lump_enum=eff['lump_enum'],
                )
            else:
                eff['opts'] = None
        else:
            upd = {}
            is_fast = str(mode_name).strip().lower() in ('fast', 'phase2')
            for k in ('uexp_tail', 'beam_k', 'lump_samples', 'lump_enum'):
                if k in expl:
                    upd[k] = eff[k]
                elif is_fast and getattr(base_opts, k) == getattr(exact_co, k):
                    upd[k] = ps[k]
            eff['opts'] = replace(base_opts, **upd) if upd else base_opts
        # Soft evidence models shifted ends directly and forbids merged windows (tol_cm > 0)
        if eff['opts'] is not None and eff['opts'].soft is not None and not (has_mt or has_tc):
            eff['merge_tol_cm'] = 0.0
        eff['mode'] = str(mode_name).strip().lower()
        return eff

    # ---- coverage ------------------------------------------------------------------------

    def covers(self, fam, probands):
        """Both parents in the graph, at least one latent (module notes); with
        `require_relative`, also a genotyped relative (`best`, D-0167: a lone child with no
        genotyped relative goes to uaf_pc / uaf_pop)."""
        probands = np.asarray(probands, dtype=np.int64)
        pp = fam.parents_of(probands)
        trio = (pp.status[:, 0] == 0) & (pp.status[:, 1] == 0)
        ok = (pp.couple >= 0) & ~trio
        if self.options['require_relative'] and ok.any():
            ok &= Coverage.of(fam, probands).token('any_relative')
        return ok

    def unavailable(self, ctx):
        """Why this run cannot use transmission at all, or None: the run's IBD is not haplotype
        segments in cM (snipar's state table, ibd='infer'), there is no genetic map (cm= or
        `maps`), the segments lack the haplotype indices the phased reading needs, or the
        pedigree is a FamilyEnsemble (the mixture is not built yet, `_candidates`).  A cascade
        (`best`, D-0167) then skips transmission with this note and its later members serve the
        probands; a single method raises its own error in `prepare`."""
        if ctx is None:
            return None
        from .._ensemble import FamilyEnsemble
        opt = self.options
        if isinstance(ctx.fam, FamilyEnsemble):
            return 'a FamilyEnsemble pedigree (the mixture over candidate pedigrees is not built)'
        if opt['segments'] is None:
            kind = _ibd_kind(ctx.ibd)
            if kind != 'segments':
                return ('the run gives no haplotype IBD segments in cM (ibd= is %s)'
                        % ('missing' if kind is None else "snipar's IBD states" if kind in
                           ('states', 'infer') else 'not a segment table'))
        if ctx.cm is None and opt['maps'] is None:
            return 'the run gives no genetic map (cm= per SNP, or the maps parameter)'
        if opt['labels'] == 'phased' and opt['segments'] is None:
            ibd = ctx.ibd
            cols = (list(ibd.columns) if hasattr(ibd, 'columns')
                    else list(ibd.keys()) if isinstance(ibd, dict) else None)
            unph = (cols is not None and not ('hap1' in cols and 'hap2' in cols)) or (
                cols is None and getattr(ibd, 'n', 0) and not getattr(ibd, 'phased', True))
            if unph:
                return ('the segments have no haplotype indices (hap1, hap2), which the default '
                        'phased reading needs (D-0159)')
        return None

    # ---- the plan ------------------------------------------------------------------------

    def prepare(self, ctx):
        import time
        from .._plan import BlockPlan
        from ..transmission import trace_couple, LabelModel, SWITCH_PER_CM, couple_window
        from ..transmission import ERROR_RATE
        opt = self.options
        fam, probands = ctx.fam, ctx.probands
        _candidates(ctx, opt['pedigrees'])
        if probands.size and not np.all(self.covers(fam, probands)):
            raise ValueError('transmission needs probands that covers() selects (both parents '
                             'in the graph, one latent at least); use a cascade for the rest')
        if probands.size and ctx.ibd is None and opt['segments'] is None:
            raise ValueError('transmission needs IBD segments: ibd= (a SegmentIndex or a table '
                             'in cM)')
        pp = fam.parents_of(probands)
        cpl = fam.couples()
        ucouple, target = np.unique(pp.couple, return_inverse=True)
        target = target.ravel().astype(np.int64)
        T = int(ucouple.size)
        # person ids of the graph's nodes: genotype rows (or the labels), '~n<node>' if latent
        gen = np.asarray(fam.genotyped, bool)
        if opt['segment_ids'] == 'labels':
            if fam.labels is None:
                raise ValueError("segment_ids='labels' needs a FamilyGraph with labels")
            ids = np.asarray(fam.labels).astype(str)
        else:
            ids = np.array([str(int(fam.row[v])) if gen[v] else '~n%d' % v
                            for v in range(fam.n_nodes)], dtype=object).astype(str)
        st = _State()
        st.ids = ids
        st.segs = _segment_index(opt['segments'] if opt['segments'] is not None else ctx.ibd,
                                 fam, ids)
        # chromosome names: the run's labels (as strings), else the segments' one chromosome
        if ctx.chrom is not None:
            lab = np.asarray(ctx.chrom).astype(str)
            names = list(dict.fromkeys(lab[np.asarray(ctx.sites)].tolist())) \
                if ctx.sites is not None else list(dict.fromkeys(lab.tolist()))
            names = list(dict.fromkeys(names + [x for x in dict.fromkeys(lab.tolist())]))
        else:
            names = [str(x) for x in st.segs.chroms.tolist()] or ['1']
            if len(names) != 1:
                raise ValueError('transmission: segments on several chromosomes need chrom=')
        maps = opt['maps'] if opt['maps'] is not None else _maps_from_run(ctx, names, st.segs)
        st.maps = maps
        st.default_chrom = names[0]
        sw = SWITCH_PER_CM if opt['switch_per_cm'] is None else float(opt['switch_per_cm'])
        st.label_mode = opt['labels']
        st.error = ERROR_RATE if opt['error'] is None else float(opt['error'])
        # other latent people to impute
        want = opt['nodes']
        extra = None
        if want is not None:
            extra = (np.flatnonzero(~gen) if isinstance(want, str)
                     else np.asarray(want, dtype=np.int64).ravel())
        uo_couples = set() if opt['unoriented'] is None else \
            set(int(c) for c in np.asarray(opt['unoriented']).ravel())
        # stage B, couple by couple
        traces, wins = [], []
        t0 = time.time()
        rec = {k: [] for k in ('target', 'couple', 'chrom', 'degree', 'status', 'chain', 'limit',
                               'first_reason', 'log_z', 'discarded', 'dropped_mass',
                               'n_skipped', 'n_sites', 'seconds')}
        degree = int(opt['degree'])
        degrees = {degree, 1}
        if opt['fallback_degree'] is not None:
            degrees.add(int(opt['fallback_degree']))
        labels = 'unphased'
        if T and st.label_mode == 'phased':
            # every genotyped person of the graph labeled at rate sw (D-0159); only those of
            # the window are used.  Without haplotype indices this raises (D-0159)
            if getattr(st.segs, 'n', 0) and not st.segs.phased:
                raise ValueError('the default reading of segments is phased (D-0159), but '
                                 'some segments have no haplotype indices; use '
                                 'transmission:labels=unphased')
            labels = LabelModel.preset('phased', ids[gen], switch_per_cm=sw)
        eff = self._resolve_phase2()
        st.readout_min_weight = (float(eff['min_weight'])
                                 if (eff['renormalize_weights'] or eff['max_cum_mass'] < 1.0
                                     or float(eff['min_weight']) > 1e-9)
                                 else 0.0)
        st.readout_max_cum_mass = float(eff['max_cum_mass']) if eff['max_cum_mass'] is not None else 1.0
        for t, c in enumerate(ucouple.tolist()):
            M, F = int(cpl.mother[c]), int(cpl.father[c])
            w = {d: couple_window(fam, c, d,
                                  max_genotyped_relatives=eff['max_genotyped_relatives'])
                 for d in degrees}
            kw = dict(ids=ids, degree=degree, windows=w,
                      fallback_degree=opt['fallback_degree'],
                      fallback_scope=opt['fallback_scope'], lumped=bool(opt['lumped']),
                      called=opt['called'], min_weight=float(eff['min_weight']),
                      max_cum_mass=float(eff['max_cum_mass']),
                      renormalize_weights=bool(eff['renormalize_weights']),
                      max_genotyped_relatives=eff['max_genotyped_relatives'],
                      static_route=eff['static_route'],
                      tol_cm=float(eff['merge_tol_cm']),
                      extra_targets=extra)
            if eff['opts'] is not None:
                kw['opts'] = eff['opts']
            if opt['masked_regions'] is not None:
                kw['masked_regions'] = opt['masked_regions']
                kw['mask_rule'] = opt['mask_rule']
                kw['mask_min_piece_cm'] = opt['mask_min_piece_cm']
            if c in uo_couples:
                kw['unoriented'] = [(M, F)]
            ct = trace_couple(fam, c, st.segs, maps, labels, **kw)
            if ct is None:
                raise RuntimeError('transmission: couple %d has no window' % c)
            traces.append(ct)
            wins.append(w)
            for ch, r in ct.chroms.items():
                rec['target'].append(t)
                rec['couple'].append(int(c))
                rec['chrom'].append(str(ch))
                rec['degree'].append(int(r.degree))
                rec['status'].append(r.status)
                rec['chain'].append(r.chain)
                rec['limit'].append(r.limit)
                rec['first_reason'].append(r.first_reason)
                rec['log_z'].append(float(r.log_z))
                rec['discarded'].append(float(r.discarded))
                rec['dropped_mass'].append(float((r.diagnostics or {}).get('dropped_mass',
                                                                           float('nan'))))
                rec['n_skipped'].append(len(r.skipped or []))
                rec['n_sites'].append(0 if r.pos is None else int(r.pos.size))
                rec['seconds'].append(float(r.seconds))
        st.traces, st.wins = traces, wins
        # the kinship tilt of the relatives the chain does not trace (TM-4b), one per couple
        # and window cap used by a traced chromosome
        st.tilts = [dict() for _ in traces]
        tilt_rec = {k: [] for k in ('target', 'couple', 'degree', 'n_relatives',
                                    'n_conditioned', 'sides', 'r2', 'r2_rel', 'kappa')}
        st.tilt_kappa = None
        if opt['tilt']:
            from ..transmission._tilt import (TiltInput, kinship_tilt, tier3_relatives,
                                              KAPPA_TILT, TILT_MAF_FLOOR)
            st.tilt_kappa = KAPPA_TILT if opt['tilt_kappa'] is None else float(opt['tilt_kappa'])
            st.tilt_maf_floor = (TILT_MAF_FLOOR if opt['tilt_maf_floor'] is None
                                 else float(opt['tilt_maf_floor']))
            for t, (c, ct) in enumerate(zip(ucouple.tolist(), traces)):
                M, F = int(cpl.mother[c]), int(cpl.father[c])
                for d in sorted({int(r.degree) for r in ct.chroms.values() if r.status == 'ok'}):
                    win = wins[t].get(d)
                    if win is None:
                        win = couple_window(fam, c, d,
                                            max_genotyped_relatives=eff['max_genotyped_relatives'])
                        wins[t][d] = win
                    wn = np.asarray(win['nodes'], np.int64)
                    rel = tier3_relatives(fam, c, wn, max_relatives=opt['tilt_max_relatives'])
                    trc = wn[np.asarray(win['genotyped'], bool)]
                    inp = TiltInput.from_kinship(fam.kinship, M, F, rel,
                                                 given=(bool(gen[M]), bool(gen[F])),
                                                 traced=trc, ids=lambda v: str(ids[int(v)]))
                    tl = kinship_tilt(inp, kappa=st.tilt_kappa, maf_floor=st.tilt_maf_floor)
                    tl.relative_nodes = rel
                    st.tilts[t][d] = tl
                    tilt_rec['target'].append(t)
                    tilt_rec['couple'].append(int(c))
                    tilt_rec['degree'].append(d)
                    tilt_rec['n_relatives'].append(int(rel.size))
                    tilt_rec['n_conditioned'].append(int(tl.n_traced))
                    tilt_rec['sides'].append(tl.sides.tolist())
                    tilt_rec['r2'].append(np.asarray(tl.r2).tolist())
                    tilt_rec['r2_rel'].append(np.asarray(tl.r2_rel).tolist())
                    tilt_rec['kappa'].append(float(tl.kappa))
        st.couples, st.n_targets = ucouple, T
        st.fam_t = np.arange(T, dtype=np.int64)           # `Snipar._pcov_add`'s family map
        st.mother_id = [str(ids[int(cpl.mother[c])]) for c in ucouple.tolist()]
        st.father_id = [str(ids[int(cpl.father[c])]) for c in ucouple.tolist()]
        st.latent_parents = [[str(ids[v]) for v in (int(cpl.mother[c]), int(cpl.father[c]))
                              if not gen[v]] for c in ucouple.tolist()]
        # genotyped children of each couple (all, probands or not) and the probands' ids
        st.kids = []
        for c in ucouple.tolist():
            k = cpl.children_of(c)
            st.kids.append([str(ids[v]) for v in k[gen[k]].tolist()])
        st.proband_id = np.array([str(ids[int(v)]) for v in pp.node.tolist()], dtype=object)
        # rows of the plan: every genotyped person of every window
        allg = set()
        for w in wins:
            for win in w.values():
                if win is not None:
                    nd = np.asarray(win['nodes'])
                    allg.update(nd[np.asarray(win['genotyped'], bool)].tolist())
        for c in ucouple.tolist():
            for v in (int(cpl.mother[c]), int(cpl.father[c])):
                if gen[v]:
                    allg.add(v)
        hapg = set(allg)                # the readout's people (haplotypes needed)
        for td in st.tilts:
            for tl in td.values():
                allg.update(int(v) for v in tl.relative_nodes.tolist())
        gnodes = np.array(sorted(allg), dtype=np.int64)
        rows = np.unique(np.asarray(fam.row[gnodes], dtype=np.int64)) if gnodes.size else \
            np.zeros(0, np.int64)
        st.rows = rows
        st.row_of_id = {str(ids[v]): int(np.searchsorted(rows, fam.row[v]))
                        for v in gnodes.tolist()}
        # tier-3 relatives enter only through their calls (the tilt): the phased haplotypes are
        # read for the readout's people alone (`hap_local`: plan-row index -> haplotype row)
        hl = np.unique(np.array([st.row_of_id[str(ids[v])] for v in hapg], dtype=np.int64))
        st.hap_rows = hl
        st.hap_local = {int(r): i for i, r in enumerate(hl.tolist())}
        st.target_nodes = {}                              # extra node id -> (node, target)
        if extra is not None:
            # trace targets are person ids (rows, labels or '~n<node>'): back to graph nodes
            node_of = {}
            for v, s_ in enumerate(ids.tolist()):
                node_of.setdefault(str(s_), v)
            for t, ct in enumerate(traces):
                for tid in ct.targets:
                    if tid in st.latent_parents[t] or tid in st.target_nodes:
                        continue
                    st.target_nodes[tid] = (node_of[tid], t)
        st.sites = ctx.sites
        st.chrom = None if ctx.chrom is None else np.asarray(ctx.chrom).astype(str)
        st.cm = None if ctx.cm is None else np.asarray(ctx.cm, dtype=np.float64)
        st.phased = None
        if ctx.phased is not None and st.label_mode == 'phased':
            ph = ctx.phased
            if np.ndim(ph) != 3 or np.shape(ph)[2] != 2:
                raise ValueError('phased must have shape (n_rows, m, 2)')
            st.phased = ph
        m = 0 if ctx.sites is None else int(np.asarray(ctx.sites).size)
        st.m = m
        p = int(probands.size)
        st.per_allele = opt['per_allele']
        st.alleles = None
        if st.per_allele and m:
            st.alleles = {k: np.full((p, m), np.nan, dtype=np.float32)
                          for k in ('mother_transmitted', 'mother_untransmitted',
                                    'father_transmitted', 'father_untransmitted')}
        st.proband_t = target
        st.node_dosage = st.node_var = None
        if st.target_nodes and m:
            st.node_dosage = np.full((len(st.target_nodes), m), np.nan, dtype=np.float32)
            st.node_var = np.full((len(st.target_nodes), m), np.nan, dtype=np.float32)
        st.node_order = list(st.target_nodes)
        st.node_order_idx = {pid: q for q, pid in enumerate(st.node_order)}
        st.couple_targets = [
            list(st.latent_parents[t]) + [n for n, (_, tt) in st.target_nodes.items() if tt == t]
            for t in range(T)
        ]
        st.probands_of_t = [[] for _ in range(T)]
        if st.alleles is not None:
            for i, tt in enumerate(st.proband_t.tolist()):
                st.probands_of_t[tt].append(i)
        # Pre-parse Stage C configuration tables and row maps once per (couple, chrom)
        from ..transmission._readout import PreparedReadout
        hap_rows_of_id = ({pid: int(st.rows[r]) for pid, r in st.row_of_id.items()}
                          if st.phased is not None else None)
        st.prepared = {}
        for t in range(T):
            mid, fid = st.mother_id[t], st.father_id[t]
            kids_use = st.kids[t] if st.alleles is not None else ()
            tg = st.couple_targets[t]
            for ch, ct in st.traces[t].chroms.items():
                if ct is not None and ct.status == 'ok':
                    st.prepared[(t, str(ch))] = PreparedReadout.build(
                        ct, couple=(mid, fid), probands=kids_use, targets=tg,
                        row_of_id=st.row_of_id, hap_rows_of_id=hap_rows_of_id,
                    )
            for tl in st.tilts[t].values():
                if tl is not None and not tl.empty:
                    tl._cond_rows = np.array([st.row_of_id[o] for o in tl.cond], dtype=np.int64)
        st.fallback_cache = {}
        st.counts = {'cells': 0, 'cells_chain': 0, 'cells_fallback_window': 0,
                     'cells_fallback_nuclear': 0, 'cells_nan': 0, 'cells_impossible': 0,
                     'cells_fallback_impossible': 0, 'cells_impossible_rescued': 0,
                     'fallback_window_over_limit': 0}
        # the same per target (couple), for the provenance table of `finish`
        st.target_cells = {k: np.zeros(T, np.int64) for k in
                           ('cells', 'chain', 'fallback_window', 'fallback_nuclear', 'nan')}
        st.options = dict(opt)
        st.fam = fam
        st.freq = np.full(m, np.nan)                      # the readout's frequency per SNP
        T_ok = np.array([sum(1 for r in ct.chroms.values() if r.status == 'ok')
                         for ct in traces], dtype=np.int64)
        n_fb = sum(ct.n_fallback for ct in traces)
        n_lump = sum(ct.n_lumped for ct in traces)
        n_fail = sum(1 for ct in traces for r in ct.chroms.values() if r.status != 'ok')
        diag = {'n_couples': T, 'n_chroms': int(len(rec['chrom'])),
                'n_chroms_ok': int(T_ok.sum()), 'n_chroms_fallback_cap': int(n_fb),
                'n_chroms_lumped': int(n_lump), 'n_chroms_failed': int(n_fail),
                'labels': st.label_mode, 'switch_per_cm': sw if st.label_mode == 'phased'
                else None, 'error': st.error, 'degree': int(opt['degree']),
                'fallback_degree': opt['fallback_degree'],
                'fallback_scope': opt['fallback_scope'], 'lumped': bool(opt['lumped']),
                'mode': eff['mode'],
                'max_genotyped_relatives': eff['max_genotyped_relatives'],
                'static_route': eff['static_route'],
                'min_weight': float(eff['min_weight']),
                'max_cum_mass': float(eff['max_cum_mass']),
                'renormalize_weights': bool(eff['renormalize_weights']),
                'merge_tol_cm': float(eff['merge_tol_cm']),
                'uexp_tail': float(eff['uexp_tail']),
                'beam_k': eff['beam_k'],
                'lump_samples': int(eff['lump_samples']),
                'lump_enum': int(eff['lump_enum']),
                'sex_specific_maps': bool(maps.sex_specific),
                'log_z': [ct.log_z for ct in traces], 'stage_b_seconds': time.time() - t0,
                'traces': rec, 'cells': st.counts,
                'tilt': {'on': bool(opt['tilt']), 'kappa': st.tilt_kappa,
                         'maf_floor': getattr(st, 'tilt_maf_floor', None),
                         'max_relatives': opt['tilt_max_relatives'], 'couples': tilt_rec}}
        pcov_sums = None
        if bool(opt['pcov']):
            pcov_sums = {'v': np.zeros(T), 'nan': np.zeros(T, dtype=np.int64), 'n': 0,
                         'd': np.zeros(T), 'mismatch': 0}
        ctx.say('transmission: %d couples traced in %.1f s; chromosomes %d ok (%d at the '
                'fallback cap, %d on the lumped chain), %d without a map'
                % (T, diag['stage_b_seconds'], diag['n_chroms_ok'], n_fb, n_lump, n_fail))
        return BlockPlan(key=self.label, rows=rows, n_targets=T, probands=probands,
                         target=target, status=pp.status,
                         target_ids=np.array(['c%d' % c for c in ucouple]), state=st,
                         diagnostics=diag, halo=0, split_chrom=True, pcov_sums=pcov_sums)

    # ---- the fallback readout ------------------------------------------------------------

    def _ibd_codes(self, st, kid_ids, chrom, x):
        """(b, n_kid_pairs) IBD counts (0, 1, 2) of the children's pairs at positions x (cM),
        from the segments.  When phased haplotype indices are present, computes the exact
        maximum 1-to-1 haplotype matching (matching `_track._codes_for_pair`), so background
        sharing on `(0,0)` + `(0,1)` is coded IBD=1 rather than double-counted as IBD=2."""
        segs = st.segs
        chrom_s = str(chrom)
        k = np.flatnonzero(np.asarray(segs.chroms).astype(str) == chrom_s)
        L = (st.maps.length(chrom_s)
             if (st.maps is not None and chrom_s in st.maps.maps) else None)
        out = []
        called = None if st.options['called'] is None else \
            set(str(v) for v in st.options['called'])
        for i in range(len(kid_ids)):
            for j in range(i + 1, len(kid_ids)):
                a, b = kid_ids[i], kid_ids[j]
                if called is not None and (a not in called or b not in called):
                    out.append(np.full(x.size, -1, np.int64))
                    continue
                if not k.size:
                    out.append(np.zeros(x.size, np.int64))
                    continue
                ps = segs.pair(a, b)
                sel = ps.chrom == k[0]
                if not sel.any():
                    out.append(np.zeros(x.size, np.int64))
                    continue
                s = ps.start[sel]
                e = ps.end[sel]
                ha = ps.hap_x[sel].astype(np.int64)
                hb = ps.hap_y[sel].astype(np.int64)
                act = (x[None, :] >= s[:, None]) & (x[None, :] < e[:, None])
                if L is not None:
                    at_end = (e >= L) & (e > s)
                    if at_end.any():
                        act |= at_end[:, None] & (x[None, :] == L)
                if (ha >= 0).all() and (hb >= 0).all():
                    e_ = np.zeros((2, 2, x.size), bool)
                    for q in range(s.size):
                        e_[ha[q], hb[q]] |= act[q]
                    two = (e_[0, 0] & e_[1, 1]) | (e_[0, 1] & e_[1, 0])
                    out.append(np.where(two, 2, e_.reshape(4, x.size).any(axis=0).astype(np.int64)))
                else:
                    sl = segs._slice(str(a), str(b))
                    ty = (segs._t[sl[0]:sl[1]][sel].astype(np.int64)
                          if sl is not None else np.ones(s.size, np.int64))
                    out.append(np.minimum(2, (act * ty[:, None]).sum(axis=0)))
        return np.stack(out, 1) if out else np.zeros((x.size, 0), np.int64)

    def _fallback_read(self, st, t, chrom, x, G_of, f, kw):
        """The single-locus readout of couple t at positions x (module notes): a `Readout`, and
        which window served it ('window' or 'nuclear'), or (None, None)."""
        from ..transmission import compile_pedigree, single_locus_weights, read_configs
        from ..transmission import LimitExceeded
        fd = st.options['fallback_degree']
        degs = ([int(fd)] if fd is not None else []) + [1]
        for d in degs:
            win = st.wins[t].get(d)
            if win is None:
                continue
            key = (t, d)
            ent = st.fallback_cache.get(key)
            if ent is None:
                tg = np.asarray(win['targets'], np.int64)
                if st.target_nodes:
                    # extra targets in this window
                    loc = {int(v): i for i, v in enumerate(np.asarray(win['nodes']).tolist())}
                    gen_w = np.asarray(win['genotyped'], bool)
                    add = [loc[n] for n, _ in st.target_nodes.values()
                           if n in loc and not gen_w[loc[n]]]
                    tg = np.unique(np.r_[tg, np.asarray(add, np.int64)])
                cp = compile_pedigree(win['mother'], win['father'], genotyped=win['genotyped'],
                                      targets=tg, sex=win['sex'], orientation='exchangeable')
                gid = [str(st.ids[int(v)]) for v in np.asarray(win['nodes']).tolist()]
                obs = [gid[int(cp.nodes[v])] for v in cp.observed.tolist()]
                pos = {o: i for i, o in enumerate(obs)}
                kids = [k for k in st.kids[t] if k in pos]
                kp = []
                for i in range(len(kids)):
                    for j in range(i + 1, len(kids)):
                        a, b = sorted((pos[kids[i]], pos[kids[j]]))
                        kp.append(cp.pair_index.index((a, b)))
                ent = dict(cp=cp, gid=gid, obs=obs, kids=kids, kp=kp, ok=True, rows={})
                st.fallback_cache[key] = ent
            if not ent['ok']:
                continue
            cp = ent['cp']
            kc = self._ibd_codes(st, ent['kids'], chrom, x)
            codes = np.full((x.size, len(cp.pair_index)), -1, np.int64)
            if ent['kp']:
                codes[:, ent['kp']] = kc
            urow, inv = np.unique(codes, axis=0, return_inverse=True)
            inv = inv.ravel()
            try:
                keys, Wr = single_locus_weights(cp, ent['gid'], urow,
                                                max_states=_FALLBACK_MAX_STATES,
                                                max_steps=_FALLBACK_MAX_STEPS)
            except LimitExceeded:
                ent['ok'] = False
                st.counts['fallback_window_over_limit'] += 1
                continue
            W = Wr[inv]
            ids_o = ent['obs']
            G = np.stack([G_of(o) for o in ids_o]) if ids_o else np.zeros((0, x.size))
            kw2 = dict(kw)
            kw2.pop('haps', None)
            kw2.pop('side_post', None)
            kw2.pop('site_error', None)
            kw2['probands'] = [p for p in kw2.get('probands', ()) if p in ids_o]
            kw2['targets'] = [p for p in kw2.get('targets', ())
                              if any(p == tt for tt in self._targets_in(keys))]
            rd = read_configs(keys, W, ids_o, G, f, **kw2)
            return rd, 'window' if d != 1 else 'nuclear'
        return None, None

    @staticmethod
    def _targets_in(keys):
        out = set()
        for key in keys:
            for cls in key:
                for kind, pid, _ in cls:
                    if kind == 'target':
                        out.add(pid)
        return out

    # ---- one block -----------------------------------------------------------------------

    def impute_block(self, plan, block):
        from ..transmission._readout import (read_chrom_prepared, _to_int8_geno, _to_int8_haps)
        st = plan.state
        T = st.n_targets
        core = block.core
        b = block.pos.stop - block.pos.start
        cols = np.asarray(block.cols)
        g_raw = np.asarray(block.g)[:, core]                          # (r, b), zero-copy view
        f = np.asarray(block.mu, dtype=np.float64) / 2.0
        inv = np.asarray(block.invalid, dtype=bool) | ~np.isfinite(f)
        f = np.where(inv, 0.5, f)
        st.freq[block.pos] = np.where(inv, np.nan, f)
        chrom = block.chrom if block.chrom is not None else st.default_chrom
        chrom_s = str(chrom)
        if st.cm is None:
            raise ValueError('transmission needs cm= (the SNPs\' cM) for the readout')
        x = st.cm[cols]
        c_slice = None
        if st.phased is not None and b > 0:
            c0 = int(cols[0])
            if int(cols[-1]) - c0 + 1 == b and (b == 1 or bool((np.diff(cols) == 1).all())):
                c_slice = slice(c0, c0 + b)
        S = np.full((T, b), np.nan)
        V = np.full((T, b), np.nan)
        Mo = np.full((T, b), np.nan)
        Fa = np.full((T, b), np.nan)
        cnt = st.counts
        site_err = float(st.options['site_error'])

        for t in range(T):
            prep = st.prepared.get((t, chrom_s))
            mid, fid = st.mother_id[t], st.father_id[t]
            kids_use = st.kids[t] if st.alleles is not None else ()
            tg = st.couple_targets[t]
            res = {}
            need = np.ones(b, bool)
            if prep is not None:
                obs_r = prep.obs_plan_rows
                G_obs = _to_int8_geno(g_raw[obs_r]) if obs_r.size else np.zeros((0, b), np.int8)
                H_obs = None
                if st.phased is not None and obs_r.size:
                    hr = prep.obs_hap_rows
                    h_sub = (st.phased[hr, c_slice] if c_slice is not None
                             else st.phased[hr[:, None], cols[None, :]])
                    H_obs = _to_int8_haps(h_sub)
                couple_calls = {pid: g_raw[r] for pid, r in zip(prep.couple, prep.couple_plan_rows)
                                if r >= 0}
                ptilt = None
                tl = st.tilts[t].get(int(prep.ct.degree))
                if tl is not None and not tl.empty:
                    gc = (g_raw[tl._cond_rows].astype(np.float64) if tl._cond_rows.size
                          else np.zeros((0, b), np.float64))
                    ptilt = tl.log_factor(gc, f)
                rd = read_chrom_prepared(
                    prep, x, G_obs, f, haps_obs=H_obs, site_error=site_err,
                    error=st.error, parent_tilt=ptilt, couple_calls=couple_calls,
                    min_weight=st.readout_min_weight, max_cum_mass=st.readout_max_cum_mass,
                    geno_int8=True, haps_int8=True,
                )
                okc = rd.status == 0
                res['chain'] = (rd, okc)
                need = rd.status == 1
                imp_c = rd.status == 2
                cnt['cells_impossible'] += int((imp_c & ~inv).sum())
                if st.error == 0.0 and imp_c.any():
                    imp_idx = np.flatnonzero(imp_c)
                    rd_r = read_chrom_prepared(
                        prep, x[imp_idx], G_obs[:, imp_idx], f[imp_idx],
                        haps_obs=None if H_obs is None else H_obs[:, imp_idx],
                        site_error=site_err, error=_RESCUE_ERROR,
                        parent_tilt=None if ptilt is None else ptilt[imp_idx],
                        couple_calls={pid: arr[imp_idx] for pid, arr in couple_calls.items()},
                        min_weight=st.readout_min_weight, max_cum_mass=st.readout_max_cum_mass,
                        geno_int8=True, haps_int8=True,
                    )
                    okr = rd_r.status == 0
                    if okr.any():
                        res['chain_rescue'] = (rd_r, imp_idx, okr)
            if need.any():
                sel = np.flatnonzero(need)
                kw = dict(error=st.error, couple=(mid, fid), probands=kids_use, targets=tg,
                          site_error=site_err)
                rd2, how = self._fallback_read(
                    st, t, chrom_s, x[sel],
                    lambda o: g_raw[st.row_of_id[o], sel].astype(np.float64),
                    f[sel], kw,
                )
                if rd2 is not None:
                    res['fb'] = (rd2, sel, how)
            # assemble
            out = {k: np.full(b, np.nan) for k in ('S', 'V', 'M', 'F')}
            al = {}
            nd = {}

            def put(rd, idx, mask):
                ii = idx[mask]
                out['S'][ii] = rd.par_sum[mask]
                out['V'][ii] = rd.par_var[mask]
                out['M'][ii] = rd.mother[mask]
                out['F'][ii] = rd.father[mask]
                for pid, d in rd.alleles.items():
                    a = al.setdefault(pid, {k: np.full(b, np.nan) for k in d})
                    for k, v in d.items():
                        a[k][ii] = v[mask]
                for pid, (e, v) in rd.genotype.items():
                    if pid in st.target_nodes:
                        a = nd.setdefault(pid, (np.full(b, np.nan), np.full(b, np.nan)))
                        a[0][ii] = e[mask]
                        a[1][ii] = v[mask]
            tc = st.target_cells
            if 'chain' in res:
                rd, okc = res['chain']
                put(rd, np.arange(b), okc)
                k_ = int((okc & ~inv).sum())
                cnt['cells_chain'] += k_
                tc['chain'][t] += k_
            if 'chain_rescue' in res:
                rd_r, imp_idx, okr = res['chain_rescue']
                put(rd_r, imp_idx, okr)
                k_ = int((okr & ~inv[imp_idx]).sum())
                cnt['cells_chain'] += k_
                tc['chain'][t] += k_
                cnt['cells_impossible_rescued'] += k_
            if 'fb' in res:
                rd2, sel, how = res['fb']
                ok2 = rd2.status == 0
                put(rd2, sel, ok2)
                k_ = int((ok2 & ~inv[sel]).sum())
                cnt['cells_fallback_' + how] += k_
                tc['fallback_' + how][t] += k_
                imp2 = rd2.status == 2
                cnt['cells_fallback_impossible'] += int((imp2 & ~inv[sel]).sum())
                if st.error == 0.0 and imp2.any():
                    imp2_sel = sel[np.flatnonzero(imp2)]
                    kw_r = dict(error=_RESCUE_ERROR, couple=(mid, fid),
                                probands=kids_use, targets=tg, site_error=site_err)
                    rd2_r, how_r = self._fallback_read(
                        st, t, chrom_s, x[imp2_sel],
                        lambda o: g_raw[st.row_of_id[o], imp2_sel].astype(np.float64),
                        f[imp2_sel], kw_r,
                    )
                    if rd2_r is not None:
                        okr2 = rd2_r.status == 0
                        if okr2.any():
                            put(rd2_r, imp2_sel, okr2)
                            kr_ = int((okr2 & ~inv[imp2_sel]).sum())
                            cnt['cells_fallback_' + how_r] += kr_
                            tc['fallback_' + how_r][t] += kr_
                            cnt['cells_impossible_rescued'] += kr_
            for k in out:
                out[k][inv] = np.nan
            k_ = int((~np.isfinite(out['S']) & ~inv).sum())
            cnt['cells'] += int((~inv).sum())
            cnt['cells_nan'] += k_
            tc['cells'][t] += int((~inv).sum())
            tc['nan'][t] += k_
            S[t], V[t], Mo[t], Fa[t] = out['S'], out['V'], out['M'], out['F']
            # per-allele and other latent people
            if st.alleles is not None:
                for i in st.probands_of_t[t]:
                    a = al.get(st.proband_id[i])
                    if a is None:
                        continue
                    for k, v in a.items():
                        vv = np.where(inv, np.nan, v)
                        st.alleles[k][i, block.pos] = vv
            if st.node_dosage is not None:
                for pid, (e, v) in nd.items():
                    q = st.node_order_idx[pid]
                    st.node_dosage[q, block.pos] = np.where(inv, np.nan, e)
                    st.node_var[q, block.pos] = np.where(inv, np.nan, v)
        if plan.pcov_sums is not None:
            Snipar._pcov_add(self, plan, block, S, S, V, np.zeros_like(V))
        S32 = S.T.astype(np.float32)
        if not block.per_parent:
            return S32
        return S32, Mo.T.astype(np.float32), Fa.T.astype(np.float32)

    # ---- after the pass: the outputs of design 6.2 ----------------------------------------

    @staticmethod
    def _provenance(st, res, loc):
        """Which part of transmission served each target and proband (D-0167).

        Returns (targets, path).  `targets`: a dict of (T,) arrays, one entry per couple of the
        plan (target `target_offset + t` of the result): couple, n_chroms, n_chroms_ok,
        n_chroms_lumped (stage B on the lumped chain), n_chroms_fallback_cap (stage B at
        `fallback_degree`), n_chroms_failed (no map: the single-locus readout), and SNP cells:
        cells, cells_chain (read from the traced chain), cells_fallback_window and
        cells_fallback_nuclear (the single-locus readouts), cells_nan (left for the cascade's
        next method, which `source` then names: 'transmission+glaive').  `path`: (n,) str over
        the result's probands, '' for the probands transmission did not serve, else 'chain'
        (every read cell from the traced chain), 'fallback' (every read cell from a
        single-locus readout) or 'chain+fallback'."""
        tc = st.target_cells
        T = st.n_targets
        tab = {'couple': np.asarray(st.couples, np.int64)}
        tab['n_chroms'] = np.array([len(ct.chroms) for ct in st.traces], np.int64)
        tab['n_chroms_ok'] = np.array([sum(r.status == 'ok' for r in ct.chroms.values())
                                       for ct in st.traces], np.int64)
        tab['n_chroms_lumped'] = np.array([int(ct.n_lumped) for ct in st.traces], np.int64)
        tab['n_chroms_fallback_cap'] = np.array([int(ct.n_fallback) for ct in st.traces],
                                                np.int64)
        tab['n_chroms_failed'] = tab['n_chroms'] - tab['n_chroms_ok']
        for k in ('cells', 'chain', 'fallback_window', 'fallback_nuclear', 'nan'):
            tab[k if k == 'cells' else 'cells_' + k] = tc[k].copy()
        fbk = tc['fallback_window'] + tc['fallback_nuclear']
        pt = np.full(T, '', dtype=object)
        pt[(tc['chain'] > 0) & (fbk == 0)] = 'chain'
        pt[(tc['chain'] == 0) & (fbk > 0)] = 'fallback'
        pt[(tc['chain'] > 0) & (fbk > 0)] = 'chain+fallback'
        path = np.full(res.n, '', dtype=object)
        path[loc] = pt[st.proband_t]
        return tab, path.astype(str)

    def finish(self, plan, res, offset):
        """Set the per-allele arrays, the origin table, the couple orientation and the other
        latent people on the result `res` (rows: its probands; targets from `offset`)."""
        st = plan.state
        n, m = res.n, res.m
        loc = np.searchsorted(res.individuals, plan.probands)
        tr = res.transmission if getattr(res, 'transmission', None) is not None else {}
        tr['traces'] = st.traces
        tr['tilts'] = st.tilts               # per target {window cap: KinshipTilt}, every term
        tr['target_offset'] = int(offset)
        tr['targets'], tr['path'] = self._provenance(st, res, loc)
        if st.alleles is not None:
            if res.alleles is None:
                res.alleles = {k: np.full((n, m), np.nan, dtype=np.float32) for k in st.alleles}
            for k, v in st.alleles.items():
                res.alleles[k][loc] = v
            if st.per_allele == 'var':
                if res.allele_var is None:
                    res.allele_var = {k: np.full((n, m), np.nan, dtype=np.float32)
                                      for k in st.alleles}
                for k, v in st.alleles.items():
                    res.allele_var[k][loc] = v * (1.0 - v)
        if st.options['origin']:
            O = {k: [] for k in ('proband', 'chrom', 'pos_cm', 'start_cm', 'end_cm', 'degree',
                                 'p_hap1_maternal')}
            for i, row in enumerate(plan.probands.tolist()):
                ct = st.traces[int(st.proband_t[i])]
                pid = st.proband_id[i]
                for ch, r in ct.chroms.items():
                    lp = (r.label_post or {}).get(pid) if r.status == 'ok' else None
                    if lp is None:
                        continue
                    k = r.pos.size
                    O['proband'] += [int(row)] * k
                    O['chrom'] += [str(ch)] * k
                    O['pos_cm'] += r.pos.tolist()
                    O['start_cm'] += np.asarray(r.interval_start, float).tolist()
                    O['end_cm'] += np.asarray(r.interval_end, float).tolist()
                    O['degree'] += [int(r.degree)] * k
                    O['p_hap1_maternal'] += np.asarray(lp, float).tolist()
            res.origin = {k: np.asarray(v) for k, v in O.items()}
        if st.maps.sex_specific:
            # genome-wide P(the slot labeled mother is the mother): 1 for oriented couples; an
            # unoriented couple's per-chromosome posteriors (prior 1/2, independent
            # chromosomes) combine as a sum of log odds
            co = np.ones(st.n_targets)
            for t, ct in enumerate(st.traces):
                lo, any_ = 0.0, False
                for r in ct.chroms.values():
                    if r.status != 'ok' or not r.orientation:
                        continue
                    for _, p in r.orientation.items():
                        p = min(max(float(p), 1e-300), 1 - 1e-16)
                        lo += np.log(p) - np.log1p(-p)
                        any_ = True
                if any_:
                    co[t] = 1.0 / (1.0 + np.exp(-lo))
            if res.couple_orientation is None:
                res.couple_orientation = np.full(res.n_targets, np.nan)
            res.couple_orientation[offset:offset + st.n_targets] = co
        if st.node_dosage is not None:
            from .._result import NodeImputeResult
            nodes = np.array([st.target_nodes[p][0] for p in st.node_order], dtype=np.int64)
            o = np.argsort(nodes)
            nodes = nodes[o]
            dos, var = st.node_dosage[o], st.node_var[o]
            f = st.freq
            tau2 = np.full(nodes.size, np.nan)
            theta = np.full(nodes.size, np.nan)
            if f is not None:
                s2 = 2 * f * (1 - f)
                ok = s2 > 0
                with np.errstate(invalid='ignore', divide='ignore'):
                    r_ = np.where(ok[None, :] & np.isfinite(var), var / s2[None, :], np.nan)
                tau2 = np.nanmean(r_, axis=1)
                F = np.asarray(st.fam.inbreeding, dtype=np.float64)[nodes]
                theta = 1.0 - tau2 / (1.0 + F)
            res.nodes = NodeImputeResult(method=self.label, nodes=nodes, sites=res.sites,
                                         dosage=dos, tau2=tau2, theta=theta,
                                         rows=np.full(nodes.size, -1, np.int64),
                                         options={'variance': var})
        res.transmission = tr

