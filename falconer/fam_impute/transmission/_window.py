r"""Windows of a `FamilyGraph` around a target couple, and compilation once per pedigree shape
(TM-1; design sections 4.3 and 4.5).

**The window of a couple at degree cap $d$.**  The design counts degree from the couple's
children (4.5): degree 2 holds grandparents, aunts and uncles, and half-sibs; degree 3 adds
first cousins, great-grandparents, great-aunts and great-uncles; degree 4 adds the cousins'
children and the great-aunts' and great-uncles' children.  The window keeps
  * the couple (its latent members are the targets) and their genotyped children;
  * the genotyped people within degree $d$ of at least one genotyped child (degree from
    kinship, `FamilyGraph.relatives`), the evidence;
  * the ancestors of all of these that are themselves within degree $d$ of a genotyped child
    (latent ones included); a parent outside that set is kept as a founder, so that her
    children stay full sibs (as `_peel._subpedigree` does, whose pruning is reused: latent
    founders with one child are summed out, and only the part connected to the couple stays).
A couple without a genotyped child has no window here.

**Compile once per shape.**  `ShapeCache` puts a window in a canonical node order (color
refinement over roles, as `_peel._canonical`, but with colors that are ranks of signatures, so
that they do not depend on the input order; with the genotyped, labeled, target and sex
attributes) and compiles each distinct canonical input once.  The key is the whole canonical
input, so two windows share a compiled object only when they are the same pedigree with the
same attributes; refinement ties broken by index can only cost sharing, never correctness.
"""
import numpy as np

from .._peel import _subpedigree
from ._compile import compile_pedigree

__all__ = ['couple_window', 'ShapeCache']


def couple_window(fam, couple, degree, *, max_genotyped_relatives=None):
    r"""The window of couple `couple` (index into `fam.couples()`) at degree cap `degree`
    (module notes): dict(nodes (n,) graph nodes, mother, father (n,) local parents, genotyped
    (n,) bool, sex (n,) int8, targets (local latent couple members)), or None when the couple
    has no genotyped child or no latent member.

    max_genotyped_relatives  optional adaptive cap on the total number of genotyped people in
                    the window (FALC-A1; default None, exact uncapped).  When set and
                    `degree > 2`, every nuclear member (genotyped parent, genotyped children)
                    and every degree-2 genotyped relative is always retained, and degree-3+
                    genotyped relatives fill the remaining slots ranked by kinship to the
                    latent parent(s) (balancing both latent parents on equal-kinship ties,
                    then higher kinship to the couple's genotyped children, then node index)."""
    cp = fam.couples()
    M, F = int(cp.mother[couple]), int(cp.father[couple])
    gen = fam.genotyped
    kids = cp.children_of(couple)
    gk = kids[gen[kids]]
    if not gk.size or (gen[M] and gen[F]):
        return None
    deg = int(degree)
    if max_genotyped_relatives is not None:
        cap = int(max_genotyped_relatives)
        if cap < 0:
            raise ValueError('max_genotyped_relatives must be >= 0')
    else:
        cap = None
    rel = fam.relatives(gk, deg, min_degree=1, genotyped_only=False)
    near = np.unique(np.concatenate([gk, rel.nodes, [M, F]])).astype(np.int64)
    ev = near[gen[near]]
    if cap is not None and deg > 2 and ev.size > cap:
        # Retain all nuclear (couple + genotyped children) and degree-2 genotyped relatives;
        # fill remaining slots from degree-3+ relatives ranked by kinship to latent parents.
        rel2 = fam.relatives(gk, 2, min_degree=1, genotyped_only=False)
        near2 = np.unique(np.concatenate([gk, rel2.nodes, [M, F]])).astype(np.int64)
        ev_core = near2[gen[near2]]
        slots = cap - int(ev_core.size)
        if slots <= 0:
            ev = ev_core
        else:
            core_set = set(ev_core.tolist())
            cand = np.array([v for v in ev.tolist() if v not in core_set], dtype=np.int64)
            lat = [p for p in (M, F) if not gen[p]]
            all_q = np.unique(np.concatenate([np.array(lat, dtype=np.int64), gk, ev_core, cand]))
            km = fam.kinship_matrix(all_q)
            qpos = {int(v): i for i, v in enumerate(all_q.tolist())}
            lat_idx = [qpos[p] for p in lat]
            gk_idx = [qpos[int(k)] for k in gk.tolist()]
            core_idx = [qpos[int(u)] for u in ev_core.tolist()]
            cand_idx = [qpos[int(v)] for v in cand.tolist()]
            k_lat = km[np.ix_(cand_idx, lat_idx)]              # (n_cand, n_lat)
            k_lat_sum = k_lat.sum(axis=1)
            k_gk_max = km[np.ix_(cand_idx, gk_idx)].max(axis=1)
            side_load = km[np.ix_(core_idx, lat_idx)].sum(axis=0).astype(np.float64)
            chosen = []
            rem = list(range(cand.size))
            for _ in range(min(slots, cand.size)):
                inv_load = 1.0 / (1.0 + side_load)
                best_pos = max(
                    range(len(rem)),
                    key=lambda pos: (
                        round(float(k_lat_sum[rem[pos]]), 12),
                        round(float(k_lat[rem[pos]] @ inv_load), 12),
                        round(float(k_gk_max[rem[pos]]), 12),
                        -int(cand[rem[pos]]),
                    ),
                )
                ci = rem.pop(best_pos)
                chosen.append(int(cand[ci]))
                side_load += k_lat[ci]
            ev = np.sort(np.concatenate([ev_core, np.array(chosen, dtype=np.int64)]))
    sub = _subpedigree(fam, np.array([M, F], dtype=np.int64), ev, set(near.tolist()))
    if sub is None:
        return None
    nodes, mo, fa, obs, qloc = sub
    tg = [int(q) for q in qloc if not obs[q]]
    return dict(nodes=nodes, mother=mo, father=fa, genotyped=obs,
                sex=np.asarray(fam.sex, dtype=np.int8)[nodes], targets=np.array(tg, np.int64))


def _canonical(mo, fa, attr):
    """A canonical node order by color refinement.  Colors are ranks of sorted signatures
    (never of the order nodes are met), so relabeled copies of a pedigree get the same colors:
    first the `attr` tuple and the presence of parents, then each round the node's color, her
    parents' colors and the sorted (color, role) of her children.  Ties left at the end are
    broken by index; between truly interchangeable nodes that gives the same arrays."""
    n = mo.size
    kids = [[] for _ in range(n)]
    for v in range(n):
        if mo[v] >= 0:
            kids[mo[v]].append((v, 0))
        if fa[v] >= 0:
            kids[fa[v]].append((v, 1))

    def ranks(sig):
        d = {x: r for r, x in enumerate(sorted(set(sig)))}
        return [d[x] for x in sig]
    col = ranks([tuple(attr[v]) + (bool(mo[v] >= 0), bool(fa[v] >= 0)) for v in range(n)])
    nc = len(set(col))
    for _ in range(n):
        col = ranks([(col[v], col[mo[v]] if mo[v] >= 0 else -1, col[fa[v]] if fa[v] >= 0 else -1,
                      tuple(sorted((col[c], r) for c, r in kids[v]))) for v in range(n)])
        k = len(set(col))
        if k == nc:
            break
        nc = k
    return np.array(sorted(range(n), key=lambda v: (col[v], v)), dtype=np.int64)


class ShapeCache:
    """Compiled pedigrees by canonical shape (module notes).  `get(...)` takes the arguments
    of `compile_pedigree` (local arrays) and returns (compiled, perm): the compiled object of
    the canonical input, and perm (n,) with perm[k] the caller's node of canonical node k
    (so the caller's node of compiled local node i is perm[compiled.nodes[i]])."""

    def __init__(self):
        self.programs = {}
        self.hits = 0
        self.misses = 0

    def __len__(self):
        return len(self.programs)

    def get(self, mother, father, *, genotyped, labeled=None, targets=None, sex=None,
            unoriented=(), orientation='track'):
        mo = np.asarray(mother, dtype=np.int64)
        fa = np.asarray(father, dtype=np.int64)
        n = mo.size
        gen = np.asarray(genotyped, dtype=bool)
        lab = np.zeros(n, bool) if labeled is None else np.asarray(labeled, dtype=bool)
        sx = np.full(n, -1, np.int8) if sex is None else np.asarray(sex, dtype=np.int8)
        tmask = np.zeros(n, bool)
        if targets is not None:
            tmask[np.asarray(targets, dtype=np.int64)] = True
        uo = np.zeros(n, bool)
        for a, b in unoriented:
            uo[[a, b]] = True
        attr = [(bool(gen[v]), bool(lab[v]), bool(tmask[v]), int(sx[v]), bool(uo[v]))
                for v in range(n)]
        order = _canonical(mo, fa, attr)
        inv = np.empty_like(order)
        inv[order] = np.arange(n)
        mo_c = np.where(mo[order] >= 0, inv[np.maximum(mo[order], 0)], -1)
        fa_c = np.where(fa[order] >= 0, inv[np.maximum(fa[order], 0)], -1)
        tg_c = None if targets is None else tuple(sorted(inv[np.asarray(targets, np.int64)].tolist()))
        uo_c = tuple(sorted(tuple(int(x) for x in (inv[a], inv[b])) for a, b in unoriented))
        key = (n, tuple(mo_c.tolist()), tuple(fa_c.tolist()), tuple(gen[order].tolist()),
               tuple(lab[order].tolist()), tg_c, tuple(sx[order].tolist()), uo_c, orientation)
        cp = self.programs.get(key)
        if cp is None:
            self.misses += 1
            cp = compile_pedigree(mo_c, fa_c, genotyped=gen[order], labeled=lab[order],
                                  targets=None if tg_c is None else list(tg_c), sex=sx[order],
                                  unoriented=uo_c, orientation=orientation)
            self.programs[key] = cp
        else:
            self.hits += 1
        return cp, order
