r"""Incremental consistency checks of single-event moves (stage B; D-0110).

`closure` and the breakpoint step `_jump` test many candidates $\mathbf t=\mathbf s\oplus m_e$:
a state $\mathbf s$ already known to match an observation, moved by one event $e$.  The full
check (`StateSpace.consistent`) recomputes every allele of the candidate and every
constrained pair.  An event changes only part of that, so per candidate:

  * only the nodes whose founder ids depend on $e$'s bits are recomputed, in topological
    order, from the source state's founder ids (computed once per source); the other nodes
    are copied;
  * only the pairs with an observed endpoint that $e$ can reach are tested: the others keep
    the source's codes, which match;
  * at a breakpoint (the next interval's codes differ from those the sources match), the
    pairs whose code changed are tested too, and an event that reaches neither endpoint of
    such a pair cannot give a match (that pair keeps its old code), so its candidates are
    rejected without a test.  A pair constrained only in the next interval is always tested.

What depends on an event (its nodes, the nodes to gather, its pairs, how to recompute) is
planned once per state space (`MoveChecker`).  The result is the full check's, candidate by
candidate, so the sets, step counts and outputs of the chain do not change.  The planning and
the per-event bookkeeping cost more than they save on small blocks of candidates, so
`StateSpace.consistent_moves` uses the full check below `INCREMENTAL_MIN` candidates.

Requires the sources to match the codes they are said to match (`prev`, else `codes`), and
each candidate to be one event away from its source; lazy links (`StateSpace.lazy`, whose
consistency depends on the same state with a group off) are not handled here.
"""
import numpy as np

from ._compile import _SRC_OWN, _SRC_PIN

__all__ = ['MoveChecker', 'INCREMENTAL_MIN']

# blocks of fewer candidates use the full check (exact either way)
INCREMENTAL_MIN = 4096


def pair_codes_block(H, pa, pb, kind):
    """(k, m) int8 pair codes (`StateSpace.pair_codes`) of the pairs (pa, pb) with kinds
    `kind` (m,), from label-ordered observed ids H (k, n_O, 2)."""
    A0, A1 = H[:, pa, 0], H[:, pa, 1]
    B0, B1 = H[:, pb, 0], H[:, pb, 1]
    e00 = (A0 == B0).astype(np.int8)
    e01 = (A0 == B1).astype(np.int8)
    e10 = (A1 == B0).astype(np.int8)
    e11 = (A1 == B1).astype(np.int8)
    out = np.empty(e00.shape, np.int8)
    k0, k1, k2, k3 = (kind == 0), (kind == 1), (kind == 2), (kind == 3)
    if k0.any():
        out[:, k0] = e00[:, k0] + 2 * e01[:, k0] + 4 * e10[:, k0] + 8 * e11[:, k0]
    if k1.any():
        out[:, k1] = e00[:, k1] + e01[:, k1] + 3 * (e10[:, k1] + e11[:, k1])
    if k2.any():
        out[:, k2] = e00[:, k2] + e10[:, k2] + 3 * (e01[:, k2] + e11[:, k2])
    if k3.any():
        c0 = e00[:, k3] + e01[:, k3]
        c1 = e10[:, k3] + e11[:, k3]
        same = A0[:, k3] == A1[:, k3]
        out[:, k3] = np.where(same, np.minimum(2, c0), np.minimum(1, c0) + np.minimum(1, c1))
    return out


class _EventPlan:
    """What one event changes: the nodes to gather (`need`, local columns), how to recompute
    the affected ones (`recompute`: (local node, side, kind, argument, bit)), the observed
    people among the gathered nodes (`obs_cols` local columns, `obs_pos` positions in
    `observed`), and the pairs with an affected endpoint (`pairs`)."""

    def __init__(self, need, recompute, obs_cols, obs_pos, pairs, n_obs):
        self.need, self.recompute, self.pairs = need, recompute, pairs
        self.obs_cols, self.obs_pos = obs_cols, obs_pos
        self.col_of = np.full(n_obs, -1, np.int64)       # observed position -> column in Ho
        self.col_of[obs_pos] = np.arange(obs_pos.size)


class MoveChecker:
    """Incremental checks of single-event moves on one `StateSpace` (module notes)."""

    def __init__(self, sp):
        self.sp = sp
        dep = self._node_deps()
        cp = sp.cp
        obs = sp.observed.tolist()
        obs_index = {v: j for j, v in enumerate(obs)}
        self.plans = []
        for e in cp.events:
            bits = {b for b in range(sp.B) if (e.mask >> b) & 1}
            nodes = [v for v in range(cp.n) if (dep[v][0] | dep[v][1]) & bits]   # topological
            hit = np.zeros(len(obs), bool)
            for j, v in enumerate(obs):
                sb = int(sp._sigma_bit[j])
                hit[j] = bool((dep[v][0] | dep[v][1]) & bits) or (sb >= 0 and sb in bits)
            pairs = np.flatnonzero(hit[sp.pair_a] | hit[sp.pair_b]) if sp.n_pairs else \
                np.zeros(0, np.int64)
            ends = {obs[int(sp.pair_a[p])] for p in pairs.tolist()} | \
                {obs[int(sp.pair_b[p])] for p in pairs.tolist()}
            parents = {int(s[1]) for v in nodes for s in sp._src[v] if s[0] != _SRC_OWN}
            need = sorted(set(nodes) | parents | ends)
            loc = {v: i for i, v in enumerate(need)}
            recompute = []
            for v in nodes:
                for u, s in enumerate(sp._src[v]):
                    if s[0] == _SRC_OWN:
                        recompute.append((loc[v], u, 0, int(s[1]), -1))
                    elif s[0] == _SRC_PIN:
                        recompute.append((loc[v], u, 1, loc[int(s[1])], -1))
                    else:
                        recompute.append((loc[v], u, 2, loc[int(s[1])], int(s[2])))
            obs_cols = np.array([loc[v] for v in obs if v in loc], np.int64)
            obs_pos = np.array([obs_index[v] for v in obs if v in loc], np.int64)
            self.plans.append(_EventPlan(np.array(need, np.int64), recompute, obs_cols, obs_pos,
                                         pairs, len(obs)))

    def _raw_id(self, v, side):
        """The founder-allele column `StateSpace.resolve` reads or writes for node v's side
        (as numpy indexes it: -1 is the last column)."""
        r = int(self.sp._raw[v][side])
        return r if r >= 0 else int(self.sp.cp.n_founder_alleles) - 1

    def _founder_deps(self):
        """{founder-allele column: bits its id depends on through the link rewrites}, to a
        fixed point (rewrites can chain)."""
        sp = self.sp
        fdep = {}
        if not sp.has_links:
            return fdep
        cp = sp.cp
        changed = True
        while changed:
            changed = False
            for g in cp._link_order:
                G = cp.links[g]
                gb = {int(b) for b in G['bits']}
                for rws in G['rewrites']:
                    for lv, ls, la, ev, es, ea in rws:
                        dep = set(gb)
                        if la >= 0:
                            dep.add(int(la))
                        if ea >= 0:
                            dep.add(int(ea))
                        for se in (0, 1):
                            dep |= fdep.get(self._raw_id(ev, se), set())
                        for sl in (0, 1):
                            r = self._raw_id(lv, sl)
                            new = fdep.get(r, set()) | dep
                            if new != fdep.get(r, set()):
                                fdep[r] = new
                                changed = True
        return fdep

    def _node_deps(self):
        """Per node and side, the bits its founder id depends on."""
        sp = self.sp
        fdep = self._founder_deps()
        dep = [[None, None] for _ in range(sp.cp.n)]
        for v in range(sp.cp.n):
            for u, s in enumerate(sp._src[v]):
                if s[0] == _SRC_OWN:
                    dep[v][u] = frozenset(fdep.get(int(s[1]), ()))
                elif s[0] == _SRC_PIN:
                    dep[v][u] = dep[s[1]][0]
                else:
                    dep[v][u] = dep[s[1]][0] | dep[s[1]][1] | {int(s[2])}
        return dep

    def check(self, src, src_idx, cand, ev, codes, prev=None):
        """(k,) bool: candidates cand = src[src_idx] ^ mask[ev] whose pair codes equal
        `codes` (negative: unconstrained), given that the sources match `prev` (default
        `codes`).  The links' validity is not checked here (`StateSpace.consistent_moves`)."""
        sp = self.sp
        codes = np.asarray(codes, dtype=np.int8)
        k = cand.shape[0]
        ok = np.ones(k, bool)
        if k == 0 or sp.n_pairs == 0:
            return ok
        changed = always = None
        if prev is not None:
            prev = np.asarray(prev, dtype=np.int8)
            diff = np.flatnonzero(codes != prev)
            changed = diff[(codes[diff] >= 0) & (prev[diff] >= 0)]
            always = diff[(codes[diff] >= 0) & (prev[diff] < 0)]
        src_cm = sp.founder_ids(src)
        bits = sp.unpack(cand)
        F = sp.resolve(bits)[0] if sp.has_links else None
        # the full check's order: pairs that share something first
        rank = np.empty(sp.n_pairs, np.int64)
        rank[np.argsort(codes == 0, kind='stable')] = np.arange(sp.n_pairs)
        if always is not None and always.size:
            src_codes = self._source_codes(src, src_cm, always)
        for e in np.unique(ev).tolist():
            rows = np.flatnonzero(ev == e)
            pl = self.plans[e]
            pr = pl.pairs
            if changed is not None and changed.size and np.setdiff1d(changed, pr).size:
                ok[rows] = False                     # a changed pair the event cannot reach
                continue
            # changed pairs are now all among the event's pairs, which are tested below; so
            # are the pairs constrained only now that the event reaches; those it does not
            # reach keep the source's code
            if always is not None and always.size:
                out = np.setdiff1d(always, pr)
                if out.size:
                    good = (src_codes[src_idx[rows]][:, np.searchsorted(always, out)]
                            == codes[out][None, :]).all(axis=1)
                    ok[rows[~good]] = False
                    rows = rows[good]
                    if not rows.size:
                        continue
            pr = pr[codes[pr] >= 0]
            if pr.size == 0:
                continue
            pr = pr[np.argsort(rank[pr], kind='stable')]
            ok[rows[~self._match(pl, src_cm, src_idx[rows], bits[rows],
                                 None if F is None else F[rows], pr, codes)]] = False
        return ok

    def _source_codes(self, src, src_cm, pairs):
        """(k_src, len(pairs)) codes of the sources for some pairs."""
        sp = self.sp
        H = sp.observed_ids(src, cm=src_cm)
        return pair_codes_block(H, sp.pair_a[pairs], sp.pair_b[pairs], sp.pair_kind[pairs])

    def _match(self, pl, src_cm, sidx, bits, F, pairs, codes):
        """(r,) bool: candidates of one event whose codes of `pairs` equal `codes`."""
        sp = self.sp
        C = src_cm[sidx][:, pl.need, :]                  # (r, m, 2) gathered founder ids
        for lv, u, kind, arg, b in pl.recompute:
            if kind == 0:
                C[:, lv, u] = arg if F is None else F[:, arg]
            elif kind == 1:
                C[:, lv, u] = C[:, arg, 0]
            else:
                C[:, lv, u] = np.where(bits[:, b] == 0, C[:, arg, 0], C[:, arg, 1])
        # label order (sigma 0: label 0 is side 1), as `StateSpace.observed_ids`
        Ho = C[:, pl.obs_cols, :]
        for q, j in enumerate(pl.obs_pos.tolist()):
            sb = sp._sigma_bit[j]
            if sb >= 0:
                sw = bits[:, sb] == 0
                if sw.any():
                    t = Ho[sw, q, 0].copy()
                    Ho[sw, q, 0] = Ho[sw, q, 1]
                    Ho[sw, q, 1] = t
        pa, pb = pl.col_of[sp.pair_a[pairs]], pl.col_of[sp.pair_b[pairs]]
        kinds = sp.pair_kind[pairs]
        alive = np.arange(C.shape[0])
        # pairs in blocks of geometrically growing size, on the rows still alive
        b0, m = 0, 8
        while b0 < pairs.size and alive.size:
            blk = slice(b0, b0 + m)
            c = pair_codes_block(Ho, pa[blk], pb[blk], kinds[blk])
            keep = (c == codes[pairs[blk]][None, :]).all(axis=1)
            if not keep.all():
                alive = alive[keep]
                Ho = Ho[keep]
            b0 += m
            m *= 4
        out = np.zeros(C.shape[0], bool)
        out[alive] = True
        return out
