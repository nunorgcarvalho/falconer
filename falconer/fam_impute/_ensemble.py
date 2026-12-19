"""Weighted alternative pedigrees: `FamilyGraph.from_ensemble` (design 3.2 and 8.3).

When a family's pedigree is uncertain (pedImpute's pedigree sets, or alternatives a user
enumerates), it is given as several FamilyGraphs with weights.  A `FamilyEnsemble` holds them:

    members    [(graph_k, weight_k)]: FamilyGraphs over the same genotype row space
    component  (K,) int label of the family each member is an alternative for (default: one
               family, all members alternatives for the whole sample); within a component
               the weights are normalized to sum to 1, and different components must not
               share genotype rows

Methods that know about ensembles mix them; every other method, the engine and the coverage
tokens see the **MAP graph**, the disjoint union of the most probable member of each
component (first on ties): `ens.map`, and attribute access on the ensemble falls through to it
(snipar, observed, uaf: MAP only, design 3.2).

The Gaussian mixture (`mixture_plan`, used by glaive).  Each member k gives the BLUP weights
w_k of every proband (one target per proband, since sibships may differ between members).
The mixture's weights are w = sum_k pi_k w_k, and its posterior covariance is exact under the
mixture of pedigrees (expected over which member is true), in sigma^2 units:

    P = sum_k pi_k [ M_k - w S_k' - S_k w' + w K_k w' ],

with K_k, S_k, M_k the relationship matrix of the rows w reads, their covariance with the
targets, and the targets' covariance under member k.  tau2 = diag P; theta and theta_perp use
Var(T) and tau2_self averaged over the members.  A proband missing from a member is a lone
person there.  It is computed per component with dense matrices: components are families.
"""
import numpy as np
import scipy.sparse as sp

from ._gaussian import (GaussianPlan, covariance_plan, targets_of, _GroupKin, _group_nodes,
                        _group_phis)
from ._plan import assemble

__all__ = ['FamilyEnsemble', 'from_ensemble', 'mixture_plan', 'disjoint_union']


def disjoint_union(graphs):
    """One FamilyGraph holding `graphs` (over the same genotype row space, with disjoint
    genotyped rows) side by side; MZ groups and `assumed` marks are kept."""
    from ._family import FamilyGraph
    n_rows = graphs[0].n_rows
    mo, fa, row, sex, lab_list, mz, asm = [], [], [], [], [], [], []
    off = 0
    labeled = all(g.labels is not None for g in graphs)
    for k, g in enumerate(graphs):
        n = g.n_nodes
        cnt = np.diff(g.member_indptr)
        extra = np.maximum(cnt - 1, 0)
        n_extra = int(extra.sum())
        base_m = np.where(g.mother >= 0, g.mother + off, -1)
        base_f = np.where(g.father >= 0, g.father + off, -1)
        if n_extra:
            own = np.repeat(np.arange(n), extra)
            ex_rows = np.concatenate([g.rows_of(v)[1:] for v in np.flatnonzero(extra)])
            mo += [base_m, base_m[own]]
            fa += [base_f, base_f[own]]
            row += [g.row, ex_rows]                 # g.row is the smallest member row
            sex += [g.sex, g.sex[own]]
            if labeled:
                gl = g.labels.tolist()
                pref = '%d:' % k
                lab_list.extend(pref + s for s in gl)
                lab_list.extend('%s%s#%d' % (pref, gl[v], q) for q, v in enumerate(own.tolist()))
            ex_idx = off + n + np.arange(n_extra)
            for v in np.flatnonzero(extra):
                mz.append(np.concatenate([[off + v], ex_idx[own == v]]))
            a = getattr(g, 'assumed', None)
            asm += [np.zeros(n, bool) if a is None else a, np.zeros(n_extra, bool)]
        else:
            mo.append(base_m)
            fa.append(base_f)
            row.append(g.row)
            sex.append(g.sex)
            if labeled:
                pref = '%d:' % k
                lab_list.extend(pref + s for s in g.labels.tolist())
            a = getattr(g, 'assumed', None)
            asm.append(np.zeros(n, bool) if a is None else a)
        off += n + n_extra
    cat = np.concatenate
    u = FamilyGraph(cat(mo), cat(fa), cat(row), cat(sex).astype(np.int8),
                    np.array(lab_list, dtype=str) if labeled else None, mz=mz or None,
                    n_rows=n_rows)
    keep = np.ones(off, dtype=bool)
    for grp in mz:
        keep[grp[1:]] = False
    u.assumed = cat(asm)[keep]
    return u


class FamilyEnsemble:
    """Weighted alternative FamilyGraphs (see the module docstring).  Attributes that are not
    the ensemble's own fall through to the MAP graph `map`."""

    def __init__(self, members, component=None):
        members = list(members)
        if not members:
            raise ValueError('an ensemble needs at least one member')
        graphs = [m[0] for m in members]
        w = np.asarray([m[1] for m in members], dtype=np.float64)
        if np.any(~np.isfinite(w)) or np.any(w < 0):
            raise ValueError('ensemble weights must be finite and non-negative')
        comp = (np.zeros(len(graphs), dtype=np.int64) if component is None
                else np.asarray(component, dtype=np.int64).reshape(-1))
        if comp.size != len(graphs):
            raise ValueError('component must have one entry per member')
        n_rows = graphs[0].n_rows
        if any(g.n_rows != n_rows for g in graphs):
            raise ValueError('ensemble members must share the genotype row space (n_rows)')
        ucomp, inv = np.unique(comp, return_inverse=True)
        inv = inv.ravel()
        sums = np.bincount(inv, weights=w, minlength=ucomp.size)
        bad = np.flatnonzero(sums <= 0)
        if bad.size:
            raise ValueError('the weights of component %d sum to 0' % int(ucomp[bad[0]]))
        w = w / sums[inv]
        owner = np.full(n_rows, -1, dtype=np.int64)
        for g, c in zip(graphs, comp.tolist()):
            r = g.member_rows
            if r.size:
                ow = owner[r]
                if ((ow >= 0) & (ow != c)).any():
                    raise ValueError('two components of an ensemble share genotype rows')
                owner[r] = c
        d = self.__dict__
        d['graphs'], d['weights'], d['component'] = graphs, w, comp
        d['row_component'] = owner
        k_idx = np.arange(len(graphs), dtype=np.int64)
        o_best = np.lexsort((k_idx, -w, inv))
        inv_s = inv[o_best]
        starts = np.empty(inv_s.size, dtype=np.bool_)
        starts[0] = True
        if inv_s.size > 1:
            starts[1:] = inv_s[1:] != inv_s[:-1]
        best = o_best[starts]
        d['map_members'] = best.astype(np.int64)
        d['map'] = (graphs[int(best[0])] if best.size == 1
                    else disjoint_union([graphs[int(k)] for k in best.tolist()]))

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return getattr(self.__dict__['map'], name)

    @property
    def n_members(self):
        return len(self.graphs)

    def __repr__(self):
        return 'FamilyEnsemble(%d members in %d components; MAP %r)' % (
            self.n_members, np.unique(self.component).size, self.map)


def from_ensemble(members, component=None):
    """A FamilyEnsemble of [(graph_k, weight_k)] (see the module docstring)."""
    return FamilyEnsemble(members, component)


# ---- the Gaussian mixture ------------------------------------------------------------------------

def _row_moments(g, probands, rows):
    """Moments under graph g of the mean parents of `probands` (rows; one target each) and the
    genotypes of `rows`: (K (r, r), S (p, r), M (p, p), tau2_self (p,)), sigma^2 units.  A row
    not in g is an unrelated, non-inbred person; a proband not in g a lone person."""
    p, r = probands.size, rows.size
    K = np.eye(r)
    S = np.zeros((p, r))
    M = 0.5 * np.eye(p)
    rnode = g.node_of(rows)
    pnode = g.node_of(probands)
    # lone probands (not in g): Cov(T, own genotype) = 1/2, Var(T) = 1/2, tau2_self = 1/4
    tau2_self = np.full(p, 0.25)
    lone = pnode < 0
    for k in np.flatnonzero(lone):
        S[k, np.searchsorted(rows, probands[k])] = 0.5
    ins = np.flatnonzero(~lone)
    if ins.size:
        tg = targets_of(g, probands[ins])
        ts = np.arange(tg.n)
        obs = np.unique(rnode[rnode >= 0])
        R = _group_nodes(obs, ts, tg)
        gk = _GroupKin(g, obs, ts, tg, R, _group_phis(g, [R])[0])
        o = gk.obs_pos
        Kn = 2.0 * gk.phi[np.ix_(o, o)]
        sr = gk.slot_r[:, o]
        Sn = sr[0::2] + sr[1::2]
        ss = gk.slot_slot
        Mn = 0.5 * (ss[0::2, 0::2] + ss[0::2, 1::2] + ss[1::2, 0::2] + ss[1::2, 1::2])
        inr = np.flatnonzero(rnode >= 0)
        npos = np.searchsorted(obs, rnode[inr])
        K[np.ix_(inr, inr)] = Kn[np.ix_(npos, npos)]
        tt = tg.target
        S[np.ix_(ins, inr)] = Sn[np.ix_(tt, npos)]
        M[np.ix_(ins, ins)] = Mn[np.ix_(tt, tt)]
        # each proband's own genotype (tg.rep, the couple's child with the smallest row, need
        # not be among the rows: indexing obs by it crashed or read another person)
        pin = pnode[ins]
        pp = np.searchsorted(obs, pin)
        if np.any(pp >= obs.size) or np.any(obs[np.minimum(pp, obs.size - 1)] != pin):
            raise ValueError('_row_moments: every proband in g must be among rows')
        tau2_self[ins] = np.diag(Mn)[tt] - Sn[tt, pp] ** 2 / Kn[pp, pp]
    return K, S, M, tau2_self


def mixture_plan(ens, probands, *, key='glaive', **kw):
    """The Gaussian plan of a FamilyEnsemble: per-member covariance-form plans
    (`covariance_plan(graph_k, ..., **kw)`) mixed as in the module docstring.  One target per
    proband; `slots` and the decomposition are not defined for a mixture (None)."""
    probands = np.asarray(probands, dtype=np.int64).reshape(-1)
    p = probands.size
    comp_of = ens.row_component[probands]
    if np.any(comp_of < 0):
        raise ValueError('a proband is in no member of the ensemble')
    rows_e, tgt_e, w_e = [], [], []
    tau2 = np.empty(p)
    var_t = np.empty(p)
    tau2_self = np.empty(p)
    p_r, p_c, p_v = [], [], []
    status = np.ones((p, 2), dtype=np.int8)
    diag = {'n_members': ens.n_members, 'n_components': int(np.unique(ens.component).size)}
    # Group probands and ensemble members by component in O(p log p + K log K)
    p_ord = np.argsort(comp_of, kind='stable')
    p_comp_s = comp_of[p_ord]
    p_ucomp, p_starts = np.unique(p_comp_s, return_index=True)
    p_ends = np.r_[p_starts[1:], p_ord.size]

    m_ord = np.argsort(ens.component, kind='stable')
    m_comp_s = ens.component[m_ord]
    m_ucomp, m_starts = np.unique(m_comp_s, return_index=True)
    m_ends = np.r_[m_starts[1:], m_ord.size]
    m_loc = {int(c): (int(s), int(e)) for c, s, e in zip(m_ucomp.tolist(), m_starts.tolist(), m_ends.tolist())}

    for ci, c in enumerate(p_ucomp.tolist()):
        pi = p_ord[p_starts[ci]:p_ends[ci]]
        pc = probands[pi]
        ms, me = m_loc[c]
        ks = m_ord[ms:me]
        # each member's weights on genotype rows, per proband
        Wk = []
        for k in ks:
            g = ens.graphs[k]
            inn = g.node_of(pc) >= 0
            Wd = {}
            if inn.any():
                pl = covariance_plan(g, pc[inn], key=key, decompose=False, pcov=False, **kw)
                Wp = pl.W.tocsr()
                for j, pr in enumerate(np.flatnonzero(inn)):
                    t = pl.target[j]
                    s = slice(Wp.indptr[t], Wp.indptr[t + 1])
                    Wd[pr] = (pl.rows[Wp.indices[s]], Wp.data[s])
            for pr in np.flatnonzero(~inn):
                Wd[pr] = (np.array([pc[pr]]), np.array([0.5]))
            Wk.append(Wd)
        U = np.unique(np.concatenate([Wd[j][0] for Wd in Wk for j in range(pc.size)]
                                     + [pc]))
        Wbar = np.zeros((pc.size, U.size))
        for k, Wd in zip(ks, Wk):
            for j in range(pc.size):
                r, v = Wd[j]
                Wbar[j, np.searchsorted(U, r)] += ens.weights[k] * v
        P = np.zeros((pc.size, pc.size))
        vbar = np.zeros(pc.size)
        sbar = np.zeros(pc.size)
        for k in ks:
            K, S, M, ts_ = _row_moments(ens.graphs[k], pc, U)
            WS = Wbar @ S.T
            P += ens.weights[k] * (M - WS - WS.T + Wbar @ K @ Wbar.T)
            vbar += ens.weights[k] * np.diag(M)
            sbar += ens.weights[k] * ts_
        P = 0.5 * (P + P.T)
        tau2[pi], var_t[pi], tau2_self[pi] = np.diag(P), vbar, sbar
        r, cc = np.meshgrid(pi, pi, indexing='ij')
        p_r.append(r.ravel())
        p_c.append(cc.ravel())
        p_v.append(P.ravel())
        nz = np.abs(Wbar) > 1e-12
        jj, uu = np.nonzero(nz)
        tgt_e.append(pi[jj])
        rows_e.append(U[uu])
        w_e.append(Wbar[jj, uu])
        # a parent genotyped (and the same) in every member enters exactly
        for j, pr in enumerate(pc.tolist()):
            for side in (0, 1):
                exact, prow = True, None
                for k in ks:
                    g = ens.graphs[k]
                    v = g._node_of_int(pr)
                    par = (g.mother if side == 0 else g.father)[v] if v >= 0 else -1
                    # genotyped in every member, and the same genotyped person in each
                    if par < 0 or g.row[par] < 0 or (prow is not None and g.row[par] != prow):
                        exact = False
                        break
                    prow = g.row[par]
                status[pi[j], side] = 0 if exact else 1
    rows_u, W = assemble(p, np.concatenate(tgt_e), np.concatenate(rows_e), np.concatenate(w_e))
    with np.errstate(divide='ignore', invalid='ignore'):
        theta = 1.0 - tau2 / var_t
        theta_perp = 1.0 - tau2 / tau2_self
    pc_m = sp.csr_matrix((np.concatenate(p_v), (np.concatenate(p_r), np.concatenate(p_c))),
                         shape=(p, p))
    pc_m.sort_indices()
    used = np.abs(W.data) > 1e-8
    n_rel = np.bincount(np.repeat(np.arange(p), np.diff(W.indptr))[used],
                        minlength=p).astype(float)
    return GaussianPlan(
        key=key, rows=rows_u, W=W, probands=probands, target=np.arange(p), theta=theta,
        theta_perp=theta_perp, tau2=tau2, status=status, var_target=var_t,
        n_relatives=n_rel, target_ids=np.char.add('p', probands.astype(str)), weights='blup',
        pcov=pc_m, diagnostics=diag, rep_row=probands, tau2_self=tau2_self,
        solver=np.full(p, 'mixture'))
