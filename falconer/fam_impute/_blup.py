"""Shared BLUP solver, relative-class decomposition, and GaussianPlan assembly helpers
used across `_gaussian.py`, `_structure.py`, `_precision.py`, and `methods/lin.py`."""
import numpy as np
import scipy.sparse as sp

from ._kinship import degree_of_kinship
from ._plan import accuracy, assemble, node_entries

__all__ = ['THETA_PERP_CLASSES', 'REPAIR_CAUSES', 'blup_solve', 'classify',
           'decompose_theta_perp', 'build_gaussian_plan', 'GaussianPlanBuilder']

REPAIR_CAUSES = ('nonfinite', 'indefinite', 'singular', 'tau2_clipped')

THETA_PERP_CLASSES = ('FS', 'par', 'offspring', 'avuncular', 'grandparent', 'half_sib',
                      'first_cousin', 'deg_eq1', 'deg_eq2', 'deg_eq3', 'deg_eq4',
                      'deg_leq1', 'deg_leq2', 'deg_leq3', 'deg_leq4')
_MAX_CLASS_DEGREE = 4
_W_EPS = 1e-12                  # weights at or below this are dropped from W
_N_REL_EPS = 1e-8               # glaive's threshold for counting a relative as used
_RTOL = 1e-10
_CAT = {c: k for k, c in enumerate(THETA_PERP_CLASSES)}
_TYPE_CAT = {'FS': 'FS', 'parent': 'par', 'offspring': 'offspring', 'avuncular': 'avuncular',
             'grandparent': 'grandparent', 'half_sib': 'half_sib',
             'first_cousin': 'first_cousin'}


def blup_solve(K, s, v_t, rtol=_RTOL):
    r"""BLUP weights of a batch of targets: K (B, n, n), s (B, n), v_t (B,).
    Returns (w (B, n), tau2 (B,), causes dict cause -> (B,) bool)."""
    K = np.asarray(K, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    v_t = np.asarray(v_t, dtype=np.float64)
    B, n = s.shape
    causes = {c: np.zeros(B, dtype=bool) for c in REPAIR_CAUSES}
    if B == 0 or n == 0:
        return np.zeros((B, n)), v_t.copy(), causes
    bad = ~(np.isfinite(K).all(axis=(1, 2)) & np.isfinite(s).all(axis=1))
    causes['nonfinite'] = bad
    K = np.where(bad[:, None, None], np.eye(n)[None], 0.5 * (K + K.swapaxes(1, 2)))
    s = np.where(bad[:, None], 0.0, s)
    lam, V = np.linalg.eigh(K)
    tol = rtol * np.maximum(lam[:, -1], 1.0)
    lam_min = lam[:, 0]
    causes['indefinite'] = lam_min < -tol
    causes['singular'] = (lam_min >= -tol) & (lam_min <= tol)
    keep = lam > tol[:, None]
    inv = np.where(keep, 1.0 / np.where(keep, lam, 1.0), 0.0)
    proj = np.einsum('bij,bi->bj', V, s)
    w = np.einsum('bij,bj->bi', V, inv * proj)
    tau2 = v_t - np.einsum('bi,bi->b', s, w)
    over = tau2 < 0
    causes['tau2_clipped'] = over & ~bad & (tau2 < -1e-9 * np.maximum(v_t, 1e-300))
    tau2 = np.where(over, 0.0, tau2)
    return w, tau2, causes


def classify(fam, rep, slots, others, two_phi, assumed=None):
    """(degree, type) of each node in `others` relative to the representative child `rep` of
    a target with parent nodes `slots` ([mother, father], -1 phantom); `two_phi` (len(others),)
    is 2 phi(o, rep)."""
    mo, fa = fam.mother, fam.father
    asm = assumed if assumed is not None else np.zeros(fam.n_nodes, dtype=bool)
    a, b = int(slots[0]), int(slots[1])
    real = [s for s in (a, b) if s >= 0]
    deg = np.where(two_phi > 1e-6, degree_of_kinship(0.5 * np.asarray(two_phi, float)), -1)
    types = []
    for k, o in enumerate(np.asarray(others, dtype=np.int64)):
        om, of_ = int(mo[o]), int(fa[o])
        opar = {x for x in (om, of_) if x >= 0}
        t = None
        if a >= 0 and b >= 0 and opar == {a, b}:
            t = 'FS'
        elif o in real:
            t = 'parent'
        elif rep in opar:
            t = 'offspring'
        else:
            for p in real:
                pp_ = {x for x in (int(mo[p]), int(fa[p])) if x >= 0}
                if len(pp_) == 2 and opar == pp_ and o != p:
                    t = 'avuncular'
                    break
                if o in pp_:
                    t = 'grandparent'
                    break
            if t is None:
                shared = set(real) & opar
                if len(shared) == 1 and not asm[next(iter(shared))]:
                    t = 'half_sib'
            if t is None:
                for s1 in real:
                    g1 = (int(mo[s1]), int(fa[s1]))
                    if g1[0] < 0 or g1[1] < 0:
                        continue
                    for s2 in opar:
                        g2 = (int(mo[s2]), int(fa[s2]))
                        if set(g1) == set(g2) and not (asm[g1[0]] or asm[g1[1]]):
                            t = 'first_cousin'
                            break
                    if t is not None:
                        break
        if t in ('FS', 'parent', 'offspring'):
            deg[k] = 1
        types.append(t)
    return deg, types


def decompose_theta_perp(fam, obs, Kc, K, s, rep, slots, var_t, tau2_self, assumed=None):
    """theta_perp per relative class and semicolon-joined class string for one target."""
    i = int(np.flatnonzero(obs == rep)[0])
    others = np.flatnonzero((obs != rep) & (Kc[:, i] > 1e-6))
    deg, types = classify(fam, rep, slots, obs[others], Kc[others, i], assumed)
    members = {c: [] for c in THETA_PERP_CLASSES}
    classes = {'self'}
    for k, (d, ty) in enumerate(zip(deg, types)):
        j = int(others[k])
        if ty is not None:
            classes.add(ty)
            members[_TYPE_CAT[ty]].append(j)
        if 1 <= d <= _MAX_CLASS_DEGREE:
            members['deg_eq%d' % d].append(j)
            for kk in range(d, _MAX_CLASS_DEGREE + 1):
                members['deg_leq%d' % kk].append(j)
            if ty is None:
                classes.add('deg%d' % d)
    out = np.zeros(len(THETA_PERP_CLASSES))
    done = {}
    for c, js in members.items():
        if not js:
            continue
        key = tuple(sorted(js))
        if key not in done:
            idx = np.array([i] + list(key))
            sv = s[idx]
            try:
                x = np.linalg.solve(K[np.ix_(idx, idx)], sv)
            except np.linalg.LinAlgError:
                x = np.linalg.lstsq(K[np.ix_(idx, idx)], sv, rcond=None)[0]
            done[key] = min(max(1.0 - (var_t - float(sv @ x)) / tau2_self, 0.0), 1.0)
        out[_CAT[c]] = done[key]
    return out, ';'.join(sorted(classes))


def build_gaussian_plan(plan_cls, fam, probands, tg, rows_u, W, tau2, var_t, tau2_self,
                        n_rel, eff_n, group, solver, *, key, pcov, diag,
                        theta_perp_by=None, classes=None):
    """Assemble a `GaussianPlan` from target weights, moments, and diagnostics."""
    theta, theta_perp = accuracy(tau2, var_t, tau2_self)
    sl = tg.slots[tg.target]
    status = np.where((sl >= 0) & fam.genotyped[np.maximum(sl, 0)], 0, 1).astype(np.int8)
    rep_row = fam.row[tg.rep]
    tid = np.where(tg.couple >= 0, np.char.add('c', rep_row.astype(str)),
                   np.char.add('p', rep_row.astype(str)))
    return plan_cls(
        key=key, rows=rows_u, W=W, probands=probands, target=tg.target, theta=theta,
        theta_perp=theta_perp, tau2=tau2, status=status, var_target=var_t,
        n_relatives=n_rel, eff_n_relatives=eff_n, target_ids=tid, weights='blup', pcov=pcov,
        diagnostics=diag, slots=tg.slots, rep=tg.rep, rep_row=rep_row, group=group,
        solver=np.asarray(solver).astype(str), tau2_self=tau2_self,
        theta_perp_by=theta_perp_by,
        classes=None if classes is None else np.asarray(classes).astype(str))


class GaussianPlanBuilder:
    """Shared group-solution accumulator for `_gaussian.covariance_plan` and
    `_structure.structure_plan`."""

    def __init__(self, fam, probands, tg, decompose, pcov):
        t = tg.n
        self.fam, self.probands, self.tg = fam, probands, tg
        self.t, self.decompose, self.pcov = t, bool(decompose), bool(pcov)
        self.tau2 = np.empty(t)
        self.var_t = np.empty(t)
        self.tau2_self = np.empty(t)
        self.group = np.empty(t, dtype=np.int64)
        self.solver = np.empty(t, dtype=object)
        self.by = np.full((t, len(THETA_PERP_CLASSES)), np.nan) if decompose else None
        self.classes = np.empty(t, dtype=object) if decompose else None
        self.ent_t, self.ent_n, self.ent_w = [], [], []
        self.p_rows, self.p_cols, self.p_vals = [], [], []
        self.n_rel = np.zeros(t)
        self.eff_n = np.zeros(t)
        self.nb_t, self.nb_nodes, self.nb_w = [], [], []

    def add_group(self, g, how, obs_n, ts, K, S, M, B, *, Kc=None, t2=None, assumed=None):
        """Record one solved group's weights, posterior covariance, and decomposition."""
        tg = self.tg
        P = M - B @ S.T
        P = 0.5 * (P + P.T)
        if t2 is not None:
            P[np.diag_indices_from(P)] = t2
        else:
            t2 = np.diag(P)
        rep_pos = np.searchsorted(obs_n, tg.rep[ts])
        v = np.diag(M).copy()
        s_rep = S[np.arange(ts.size), rep_pos]
        k_rep = K[rep_pos, rep_pos]
        self.tau2[ts] = t2
        self.var_t[ts] = v
        self.tau2_self[ts] = v - s_rep ** 2 / k_rep
        self.group[ts] = g
        self.solver[ts] = how
        Kc_use = K if Kc is None else Kc
        for k, tt in enumerate(ts):
            w = B[k]
            keep = np.abs(w) > _W_EPS
            self.ent_t.append(np.full(int(keep.sum()), tt))
            self.ent_n.append(obs_n[keep])
            self.ent_w.append(w[keep])
            used = np.abs(w) > _N_REL_EPS
            self.n_rel[tt] = used.sum()
            self.eff_n[tt] = (w.sum() ** 2) / (np.sum(w ** 2) + 1e-30) if used.any() else 0.0
            if self.decompose:
                self.by[tt], self.classes[tt] = decompose_theta_perp(
                    self.fam, obs_n, Kc_use, K, S[k], int(tg.rep[tt]), tg.slots[tt],
                    v[k], self.tau2_self[tt], assumed)
        if self.pcov:
            if how == 'component':
                r, c = np.meshgrid(ts, ts, indexing='ij')
                self.p_rows.append(r.ravel())
                self.p_cols.append(c.ravel())
                self.p_vals.append(P.ravel())
            else:
                self.p_rows.append(ts)
                self.p_cols.append(ts)
                self.p_vals.append(np.diag(P))
                self.nb_t.append(int(ts[0]))
                self.nb_nodes.append(obs_n)
                self.nb_w.append(B[0])

    def add_two_set(self, r_, c_, v_):
        self.p_rows += [r_, c_]
        self.p_cols += [c_, r_]
        self.p_vals += [v_, v_]

    def finish(self, plan_cls, key, diag):
        t = self.t
        if self.ent_t:
            et = np.concatenate(self.ent_t)
            en = np.concatenate(self.ent_n)
            ew = np.concatenate(self.ent_w)
        else:
            et, en, ew = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
        idx, rows, w = node_entries(self.fam, en, ew)
        rows_u, W = assemble(t, et[idx], rows, w)
        pc = None
        if self.pcov:
            pc = sp.csr_matrix(
                (np.concatenate(self.p_vals) if self.p_vals else np.zeros(0),
                 (np.concatenate(self.p_rows) if self.p_rows else np.zeros(0, np.int64),
                  np.concatenate(self.p_cols) if self.p_cols else np.zeros(0, np.int64))),
                shape=(t, t))
            pc.sort_indices()
        return build_gaussian_plan(
            plan_cls, self.fam, self.probands, self.tg, rows_u, W, self.tau2, self.var_t,
            self.tau2_self, self.n_rel, self.eff_n, self.group, self.solver,
            key=key, pcov=pc, diag=diag, theta_perp_by=self.by, classes=self.classes)
