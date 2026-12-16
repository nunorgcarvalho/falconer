"""Genotype-free simulation of RDR-IBD pair tables with known class coefficients (test helper).

Loci are unlinked.  At each locus every parental haplotype of the mate pairs carries an IBD
label: with probability `rho` one of `pool` labels of its deme (two such haplotypes of a deme
are IBD with probability 1 / pool), otherwise a label of its own.  This gives background IBD
between unrelated families, autozygosity of the parents at the same rate, and, with several
demes, pairs of families that share more IBD at every locus (pair-level relatedness and
stratification).  Each mate pair has 1 to 3 genotyped offspring; parents are latent (a
`parents_genotyped` share of families have both parents genotyped: every untransmitted
haplotype covered).  An offspring's untransmitted haplotype on one parental side is covered at
a locus when a sibling received it.

The phenotype covariance is exactly the model of falconer.rdr_ibd (in the raw class scale,
self pairs included), plus a sibship environment, a deme environment and an error term:

    Sigma = theta_TT D_TT + theta_x (D_UT + D_TU) + theta_UU D_UU + v_sib S + v_deme M + v_e I

with the true (fully observed) classes D.  It is a covariance: the classes are those of a
random-effects model with one allele value per label and per-locus effects
(beta + gamma, gamma) of covariance [[theta_TT, theta_x], [theta_x, theta_UU]].
"""
import numpy as np
import scipy.sparse as sp

from falconer import rdr_ibd


def _incidence(labels, keep, n_lab):
    """(n, n_lab) sparse counts of the labels in labels (n, 2, L) where keep (n, 2, L)."""
    n = labels.shape[0]
    rows = np.broadcast_to(np.arange(n)[:, None, None], labels.shape)[keep]
    return sp.coo_matrix((np.ones(int(keep.sum())), (rows, labels[keep])), shape=(n, n_lab)).tocsr()


def simulate(rng, *, n_families=700, size_p=(0.3, 0.5, 0.2), n_loci=100, rho=0.4, pool=150, demes=1,
             parents_genotyped=0.0, v=(0.4, 0.1, 0.15), v_sib=0.1, v_deme=0.0, v_e=None):
    sizes = rng.choice(np.arange(1, len(size_p) + 1), size=n_families, p=np.asarray(size_p) / np.sum(size_p))
    deme = rng.integers(0, demes, n_families)
    L = n_loci
    H = 4 * n_families                                     # parental haplotypes: family f has 4f .. 4f+3
    hap_deme = np.repeat(deme, 4)
    pooled = rng.random((H, L)) < rho
    lab = np.where(pooled, hap_deme[:, None] * pool + rng.integers(0, pool, (H, L)),
                   demes * pool + np.arange(H)[:, None])
    n_lab_locus = demes * pool + H
    lab = lab + np.arange(L)[None, :] * n_lab_locus        # global label ids, one namespace per locus
    n_lab = L * n_lab_locus
    fam_of = np.repeat(np.arange(n_families), sizes)
    n = len(fam_of)
    tm = rng.integers(0, 2, (n, L))
    tf = rng.integers(0, 2, (n, L))
    base = 4 * fam_of[:, None]
    T = np.stack([lab[base + tm, np.arange(L)], lab[base + 2 + tf, np.arange(L)]], axis=1)       # (n, 2, L)
    U = np.stack([lab[base + 1 - tm, np.arange(L)], lab[base + 3 - tf, np.arange(L)]], axis=1)
    # coverage: some sibling received the other haplotype of that parent at that locus
    cov = np.zeros((n, 2, L), dtype=bool)
    order = np.argsort(fam_of, kind='stable')
    starts = np.flatnonzero(np.r_[True, np.diff(fam_of[order]) != 0])
    ends = np.r_[starts[1:], n]
    geno_par = rng.random(n_families) < parents_genotyped
    for a, b in zip(starts, ends):
        mem = order[a:b]
        f = fam_of[mem[0]]
        if geno_par[f]:
            cov[mem] = True
            continue
        for s, t in ((0, tm), (1, tf)):
            tt = t[mem]                                     # (k, L)
            for j in range(len(mem)):
                cov[mem[j], s] = np.any(tt != tt[j][None, :], axis=0)
    full = np.ones_like(cov)
    HT = _incidence(T, full, n_lab)
    HU = _incidence(U, full, n_lab)
    HUc = _incidence(U, cov, n_lab)
    HTc = _incidence(T, cov, n_lab)
    D_TT = (HT @ HT.T).toarray() / L
    D_UT = (HU @ HT.T).toarray() / L                       # [i, x] = U_i with T_x
    D_UU = (HU @ HU.T).toarray() / L
    O_UT = (HUc @ HT.T).toarray() / L                      # observed: on i's covered stretches
    O_UU = (HUc @ HUc.T).toarray() / L
    Cmat = ((HTc - HUc) @ HT.T).toarray() / L              # [i, x] = contrast from i's side
    S = (fam_of[:, None] == fam_of[None, :]).astype(float)
    M = (deme[fam_of][:, None] == deme[fam_of][None, :]).astype(float)
    theta = rdr_ibd.theta_from_v(*v)
    G = theta[0] * D_TT + theta[1] * (D_UT + D_UT.T) + theta[2] * D_UU
    g_var = float(np.mean(np.diag(G)))
    if v_e is None:
        v_e = max(1.0 - g_var - v_sib - v_deme, 0.2)
    Sigma = G + v_sib * S + v_deme * M + v_e * np.eye(n)
    iu, xu = np.triu_indices(n, 1)
    cols = dict(D_TT=D_TT[iu, xu], D_UT=O_UT[iu, xu], D_TU=O_UT.T[iu, xu], D_UU=O_UU[iu, xu],
                C_i=Cmat[iu, xu], C_x=Cmat.T[iu, xu])
    nz = np.zeros(len(iu), dtype=bool)
    for c in cols.values():
        nz |= c != 0
    nz |= (D_UT[iu, xu] != 0) | (D_UT.T[iu, xu] != 0) | (D_UU[iu, xu] != 0)     # rows for the true classes too
    nz |= fam_of[iu] == fam_of[xu]
    table = dict(i=iu[nz], x=xu[nz], **{k: c[nz] for k, c in cols.items()})
    true = dict(D_TT=D_TT[iu, xu][nz], D_UT=D_UT[iu, xu][nz], D_TU=D_UT.T[iu, xu][nz], D_UU=D_UU[iu, xu][nz])
    R_oo = D_TT / 2
    R_op = D_TT / 2 + (D_UT + D_UT.T) / 4
    R_pp = (D_TT + D_UT + D_UT.T + D_UU) / 4
    allp = dict(i=iu, x=xu, obs=np.column_stack([cols['D_TT'], cols['D_UT'], cols['D_TU'], cols['D_UU']]),
                S=np.column_stack([D_TT[iu, xu], D_UT[iu, xu] + D_UT.T[iu, xu], D_UU[iu, xu]]))
    return dict(n=n, table=table, true=true, all_pairs=allp, coverage=cov.mean(axis=(1, 2)), sibship=fam_of, deme=deme[fam_of],
                Sigma=Sigma, chol=np.linalg.cholesky(Sigma), theta=theta, v=np.asarray(v, float), v_sib=v_sib,
                v_e=v_e, R=(R_oo, R_pp, R_op), S=S, n_loci=L, k0=float(np.mean(D_TT[iu, xu]) / 4))


def draw(sim, rng):
    return sim['chol'] @ rng.normal(size=sim['n'])


def oracle_calibration(sim, focal, exclude=None):
    """L (4, 3): the least-squares prediction of the true class sums (D_TT, D_UT + D_TU, D_UU)
    from the observed columns (D_TT, D_UT, D_TU, D_UU), with an intercept, over the pairs of
    the set (a member in `focal`, not within an `exclude` label): the calibration that the
    held-out-stretch procedure of design section 3 estimates."""
    a = sim['all_pairs']
    m = focal[a['i']] | focal[a['x']]
    if exclude is not None:
        m &= exclude[a['i']] != exclude[a['x']]
    Xo = np.column_stack([np.ones(int(m.sum())), a['obs'][m]])
    coef = np.linalg.lstsq(Xo, a['S'][m], rcond=None)[0]
    return coef[1:]
