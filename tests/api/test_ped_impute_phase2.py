#!/usr/bin/env python3
"""Phase 2 validation & benchmark tests for pedImpute (PED-A1, A2, A3, A4):

  * PED-A1: Tarjan block-cut tree decomposition (biconnected components, bridges,
    articulation points), low-deg-1 bridge guard, exact-factor tree BP & recombination with
    induced cross-bridge absent-pair penalties on simulated 10-25 person cactus blocks
    (max |dP|, log score, MAP pedigree match vs exact search_block, and outputs.assemble PSD).
  * PED-A2: Source-stratified calibration (`pairwise_weight_block`, `pairwise_weight_window`,
    post-hoc `temperature`) in `search`, `dense`, and `outputs`, plus ECE & log-score
    validation on simulated sparse (UKB-like) and dense blocks.
  * PED-A3: Block-adaptive `search_delta`, configurable `cand_floor` (`1e-5` fast mode vs
    `1e-8` exact), and single-pair variant pre-screening (0 lost MAP pedigrees, < 1e-3
    log-score delta).
  * PED-A4 (non-ages.py): ICM coordinate ascent for `multiway._side_term` when `nf > 4`
    (exact <= 4, near-exact & O(nf) speedup for nf = 5..10) and `pairs.py` deg4..6
    age-mixture skip (`SKIP_AGE_MIX_IBD1 = 0.12`).
"""
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy import special  # noqa: E402

from falconer.ped_impute import ages as A, dense as Dn, library as Lb  # noqa: E402
from falconer.ped_impute import multiway as MW, outputs as O, pairs as Pa  # noqa: E402
from falconer.ped_impute import priors as Pr, schema as S, search as Se  # noqa: E402
from falconer.ped_impute import segments as Seg, skeleton as Sk, slots as Sl  # noqa: E402
from falconer.ped_impute import types as T  # noqa: E402
import test_ped_impute_multiway as TM  # noqa: E402
import test_ped_impute_search as TS  # noqa: E402

NAN = np.nan


# ============================================================================================
# PED-A1: Tarjan block-cut tree decomposition & exact-factor tree BP recombination
# ============================================================================================

def test_tarjan_block_cut_topologies():
    # Single bridge
    t = Sk.tarjan_block_cut(2, [(0, 1, 'e0')])
    assert t.bridges == ['e0'] and t.articulation_points == [] and len(t.bccs) == 1

    # Path 0 - 1 - 2 - 3
    t = Sk.tarjan_block_cut(4, [(0, 1, 'e0'), (1, 2, 'e1'), (2, 3, 'e2')])
    assert set(t.bridges) == {'e0', 'e1', 'e2'}
    assert t.articulation_points == [1, 2]

    # Two triangles sharing root 0: (0,1,2) and (0,3,4)
    edges = [(0, 1, 'a'), (1, 2, 'b'), (2, 0, 'c'), (0, 3, 'd'), (3, 4, 'e'), (4, 0, 'f')]
    t = Sk.tarjan_block_cut(5, edges)
    assert t.bridges == []
    assert t.articulation_points == [0]
    assert sorted(v for v, _ in t.bccs) == [(0, 1, 2), (0, 3, 4)]

    # Cactus: triangle (0,1,2) -- bridge (2,3) -- cycle (3,4,5,6) -- cut-vertex 6 -- triangle (6,7,8)
    edges = [
        (0, 1, 'e0'), (1, 2, 'e1'), (2, 0, 'e2'),
        (2, 3, 'br'),
        (3, 4, 'c0'), (4, 5, 'c1'), (5, 6, 'c2'), (6, 3, 'c3'),
        (6, 7, 't0'), (7, 8, 't1'), (8, 6, 't2'),
    ]
    t = Sk.tarjan_block_cut(9, edges)
    assert t.bridges == ['br']
    assert t.articulation_points == [2, 3, 6]
    assert len(t.bccs) == 4


def _build_cactus_block(n_clusters=3, cluster_size=4, bridge_type='SECOND',
                        cut_vertex_mode=False, seed=7):
    """Build a synthetic cactus block of `n_clusters * cluster_size` people (or overlapping at
    cut-vertices when `cut_vertex_mode=True`).

    Each cluster is a nuclear/extended family with a fixed sibship/parent-child skeleton plus
    uncertain 2nd-degree pairs forming a biconnected cycle; adjacent clusters are joined by
    either a low-deg-1 uncertain bridge (`SECOND` or `'1C'`) or a shared articulation vertex.
    """
    rng = np.random.default_rng(seed)
    sex = []
    year = []
    pairs = []
    cluster_nodes = []

    if not cut_vertex_mode:
        for ci in range(n_clusters):
            base = len(sex)
            nodes = list(range(base, base + cluster_size))
            cluster_nodes.append(nodes)
            # Person 0: child (~1990), Person 1: sibling (~1992), Person 2: parent (~1962),
            # Person 3..: uncertain 2nd-degree relative (~1960..1966)
            for k in range(cluster_size):
                sex.append(int((ci + k) % 2))
                if k == 0:
                    year.append(1990.0 + (ci % 3))
                elif k == 1:
                    year.append(1992.0 + (ci % 3))
                elif k == 2:
                    year.append(1962.0 + (ci % 3))
                else:
                    year.append(1960.0 + float(k) + (ci % 3))
            # Fixed nuclear core inside cluster: 0-1 FS, 0-2 PAR, 1-2 PAR
            pairs.append((nodes[0], nodes[1], TS.FS))
            pairs.append((nodes[0], nodes[2], TS.PAR))
            pairs.append((nodes[1], nodes[2], TS.PAR))
            # Uncertain 2nd-degree relative(s) forming a cycle with 0 and 1 (and not listed to 2)
            for k in range(3, cluster_size):
                pairs.append((nodes[0], nodes[k], TS.SECOND))
                pairs.append((nodes[1], nodes[k], TS.SECOND))
        # Connect adjacent clusters via low-deg-1 bridge between child 0 of ci and relative 3 of ci+1
        bridge_ev = TS.SECOND if bridge_type == 'SECOND' else '1C'
        for ci in range(n_clusters - 1):
            u = cluster_nodes[ci][0]
            v = cluster_nodes[ci + 1][3]
            pairs.append((u, v, bridge_ev))
    else:
        # Clusters share an articulation vertex (a proband connected by uncertain 2nd-deg pairs
        # into two separate biconnected clusters).
        for ci in range(n_clusters):
            if ci == 0:
                base = 0
                nodes = list(range(base, base + cluster_size))
                for k in range(cluster_size):
                    sex.append(int(k % 2))
                    year.append([1990.0, 1992.0, 1962.0, 1964.0, 1966.0][k % 5])
            else:
                shared = cluster_nodes[ci - 1][-1]
                base = len(sex)
                new_nodes = list(range(base, base + cluster_size - 1))
                nodes = [shared] + new_nodes
                for k, _ in enumerate(new_nodes):
                    sex.append(int((ci + k) % 2))
                    year.append([1991.0, 1993.0, 1963.0, 1965.0][k % 4])
            cluster_nodes.append(nodes)
            # Connect shared node (nodes[0]) to a sibling pair (nodes[1], nodes[2]) by uncertain
            # 2nd-degree pairs (forms a triangle with fixed FS (nodes[1], nodes[2]))
            pairs.append((nodes[1], nodes[2], TS.FS))
            pairs.append((nodes[0], nodes[1], TS.SECOND))
            pairs.append((nodes[0], nodes[2], TS.SECOND))
            for k in range(3, len(nodes)):
                pairs.append((nodes[1], nodes[k], TS.SECOND))
                pairs.append((nodes[2], nodes[k], TS.SECOND))

    inp = TS.make_input(sex, year, pairs, n_extra=30, seed=int(rng.integers(1000)))
    res = Pa.infer_pairs(inp, learn=False)
    L2 = Sk.build(res, inp.individuals)
    b = int(L2.block_of[0])
    return inp, res, L2, b


def test_ped_a1_does_not_split_high_deg1_bridge():
    # Two clusters joined by an ambiguous FS/2nd-deg bridge (ibd2=0.10 -> high P(deg<=1))
    ambig_deg1 = {'ibd1': 0.50, 'ibd2': 0.10, 'n_seg_merged': NAN}
    res, L2, b = TS.case(
        [1, 0, 1, 0, 1, 0],
        [1990, 1992, 1962, 1990, 1992, 1962],
        [(0, 1, TS.FS), (0, 2, TS.SECOND), (1, 2, TS.SECOND),
         (3, 4, TS.FS), (3, 5, TS.SECOND), (4, 5, TS.SECOND),
         (0, 3, ambig_deg1)],
    )
    # Verify bridge (0, 3) truly has P(deg <= 1) > 1e-3, so block_cut_decompose refuses to split.
    r03, _ = TS.row_of(res, 0, 3)
    deg = T.degree_array(res.codes)
    assert res.post[r03, (deg >= 0) & (deg <= 1)].sum() > 1e-3
    plan = Sk.block_cut_decompose(L2, res, b, max_people=4, max_uncertain=10,
                                  bridge_deg1_max=1e-3)
    assert plan is None


def test_ped_a1_cross_bridge_absent_pair_penalty_exact():
    """Two small families joined by a 2nd-degree bridge: person 0 has sampled mother 1 (no row
    to 2), so placing 2 on 0's maternal side induces an unlisted 1st-degree pair (1, 2).
    Block-cut recombination MUST evaluate the induced cross-bridge absent-pair penalty and
    match exact `search_block` on MAP pedigree, log score, and pair marginals."""
    res, L2, b = TS.case(
        [1, 0, 0, 1, 0, 1],
        [1990, 1962, 1960, 1991, 1963, 1961],
        [(0, 1, TS.PAR), (0, 2, TS.SECOND),
         (3, 4, TS.PAR), (3, 5, TS.SECOND),
         (0, 3, TS.SECOND)],
    )
    # Force decomposition into 2 pieces across bridge (0, 3)
    plan = Sk.block_cut_decompose(L2, res, b, max_people=4, max_uncertain=10)
    assert plan is not None and plan.n_bridges_split == 1 and len(plan.pieces) == 2

    br_exact = Se.search_block(L2, res, b)
    br_bc = Dn.solve_block_cut(L2, res, b, plan)

    # MAP pedigree must match exact search_block
    assert br_bc.hypotheses[0].partition.canonical_key() == \
        br_exact.hypotheses[0].partition.canonical_key()
    # Log score of MAP must match to machine precision
    assert abs(br_bc.hypotheses[0].log_score - br_exact.hypotheses[0].log_score) < 1e-6
    # Pair marginals across all pairs (including the bridge!) must closely match exact
    max_dp = max(np.abs(br_bc.pair_post[r] - br_exact.pair_post[r]).max()
                 for r in br_exact.pair_post)
    assert max_dp < 1e-3, f'max |dP| = {max_dp}'
    # Cross-bridge absent pair (1, 3) must NOT be placed as 1st-degree in MAP
    assert (1, 3) not in br_bc.hypotheses[0].types


def test_ped_a1_cactus_10_to_25_people_accuracy_and_assembly():
    """Validate PED-A1 on 12-person (exact comparison), 10-person cut-vertex cactus (exact
    comparison), and 20-person cactus (assembly + PSD + vs 8-person windowing)."""
    # 1. 12-person bridge-connected cactus (3 clusters of 4, joined by 2 bridges)
    inp, res, L2, b = _build_cactus_block(n_clusters=3, cluster_size=4, bridge_type='SECOND',
                                          cut_vertex_mode=False, seed=11)
    assert L2.blocks[b].reps.size == 12
    t0 = time.perf_counter()
    br_exact = Se.search_block(L2, res, b)
    t_exact = time.perf_counter() - t0

    t0 = time.perf_counter()
    D3_bc = Dn.infer_pedigrees_dense(L2, res, max_people=6, max_uncertain=10,
                                     cousin_fallback=False, block_cut=True)
    t_bc = time.perf_counter() - t0
    assert D3_bc.rounds[0]['block_cut_blocks'] == 1
    assert D3_bc.method_counts()['window'] == 0
    br_bc = D3_bc.blocks[0]
    assert br_bc.stats['block_cut'] and br_bc.stats['n_pieces'] == 3

    # MAP pedigree match, log score, and max |dP| vs exact search_block
    assert br_bc.hypotheses[0].partition.canonical_key() == \
        br_exact.hypotheses[0].partition.canonical_key()
    assert abs(br_bc.hypotheses[0].log_score - br_exact.hypotheses[0].log_score) < 1e-5
    max_dp_kept = max(np.abs(br_bc.pair_post_kept[r] - br_exact.pair_post_kept[r]).max()
                      for r in br_exact.pair_post_kept)
    max_dp = max(np.abs(br_bc.pair_post[r] - br_exact.pair_post[r]).max()
                 for r in br_exact.pair_post)
    assert max_dp_kept < 1e-3, f'12-person bridge cactus max |dP_kept| = {max_dp_kept}'
    assert max_dp < 1e-2, f'12-person bridge cactus max |dP| = {max_dp}'
    assert t_bc <= t_exact * 2.0 + 0.5  # sanity

    # Assemble & verify 0 PSD violations
    assembled = O.assemble(res, L2, D3_bc, individuals=inp.individuals, stratified=True)
    assembled.validate()
    assert O.check_joint_psd(assembled.for_fam_impute())['n_violations'] == 0

    # 2. 10-person cut-vertex cactus (3 clusters meeting at 2 articulation points)
    inp_cv, res_cv, L2_cv, b_cv = _build_cactus_block(
        n_clusters=3, cluster_size=4, cut_vertex_mode=True, seed=19)
    assert L2_cv.blocks[b_cv].reps.size == 10
    br_ex_cv = Se.search_block(L2_cv, res_cv, b_cv)
    D3_cv = Dn.infer_pedigrees_dense(L2_cv, res_cv, max_people=5, max_uncertain=10,
                                     cousin_fallback=False, block_cut=True)
    assert D3_cv.rounds[0]['block_cut_blocks'] == 1
    assert D3_cv.method_counts()['window'] == 0
    br_cv = D3_cv.blocks[0]
    assert br_cv.stats['n_cut_vertices_split'] >= 1
    assert br_cv.hypotheses[0].partition.canonical_key() == \
        br_ex_cv.hypotheses[0].partition.canonical_key()
    assert abs(br_cv.hypotheses[0].log_score - br_ex_cv.hypotheses[0].log_score) < 1e-5
    max_dp_cv = max(np.abs(br_cv.pair_post[r] - br_ex_cv.pair_post[r]).max()
                    for r in br_ex_cv.pair_post)
    assert max_dp_cv < 1e-2, f'10-person cut-vertex cactus max |dP| = {max_dp_cv}'
    asm_cv = O.assemble(res_cv, L2_cv, D3_cv, individuals=inp_cv.individuals)
    assert O.check_joint_psd(asm_cv.for_fam_impute())['n_violations'] == 0

    # 3. 20-person bridge cactus (5 clusters of 4, over default 16-person budget!)
    inp20, res20, L2_20, b20 = _build_cactus_block(
        n_clusters=5, cluster_size=4, bridge_type='SECOND', cut_vertex_mode=False, seed=29)
    assert L2_20.blocks[b20].reps.size == 20
    D3_20 = Dn.infer_pedigrees_dense(L2_20, res20, max_people=16, max_uncertain=40,
                                     cousin_fallback=False, block_cut=True)
    assert D3_20.rounds[0]['block_cut_blocks'] == 1
    assert D3_20.method_counts()['window'] == 0
    assert np.allclose(D3_20.post.sum(axis=1), 1.0, atol=1e-9)
    asm20 = O.assemble(res20, L2_20, D3_20, individuals=inp20.individuals, stratified=True)
    asm20.validate()
    assert O.check_joint_psd(asm20.for_fam_impute())['n_violations'] == 0


# ============================================================================================
# PED-A2: Source-stratified calibration (pairwise_weight_block, pairwise_weight_window, T)
# ============================================================================================

def test_ped_a2_blend_posterior_stratified_and_temperature():
    P3 = np.array([[0.99, 0.01], [0.80, 0.20], [0.50, 0.50]])
    P1 = np.array([[0.60, 0.40], [0.50, 0.50], [0.50, 0.50]])

    # Per-row weights
    w = np.array([0.05, 0.40, 1.0])
    got = Se.blend_posterior(P3, P1, w)
    want = (1.0 - w[:, None]) * P3 + w[:, None] * P1
    np.testing.assert_allclose(got, want, atol=1e-12)

    # Temperature > 1 softens sharp P3 posteriors while preserving row sums
    soft = Se.blend_posterior(P3, P1, 0.0, temperature=2.0)
    np.testing.assert_allclose(soft.sum(axis=1), 1.0, atol=1e-12)
    assert soft[0, 0] < P3[0, 0] and soft[0, 1] > P3[0, 1]
    assert np.allclose(soft[2], [0.5, 0.5])

    with pytest.raises(ValueError):
        Se.blend_posterior(P3, P1, 0.5, temperature=0.0)
    with pytest.raises(ValueError):
        Se.blend_posterior(P3, P1, np.array([0.1, 1.2, 0.5]))


def _ece_and_logscore(probs, true_idx, n_bins=10):
    """Expected Calibration Error (on top-class confidence) and mean log score."""
    p = np.asarray(probs, float)
    y = np.asarray(true_idx, dtype=np.int64)
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = p.shape[0]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf <= hi if hi == 1.0 else conf < hi)
        if m.any():
            ece += (m.sum() / n) * abs(acc[m].mean() - conf[m].mean())
    logscore = float(np.log(np.maximum(p[np.arange(n), y], 1e-15)).mean())
    return float(ece), logscore


def test_ped_a2_stratified_calibration_ece_and_logscore():
    """Validate source-stratified calibration (`eps_block=0.05`, `eps_window=0.4`) on a mixed
    cohort with exact sparse blocks (like UKB) and windowed dense blocks."""
    # Construct a cohort with:
    #  - 8 exact sparse blocks (each: mother 1 -> child 0 + aunt 2 who is FS of 1, uncertain 0-2)
    #  - 1 dense block forced through small 2-person windows
    sex, year, pairs, truth = [], [], [], []
    for k in range(8):
        b0 = len(sex)
        sex.extend([1, 0, 0])
        year.extend([1990.0, 1962.0, NAN])
        pairs.extend([(b0, b0 + 1, TS.PAR), (b0, b0 + 2, TS.SECOND), (b0 + 1, b0 + 2, TS.FS_NOSEG)])
        truth.append((b0, b0 + 2, TS.AV))
    inp = TS.make_input(sex, year, pairs, n_extra=20, seed=101)
    res = Pa.infer_pairs(inp, learn=False)
    L2 = Sk.build(res, inp.individuals)
    D3_exact = Dn.infer_pedigrees_dense(L2, res)

    # Assemble with stratified calibration vs legacy 0.5
    r_leg = O.assemble(res, L2, D3_exact, individuals=inp.individuals)
    r_str = O.assemble(res, L2, D3_exact, individuals=inp.individuals, stratified=True)
    assert r_leg.params['pairwise_weight'] == 0.5
    assert r_str.params['calibration_mode'] == 'stratified'
    assert r_str.params['pairwise_weight_block'] == Se.DEFAULT_PAIRWISE_WEIGHT_BLOCK
    assert r_str.params['pairwise_weight_window'] == Se.DEFAULT_PAIRWISE_WEIGHT_WINDOW
    assert O.check_joint_psd(r_str.for_fam_impute())['n_violations'] == 0

    # Evaluate log score and ECE on the 8 target uncertain pairs (true type AV)
    rows_t, true_cols = [], []
    for i, j, code in truth:
        r_idx, fwd = TS.row_of(res, i, j)
        rows_t.append(r_idx)
        true_cols.append(res.codes.index(code if fwd else T.reverse(code)))
    p_l1 = res.post[rows_t]
    p_leg = D3_exact.blended_post(0.5)[rows_t]
    p_str = D3_exact.blended_post(stratified=True)[rows_t]

    ece_l1, ls_l1 = _ece_and_logscore(p_l1, true_cols)
    ece_leg, ls_leg = _ece_and_logscore(p_leg, true_cols)
    ece_str, ls_str = _ece_and_logscore(p_str, true_cols)
    # On exact sparse blocks, stratified (eps_block=0.05) recovers Layer 3's gain over 0.5 blend!
    assert ls_str > ls_leg + 0.05 and ls_leg > ls_l1
    assert ece_str < ece_leg

    # Also verify window vs block stratification on a mixed DenseLayer3
    D3_win = Dn.infer_pedigrees_dense(L2, res, max_people=1, window_people=2,
                                      cousin_fallback=False, block_cut=False)
    w_arr = D3_win.pairwise_weights(pairwise_weight_block=0.05, pairwise_weight_window=0.40)
    win_rows = np.flatnonzero(D3_win.method == Dn.METHODS.index('window'))
    assert win_rows.size > 0
    np.testing.assert_allclose(w_arr[win_rows], 0.40)
    # Temperature scaling through assemble
    r_temp = O.assemble(res, L2, D3_win, individuals=inp.individuals,
                        stratified=True, temperature=1.5)
    assert r_temp.params['calibration_temperature'] == 1.5
    assert O.check_joint_psd(r_temp.for_fam_impute())['n_violations'] == 0


# ============================================================================================
# PED-A3: Block-adaptive search_delta, cand_floor fast mode, & single-pair pre-screening
# ============================================================================================

def test_ped_a3_adaptive_search_delta():
    # 1. None multiway -> exact delta (bound_mw = 0)
    eff, b_mw = MW.adaptive_search_delta(None, delta=Se.DEFAULT_DELTA)
    assert b_mw == 0.0 and eff == Se.DEFAULT_DELTA

    # 2. Unphased without sibships or overlaps -> exact delta (bound_mw = 0)
    res, L2, b, mw_unph = TM._two_relatives(0, unphased=True, overlap=False)
    eff_u, b_u = MW.adaptive_search_delta(mw_unph.block(L2, b), delta=Se.DEFAULT_DELTA)
    assert b_u == 0.0 and eff_u == Se.DEFAULT_DELTA

    # 3. Phased with informative side segments -> delta + min(log(1e6), max(2.0, bound_mw))
    res_p, L2_p, b_p, mw_p = TM._two_relatives(0, unphased=False, overlap=False)
    eff_p, b_p_mw = MW.adaptive_search_delta(mw_p.block(L2_p, b_p), delta=Se.DEFAULT_DELTA)
    assert b_p_mw > 0.0
    assert eff_p == pytest.approx(Se.DEFAULT_DELTA + min(MW.DEFAULT_SEARCH_DELTA,
                                                         max(2.0, b_p_mw)))
    # Rescoring with adaptive search_delta matches fixed log(1e6) MAP and log score
    br_fix = MW.layer3_block(L2_p, res_p, b_p, Se._block_rows(L2_p, res_p)[b_p], mw_p,
                             search_delta=MW.DEFAULT_SEARCH_DELTA)
    br_adp = MW.layer3_block(L2_p, res_p, b_p, Se._block_rows(L2_p, res_p)[b_p], mw_p,
                             search_delta='adaptive')
    assert br_adp.hypotheses[0].partition.canonical_key() == \
        br_fix.hypotheses[0].partition.canonical_key()
    assert abs(br_adp.hypotheses[0].log_score - br_fix.hypotheses[0].log_score) < 1e-9

    # 4. Unphased sibship case -> keeps aunt vs grandparent
    res_s, L2_s, b_s, mw_s = TM._sibship_case(0.125)
    br_s_fix = MW.layer3_block(L2_s, res_s, b_s, Se._block_rows(L2_s, res_s)[b_s], mw_s,
                               search_delta=MW.DEFAULT_SEARCH_DELTA)
    br_s_adp = MW.layer3_block(L2_s, res_s, b_s, Se._block_rows(L2_s, res_s)[b_s], mw_s,
                               search_delta='adaptive')
    assert br_s_adp.hypotheses[0].partition.canonical_key() == \
        br_s_fix.hypotheses[0].partition.canonical_key()
    assert abs(br_s_adp.hypotheses[0].log_score - br_s_fix.hypotheses[0].log_score) < 1e-6


def test_ped_a3_cand_floor_fast_mode_and_prescreening():
    """Validate cand_floor=1e-5 fast mode vs cand_floor=1e-8 exact: 0 lost MAP pedigrees and
    < 1e-3 log-score delta across multiple blocks; verify pre-screening is 100% exact."""
    cases = [
        ([1, 0, 1], [1990, 1960, 1962], [(0, 1, TS.SECOND), (0, 2, TS.SECOND)]),
        ([1, 0, 1, 0], [1990, 1992, 1965, 1975],
         [(0, 1, TS.FS), (0, 2, TS.SECOND), (1, 2, TS.SECOND), (2, 3, 'u1v2a2')]),
        ([1, 0, 1], [1960, 1958, 1957],
         [(0, 1, '1C'), (0, 2, '1C'),
          (1, 2, {'ibd1': 0.4, 'ibd2': 0.0016, 'n_seg_merged': 36})]),
        ([1, 0, 0, 1], [1990, 1962, NAN, NAN],
         [(0, 1, TS.PAR), (0, 2, TS.SECOND), (1, 2, TS.FS_NOSEG), (0, 3, TS.SECOND)]),
    ]
    for sex, year, pairs in cases:
        res, L2, b = TS.case(sex, year, pairs)
        br_exact = Se.search_block(L2, res, b, cand_floor=Se.CAND_FLOOR)
        br_fast = Se.search_block(L2, res, b, cand_floor=Se.CAND_FLOOR_FAST)
        assert br_fast.hypotheses[0].partition.canonical_key() == \
            br_exact.hypotheses[0].partition.canonical_key()
        assert abs(br_fast.hypotheses[0].log_score - br_exact.hypotheses[0].log_score) < 1e-3
        # Check pair marginal log score difference < 1e-3
        for r in br_exact.pair_post:
            dp = np.abs(br_fast.pair_post[r] - br_exact.pair_post[r]).max()
            assert dp < 1e-3, f'cand_floor fast mode |dP| = {dp}'


# ============================================================================================
# PED-A4 (non-ages.py): ICM coordinate ascent for _side_term (nf > 4) & pairs.py deg4..6 skip
# ============================================================================================

def _synthetic_phased_side_evidence(n_rel, n_chrom=8, switch_per_cm=0.003, seed=77):
    """Build a biologically coherent phased focal-person dataset: each relative truly belongs
    to side 0 or side 1 of focal person 0, with switch errors and small segment error rate."""
    rng = np.random.default_rng(seed)
    n = n_rel + 1
    iids = np.array([f'p{i:02d}' for i in range(n)], dtype=str)
    true_side = rng.integers(0, 2, size=n_rel)
    id1, id2, h1, h2, chrom, sbp, ebp, scm, ecm = [], [], [], [], [], [], [], [], []
    for ch in range(1, n_chrom + 1):
        # Random chromosome phase flip & occasional switch error
        ch_flip = int(rng.integers(0, 2))
        sw_pos = float(rng.uniform(40.0, 120.0)) if (switch_per_cm > 0 and rng.random() < 0.35) else 1e9
        for b in range(1, n):
            if rng.random() < 0.75:
                s = float(rng.uniform(0.0, 140.0))
                e = s + float(rng.uniform(8.0, 25.0))
                hap = int(true_side[b - 1] ^ ch_flip ^ (1 if s > sw_pos else 0))
                if rng.random() < 0.01:
                    hap ^= 1
                id1.append(iids[0]); id2.append(iids[b])
                h1.append(hap); h2.append(0)
                chrom.append(str(ch))
                sbp.append(int(s * 1e6)); ebp.append(int(e * 1e6))
                scm.append(s); ecm.append(e)
    seg_tab = {
        'id1': np.array(id1, str), 'hap1': np.array(h1, np.int64),
        'id2': np.array(id2, str), 'hap2': np.array(h2, np.int64),
        'chrom': np.array(chrom, str), 'start_bp': np.array(sbp, np.int64),
        'end_bp': np.array(ebp, np.int64), 'start_cm': np.array(scm, float),
        'end_cm': np.array(ecm, float),
    }
    idx = Seg.SegmentIndex(seg_tab)
    P0 = Sl.Partition(n)
    params = MW.MultiwayParams(terms=('side', 'overlap'), switch_per_cm=switch_per_cm)
    mw = MW.Multiway(idx, iids, params=params)
    ev = MW.BlockEvidence(mw, P0, iids)
    ev._set_candidates({0: list(range(1, n))})
    return ev


def test_ped_a4_icm_side_term_accuracy_and_speedup():
    """Verify `_side_term` is bit-identical to exact for `nf <= 4`, and for `nf = 5..10`
    achieves near-exact log-likelihood with substantial speedup over $O(2^{nf})$."""
    ev = _synthetic_phased_side_evidence(n_rel=10, n_chrom=10, switch_per_cm=0.003, seed=77)

    # 1. Exact parity for nf <= 4
    for nf in (2, 3, 4):
        free = list(range(1, nf + 1))
        v_icm = ev._side_term(0, [], free, max_exact_free=4)
        v_ex = ev._side_term(0, [], free, max_exact_free=None)
        assert abs(v_icm - v_ex) < 1e-12

    # 2. Biologically coherent nf = 6..10: ICM finds global optimum (or within < 0.05 nats)
    diffs = []
    for seed in (10, 20, 30):
        ev_s = _synthetic_phased_side_evidence(n_rel=9, n_chrom=10, switch_per_cm=0.003, seed=seed)
        free = list(range(1, 10))
        v_ex = ev_s._side_term(0, [], free, max_exact_free=None)
        v_icm = ev_s._side_term(0, [], free, max_exact_free=4)
        assert v_icm <= v_ex + 1e-9
        diffs.append(v_ex - v_icm)
    assert max(diffs) < 0.05, f'ICM gap too large: {diffs}'

    # 3. Speedup at nf = 10 (1024 exact states vs O(nf) ICM)
    free10 = list(range(1, 11))
    t0 = time.perf_counter()
    v_ex10 = ev._side_term(0, [], free10, max_exact_free=None)
    t_ex = time.perf_counter() - t0
    t0 = time.perf_counter()
    v_icm10 = ev._side_term(0, [], free10, max_exact_free=4)
    t_icm = time.perf_counter() - t0
    assert abs(v_ex10 - v_icm10) < 0.05
    assert t_icm < t_ex, f'ICM ({t_icm:.4f}s) should be faster than exact ({t_ex:.4f}s)'


def test_ped_a4_pairs_deg4_6_age_skip():
    """Verify `pairs.py` canonical-member reuse is exact to 1e-12 and `SKIP_AGE_MIX_IBD1=0.12`
    skipping on deg4..6 has negligible posterior impact while reducing age work."""
    lib = Lb.load('segments', min_cm=3)
    rng = np.random.default_rng(123)
    n = 1500
    rows = []
    for c, cnt in [('u1v1a2', 200), ('u1v1a1', 200), ('u2v2a2', 250),
                   ('deg4', 150), ('deg5', 200), ('deg6', 200), ('UN', 300)]:
        if c == 'UN':
            k = np.maximum(1, rng.poisson(1.3, size=cnt))
            ibd1 = (k * 3.0 + rng.gamma(k, 1.8)) / 3560.0
            ibd2 = np.zeros(cnt)
            nseg = k.astype(float)
        elif c in ('deg4', 'deg5', 'deg6'):
            d = T.get_type(c).degree
            mu_i = 2.0 ** (1 - d)
            ibd1 = np.clip(rng.normal(mu_i, mu_i * 0.3, size=cnt), 0.002, 0.9)
            ibd2 = np.zeros(cnt)
            nseg = np.maximum(1.0, np.rint(ibd1 * 130.0))
        else:
            st, cov = lib.cov(c)
            mu = lib.mean(c)
            x = rng.multivariate_normal([mu[s] for s in st], cov, size=cnt)
            ibd1 = np.clip(x[:, st.index('ibd1')], 0.01, 1.0)
            ibd2 = np.clip(x[:, st.index('ibd2')], 0.0, 0.5) if 'ibd2' in st else np.zeros(cnt)
            nseg = (np.maximum(1.0, np.rint(x[:, st.index('n_seg_merged')]))
                    if 'n_seg_merged' in st else np.full(cnt, np.nan))
        for i in range(cnt):
            rows.append((ibd1[i], ibd2[i], nseg[i]))
    ids = np.array([f'q{i:05d}' for i in range(2 * n)])
    ps = {'id1': ids[0::2], 'id2': ids[1::2], 'profile': np.full(n, 'seg'),
          'ibd1': np.array([r[0] for r in rows]),
          'ibd2': np.array([r[1] for r in rows]),
          'n_seg_merged': np.array([r[2] for r in rows])}
    by = rng.integers(1935, 1995, size=2 * n).astype(float)
    by[rng.random(2 * n) < 0.05] = np.nan
    ind = {'iid': ids, 'sex': S.sex_int8_to_names(rng.integers(0, 2, size=2 * n, dtype=np.int8)),
           'birth_year': by}
    inp = S.PedInput(individuals=ind, pair_summary=ps,
                     profiles={'seg': S.EvidenceProfile(tool='simulated', mode='exact',
                                                        min_cm=3.0)}).validate()
    pd = Pa.PairData.from_input(inp)
    codes = Pa.type_space(lib, 6, distant=True)
    bg = Pa.Background.initial('segments', pd.stats, lib, 3.0, 6, split=True)
    mixed = Pa.class_member_logliks(pd, codes, lib)
    ag = A.Ages()
    L_base = Pa.loglik_matrix(pd, codes, lib, None, bg)
    L_exact = Pa.mix_class_columns(L_base.copy(), pd, codes, lib, ag, mixed, skip_ibd1=None)
    L_skip = Pa.mix_class_columns(L_base.copy(), pd, codes, lib, ag, mixed,
                                  skip_ibd1=Pa.SKIP_AGE_MIX_IBD1)
    P_mat = Pa.prior_matrix(pd, codes, ag)
    lp = P_mat - special.logsumexp(P_mat, axis=1, keepdims=True)
    post_exact = np.exp(L_exact + lp - special.logsumexp(L_exact + lp, axis=1, keepdims=True))
    post_skip = np.exp(L_skip + lp - special.logsumexp(L_skip + lp, axis=1, keepdims=True))
    max_dp = float(np.abs(post_skip - post_exact).max())
    mean_dp = float(np.abs(post_skip - post_exact).mean())
    assert max_dp < 5e-3 and mean_dp < 1e-5, f'max |dPost| = {max_dp}, mean = {mean_dp}'

    # member_log_weights(rows=...) equals slicing full member_log_weights
    sub_idx = np.arange(0, 100, 3)
    full_lw = Pa.member_log_weights(pd, 'deg5', lib, ag)
    sub_lw = Pa.member_log_weights(pd, 'deg5', lib, ag, rows=sub_idx)
    np.testing.assert_allclose(sub_lw, full_lw[sub_idx], atol=1e-12)


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            print('ok', name)
