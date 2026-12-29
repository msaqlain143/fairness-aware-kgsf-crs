"""Tests for 23.11 (protocol Section 15). Synthetic data only.

Run: .venv/Scripts/python.exe -m pytest -q tests/test_2311_tradeoff.py -p no:cacheprovider
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from revised_faircrs import ablation_2310 as A, groups, heldout_2308 as H, rerank, tradeoff_2311 as T  # noqa: E402
from test_2310_ablation import make  # noqa: E402


@pytest.fixture(scope="module")
def D():
    S, S3, turns = make()
    catalog = S.catalog
    freq = {m: [0, 3, 9][S.level[S.row_of[m]]] for m in catalog}
    G = groups.build_global_structure(catalog, freq, "S3")
    assert np.array_equal(G.level, S.level)
    for t in turns:
        t.sn = T._norm(t.score, "minmax")
    return S, S3, G, turns


@pytest.mark.parametrize("system,v", [(T.GF, 1.0), (T.GF, 64.0), (T.XC, 0.3), (T.XC, 0.9), (T.XP, 0.3), (T.XP, 0.9), (T.CF, 16.0), (T.RS, 16.0)])
def test_reduced_pools_give_identical_lists(D, system, v):
    S, _, G, turns = D
    red = [T.prepare(t, S, G)[1 if system in T.LEVEL_LAYOUT else 0] for t in turns]
    a, b = (T.run_system(system, x, S, G, 1.0, v).lists for x in (turns, red))
    assert [x.tolist() for x in a] == [x.tolist() for x in b]


def test_fairco_correction_is_merit_times_relative_correction(D):
    S = D[0]
    f, r = rerank.FairCoController(S, 1.0, "Vc"), rerank.DeficitController(S, "form1", 0.0, 1.0)
    V = np.random.default_rng(0).random(S.n_cells)
    f.V, r.V = V, V
    Vc = S.category_sum(V)
    d = rerank.deficit(V, S, "form1", 0.0)
    assert np.allclose(np.maximum(0, S.m * Vc - V) / Vc, S.m * d)
    t = D[3][0]
    assert np.allclose(f.bonus(t), S.Abar[t.rows] @ (S.m * d)) and np.allclose(r.bonus(t), S.Abar[t.rows] @ d)


@pytest.mark.parametrize("args,want", [
    ((-0.3, -0.4, -0.2, 0.15, True), "Better"), ((0.3, 0.2, 0.4, 0.15, True), "Worse"), ((0.3, 0.2, 0.4, 0.15, False), "Better"),
    ((-0.05, -0.08, -0.02, 0.15, True), "Equivalent"), ((-0.05, -0.2, 0.02, 0.15, True), "Unresolved"), ((-0.1, -0.2, -0.01, 0.15, True), "Unresolved"),
    ((0.0, -0.15, 0.1, 0.15, True), "Unresolved"), ((-0.3, -0.4, -0.2, 0.15, True, True), "At floor")])
def test_labels(args, want):
    assert T.label(*args) == want


def test_theta_metrics_match_direct_formula(D):
    S = D[0]
    E = np.random.default_rng(1).random((1, S.n_cells))
    m = T.theta_metrics(E, S, np.ones((1, len(S.categories)), bool))
    _, TH, _ = H._cat_terms(E, S)
    assert np.isclose(m["mean_theta_min"][0], TH.mean()) and np.isclose(m["worst_theta_min"][0], TH.min())
    th = E[0] / S.category_sum(E[0]) / S.m
    lev = np.array([p for _, p in S.cells])
    for p in range(3):
        assert np.isclose(m[f"theta_L{p + 1}"][0], th[lev == p].mean())
        assert np.isclose(m[f"shortfall_L{p + 1}"][0], np.maximum(0, 1 - th[lev == p]).mean())
    for c, k in enumerate(T.smallest_cells(S)):
        assert S.M[k] == S.M[S.cell_cat == c].min()


def test_theta_contrast_zero_for_identical_and_matches_f_bootstrap_draws(D):
    S, S3, G, turns = D
    x, y = (list(T.run_system(s, turns, S, G, 1.0, 8.0).lists) for s in (T.RS, T.CF))
    gb = T.TradeoffBootstrap(turns, {"x": x, "x2": x, "y": y}, [S, S3], 50, 1)
    assert all(r["difference"] == r["lo"] == r["hi"] == 0 for r in gb.theta_contrast("x", "x2"))
    r = {q["metric"]: q for q in gb.theta_contrast("x", "y")}
    old = gb.contrast("x", "y")
    assert np.isclose(r["mean_theta_min"]["difference"], old["d_theta_min_n5"]) and np.isclose(r["mean_theta_min"]["lo"], old["d_theta_min_n5_lo"])


def test_swap_steps_example():
    lab = np.zeros(20, bool)
    lab[[1, 11, 12]] = True
    base, final = np.array([0, 1, 2, 3]), np.array([11, 0, 12, 3])     # 1 (L) and 2 (U) leave; 11, 12 (L) enter
    s1, s2, c = T.swap_steps(base, final, lab)
    assert s1.tolist() == [0, 11, 2, 3] and s2.tolist() == [0, 11, 12, 3]
    assert c == {"L_for_L": 1, "L_for_U": 1, "U_for_L": 0, "U_for_U": 0}


def test_replacement_shares_sum_to_one_and_keep_movies(D):
    S, _, G, turns = D
    b, f = (np.stack(T.run_system(s, turns, S, G, 1.0, v).rows) for s, v in ((T.RS, 0.0), (T.RS, 8.0)))
    r = T.replacement(b, f, S)
    assert np.isclose(r["share_L_for_L"] + r["share_unlabelled_replaced"] + r["share_order"], 1)
    lab = A.comparable(S, np.arange(len(S.catalog)))
    for x, y in zip(b, f):
        s1, s2, _ = T.swap_steps(x, y, lab)
        assert set(s2) == set(y) and lab[s1].sum() == lab[x].sum()


def test_pareto_matches_interpolation():
    ret, F, ok = [1, .99, .98, .97, .96], [5, 3, 3.5, 1, .5], [True, True, True, True, False]
    p = T.pareto(ret, F, ok)
    assert p.tolist() == [[.97, 1], [.99, 3], [1, 5]]
    assert np.isclose(A.interpolate_curve(ret, F, ok, [.98])[0], 2)
