"""Tests for 23.13, 23.13a and 23.14 (Amendment 2). Synthetic data only.

Run: .venv/Scripts/python.exe -m pytest -q tests/test_2313_movielens.py -p no:cacheprovider
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from revised_faircrs import ablation_2310 as A, groups, movielens_2313 as M, tradeoff_2311 as T  # noqa: E402
from test_2310_ablation import make  # noqa: E402


@pytest.fixture(scope="module")
def D():
    return make()


def cats_of(S):
    """Genres of every movie, rebuilt from the memberships in comparable cells."""
    return {m: sorted({S.cells[k][0] for k in np.flatnonzero(S.B[r])}) for m, r in S.row_of.items()}


def test_grids_of_section_16_5():
    c = M.config("new", False)
    assert len(c["lams"]) == 26 and len(c["gammas"]) == 13 and len(c["dense"]) == 104 == len(M.grid(M.RSKG, c))
    assert c["lams"][0] == c["dense"][0] == .005 and c["lams"][-1] == c["dense"][-1] == 512 and list(c["lams"]) == sorted(c["lams"])
    o = M.config("old", False)
    assert (o["lams"], o["dense"], o["gammas"]) == (A.LAMS, A.LAMS_DENSE, T.GAMMAS)


def test_planned_number_of_passes():
    c = M.config("new", False)
    n = lambda s: len(M.grid(s, c))
    arms, sh = sum(n(s) for s in (*M.ARMS, M.BB)), 20 * (n(M.RSSH) + n(M.CFSH))
    extra = 20 * n(M.RSSA) + n(M.RSD) + n(M.CFD)
    assert 2 * (arms + sh) + extra == 11130 and 3 * (arms + sh) + extra == 15551


def test_coverage_corrected_sizes(D):
    S, cov = D[0], np.array([.5, .8, 1.0])
    C = M.coverage_corrected(S, cov)
    for k, (c, p) in enumerate(S.cells):
        assert np.isclose(C.M[k], S.M[k] / cov[p])
        tot = sum(S.M[j] / cov[S.cells[j][1]] for j in range(S.n_cells) if S.cells[j][0] == c)
        assert np.isclose(C.m[k], S.M[k] / cov[p] / tot)
    assert C.cells == S.cells and C.B is S.B and np.allclose(M.coverage_corrected(S, [1, 1, 1]).m, S.m)


def test_rescoring_equals_rebuilt_structure(D):
    S, S3, turns = D
    x, y = (list(A.run_lists(turns, S, k, 1.0, 8.0).lists) for k in ("ratio", "fairco"))
    r = M.Boot(turns, {"x": x, "y": y}, [S, S3], 60, 3).rescored("x", "y", ["b"])
    cat = S.catalog
    freq = {m: [0, 3, 9][S.level[S.row_of[m]]] for m in cat}
    S2 = groups.build_structure(cat, freq, M.without(cats_of(S), ["b"]), "S3", 5)
    q = M.Boot(turns, {"x": x, "y": y}, [S2], 60, 3).group_contrast("x", "y")
    for k in ("F_x_n5", "F_y_n5", "d_F_n5", "d_F_n5_lo", "d_F_n5_hi", "shared_n5", "p_raw"):
        assert np.isclose(r[k], q[k]), k


def test_rescored_mean_over_comparators_without_drop(D):
    S, S3, turns = D
    L = {str(l): list(A.run_lists(turns, S, "ratio", 1.0, l).lists) for l in (2.0, 8.0, 32.0)}
    gb = M.Boot(turns, L, [S, S3], 60, 3)
    a, b = gb.rescored("2.0", ["8.0", "32.0"], []), gb.group_contrast("2.0", ["8.0", "32.0"])
    assert all(np.isclose(a[k], b[k]) for k in ("d_F_n5", "d_F_n5_lo", "d_F_n5_hi", "p_raw"))


def test_smallest_cell_tie_goes_to_popular_level(D):
    from dataclasses import replace
    S = D[0]
    t = replace(S, M=np.ones(S.n_cells))
    assert all(S.cells[k][1] == max(S.P[S.cells[k][0]]) for k in M.smallest_cells(t))
    assert all(S.cells[k][1] == min(S.P[S.cells[k][0]]) for k in T.smallest_cells(t))


def test_labels_and_decision_use_the_given_margin():
    r = {"F_x_n5": .2, "F_y_n5": .3, "d_F_n5": -.1, "d_F_n5_lo": -.12, "d_F_n5_hi": -.05}
    assert M.add_labels(dict(r), .06)["label_F"] == "Better" and M.add_labels(dict(r), .15)["label_F"] == "Equivalent"
    assert M.add_labels({**r, "F_x_n5": .05, "F_y_n5": .055}, .06)["label_F"] == "At floor"
    row = {**r, "p_holm": .01, "d_Recall@10_lo": -.001}
    assert M.decide(row, row, .06)[0] == "Supported" and M.decide(row, row, .15)[0] == "No meaningful benefit"
    assert M.decide({**row, "F_y_n5": .05}, row, .06)[0].startswith("Not testable")
    assert M.decide({**row, "d_Recall@10_lo": -.004}, row, .06)[0] == "Unresolved"


def test_pools_reduced_with_all_labels_fit_genre_variants(D):
    """A pool built for a variant gives the lists of the full pool under that variant."""
    S, _, turns = D
    freq = {m: [0, 3, 9][S.level[S.row_of[m]]] for m in S.catalog}
    S2 = groups.build_structure(S.catalog, freq, M.without(cats_of(S), ["a", "c"]), "S3", 5)
    G = groups.build_global_structure(S.catalog, freq, "S3")
    red = [T.prepare(t, S2, G)[0] for t in turns]
    for s in (M.RS, M.CF):
        a, b = (T.run_system(s, x, S2, G, 1.0, 8.0).lists for x in (turns, red))
        assert all(np.array_equal(u, v) for u, v in zip(a, b))


def test_same_values_detects_differences_and_missing_rows():
    a = pd.DataFrame({"k": [1, 2], "v": [1.0, np.nan]})
    assert M.same_values(a, a, ["k"], ["v"], "t") == 2
    with pytest.raises(RuntimeError):
        M.same_values(a.assign(v=[1.0, 2.0]), a, ["k"], ["v"], "t")
    with pytest.raises(RuntimeError):
        M.same_values(a.iloc[:1], a, ["k"], ["v"], "t")


def test_bias_tables_point_values(D):
    B = importlib.import_module("23_13a_bias_before_reranking")
    S, _, turns = D
    rows, lab = [t.rows[:A.K] for t in turns], S.B.sum(axis=1) > 0
    summ, genre, cells, levels, diff = B.analyse("X", turns, rows, S, lab, 40)
    v = sum(A.fold_vector([t], A.run_lists([t], S, "ratio", 1.0, 0.0), S, D[1]) for t in turns)
    assert np.isclose(summ[0]["F"], A.summarize(v, S, D[1])["F_n5"][0])
    h = np.bincount([S.level[S.row_of[m]] for t in turns for m in t.targets], minlength=3)
    got = [r["share"] for r in levels if r["source"] == "Human" and r["movies"] == "all"]
    assert np.allclose(got, h / h.sum())
    q = [r for r in diff if r["quantity"] == "share of level, all movies" and r["source"] == "X"]
    assert np.isclose(sum(r["difference"] for r in q), 0)
    for g in S.categories:
        c = [r for r in cells if r["source"] == "X" and r["genre"] == g]
        assert np.isclose(sum(r["share"] for r in c), 1) and all(np.isclose(r["theta"], r["share"] / r["target_share"]) for r in c)
