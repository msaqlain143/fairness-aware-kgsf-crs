"""Phase 2 (23.x): property tests for the revised intrinsic-merit estimand and the C1-C3 rerankers.

Run from the repository root:  .venv/Scripts/python.exe -m pytest -v tests/test_23_revised_properties.py
Synthetic tests need no data. The real-catalog checks read only the catalog pickle and the
21.22A profile, and are skipped if those files are missing.
"""
from __future__ import annotations

import copy
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from revised_faircrs import data, groups, metrics, rerank  # noqa: E402
from revised_faircrs.data import Turn  # noqa: E402

RNG = np.random.default_rng(23)


# ----------------------------------------------------------------------------- synthetic fixtures
def toy_catalog(n=120, seed=0):
    rng = np.random.default_rng(seed)
    catalog = list(range(1000, 1000 + n))
    freq = {m: int(rng.choice([0, 0, 1, 1, 2, 3, 4, 5, 6, 9, 20])) for m in catalog}
    names = ["a", "b", "c", "d"]
    cats = {m: sorted(set(rng.choice(names, size=rng.integers(0, 3), replace=False))) for m in catalog}
    return catalog, freq, cats


def toy_turns(S, n_turns=12, pool=40, seed=1, multi=False):
    rng = np.random.default_rng(seed)
    turns = []
    for t in range(n_turns):
        ids = np.array(rng.choice(S.catalog, size=pool, replace=False))
        score = np.sort(rng.normal(size=pool))[::-1].copy()
        q = rng.dirichlet(np.ones(pool))
        targets = [int(ids[rng.integers(pool)])] * (2 if multi and t % 3 == 0 else 1)
        turns.append(Turn(t, t // 3, "tune", ids, np.array([S.row_of[int(i)] for i in ids]), score,
                          {"R0": q, "soft": q}, targets, list(range(len(targets)))))
    return turns


def controllers(S):
    return {
        "baseline": rerank.Baseline(),
        "form1": rerank.DeficitController(S, "form1", 1.0, 2.0),
        "form2": rerank.DeficitController(S, "form2", 0.0, 2.0),
        "fairco_turns": rerank.FairCoController(S, 1.0, "turns"),
        "fairco_vc": rerank.FairCoController(S, 1.0, "Vc"),
    }


@pytest.fixture(scope="module")
def S():
    catalog, freq, cats = toy_catalog()
    return groups.build_structure(catalog, freq, cats, "S3", 3)


# ============================================================================= 1. Proposition 1
def test_D_nonnegative_and_zero_iff_parity():
    for _ in range(500):
        n = RNG.integers(2, 7)
        m = RNG.dirichlet(np.ones(n))
        e = RNG.dirichlet(np.ones(n))
        assert metrics.chi2_divergence(e, m) >= 0
        assert metrics.chi2_divergence(m, m) == pytest.approx(0.0, abs=1e-15)
        if not np.allclose(e / m, 1.0):
            assert metrics.chi2_divergence(e, m) > 0


def test_D_equals_zero_iff_all_theta_one(S):
    x = np.ones(len(S.catalog))  # uniform item exposure gives E_cp = M_cp, i.e. theta = 1 everywhere
    res = metrics.evaluate_fairness(x, S)
    assert res["F"] == pytest.approx(0.0, abs=1e-12)
    assert all(t["theta_min"] == pytest.approx(1.0) for t in res["terms"].values())
    x[S.members[0][0]] += 1.0  # any departure from parity makes D_c > 0 in that category
    res2 = metrics.evaluate_fairness(x, S)
    assert res2["terms"][S.cells[0][0]]["D_c"] > 0


@pytest.mark.parametrize("alpha", [1e-6, 0.37, 1.0, 13.0, 1e6])
def test_scale_invariance(S, alpha):
    x = RNG.gamma(0.5, size=len(S.catalog))
    a, b = metrics.evaluate_fairness(x, S), metrics.evaluate_fairness(alpha * x, S)
    assert b["F"] == pytest.approx(a["F"], rel=1e-10)
    for c in a["terms"]:
        assert b["terms"][c]["D_c"] == pytest.approx(a["terms"][c]["D_c"], rel=1e-10)
        assert b["terms"][c]["theta_min"] == pytest.approx(a["terms"][c]["theta_min"], rel=1e-10)


def test_simplex_upper_bound_and_attainment():
    for _ in range(500):
        n = RNG.integers(2, 7)
        m = RNG.dirichlet(np.ones(n))
        e = RNG.dirichlet(RNG.uniform(0.05, 2, size=n))
        bound = 1.0 / m.min() - 1.0
        assert metrics.chi2_divergence(e, m) <= bound + 1e-12
        vertex = np.zeros(n)
        vertex[np.argmin(m)] = 1.0
        assert metrics.chi2_divergence(vertex, m) == pytest.approx(bound, rel=1e-12)


# ============================================================================= 2. Grouping & merit
def test_equal_frequency_same_level_and_monotone():
    for name, scheme in groups.SCHEMES.items():
        lv = [groups.level_of(f, scheme) for f in range(0, 400)]
        assert all(a <= b for a, b in zip(lv, lv[1:])), name
        for f in range(400):
            assert groups.level_of(f, scheme) == groups.level_of(int(f), scheme)
    s3 = groups.SCHEMES["S3"]
    assert [groups.level_of(f, s3) for f in (0, 1, 2, 5, 6, 346)] == [0, 0, 1, 1, 2, 2]


def test_no_tie_splitting_in_structure(S):
    catalog, freq, _ = toy_catalog()
    by_f = {}
    for m in catalog:
        by_f.setdefault(freq[m], set()).add(int(S.level[S.row_of[m]]))
    assert all(len(v) == 1 for v in by_f.values())


def test_structure_independent_of_scores_kg_and_tau(S):
    params = set(inspect.signature(groups.build_structure).parameters)
    assert params == {"catalog", "freq", "cats", "scheme_name", "n_min"}
    snapshot = (copy.deepcopy(S.cells), S.M.copy(), S.m.copy(), copy.deepcopy(S.P))
    for seed, tau in ((3, 0.0), (4, 0.01), (5, 0.05)):
        turns = toy_turns(S, seed=seed)
        for t in turns:
            t.score = RNG.normal(size=len(t.score)) * 50  # arbitrary scores / KG evidence
        rerank.run_sequence(turns, rerank.DeficitController(S, "form2", 1.0, 5.0), tau)
        assert S.cells == snapshot[0] and S.P == snapshot[3]
        assert np.array_equal(S.M, snapshot[1]) and np.array_equal(S.m, snapshot[2])
    catalog, freq, cats = toy_catalog()
    S2 = groups.build_structure(catalog, freq, cats, "S3", 3)
    assert S2.cells == S.cells and np.array_equal(S2.M, S.M)


def test_C_plus_definition(S):
    for c in S.categories:
        assert len(S.P[c]) >= 2
        assert all(S.all_cells_M[(c, p)] >= S.n_min for p in S.P[c])
    for (c, p), M in S.all_cells_M.items():
        if c in S.P and M >= S.n_min:
            assert p in S.P[c]
    for ci in range(len(S.categories)):
        assert S.m[S.cell_cat == ci].sum() == pytest.approx(1.0)


# ============================================================================= 3. Constraints C1-C3
@pytest.mark.parametrize("tau", [0.0, 0.02, 0.04, 0.2])
def test_C1_and_C2_on_every_list(S, tau):
    for name, ctl in controllers(S).items():
        turns = toy_turns(S, seed=7)
        res = rerank.run_sequence(turns, ctl, tau)
        for t, lst in zip(turns, res.lists):
            _check_c1_c2(t, lst, tau, name)
    turns = toy_turns(S, seed=7)
    res = rerank.run_sequence(turns, None, tau, calibrate=(S, 0.5))
    for t, lst in zip(turns, res.lists):
        _check_c1_c2(t, lst, tau, "calibrated")


def _check_c1_c2(t, lst, tau, name):
    assert len(lst) == metrics.K and len(set(lst.tolist())) == metrics.K, name   # C1 distinct Top-K
    assert set(lst.tolist()) <= set(t.ids.tolist()), name                       # C1 from I_tau
    pos = [int(np.flatnonzero(t.ids == i)[0]) for i in lst]
    elig = t.q["R0"] >= tau
    flags = [bool(elig[p]) for p in pos]
    assert flags == sorted(flags, reverse=True), name                           # eligible first
    n_el = int(elig.sum())
    if n_el >= metrics.K:
        assert all(flags), name
    else:                                                                         # exact fallback
        assert sum(flags) == n_el, name
        expected_fb = [p for p in range(len(t.ids)) if not elig[p]][: metrics.K - n_el]
        assert pos[n_el:] == expected_fb, name


def test_C2_fallback_exact_small_example():
    scores = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.5])
    eligible = np.array([False, True, False, False, True, False])
    bonus = np.array([0.0, 0.0, 0.0, 0.0, 9.0, 0.0])
    pos, fb = rerank.select_list(scores, eligible, bonus, k=4)
    assert pos.tolist() == [4, 1, 0, 2] and fb == 2


def test_lambda_zero_tau_zero_is_frozen_backbone(S):
    turns = toy_turns(S, seed=11)
    res = rerank.run_sequence(turns, rerank.DeficitController(S, "form1", 1.0, 0.0), 0.0)
    for t, lst in zip(turns, res.lists):
        assert lst.tolist() == t.ids[: metrics.K].tolist()


def test_C3_non_anticipative(S):
    for name in ("form1", "form2", "fairco_turns", "fairco_vc"):
        base = toy_turns(S, n_turns=15, seed=21)
        alt = toy_turns(S, n_turns=15, seed=21)
        for t in alt[8:]:  # alter the future: pools, scores and q
            t.score = -t.score[::-1].copy()
            t.q = {"R0": t.q["R0"][::-1].copy(), "soft": t.q["soft"][::-1].copy()}
            t.ids = t.ids[::-1].copy()
            t.rows = t.rows[::-1].copy()
        r1 = rerank.run_sequence(base, controllers(S)[name], 0.02)
        r2 = rerank.run_sequence(alt, controllers(S)[name], 0.02)
        for j in range(8):
            assert r1.lists[j].tolist() == r2.lists[j].tolist(), (name, j)


def test_one_list_per_turn_on_multi_target_turns(S):
    events = pd.DataFrame({"event_id": [1, 2, 3, 4, 5, 6], "conv_id": [7, 7, 7, 8, 8, 9],
                           "source_record_index": [10, 10, 12, 20, 20, 30],
                           "target_movie_id": [101, 102, 103, 104, 105, 106]})
    g = data.group_turns(events)
    assert g.source_record_index.tolist() == [10, 12, 20, 30]
    assert g.targets.tolist() == [[101, 102], [103], [104, 105], [106]]
    assert g.first_event_id.tolist() == [1, 3, 4, 6]
    turns = toy_turns(S, n_turns=9, seed=31, multi=True)
    ctl = rerank.FairCoController(S, 1.0, "turns")
    res = rerank.run_sequence(turns, ctl, 0.0)
    assert len(res.lists) == len(turns) and ctl.t == len(turns)          # one update per turn
    x = metrics.item_exposure(res.lists, S.row_of, len(S.catalog))
    assert x.sum() == pytest.approx(len(turns) * metrics.W.sum())         # one list's weight per turn
    with pytest.raises(ValueError):
        data.group_turns(events.assign(conv_id=[7, 8, 7, 8, 8, 9]))


def test_test_split_lock():
    with pytest.raises(PermissionError):
        data.guard(ROOT / "results_final_test_m2" / "anything.csv")


# ============================================================================= 4. Diagnostics
def test_theta_min_exact():
    class S1:  # one category, three levels, merit (0.5, 0.3, 0.2)
        categories = ["c"]
        cell_cat = np.array([0, 0, 0])
        m = np.array([0.5, 0.3, 0.2])
    t = metrics.category_terms(np.array([2.0, 6.0, 2.0]), S1)["c"]  # e = (0.2, 0.6, 0.2)
    assert t["theta_min"] == pytest.approx(0.4)
    assert t["D_c"] == pytest.approx((0.3 ** 2) / 0.5 + (0.3 ** 2) / 0.3 + 0.0)


@pytest.mark.parametrize("M", [1, 2, 5, 37])
def test_gini_uniform_and_concentrated(M):
    assert metrics.gini(np.full(M, 3.7)) == pytest.approx(0.0, abs=1e-12)
    one = np.zeros(M)
    one[0] = 5.0
    assert metrics.gini(one) == pytest.approx((M - 1) / M)
    assert np.isnan(metrics.gini(np.zeros(M)))


def test_common_set_and_coverage():
    base = {"a": {"in_C_L_plus": True, "D_c": 2.0}, "b": {"in_C_L_plus": True, "D_c": 4.0},
            "c": {"in_C_L_plus": False, "D_c": np.nan}}
    sys_ = {"a": {"in_C_L_plus": True, "D_c": 1.0}, "b": {"in_C_L_plus": False, "D_c": np.nan},
            "c": {"in_C_L_plus": True, "D_c": 9.0}}
    r = metrics.common_set(sys_, base)
    assert r["common_categories"] == 1 and r["F_common"] == 1.0 and r["F_common_A0"] == 2.0
    assert r["reduction_pct"] == pytest.approx(50.0)


def test_zero_exposure_category_excluded_from_C_L_plus(S):
    x = np.zeros(len(S.catalog))
    k0 = 0
    x[S.members[k0]] = 1.0
    res = metrics.evaluate_fairness(x, S)
    assert res["C_L_plus"] == len({S.cells[k][0] for k in range(S.n_cells) if x[S.members[k]].sum() > 0})
    assert res["coverage"] == pytest.approx(res["C_L_plus"] / res["C_plus"])


# ============================================================================= real catalog (read-only)
CAT_OK = data.PATHS["catalog"].exists() and data.PATHS["profiles"].exists()


@pytest.mark.skipif(not CAT_OK, reason="catalog files missing locally")
def test_real_catalog_locked_structure_counts():
    catalog, freq, cats = groups.load_catalog(data.PATHS["catalog"], data.PATHS["profiles"])
    assert len(catalog) == 6924 and sum(bool(v) for v in cats.values()) == 568
    s5 = groups.build_structure(catalog, freq, cats, "S3", 5)
    s3 = groups.build_structure(catalog, freq, cats, "S3", 3)
    assert (len(s5.categories), s5.n_cells) == (14, 36)
    assert (len(s3.categories), s3.n_cells) == (20, 48)


def test_deficit_forms_bounds_and_zero_ledger(S):
    V = RNG.gamma(1.0, size=S.n_cells)
    for form in ("form1", "form2"):
        for alpha in (0.0, 1.0, 5.0):
            d = rerank.deficit(V, S, form, alpha)
            assert np.all(d >= 0) and np.all(d <= 1)
            z = rerank.deficit(np.zeros(S.n_cells), S, form, alpha)
            assert np.allclose(z, 0.0)  # empty ledger: alpha = 0 gives d = 0; alpha > 0 gives theta_hat = 1
    # A parity ledger has zero deficit under both forms.
    Vp = S.M.copy()
    for form in ("form1", "form2"):
        assert np.allclose(rerank.deficit(Vp, S, form, 0.0), 0.0)
