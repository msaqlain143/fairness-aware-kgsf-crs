"""Tests for 23.25 (Amendment 6). Synthetic data only.

Run: .venv/Scripts/python.exe -m pytest -q tests/test_2325_budgeted.py -p no:cacheprovider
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

from revised_faircrs import ablation_2310 as A, budgeted_2325 as Q, movielens_2313 as M, rerank  # noqa: E402
from revised_faircrs.metrics import W  # noqa: E402
from test_2310_ablation import make  # noqa: E402

GRID, INIT = Q.grid, Q.init                                                                       # the originals, also inside a worker


def small_grid(system, smoke=False):
    return GRID(system, True)


def small_init(*args):
    """Q.init for workers that use the small grid: on Windows they import Q afresh and miss a patch of the main process."""
    Q.grid = small_grid
    INIT(*args)


@pytest.fixture(scope="module")
def D():
    S, S3, turns = make(n_turns=100, pool=120)
    return S, S3, turns, [[i for i in range(100) if (i // 3) % 5 == j] for j in range(5)]


def F_of(V, S):
    return np.mean([np.sum((V[S.cell_cat == c] / V[S.cell_cat == c].sum() - S.m[S.cell_cat == c]) ** 2 / S.m[S.cell_cat == c]) for c in range(len(S.categories))])


def test_correction_is_the_gradient_and_sums_to_zero(D):
    S = D[0]
    V = np.random.default_rng(1).random(S.n_cells) + 0.1
    g, h = Q.correction(V, S, 7), 1e-6
    num = [-7 * (F_of(V + h * e, S) - F_of(V - h * e, S)) / (2 * h) for e in np.eye(S.n_cells)]
    assert np.allclose(g, num, atol=1e-6)
    assert np.allclose(np.bincount(S.cell_cat, V * g), 0, atol=1e-12)
    assert np.allclose(Q.correction(S.m, S, 1), 0)                                                # parity: no correction


def test_shortfall_equals_the_old_controller(D):
    S, _, turns, _ = D
    c = rerank.FairCoController(S, 1.0, "Vc")
    c.update(turns[0].rows[:10])
    t = Q.pack(turns[1], S)
    assert np.allclose(c.bonus(turns[1]), (t["A"] @ Q.shortfall(c.V, S))[t["inv"]])


@pytest.mark.parametrize("kg", [False, True])
def test_fast_code_equals_the_reference(D, kg):
    S, _, turns, _ = D
    rho = [Q.rho_of(Q.features(t), (0.8, 1.5 * kg, 0.4)) for t in turns]
    lists = {}
    for eps in (0.002, 0.03, 0.3):
        ref = Q.Reference(S, eps)
        want = np.stack([t.rows[ref.step(t.rows, p)] for t, p in zip(turns, rho)])
        got, loss = Q.sequence(Q.GBK if kg else Q.GB, [Q.pack(t, S) for t in turns], rho, S, eps)
        assert np.array_equal(got, want) and np.isclose(loss, ref.spent / (ref.allowed / eps)) and loss <= eps + 1e-9
        lists[eps] = got
    V = [sum(W @ S.B[r] for r in lists[e]) for e in (0.002, 0.3)]
    assert F_of(V[1], S) < F_of(V[0], S)


def test_no_graph_and_no_strength_give_the_backbone(D):
    S, _, turns, _ = D
    P, rho = [Q.pack(t, S) for t in turns], [Q.rho_of(Q.features(t), (0.8, 0.0, 0.4)) for t in turns]
    base = np.stack([t.rows[:10] for t in turns])
    for s in (Q.GB, Q.GP, Q.CR, Q.RK):
        rows, loss = Q.sequence(s, P, rho, S, 0.0)
        assert np.array_equal(rows, base) and abs(loss) < 1e-12


def test_fit_recovers_coefficients_and_bounds(D):
    _, _, turns, _ = D
    rng, true = np.random.default_rng(4), np.array([1.2, 2.0, 0.7])
    F = np.stack([Q.features(t) for t in turns] * 40)
    at = np.array([(i, rng.choice(F.shape[1], p=Q.rho_of(f, true))) for i, f in enumerate(F)])
    assert np.allclose(Q.fit(F, at, True), true, atol=0.25)
    assert Q.fit(F, at, False)[1] == 0
    bad = np.array([(i, rng.choice(F.shape[1], p=np.exp(-2 * f[:, 1]) / np.exp(-2 * f[:, 1]).sum())) for i, f in enumerate(F)])
    assert Q.fit(F, bad, True)[1] == 0                                             # evidence against the graph: coefficient at its bound


def test_coefficients_do_not_depend_on_scaling(D):
    _, _, turns, _ = D
    F, at = Q.fit_data(turns, D[0].row_of)
    a, b = Q.fit(F, at, True), Q.fit(F * [50, 1, 1], at, True)
    assert np.allclose(a, b * [50, 1, 1], rtol=1e-3, atol=1e-6)


def run_all(S, S3, turns, sets):
    Q.init(S, S3, turns, {"all": sets}, True)
    fits, runs = Q.tasks(["all"])
    coef = {k: c for k, c, _ in map(Q.fit_task, fits)}
    return coef, {k: v for k, *v in (Q.run_task(((sub, s, k, o), coef[sub, o, s in Q.WITH_KG])) for sub, s, k, o in runs)}


def test_selection_never_uses_targets_of_the_evaluated_fold(D):
    S, S3, turns, sets = D
    import copy
    other = [copy.copy(t) for t in turns]
    for i in sets[2]:
        other[i].targets = [int(other[i].ids[60])]                                                # change only the targets of fold 2
    (c1, r1), (c2, r2) = run_all(S, S3, turns, sets), run_all(S, S3, other, sets)
    v0 = np.stack([A.fold_vector([turns[i] for i in f], rerank.RunResult([turns[i].ids[:10] for i in f], [turns[i].rows[:10] for i in f], None, None), S, S3) for f in sets])
    v1 = v0.copy(); v1[2] = np.nan
    assert np.array_equal(c1["all", (2,), False], c2["all", (2,), False]) and not np.array_equal(c1["all", (1,), False], c2["all", (1,), False])
    for s in (Q.GB, Q.GP, Q.CR, Q.GBK):
        assert Q.pick(r1, "all", s, v0, S, S3, 2, 0.5, True) == Q.pick(r2, "all", s, v1, S, S3, 2, 0.5, True)
        assert np.array_equal(r1["all", s, 2, (2,)][1], r2["all", s, 2, (2,)][1])
    assert len(Q.tasks(["all"])[0]) == 2 * 15 and len(Q.tasks(["all"])[1]) == 4 * 25 + 5


def test_grids_and_readings():
    assert all(len(Q.grid(s)) == 26 == len(M.LAMS) for s in (Q.GB, Q.GP, Q.CR, Q.GBK)) and Q.grid(Q.RK) == (0.0,)
    q = {"d_F_n5": -.1, "d_F_n5_lo": -.15, "d_F_n5_hi": -.05, "p_holm": .01, "d_Recall@10_lo": -.002}
    assert Q.reading(q, .06) == Q.BETTER and Q.reading({**q, "d_Recall@10_lo": -.004}, .06) == Q.LOWER
    assert Q.reading({**q, "d_F_n5": -.05}, .06) == Q.reading({**q, "p_holm": .06}, .06) == Q.NOT
    assert Q.reading({**q, "d_F_n5": .1, "d_F_n5_lo": .02, "d_F_n5_hi": .2}, .06) == Q.WORSE
    k = ("KGSF", "all"), ("KBRD", "all"), ("KBRD", M.NEAR)
    assert Q.decision(dict(zip(k, (Q.BETTER, Q.LOWER, Q.BETTER)))) == "Positive on both backbones"
    assert Q.decision(dict(zip(k, (Q.BETTER, Q.BETTER, Q.NOT)))) == "Positive on KGSF only"
    assert Q.decision(dict(zip(k, (Q.NOT, Q.WORSE, Q.BETTER)))) == "Not an improvement over Cat-FairCo"


def test_readings_table():
    E = importlib.import_module("23_25_budgeted_correction")
    base = {"comparison": "main", "d_F_n5": -.1, "d_F_n5_lo": -.15, "d_F_n5_hi": -.05, "p_raw": .001, "d_Recall@10_lo": -.002}
    C = pd.DataFrame([{**base, "backbone": b, "turns": t} for b, t in (("KGSF", "all"), ("KBRD", "all"), ("KBRD", M.NEAR))])
    R, v = E.readings(C, .06)
    assert len(R) == 4 and np.allclose(R.p_holm, .002) and v == "Positive on both backbones"


@pytest.mark.parametrize("smoke", [True, False])
def test_whole_analysis_on_synthetic_pools(D, smoke, monkeypatch):
    """Everything after the loading of the real files: baselines, new systems, tables, readings."""
    from types import SimpleNamespace
    from revised_faircrs import rankmatched_2317 as R
    E = importlib.import_module("23_25_budgeted_correction")
    S, S3, turns, sets = D
    st = object.__new__(M.Study)
    for t in turns:
        t.listed, t.flat = list(t.targets), False
    cfg = {**M.config("new", True), "reps": 50}
    st.b, st.S, st.S3, st.cfg, st.full, st.cat = "KBRD", S, S3, cfg, turns, np.asarray(S.catalog)
    st.sets, st.structs, st.fold_of = {"all": sets, M.NEAR: [f[:15] for f in sets]}, {"main": (S, S3)}, {t.conv: t.conv % 5 for t in turns}
    st.labelled, st.V, st.L, st.selected = {"main": A.comparable(S, np.arange(len(S.catalog)))}, {}, {}, []
    for f, j in ((f, j) for j, f in enumerate(sets) for f in f):
        assert turns[f].conv % 5 == j
    if not smoke:
        monkeypatch.setattr(Q, "grid", small_grid)                                                # the full path, with few settings
        monkeypatch.setattr(Q, "init", small_init)
    T = object.__new__(E.Test)
    T.b, T.L, T.cfg, T.smoke, T.workers, T.st = "KBRD", SimpleNamespace(S=S, S3=S3), cfg, True, 2, st
    T.pool, T.named = R.reduced_turns(turns, S), np.zeros((len(turns), len(S.catalog)), bool)
    T.baselines(); T.smoke = smoke; T.new_systems()
    out = T.analyse()
    assert len(out["contrasts"]) == 2 * len(E.PAIRS) and len(out["main_table"]) == 2 * 8 and not out["contrasts"][["d_F_n5", "d_Recall@10"]].isna().any().any()
    assert (out["selected_settings"].groupby(["turns", "system"]).size() == 5).all() and len(out["coefficients"]) == 2 * 30
    T.named[:] = True
    with pytest.raises(RuntimeError):
        T.analyse()
    k = out["contrasts"]
    C = pd.concat([k[k.turns == "all"].assign(backbone="KGSF"), k])
    assert len(E.readings(C, .06)[0]) == 4
