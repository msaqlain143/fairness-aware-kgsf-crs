"""Tests for 23.10 (protocol Sections 3-11; brief Section 6). Synthetic data only.

Run: .venv/Scripts/python.exe -m pytest -q tests/test_2310_ablation.py -p no:cacheprovider
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from revised_faircrs import ablation_2310 as A, groups, heldout_2308 as H, metrics, rerank  # noqa: E402
from revised_faircrs.data import Turn  # noqa: E402


def make(n_turns=30, pool=120, seed=1):
    rng = np.random.default_rng(seed)
    catalog = list(range(1000, 1400))
    freq = {m: int(rng.choice([0, 0, 1, 1, 2, 3, 5, 6, 20])) for m in catalog}
    cats = {m: sorted(set(rng.choice(list("abcd"), size=rng.choice([0, 0, 1, 2]), replace=False))) for m in catalog}
    S, S3 = (groups.build_structure(catalog, freq, cats, "S3", n) for n in (5, 3))
    turns = []
    for i in range(n_turns):
        ids = rng.choice(catalog, size=pool, replace=False)
        t = Turn(i, i // 3, "tune", ids, np.array([S.row_of[int(m)] for m in ids]),
                 np.sort(rng.normal(size=pool).round(1))[::-1].copy(), {"R0": np.ones(pool)},
                 [int(ids[rng.integers(15)])], [i])
        kr = np.where(rng.random(pool) < 0.4, rng.integers(1, 200, pool), 0)
        t.kg_rank, t.kappa = kr, np.where(kr > 0, np.exp(-kr / 50), 0.0)
        turns.append(t)
    return S, S3, turns


@pytest.fixture(scope="module")
def D():
    return make()


@pytest.mark.parametrize("kind,omega,lam", [("ratio", 1.0, 2.0), ("ratio", 0.25, 6.0), ("ratio", 0.0, 512.0),
                                            ("fairco", 1.0, 4.0), ("fairco", 0.5, 32.0)])
def test_reduced_pool_gives_identical_lists(D, kind, omega, lam):
    S, _, turns = D
    full = A.run_lists(turns, S, kind, omega, lam).lists
    red = A.run_lists([A.reduce_pool(t, S) for t in turns], S, kind, omega, lam).lists
    assert [l.tolist() for l in full] == [l.tolist() for l in red]


def test_omega_one_equals_nokg_and_lambda_zero_equals_backbone(D):
    from revised_faircrs.diagnostics import KGModulated
    S, _, turns = D
    nokg = rerank.run_sequence(turns, rerank.DeficitController(S, "form1", 0.0, 4.0), 0.0).lists
    wrap = rerank.run_sequence(turns, KGModulated(rerank.DeficitController(S, "form1", 0.0, 4.0), 1.0), 0.0).lists
    ours = A.run_lists(turns, S, "ratio", 1.0, 4.0).lists
    assert all(a.tolist() == b.tolist() == c.tolist() for a, b, c in zip(nokg, wrap, ours))
    for l, t in zip(A.run_lists(turns, S, "ratio", 0.5, 0.0).lists, turns):
        assert l.tolist() == t.ids[:10].tolist()
    zero = rerank.run_sequence(turns, KGModulated(rerank.DeficitController(S, "form1", 0.0, 0.0), 0.5), 0.0).lists
    assert all(l.tolist() == t.ids[:10].tolist() for l, t in zip(zero, turns))


def test_no_future_information(D):
    S, _, turns = D
    alt = [copy.copy(t) for t in turns]
    for t in alt[15:]:
        t.score, t.kappa = -t.score[::-1].copy(), t.kappa[::-1].copy()
    a, b = (A.run_lists(x, S, "ratio", 0.25, 8.0).lists for x in (turns, alt))
    assert [l.tolist() for l in a[:15]] == [l.tolist() for l in b[:15]]


def test_shuffles_keep_values_and_are_deterministic(D):
    S, _, turns = D
    changed = 0
    for t in (A.reduce_pool(t, S) for t in turns):
        k1, k2 = A.shuffled_kappa(t, 3, "KGSF"), A.shuffled_kappa(t, 3, "KGSF", True)
        assert np.array_equal(k1, A.shuffled_kappa(t, 3, "KGSF"))
        for p in (0, 1, 2):
            g = t.comp & (t.lev == p)
            assert sorted(k1[g]) == sorted(t.kappa[g])                 # same values in turn and level
        assert sorted(k2[t.comp]) == sorted(t.kappa[t.comp])           # same values in the turn
        assert np.array_equal(k1[~t.comp], t.kappa[~t.comp]) and np.array_equal(k2[~t.comp], t.kappa[~t.comp])
        changed += int((k1 != t.kappa).sum())
    assert changed > 0


def test_folds():
    f = A.assign_folds(range(707))
    assert sorted(np.bincount(list(f.values()))) == [141, 141, 141, 142, 142]
    assert f == A.assign_folds(reversed(range(707)))


def test_fold_vector_matches_library_metrics(D):
    S, S3, turns = D
    res = A.run_lists(turns, S, "ratio", 0.5, 4.0)
    m = A.summarize(A.fold_vector(turns, res, S, S3), S, S3)
    x = metrics.item_exposure(res.lists, S.row_of, len(S.catalog))
    for tag, st in (("n5", S), ("n3", S3)):
        e = metrics.evaluate_fairness(x, st)
        assert m[f"F_{tag}"][0] == pytest.approx(e["F"]) and m[f"covered_{tag}"][0] == e["C_L_plus"]
        assert m[f"F_{tag}"][0] >= 0
    hits = np.mean([t.targets[0] in l for t, l in zip(turns, res.lists)])
    assert m["Recall@10"][0] == pytest.approx(hits)


def test_selection_rule(monkeypatch):
    base = {"F_n5": np.array([8.0]), "covered_n5": np.array([10]), "Recall@10": np.array([.2]), "NDCG@10": np.array([.1])}
    m = {"F_n5": np.array([.1, .5, .5, .5, .2]), "covered_n5": np.array([9, 10, 10, 10, 10]),
         "Recall@10": np.array([.2, .196, .198, .198, .19]), "NDCG@10": np.array([.1, .1, .1, .1, .1])}
    monkeypatch.setattr(A, "summarize", lambda V, S, S3: base if V == "b" else m)
    lams, om = [1, 2, 8, 4, 16], [.5, .5, .5, .5, .5]
    assert A.select("m", "b", om, lams, None, None, .97) == 3        # coverage, retention, Recall tie, lambda tie
    assert A.select("m", "b", [.5, .5, .25, .75, .5], [1, 2, 4, 4, 16], None, None, .97) == 3  # omega tie
    assert A.select("m", "b", om, lams, None, None, 1.0) is None
    assert A.select_reverse("m", "b", om, lams, None, None, .10) == 3
    assert A.select_reverse("m", "b", om, lams, None, None, .001) is None


def test_p_holm():
    assert A.bootstrap_p(-np.ones(1999)) == pytest.approx(2 / 2000)
    assert A.bootstrap_p(np.r_[np.ones(500), -np.ones(500)]) == 1.0
    assert np.allclose(A.holm([.01, .04, .03, .5]), [.04, .09, .09, .5])


def test_group_contrast_matches_paired_bootstrap(D):
    S, S3, turns = D
    L = {k: A.run_lists(turns, S, "ratio", o, l).lists for k, o, l in
         (("x", .5, 6.), ("y", 1., 3.), ("z", 1., 12.))}
    g = A.GroupBootstrap(turns, L, [S, S3], 200, 7)
    old, new = g.contrast("x", "y"), g.group_contrast("x", "y")
    for k in ("d_F_n5", "d_F_n5_lo", "d_F_n5_hi", "d_F_n3", "d_Recall@10", "d_NDCG@10_lo"):
        assert new[k] == pytest.approx(old[k])
    assert g.group_contrast("x", ["y", "y", "y"])["d_F_n5_hi"] == pytest.approx(old["d_F_n5_hi"])
    two = g.group_contrast("x", ["y", "z"])
    assert two["d_Recall@10"] == pytest.approx(np.mean([g.contrast("x", c)["d_Recall@10"] for c in "yz"]))


def row(d, lo, hi, p=.004, fy=1.0, rlo=0.0):
    return {"d_F_n5": d, "d_F_n5_lo": lo, "d_F_n5_hi": hi, "p_holm": p, "F_y_n5": fy, "d_Recall@10_lo": rlo}


def test_decision_order():
    good = row(-.3, -.4, -.2)
    assert A.decide(good, good)[0] == "Supported"
    assert A.decide(good, row(-.3, -.4, -.2, fy=.14))[0] == "Not testable at this margin"
    assert A.decide(good, row(-.1, -.14, -.05))[0] == "Unresolved"
    assert A.decide(good, row(-.3, -.4, -.2, rlo=-.004))[0] == "Unresolved"
    assert A.decide(good, row(-.3, -.4, -.2, p=.06))[0] == "Unresolved"
    assert A.decide(row(0, -.1, .1), row(-.05, -.14, .02))[0] == "No meaningful benefit"


def test_curve_and_display_change(D):
    c = A.interpolate_curve([1.0, .98, .96, .97], [2.0, 1.0, 0.5, 3.0], [True] * 4, np.array([.95, .97, .99, 1.0]))
    assert np.isnan(c[0]) and np.allclose(c[1:], [.75, 1.5, 2.0])
    S, _, turns = D
    l = A.run_lists(turns, S, "ratio", 1., 4.).lists
    assert A.display_change(turns, l, l, S) == 0.0
