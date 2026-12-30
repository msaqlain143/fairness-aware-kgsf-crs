"""Tests for 23.20 and 23.21 (Amendment 4). Synthetic data only.

Run: .venv/Scripts/python.exe -m pytest -q tests/test_2320_dialogue.py -p no:cacheprovider
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from revised_faircrs import ablation_2310 as A, dialogue_2320 as D, equal_search_2321 as Q, movielens_2313 as M, rankmatched_2317 as R, tradeoff_2311 as T  # noqa: E402
from test_2310_ablation import make  # noqa: E402


@pytest.fixture(scope="module")
def data_():
    S, S3, turns = make(n_turns=60, pool=200)
    return S, S3, turns, R.reduced_turns(turns, S)


def dialogues(turns, S, seed=0):
    """A Dialogues object without files: 2 folds of conversations, random entities and rankings."""
    rng, d = np.random.default_rng(seed), object.__new__(D.Dialogues)
    d.sid, d.conv = np.array([t.sid for t in turns]), np.array([t.conv for t in turns])
    d.fold = d.conv % A.N_FOLDS
    d.ent = [frozenset(rng.choice(40, rng.integers(0, 3), replace=False).tolist()) for _ in turns]
    d.bin = np.searchsorted(D.ENTITY_BINS, [len(e) for e in d.ent])
    d.rank = np.zeros((len(turns), len(S.catalog)), dtype=np.int16)
    for i in range(len(turns)):
        r = rng.choice(len(S.catalog), 80, replace=False)
        d.rank[i, r] = np.arange(1, 81)
    d.at = {int(s): i for i, s in enumerate(d.sid)}
    return d


@pytest.mark.parametrize("kind", ["ratio", "fairco"])
def test_all_settings_together_equal_the_reference(data_, kind):
    S, S3, _, red = data_
    grid = [(o, l) for o in A.OMEGAS for l in (.005, .3, 4.0, 64.0, 512.0)]
    V, L = D.run_grid([D.pack(t, S) for t in red], [t.kappa for t in red], S, S3, kind, grid)
    for i, (o, l) in enumerate(grid):
        res = A.run_lists(red, S, kind, o, l)
        assert np.array_equal(L[i], np.stack(res.rows)) and np.allclose(V[i], A.fold_vector(red, res, S, S3))


def test_dialogue_entities_follow_the_loader_rules():
    e2i = {k: i for i, k in enumerate("abcdef")}
    u = lambda role, mv, en: {"role": role, "movies": list(mv), "entity": list(en)}
    d = [u("Recommender", "a", ""), u("Seeker", "b", "cz"), u("Recommender", "d", "e"), u("Recommender", "f", ""), u("Seeker", "", ""), u("Recommender", "a", "")]
    ev = D.dialogue_entities([d], e2i)
    assert ev == [(3, {0, 1, 2}), (5, {0, 1, 2}), (0, {0, 1, 2, 3, 4, 5})]            # first turn has no context; same-role lines are merged


def test_donors_other_conversation_same_fold_same_bin(data_):
    S, _, turns, _ = data_
    d = dialogues(turns, S)
    seen = set()
    for i in range(len(turns)):
        if not len(d.donors(i)):
            continue
        for s in range(1, 21):
            j = d.donor(i, s, "KGSF")
            assert d.conv[j] != d.conv[i] and d.fold[j] == d.fold[i] and d.bin[j] == d.bin[i] and j == d.donor(i, s, "KGSF")
            seen.add(j != d.donor(i, s, "KBRD"))
    assert seen == {True, False}
    assert np.array_equal(np.searchsorted(D.ENTITY_BINS, [0, 1, 2, 3, 4, 5, 6, 15]), [0, 1, 2, 3, 4, 5, 6, 6])


def test_value_match_keeps_values_and_follows_the_order(data_):
    _, _, _, red = data_
    rng = np.random.default_rng(1)
    for t in red:
        order = np.round(rng.random(len(t.rows)), 1)
        k = D.value_match(t, order, np.random.default_rng(5))
        assert np.array_equal(k[~t.comp], t.kappa[~t.comp])
        for p in range(3):
            ix = np.flatnonzero(t.comp & (t.lev == p))
            assert sorted(k[ix]) == sorted(t.kappa[ix])
            for x in np.unique(order[ix]):
                hi, lo = k[ix[order[ix] > x]], k[ix[order[ix] == x]]
                assert not len(hi) or hi.min() >= lo.max()
        assert np.array_equal(D.value_match(t, t.kappa, np.random.default_rng(1)), t.kappa)      # own order gives KG back


def test_raw_looks_movies_up_by_id(data_):
    S, _, turns, red = data_
    d = dialogues(turns, S)
    i = next(i for i in range(len(turns)) if len(d.donors(i)))
    k, o = D.placebo_kappa(D.RAW, red[i], d, None, 3, "KGSF")
    j = d.donor(i, 3, "KGSF")
    want = [np.exp(-d.rank[j, S.row_of[int(m)]] / 50) if d.rank[j, S.row_of[int(m)]] else 0.0 for m in red[i].ids]
    assert np.allclose(k, want) and k is o


def test_static_order_excludes_own_conversation_and_heldout_fold(data_):
    S, _, turns, red = data_
    d = dialogues(turns, S)
    st = D.static_orders(d, red)
    for i in (0, 7, 31):
        for j in range(A.N_FOLDS):
            cs = [c for c in np.unique(d.conv) if c != d.conv[i] and d.fold[d.conv == c][0] != j]
            want = np.mean([D.kappa_of(d.rank[d.conv == c]).mean(axis=0) for c in cs], axis=0)[red[i].rows]
            assert np.allclose(st[i][j], want) and np.array_equal(st[i][j] == 0, want == 0)
    e = dialogues(turns, S)                                                                       # changing evaluation dialogues changes nothing in tuning
    e.rank[e.fold == 2] = 0
    s2 = D.static_orders(e, red)
    assert all(np.array_equal(a[2], b[2]) for a, b in zip(st, s2)) and not all(np.array_equal(a[1], b[1]) for a, b in zip(st, s2))


def test_ties_and_statistics(data_):
    _, _, _, red = data_
    t = red[0]
    assert D.tied(t, np.zeros(len(t.rows)))[t.comp].sum() == sum((n := (t.comp & (t.lev == p)).sum()) * (n > 1) for p in range(3))
    assert not D.tied(t, np.arange(len(t.rows), dtype=float)).any()
    q = dict(zip(D.STATS, D.turn_stats(t, t.kappa, t.kappa, frozenset({1, 2}), frozenset({2, 3}))))
    assert q["changed1"] == q["changed2"] == q["changed3"] == 0 and q["share_entity"] == 1 and np.isclose(q["jaccard"], 1 / 3)
    assert np.isnan(dict(zip(D.STATS, D.turn_stats(t, t.kappa, t.kappa, frozenset(), frozenset())))["jaccard"])


def test_readings_use_the_section_17_conditions():
    r = {"d_F_n5": -.1, "d_F_n5_lo": -.15, "d_F_n5_hi": -.05, "p_holm": .01}
    tie = {"d_F_n5": -.01, "d_F_n5_lo": -.05, "d_F_n5_hi": .03, "p_holm": 1.0}
    assert D.reading(r, .01, .06) == D.R_DEP and D.reading(tie, .2, .06) == D.R_NOT and D.reading(tie, .05, .06) == D.R_UNRES
    assert D.reading(r, .2, .06, (D.S_DEP, D.S_NOT)) == D.S_DEP and D.reading({**r, "p_holm": .2}, .2, .06) == D.R_UNRES


def test_equal_search_grids():
    c = M.config("new", False)
    for s, (lo, hi) in {T.GF: (.0025, 1024), T.XC: (.002, .995), T.XP: (.002, .995)}.items():
        g = Q.GRID[s]
        old = c["lams"] if s == T.GF else c["gammas"]
        assert len(g) == len(set(g)) == 104 and set(old) <= set(g) and list(g) == sorted(g) and np.isclose(g[0], lo) and np.isclose(g[-1], hi)
