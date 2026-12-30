"""Tests for 23.23 (Amendment 5). Synthetic data only.

Run: .venv/Scripts/python.exe -m pytest -q tests/test_2323_repeated.py -p no:cacheprovider
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from revised_faircrs import ablation_2310 as A, dialogue_2320 as D, movielens_2313 as M, rankmatched_2317 as R, repeated_2323 as P  # noqa: E402
from revised_faircrs.metrics import W  # noqa: E402
from test_2310_ablation import make  # noqa: E402


def utt(role, text, movies=(), entity=()):
    return {"role": role, "text": text.split(), "movies": list(movies), "entity": list(entity)}


E2I = {"A": 1, "B": 2, "C": 3, "44": 4, "actor": 9}
TAG = {"11": 1, "22": 2, "33": 3, "44": 4}


def mentions(d, twins=None, titles=None):
    return P.event_mentions([d], E2I, TAG, {1, 2, 3, 4}, twins or {}, titles)


def test_only_earlier_turns_count():
    d = [utt("Seeker", "i like @11", "A"), utt("Recommender", "ok"), utt("Recommender", "try @22", "B"), utt("Recommender", "or @33", "C"),
         utt("Seeker", "seen @22", "B"), utt("Recommender", "@11 again", "A"), utt("Seeker", "bye @33", "C")]
    ev = mentions(d)
    assert [(m, set(s)) for m, s, _ in ev] == [(2, {1}), (3, {1}), (1, {1, 2, 3})]              # merged response: @22 does not count for @33


def test_tags_without_link_entities_and_twins():
    d = [utt("Seeker", "@44! was good"), utt("Seeker", "that film", entity=["C", "actor"]), utt("Recommender", "@22", "B")]
    assert set(mentions(d)[0][1]) == {3, 4}                                                       # unlinked tag and entity link; people are not movies
    assert set(mentions(d, twins={4: {1}})[0][1]) == {1, 3, 4}
    with pytest.raises(KeyError):
        mentions([utt("Seeker", "@99"), utt("Recommender", "@22", "B")])
    with pytest.raises(ValueError):
        mentions([utt("Seeker", "no tag", "A"), utt("Recommender", "@22", "B")])


def test_events_have_the_order_of_23_20():
    d = [utt("Recommender", "@11", "A"), utt("Seeker", "@22", "B"), utt("Recommender", "@33 @11", ["C", "A"]), utt("Seeker", "x"), utt("Recommender", "@22", "B")]
    assert [m for m, _, _ in mentions(d)] == [m for m, _ in D.dialogue_entities([d], E2I)]


def test_typed_titles_are_separate_from_mentions():
    t = {"office space": [2], "the other": [3]}
    d = [utt("Seeker", "watch Office Space ! and @33", "C"), utt("Seeker", "the other day"), utt("Recommender", "@11", "A")]
    _, named, typed = mentions(d, titles=t)[0]
    assert set(named) == {3} and set(typed) == {2}


@pytest.fixture(scope="module")
def pools():
    S, S3, turns = make(n_turns=40, pool=120)
    rng, n = np.random.default_rng(3), len(S.catalog)
    scores, rank, named = np.zeros((len(turns), n)), np.zeros((len(turns), n), np.int16), np.zeros((len(turns), n), bool)
    for i, t in enumerate(turns):
        t.listed, t.flat = list(t.targets), False
        scores[i] = t.score.min() - 1 - rng.random(n)
        scores[i, t.rows] = t.score
        rank[i, t.rows] = t.kg_rank
        out = np.setdiff1d(np.arange(n), t.rows)
        rank[i, out[:30]] = 500 + np.arange(30)
        if i % 4:
            named[i, t.rows[rng.choice(30, 5, replace=False)]] = True
            named[i, out[rng.integers(len(out))]] = True
        if i % 5 == 1:
            named[i, S.row_of[t.targets[0]]] = True
    return S, S3, turns, scores, rank, named


def test_no_mention_gives_the_frozen_pool(pools):
    S, _, turns, scores, rank, named = pools
    for i, t in enumerate(turns):
        r = P.remove_mentioned(t, scores[i], np.zeros_like(named[i]), rank[i], S, 120)
        assert all(np.array_equal(getattr(r, k), getattr(t, k)) for k in ("ids", "rows", "score", "kg_rank", "kappa")) and r.targets == t.targets


def test_removal_and_refill(pools):
    S, _, turns, scores, rank, named = pools
    for i, t in enumerate(turns):
        r = P.remove_mentioned(t, scores[i], named[i], rank[i], S, 120)
        s = np.where(named[i], -np.inf, scores[i])
        assert len(r.rows) == len(set(r.rows)) == 120 and not named[i][r.rows].any() and set(r.rows) == set(np.argsort(-s, kind="stable")[:120])
        assert (np.diff(r.score) <= 0).all() and np.allclose(r.kappa, D.kappa_of(rank[i][r.rows]))
        assert np.array_equal(r.rows[:(~named[i][t.rows]).sum()], t.rows[~named[i][t.rows]])
        assert r.targets == [m for m in t.targets if not named[i][S.row_of[m]]]
    small = P.remove_mentioned(turns[1], scores[1], ~np.isin(np.arange(len(S.catalog)), turns[1].rows[:50]), rank[1], S, 120)
    assert len(small.rows) == 50                                                                  # shrinks only if the catalogue runs out


def test_wrong_scores_stop(pools):
    S, _, turns, scores, rank, named = pools
    with pytest.raises(ValueError):
        P.remove_mentioned(turns[0], scores[0] + 1, named[0], rank[0], S, 120)
    bad = scores[0].copy()
    bad[np.setdiff1d(np.arange(len(bad)), turns[0].rows)[0]] = 99
    with pytest.raises(ValueError):
        P.remove_mentioned(turns[0], bad, named[0], rank[0], S, 120)


def test_arms_after_removal_equal_the_reference_and_show_no_mention(pools):
    S, S3, turns, scores, rank, named = pools
    red = R.reduced_turns([P.remove_mentioned(t, scores[i], named[i], rank[i], S, 120) for i, t in enumerate(turns)], S)
    cfg = M.config("new", True)
    P.init_arms(S, S3, red, {"all": [list(range(20)), list(range(20, 40))]}, cfg)
    for s, kind in ((M.BB, "ratio"), (M.RS, "ratio"), (M.RSKG, "ratio"), (M.CF, "fairco"), (M.CFKG, "fairco")):
        _, V, L = P.arm_task(("all", s))
        for k, (o, l) in enumerate(M.grid(s, cfg)):
            for j, f in enumerate((red[:20], red[20:])):
                res = A.run_lists(f, S, kind, o, l)
                assert np.array_equal(L[j][k], np.stack(res.rows)) and np.allclose(V[k, j], A.fold_vector(f, res, S, S3))
                assert not np.take_along_axis(named[20 * j:20 * j + 20], L[j][k].astype(int), axis=1).any()
    assert V[0, :, -1].sum() == sum(len(t.targets) for t in red) < 40                             # mentioned targets are not scored


def test_description():
    named = np.zeros((2, 30), bool); named[0, [0, 1]] = True
    comp = np.zeros(30, bool); comp[:3] = True
    rows = np.stack([np.arange(10), np.arange(10, 20)])
    q = P.describe_lists(rows, named, comp)
    assert np.isclose(q["top10_slots_mentioned"], .1) and q["turns_with_a_mentioned_movie"] == .5
    assert np.isclose(q["exposure_mentioned"], W[:2].sum() / (2 * W.sum())) and np.isclose(q["comparable_exposure_mentioned"], W[:2].sum() / W[:3].sum())


def test_reading_needs_both_contrasts():
    ok = {"d_F_n5": -.1, "d_F_n5_hi": -.02, "p_holm": .01}
    assert P.reading(ok, ok, .06) == P.R_OK
    for bad in ({"d_F_n5": -.05}, {"d_F_n5_hi": .01}, {"p_holm": .06}):
        assert P.reading(ok, {**ok, **bad}, .06) == P.reading({**ok, **bad}, ok, .06) == P.R_NO
