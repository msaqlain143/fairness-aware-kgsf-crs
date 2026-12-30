"""Tests for 23.17 (Amendment 3). Synthetic data only.

Run: .venv/Scripts/python.exe -m pytest -q tests/test_2317_rank_matched.py -p no:cacheprovider
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from revised_faircrs import ablation_2310 as A, movielens_2313 as M, rankmatched_2317 as R  # noqa: E402
from test_2310_ablation import make  # noqa: E402


@pytest.fixture(scope="module")
def D():
    S, _, turns = make(n_turns=12, pool=390)
    return S, turns, R.reduced_turns(turns, S)


def test_bins_use_the_full_pool_rank(D):
    _, full, red = D
    for f, t in zip(full, red):
        assert all(f.ids[r - 1] == i for r, i in zip(t.brank, t.ids))
    t = red[0]
    want = np.select([t.brank <= 50, t.brank <= 100, t.brank <= 200], [0, 1, 2], 3)
    assert np.array_equal(t.bin, want)
    assert np.array_equal(np.searchsorted(R.BIN_EDGES, [1, 50, 51, 100, 101, 200, 201, 500]), [0, 0, 1, 1, 2, 2, 3, 3])


def test_permutes_only_within_turn_level_and_bin(D):
    _, _, red = D
    changed = 0
    for t in red:
        k = R.rank_matched_kappa(t, 3, "KGSF")
        assert np.array_equal(k, R.rank_matched_kappa(t, 3, "KGSF"))
        assert np.array_equal(k[~t.comp], t.kappa[~t.comp])
        for p in range(3):
            for b in range(4):
                g = t.comp & (t.lev == p) & (t.bin == b)
                assert sorted(k[g]) == sorted(t.kappa[g])
        changed += (k != t.kappa).sum()
        assert not np.array_equal(k, R.rank_matched_kappa(t, 4, "KGSF"))
    assert changed > 0


def test_total_correlation_equals_the_23_13b_calculation(D):
    _, _, red = D
    t = red[0]
    want = pd.Series(t.kappa[t.comp]).corr(pd.Series(-t.brank[t.comp]), method="spearman")
    assert np.isclose(R.rank_correlations(t, t.kappa)[0], want)


def test_placebo_keeps_rank_link_between_bins_and_removes_it_within(D):
    """kappa that falls with rank: the total link stays, the link inside groups disappears."""
    _, _, red = D
    tot, wit = [], []
    for t in red:
        t.kappa = np.exp(-t.brank / 100)
        assert np.allclose(R.rank_correlations(t, t.kappa), 1)
        for s in range(1, 21):
            a, b = R.rank_correlations(t, R.rank_matched_kappa(t, s, "KBRD"))
            tot.append(a); wit.append(b)
    assert np.mean(tot) > .75 and abs(np.mean(wit)) < .05


def test_reading():
    r = {"d_F_n5": -.1, "d_F_n5_lo": -.15, "d_F_n5_hi": -.05, "p_holm": .01}
    assert R.reading(r, .2, .06) == R.reading(r, .01, .06) == R.R_NOT
    assert R.reading({**r, "p_holm": .06}, .2, .06) == R.R_UNRES
    assert R.reading({**r, "d_F_n5": -.05}, .2, .06) == R.R_UNRES
    assert R.reading({**r, "d_F_n5_hi": .01}, .2, .06) == R.R_UNRES                              # includes 0, not a tie
    tie = {"d_F_n5": -.01, "d_F_n5_lo": -.05, "d_F_n5_hi": .03, "p_holm": 1.0}
    assert R.reading(tie, .10, .06) == R.R_RANK and R.reading(tie, .099, .06) == R.R_UNRES
    assert R.reading({**r, "d_F_n5": .1, "d_F_n5_lo": .05, "d_F_n5_hi": .15}, .2, .06) == R.R_UNRES


def test_placebo_uses_the_kg_grid_and_controllers():
    c = M.config("new", False)
    for kg, rm in R.FAMILY.values():
        assert M.grid(rm, c) == M.grid(kg, c) and len(M.grid(rm, c)) == 104 and rm.startswith("Cat") == kg.startswith("Cat")
    assert 3 * 2 * len(c["seeds"]) * 104 == 12480
