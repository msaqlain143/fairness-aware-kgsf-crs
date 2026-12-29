"""Tests for the 23.10+ duplicate-target helper.

Run: .venv/Scripts/python.exe -m pytest -q tests/test_2310_dedupe_targets.py -p no:cacheprovider
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from revised_faircrs import data  # noqa: E402
from revised_faircrs.bootstrap import conversation_aggregates  # noqa: E402
from revised_faircrs.data import Turn  # noqa: E402
from revised_faircrs.targets_2310 import dedupe_targets, target_counts  # noqa: E402


def make_turn(sid, targets):
    ids = np.arange(100, 120)
    t = Turn(sid, sid, "tune", ids, np.arange(20), np.linspace(1, 0, 20), {"R0": np.ones(20)},
             list(targets), list(range(len(targets))))
    t.kappa = np.linspace(0, 1, 20)
    return t


def test_repeats_removed_in_first_seen_order_and_input_unchanged():
    turns = [make_turn(0, [105, 101, 105, 101]), make_turn(1, [103]), make_turn(2, [104, 102])]
    out = dedupe_targets(turns)
    assert [t.targets for t in out] == [[105, 101], [103], [104, 102]]
    assert [t.targets for t in turns] == [[105, 101, 105, 101], [103], [104, 102]]


def test_other_attributes_kept_and_idempotent():
    t = make_turn(0, [105, 105])
    d = dedupe_targets([t])[0]
    assert d.kappa is t.kappa and d.ids is t.ids and d.score is t.score
    assert d.event_ids == t.event_ids and (d.sid, d.conv, d.split) == (t.sid, t.conv, t.split)
    assert dedupe_targets([d])[0].targets == d.targets


def test_counts():
    turns = [make_turn(0, [105, 105, 105]), make_turn(1, [103, 104])]
    assert target_counts(turns) == {"turns": 2, "pairs_listed": 5, "pairs_distinct": 3,
                                    "repeated_pairs": 2, "turns_with_repeats": 1}


def test_repeated_hit_counts_once_in_bootstrap_utility():
    class S:  # minimal structure: no cells are needed for utility
        n_cells = 1
        B = np.zeros((20, 1))
        row_of = {i: i - 100 for i in range(100, 120)}
    turns = [make_turn(0, [105, 105]), make_turn(1, [119])]  # one repeated hit, one miss
    lists = [t.ids[:10] for t in turns]
    recall = lambda ts: (lambda U: U[:, 0].sum() / U[:, 3].sum())(conversation_aggregates(ts, lists, [S])[2])
    assert recall(turns) == pytest.approx(2 / 3)
    assert recall(dedupe_targets(turns)) == pytest.approx(1 / 2)


@pytest.mark.skipif(not data.PATHS["val_manifest"].exists(), reason="validation manifest missing locally")
def test_real_warm_tune_counts():
    man = pd.read_csv(data.guard(data.PATHS["val_manifest"]))
    warm, tune, _ = data.split_conversations(man.conv_id)
    g = data.group_turns(man[man.conv_id.isin(warm | tune)])
    turns = [make_turn(int(r.source_record_index), r.targets) for r in g.itertuples(index=False)]
    assert target_counts(turns) == {"turns": 1794, "pairs_listed": 2386, "pairs_distinct": 2360,
                                    "repeated_pairs": 26, "turns_with_repeats": 17}
