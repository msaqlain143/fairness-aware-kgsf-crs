"""Synthetic tests for inspired_feasibility.py (no INSPIRED data)."""
import collections
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")                                   # reddit_v2_feasibility.py imports it
spec = importlib.util.spec_from_file_location("inspired_feasibility", Path(__file__).resolve().parents[1] / "inspired_feasibility.py")
I = importlib.util.module_from_spec(spec); spec.loader.exec_module(I)


def test_parse_movies():
    assert I.parse_movies("Heat (1995);  Up (2009 film); ; Solo ()") == [("Heat", 1995), ("Up", 2009), ("Solo", None)]
    assert I.parse_movies("2001 A Space Odyssey (1968)") == [("2001 A Space Odyssey", 1968)] and I.parse_movies("Heat") == [("Heat", None)] and I.parse_movies("") == []


def dialog():
    return [("RECOMMENDER", "hi", "Up (2009)", ""), ("SEEKER", "I like Heat (1995) and Solo", "Heat (); Solo ()", "Al Pacino"), ("SEEKER", "yes", "", ""),
            ("RECOMMENDER", "x", "Dune (2021)", ""), ("RECOMMENDER", "y", "Dune (2021); Heat (1995)", ""), ("SEEKER", "z", "Twin ()", ""), ("RECOMMENDER", "w", "Dune (); Up (2010); Twin ()", "")]


def test_turns_years_and_mentions():
    src = collections.Counter()
    t = I.resolve(dialog(), {"solo": [2018], "twin": [1990, 2001]}, src)
    assert [x["speaker"][0] for x in t] == list("RSRSR") and t[1]["movies"] == [("heat", 1995), ("solo", 2018)]
    assert t[2]["movies"] == [("dune", 2021), ("heat", 1995)] and t[4]["movies"] == [("dune", 2021), ("up", 2010), ("twin", None)]
    assert src == {"annotation": 5, "text": 1, "database": 1, "missing": 3}
    r = I.recommendation_turns(t)
    assert len(r) == 2 and r[0][1] == [False, True] and r[1][1] == [True, False, True] and len(r[0][2]) == 2      # first turn is no recommendation turn; the turn itself is not context


def test_folds():
    f = I.folds([f"d{i}" for i in range(23)])
    assert f == I.folds([f"d{i}" for i in reversed(range(23))]) and sorted(collections.Counter(f.values()).values()) == [4, 4, 5, 5, 5]
