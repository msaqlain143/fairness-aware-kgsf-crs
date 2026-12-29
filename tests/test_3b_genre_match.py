"""Tests for the Phase 3B matching rule. Synthetic data only."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from revised_faircrs.genre_match_3b import Index, clean_genres, match_all, movielens_titles, normalise, split_year  # noqa: E402


def index(*rows):
    ix = Index()
    for sid, raw in rows:
        ix.add(sid, *movielens_titles(raw))
    return ix


@pytest.mark.parametrize("raw,want", [
    ("Matrix, The (1999)", ("the matrix", [], 1999)),
    ("City of Lost Children, The (Cité des enfants perdus, La) (1995)", ("the city of lost children", ["la cite des enfants perdus"], 1995)),
    ("Seven (a.k.a. Se7en) (1995)", ("seven", ["se7en"], 1995)), ("Avventura, L' (Adventure, The) (1960)", ("lavventura", ["the adventure"], 1960)),
    ("Babylon 5", ("babylon 5", [], None)), ("Show (2006–2007)", ("show", ["2006 2007"], None)), ("(500) Days of Summer (2009)", ("500 days of summer", [], 2009))])
def test_movielens_titles(raw, want):
    assert movielens_titles(raw) == want


def test_catalogue_title():
    assert split_year("Are We Done Yet%3F  (2007)") == ("Are We Done Yet?", 2007) and split_year("Titanic") == ("Titanic", None)
    assert normalise("Amélie & Ocean's Eleven: Part_2") == "amelie and oceans eleven part 2"


def test_steps():
    ix = index((1, "Halloween (1978)"), (2, "Halloween (2007)"), (3, "Twin (2000)"), (4, "Twin (2000)"), (5, "Near (2001)"), (6, "Near (2003)"),
               (7, "Foreign (Local Name) (1990)"), (8, "One (1980)"))
    f = ix.lookup
    assert f("halloween", 1978) == ("A", [1]) and f("halloween", 2008) == ("B1", [2]) and f("halloween", 1990) == ("none", [])
    assert f("twin", 2000) == ("ambiguous", [3, 4]) and f("near", 2002) == ("ambiguous", [5, 6])
    assert f("local name", 1990) == ("B2", [7]) and f("local name", 1991) == ("none", [])
    assert f("one", 1981, exact_only=True) == ("none", [])


def test_exact_year_wins_over_neighbour_and_main_over_alternative():
    ix = index((1, "X (2000)"), (2, "X (2001)"), (3, "Y (X) (1999)"))
    assert ix.lookup("x", 2000) == ("A", [1]) and ix.lookup("x", 1999) == ("B1", [1])


def test_missing_year_empty_and_duplicates():
    ix = index((1, "Solo (2018)"), (2, "Pair (1990)"), (3, "Pair (1995)"), (4, "Dup (2000)"))
    r = {x["movie"]: x for x in match_all([(10, "solo", None), (11, "pair", None), (12, "", 2000), (13, "dup", 2000), (14, "dup", 2001), (15, "solo", 2018), (16, "solo", 2018)], [ix])}
    assert r[10]["step"] == "C_unique_no_year" and r[10]["source_id"] is None and r[11]["step"] == "no_year" and r[12]["step"] == "empty_title"
    assert r[13]["step"] == "A" and r[14]["step"] == "dropped_duplicate" and r[14]["source_id"] is None and r[15]["source_id"] == r[16]["source_id"] == 1


def test_two_fallback_matches_to_one_record_are_both_dropped():
    r = match_all([(1, "z", 1999), (2, "z", 2001)], [index((9, "Z (2000)"))])
    assert [x["step"] for x in r] == ["dropped_duplicate"] * 2


def test_later_index_only_if_no_candidate():
    r = match_all([(1, "m", 2000), (2, "n", 2000)], [index((1, "M (2000)"), (2, "M (2000)")), index((3, "M (2000)"), (4, "N (2001)"))])
    assert r[0]["step"] == "ambiguous" and r[1]["source_id"] == 4


def test_genres():
    assert clean_genres("Action|IMAX") == ["Action"] and clean_genres("(no genres listed)") == [] and clean_genres("IMAX") == []


# ---- hand-check scoring
def sheet(no=(), unsure=(), wrong_year=()):
    import pandas as pd
    lv = ["{0-1}"] * 34 + ["{2-5}"] * 33 + ["{>=6}"] * 33
    st = (["B1"] * 8 + ["A"] * 26) + (["B2"] * 8 + ["A"] * 25) * 2
    return pd.DataFrame({"popularity_level": lv, "matching_step": st, "correct_movie": ["no" if i in no else "Unsure" if i in unsure else " YES" for i in range(100)],
                         "note": ["Wrong year, 1980 film" if i in wrong_year else None for i in range(100)]})


SIZES = {(v, g): n for v in ("{0-1}", "{2-5}", "{>=6}") for g, n in (("A", 900), ("fallback", 100))}


def test_score_pass_unsure_and_wrong_year():
    from revised_faircrs.genre_match_3b import score_hand_check
    r = score_hand_check(sheet(), SIZES)
    assert r["correct"] == 100 and r["pass_mark"] and not r["discuss"] and r["weighted"] == pytest.approx(1)
    r = score_hand_check(sheet(unsure=(10, 40, 70), no=(11, 41, 71)), SIZES)
    assert r["correct"] == 94 and not r["pass_mark"] and r["unsure"] == 3
    r = score_hand_check(sheet(wrong_year=range(20, 26)), SIZES)
    assert r["correct"] == 100 and r["pass_mark"] and r["wrong_year"] == 6 and r["correct_without_wrong_year"] == 94 and r["discuss"]
    r = score_hand_check(sheet(no=(40, 41, 42, 43)), SIZES)                 # 96 overall, 29 of 33 in one level
    assert r["correct"] == 96 and not r["pass_mark"]


def test_weighting_and_blank_rows():
    from revised_faircrs.genre_match_3b import score_hand_check
    r = score_hand_check(sheet(no=range(4)), SIZES)                         # 4 of 8 fallback matches wrong in one level
    assert r["weighted"] == pytest.approx(1 - (100 / 3000) * 0.5) and r["weighted_interval"][0] < r["weighted"]
    d = sheet(); d.loc[3, "correct_movie"] = ""
    with pytest.raises(ValueError):
        score_hand_check(d, SIZES)
