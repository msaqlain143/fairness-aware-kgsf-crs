#!/usr/bin/env python
"""Phase 3B: score the reduced hand check (rows 1-50 of hand_check_100.csv). No reranking, no F.

The reduced rule was set AFTER the 50 answers were known. It is not the rule of docs/GENRE_MATCHING_RULE.md
Section 8, which needs all 100 rows; score_hand_check() for that rule is left as it was and is not used.
The sheet is only read. Only totals are written, no movie-level rows.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from revised_faircrs import experiment as X
from revised_faircrs.genre_match_3b import wilson

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "results_revised_23" / "phase_3B_local"
OUT = ROOT / "results_revised_23" / "hand_check_3B_reduced"
LEV = ["{0-1}", "{2-5}", "{>=6}"]
SEED, N, MIN_CORRECT, MIN_LEVEL = 2313, 50, 48, 0.90


def replay_order() -> list:
    """Movie ids in sheet order, redrawn with the sampling code of 23_3B_genre_matching.py."""
    d = pd.read_csv(LOCAL / "matched_labels_movielens.csv")
    rng, take = np.random.default_rng(SEED), []
    for p, n in enumerate((34, 33, 33)):
        L = d[d.new & (d.level == p)]
        fb, a = L[L.step.isin(["B1", "B2"])], L[L.step == "A"]
        k = min(8, len(fb))
        take += [fb.iloc[np.sort(rng.choice(len(fb), k, replace=False))], a.iloc[np.sort(rng.choice(len(a), n - k, replace=False))]]
    s = pd.concat(take)
    return s.iloc[rng.permutation(len(s))].movie.tolist()


def rate(ok) -> dict:
    k, n = int(ok.sum()), len(ok)
    lo, hi = wilson(k, n)
    return {"yes": k, "checked": n, "share": k / n, "wilson_low": lo, "wilson_high": hi}


def weighted(ok, level, group, sizes: dict, draws: int = 20000) -> dict:
    """Same estimate as score_hand_check: level x (A or fallback) weights, Jeffreys posterior per group."""
    rng, total, est, sim = np.random.default_rng(SEED), sum(sizes.values()), 0.0, 0.0
    for (v, g), n in sorted(sizes.items()):
        m = (level == v) & (group == g)
        k, c = int(ok[m].sum()), int(m.sum())
        if not c:
            raise ValueError(f"no checked match in {v} {g}")
        est, sim = est + n / total * k / c, sim + n / total * rng.beta(k + 0.5, c - k + 0.5, draws)
    lo, hi = np.percentile(sim, [2.5, 97.5])
    return {"estimate": est, "low": float(lo), "high": float(hi)}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    sheet = LOCAL / "hand_check_100.csv"
    sha = X.sha256(sheet)
    full = pd.read_csv(sheet, encoding="utf-8-sig")
    if full.no.tolist() != list(range(1, 101)) or full.movie_entity_id.tolist() != replay_order():
        raise RuntimeError("sheet order differs from the seeded random order")
    if full.loc[N:, ["correct_movie", "genres_reasonable", "note"]].notna().any(axis=None):
        raise RuntimeError("rows 51-100 are expected to be blank")
    df = full.iloc[:N]
    ans = {c: df[c].fillna("").astype(str).str.strip().str.lower() for c in ("correct_movie", "genres_reasonable")}
    if not all(a.isin(["yes", "no", "unsure"]).all() for a in ans.values()):
        raise ValueError("rows 1-50 need yes, no or unsure")
    level, step = df.popularity_level, df.matching_step
    group = step.map(lambda s: "A" if s == "A" else "fallback")
    z = pd.read_csv(LOCAL / "strata_sizes.csv")
    sizes = {(LEV[a], g): int(n) for a, g, n in zip(z.level, z.group, z.movies)}

    rows = []
    cuts = [("all", "all", np.ones(N, bool))] + [("level", v, level == v) for v in LEV] + [("step", s, step == s) for s in ("A", "B1", "B2")] \
        + [("level x step", f"{v} {g}", (level == v) & (group == g)) for v in LEV for g in ("A", "fallback")]
    for q, a in ans.items():
        for by, value, m in cuts:
            rows.append({"question": q, "by": by, "value": value, **rate((a == "yes")[m]), "no": int((a[m] == "no").sum()), "unsure": int((a[m] == "unsure").sum())})
    T = pd.DataFrame(rows)
    ok = ans["correct_movie"] == "yes"
    lv = T[(T.question == "correct_movie") & (T.by == "level")]
    res = {
        "rule": f"reduced, set after the answers were known: >= {MIN_CORRECT} of {N} correct and >= 90 % per level; unsure is not correct",
        "original_rule_applied": False, "rows_scored": "1-50", "rows_not_reviewed": "51-100", "order_is_seeded_random": True,
        "correct_movie": int(ok.sum()), "genres_reasonable": int((ans["genres_reasonable"] == "yes").sum()), "genres_unsure": int((ans["genres_reasonable"] == "unsure").sum()),
        "wrong_year_notes": int(df.note.fillna("").astype(str).str.contains(r"wrong\s+year", case=False, regex=True).sum()), "notes_filled": int(df.note.notna().sum()),
        "weighted": {q: weighted(a == "yes", level, group, sizes) for q, a in ans.items()},
        "stratum_sizes": {f"{v} {g}": n for (v, g), n in sizes.items()},
        "passed_reduced_rule": bool(ok.sum() >= MIN_CORRECT and (lv.share >= MIN_LEVEL).all()),
    }
    OUT.mkdir(parents=True)
    T.to_csv(OUT / "summary_by_group.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    X.write_manifest(OUT, "phase_3B_hand_check_reduced", Path(__file__), {"seed": SEED, "sheet_sha256": sha, "heldout_loaded": False, "test_loaded": False, "reranker_run": False, "F_computed": False})
    assert X.sha256(sheet) == sha
    print(json.dumps(res, indent=1), T.to_string(), sep="\n")


if __name__ == "__main__":
    main()
