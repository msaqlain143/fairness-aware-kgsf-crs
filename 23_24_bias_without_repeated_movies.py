#!/usr/bin/env python
"""Experiment 23.24, ReDial closing check: 23.13a without movies already mentioned (descriptive, post hoc).

The analysis code of 23.13a and the definition and removal of mentioned movies of 23.23 (Amendment 5) are used
unchanged. Warm + tune validation only; nothing is reranked or selected; no held-out or test data.

Fixed before the run:
- Models: mentioned movies leave the candidates and the list is refilled from the saved full scores.
- Humans: recommendations of movies already mentioned are left out.
- Main turns: those with at least one human recommendation left, so that both sides use the same turns, as in
  23.13a. Sensitivity: all turns (a turn without a recommendation left then counts for the model only).
- Amplification holds on a backbone if the share of {>=6} within a genre, mean over genres, is higher for the
  model than for humans and the 95 % interval excludes zero (the "amplify" reading of 23.13a) on the main turns.
  KBRD needs this with and without its near-flat turns.

Run:   .venv/Scripts/python.exe 23_24_bias_without_repeated_movies.py
Smoke: add --smoke --out <scratch folder>   (few conversations; prints checks only)
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from revised_faircrs import ablation_2310 as A
from revised_faircrs import experiment as X
from revised_faircrs import movielens_2313 as M
from revised_faircrs import repeated_2323 as P

E10 = importlib.import_module("23_10_kg_ablation_matched_utility")   # Tee (unchanged)
E13A = importlib.import_module("23_13a_bias_before_reranking")       # analyse (unchanged)
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_24_bias_without_repeated_movies"
NAMES = ("summary", "by_genre", "by_genre_and_level", "level_shares", "model_minus_human")
BEFORE, MAIN, EVERY = "before removal (23.13a)", "after removal", "after removal, all turns"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    if a.smoke and a.out == OUT:
        raise ValueError("--smoke needs its own --out")
    t0, info, reps = time.time(), P.amendment_info(), 100 if a.smoke else E13A.REPS
    L = M.load_labels("new")
    S, labelled = L.S, np.array([bool(L.cats[m]) for m in L.catalog])
    a.out.mkdir(parents=True)
    sys.stdout = tee = E10.Tee(a.out / "console_output.log")
    print("definition of mentioned movies", info, "\nDESCRIPTIVE, POST HOC: no reranking")
    parts, counts = {k: [] for k in NAMES}, []
    for b in A.BACKBONES:
        st = M.Study(b, L, {}, ("all", M.NEAR), a.smoke)
        full = st.full
        named, _ = P.load_mentions(full, S)
        scores, zero = P.load_scores(b, full, S), np.zeros(len(L.catalog))
        for t, s in zip(full, scores):                                            # without removal: the frozen pool
            if not np.array_equal(P.remove_mentioned(t, s, np.zeros(len(zero), bool), zero, S).ids, t.ids):
                raise RuntimeError("the pool rebuilt without removal differs from the frozen pool")
        new = [P.remove_mentioned(t, s, m, zero, S) for t, s, m in zip(full, scores, named)]
        if any(m[t.rows[: A.K]].any() or m[[S.row_of[x] for x in t.targets]].any() for t, m in zip(new, named)):
            raise RuntimeError("a mentioned movie is left")
        for sub in st.sets:
            idx = [i for f in st.sets[sub] for i in f]
            name = b if sub == "all" else f"{b} without near-flat turns"
            for label, T in ((BEFORE, [full[i] for i in idx]), (MAIN, [new[i] for i in idx if new[i].targets]), (EVERY, [new[i] for i in idx])):
                for k, rows in zip(NAMES, E13A.analyse(name, T, [t.rows[: A.K] for t in T], S, labelled, reps)):
                    parts[k] += [{"analysis": label, **r} for r in rows]
            old, left = sum(len(full[i].targets) for i in idx), sum(len(new[i].targets) for i in idx)
            counts.append({"backbone": name, "turns": len(idx), "turns_with_recommendation_left": sum(bool(new[i].targets) for i in idx), "human_recommendations": old, "removed": old - left,
                           "top10_slots_removed": int(sum(named[i][full[i].rows[: A.K]].sum() for i in idx)), "top10_slots": A.K * len(idx)})
        print(f"{b}: {len(full)} frozen pools rebuilt, no mentioned movie left after removal", flush=True)
    files = {**{k: pd.DataFrame(v) for k, v in parts.items()}, "removal_counts": pd.DataFrame(counts)}
    if not a.smoke:                                                               # the part before removal must be 23.13a
        for k in NAMES:
            new, old = files[k][files[k].analysis == BEFORE].drop(columns="analysis").reset_index(drop=True), pd.read_csv(E13A.OUT / f"{k}.csv", float_precision="round_trip")
            num = old.select_dtypes("number").columns
            if len(new) != len(old) or not np.allclose(new[num].astype(float), old[num], rtol=0, atol=1e-9, equal_nan=True):
                raise RuntimeError(f"{k} differs from 23.13a")
        print("before removal: all five tables equal 23.13a")
    d = files["model_minus_human"]
    main_rows = d[d.quantity.str.startswith("share of level within") & (d.level == E13A.LEV[2]) & ~d.source.str.contains("weights")]
    files["readings"] = main_rows.drop(columns=["source", "quantity"])
    at = main_rows[main_rows.analysis == MAIN].set_index("backbone").reading
    holds = {"KGSF": at["KGSF"] == "amplify", "KBRD": at["KBRD"] == "amplify" and at["KBRD without near-flat turns"] == "amplify"}
    for k, v in files.items():
        v.to_csv(a.out / f"{k}.csv", index=False)
    if a.smoke:
        print("smoke finished:", {k: len(v) for k, v in files.items()})
    else:
        pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 500)
        for k in ("removal_counts", "readings"):
            print(f"\n{k.upper()}\n", files[k].round(4).to_string(index=False))
        print("\nLEVEL {>=6}, MODEL MINUS HUMAN\n", d[(d.level == E13A.LEV[2]) & (d.analysis != BEFORE)].drop(columns=["turns", "conversations", "level", "reading"]).round(4).to_string(index=False))
        s = files["summary"]
        print("\nSUMMARY\n", s[~s.source.str.contains("weights")][["analysis", "backbone", "source", "F", "F_lo", "F_hi", "covered", "theta_L1", "theta_L2", "theta_L3"]].round(3).to_string(index=False))
        print("\nAMPLIFICATION HOLDS:", holds)
    X.write_manifest(a.out, "23.24_bias_without_repeated_movies", Path(__file__), {
        "amendment": info, "descriptive": True, "post_hoc": True, "smoke": a.smoke, "split_scored": "validation warm + tune only", "heldout_loaded": False, "test_loaded": False, "reranking_performed": False,
        "label_file_sha256": L.sha256, "bootstrap_seed": E13A.SEED_BOOT, "reps": reps, "amplification_holds": None if a.smoke else holds, "deviations": [], "runtime_s": round(time.time() - t0, 1)})
    print(f"runtime {time.time() - t0:.0f} s, output {a.out}")
    tee.flush()


if __name__ == "__main__":
    main()
