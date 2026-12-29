#!/usr/bin/env python
"""Experiment 23.13a: within-genre popularity bias before any reranking (descriptive).

Follows docs/AMENDMENT_2_NEW_LABELS.md, Section 16.13. Frozen backbone Top-10 lists and human
recommendations on the same warm + tune validation turns, MovieLens labels. Nothing is reranked or
selected. No held-out or test data are loaded.

Run:   .venv/Scripts/python.exe 23_13a_bias_before_reranking.py
Smoke: add --smoke --out <scratch folder>  (few conversations; prints checks and timing, no effects)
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
from revised_faircrs import heldout_2308 as H
from revised_faircrs import kbrd_2309 as KB
from revised_faircrs import movielens_2313 as M

E10 = importlib.import_module("23_10_kg_ablation_matched_utility")   # Tee (unchanged)
E13 = importlib.import_module("23_13_kg_ablation_movielens")         # amendment_info
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "experiment_23_13a_bias_before_reranking"
SEED_BOOT, REPS = 23130, 2000
LEV = ("{0-1}", "{2-5}", "{>=6}")
HUMAN = "Human"


def totals(turns, rows, weights, S, labelled, convs):
    """Per conversation: exposure per cell, per level over all movies, per level over labelled movies."""
    ci = {c: j for j, c in enumerate(convs)}
    E, P, Q = np.zeros((len(convs), S.n_cells)), np.zeros((len(convs), 3)), np.zeros((len(convs), 3))
    for t, r in zip(turns, rows):
        r, j = np.asarray(r, dtype=int), ci[t.conv]
        w = weights[: len(r)]
        E[j] += w @ S.B[r]
        P[j] += np.bincount(S.level[r], weights=w, minlength=3)
        Q[j] += np.bincount(S.level[r], weights=w * labelled[r], minlength=3)
    return E, P, Q


def cell_shares(E, S):
    """Share of each cell in its genre's exposure [reps x cells]; NaN if the genre has none."""
    tot = np.stack([E[:, S.cell_cat == c].sum(axis=1) for c in range(len(S.categories))], axis=1)[:, S.cell_cat]
    return np.divide(E, tot, out=np.full(E.shape, np.nan), where=tot > 0)


def interval(b):
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    return {"lo": lo, "hi": hi}


def analyse(name, turns, model_rows, S, labelled, reps):
    """All tables of one backbone on one set of turns."""
    lev, convs = np.array([p for _, p in S.cells]), sorted({t.conv for t in turns})
    n = len(convs)
    draws = np.random.default_rng(SEED_BOOT).integers(0, n, size=(reps, n))
    C = np.zeros((reps, n)); np.add.at(C, (np.repeat(np.arange(reps), n), draws.ravel()), 1.0)
    human = [[S.row_of[m] for m in t.targets] for t in turns]
    src = {name: totals(turns, model_rows, A.W, S, labelled, convs), f"{name}, no position weights": totals(turns, model_rows, np.ones(A.K), S, labelled, convs),
           HUMAN: totals(turns, human, np.ones(max(map(len, human))), S, labelled, convs)}
    st = {}
    for k, (E, P, Q) in src.items():
        both = [np.vstack([x.sum(0), C @ x]) for x in (E, P, Q)]                     # row 0 = point estimate
        D, _, inC = H._cat_terms(both[0], S)
        sh = cell_shares(both[0], S)
        st[k] = {"D": D, "inC": inC, "e": sh, "theta": sh / S.m, "all": both[1] / both[1].sum(1, keepdims=True), "lab": both[2] / both[2].sum(1, keepdims=True),
                 "n": both[0][0], "slots": both[1][0].sum(), "lab_share": both[2][0].sum() / both[1][0].sum()}
    head = {"backbone": name, "conversations": n, "turns": len(turns)}
    summ, genre, cells, levels, diff = [], [], [], [], []
    with np.errstate(invalid="ignore"):
        for k, s in st.items():
            F = np.nanmean(np.where(s["inC"], s["D"], np.nan), axis=1)
            row = {**head, "source": k, "F": F[0], "F_lo": interval(F[1:])["lo"], "F_hi": interval(F[1:])["hi"], "covered": int(s["inC"][0].sum()), "genres": len(S.categories),
                   "total_weight": s["slots"], "labelled_share": s["lab_share"]}
            for p in range(3):
                th = np.nanmean(s["theta"][:, lev == p], axis=1)
                row.update({f"theta_L{p + 1}": th[0], **{f"theta_L{p + 1}_{q}": v for q, v in interval(th[1:]).items()}})
                ci = np.nanpercentile(s["theta"][1:, lev == p], [2.5, 97.5], axis=0)
                row.update({f"genres_L{p + 1}": int((lev == p).sum()), f"genres_L{p + 1}_above_1": int((ci[0] > 1).sum()), f"genres_L{p + 1}_below_1": int((ci[1] < 1).sum())})
            row["bias_exists"] = bool(row["theta_L3_lo"] > 1)
            summ.append(row)
            for c, g in enumerate(S.categories):
                genre.append({**head, "source": k, "genre": g, "D_c": s["D"][0, c], **{f"D_c_{q}": v for q, v in interval(s["D"][1:, c]).items()}, "exposure": s["n"][S.cell_cat == c].sum()})
            for i, (g, p) in enumerate(S.cells):
                cells.append({**head, "source": k, "genre": g, "level": LEV[p], "movies": int(S.M[i]), "target_share": S.m[i], "share": s["e"][0, i], "theta": s["theta"][0, i],
                              **{f"theta_{q}": v for q, v in interval(s["theta"][1:, i]).items()}})
            for scope in ("all", "lab"):
                base = np.ones(len(S.catalog), bool) if scope == "all" else labelled
                cat_share = np.bincount(S.level[base], minlength=3) / base.sum()
                for p in range(3):
                    levels.append({**head, "movies": "all" if scope == "all" else "labelled", "level": LEV[p], "source": k, "share": s[scope][0, p], **interval(s[scope][1:, p]),
                                   "catalogue_share": cat_share[p], "ratio_to_catalogue": s[scope][0, p] / cat_share[p]})
        h = st[HUMAN]
        for k, s in st.items():
            if k == HUMAN:
                continue
            for scope, nm in (("all", "all movies"), ("lab", "labelled movies")):
                for p in range(3):
                    d = s[scope][:, p] - h[scope][:, p]
                    diff.append({**head, "source": k, "quantity": f"share of level, {nm}", "level": LEV[p], "model": s[scope][0, p], "human": h[scope][0, p], "difference": d[0], **interval(d[1:])})
            for p in range(3):
                a, b = s["e"][:, lev == p], h["e"][:, lev == p]
                ok = np.isfinite(a) & np.isfinite(b)
                a, b = (np.nanmean(np.where(ok, v, np.nan), axis=1) for v in (a, b))
                diff.append({**head, "source": k, "quantity": "share of level within genre, mean over genres", "level": LEV[p], "model": a[0], "human": b[0], "difference": a[0] - b[0], **interval((a - b)[1:])})
            sh = s["inC"] & h["inC"]
            a, b = H._shared_mean(s["D"], sh), H._shared_mean(h["D"], sh)
            diff.append({**head, "source": k, "quantity": "F (human value inflated by few targets)", "level": "", "model": a[0], "human": b[0], "difference": a[0] - b[0], **interval((a - b)[1:])})
    for r in diff:
        if r["quantity"].startswith("share of level within") and r["level"] == LEV[2]:
            r["reading"] = "amplify" if r["lo"] > 0 else "dampen" if r["hi"] < 0 else "unresolved"
    return summ, genre, cells, levels, diff


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {a.out}")
    if a.smoke and a.out == OUT:
        raise ValueError("--smoke needs its own --out")
    t0, info = time.time(), E13.amendment_info()
    L = M.load_labels("new")
    labelled = np.array([bool(L.cats[m]) for m in L.catalog])
    a.out.mkdir(parents=True)
    sys.stdout = tee = E10.Tee(a.out / "console_output.log")
    print("amendment", info, "\nDESCRIPTIVE: no reranking, no decision rule")
    parts, counts = [], {}
    for b in A.BACKBONES:
        st = M.Study(b, L, {}, ("all", M.NEAR), a.smoke)
        counts[b] = st.counts
        for sub in st.sets:
            turns = st.turns(sub)
            rows = [t.rows[: A.K] for t in turns]
            name = b if sub == "all" else f"{b} without near-flat turns"
            parts.append(analyse(name, turns, rows, L.S, labelled, 100 if a.smoke else REPS))
            v = sum(A.fold_vector([t], A.run_lists([t], L.S, "ratio", 1.0, 0.0), L.S, L.S3) for t in turns)
            m = A.summarize(v, L.S, L.S3)
            assert abs(parts[-1][0][0]["F"] - m["F_n5"][0]) < 1e-9 and parts[-1][0][0]["covered"] == m["covered_n5"][0]
            print(f"{name}: {len(turns)} turns, F equals the metric code", flush=True)
    names = ("summary", "by_genre", "by_genre_and_level", "level_shares", "model_minus_human")
    files = {n: pd.DataFrame([r for p in parts for r in p[i]]) for i, n in enumerate(names)}
    for k, v in files.items():
        v.to_csv(a.out / f"{k}.csv", index=False)
    if a.smoke:
        print("smoke finished:", {k: len(v) for k, v in files.items()})
    else:
        pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 500, "display.float_format", "{:.3f}".format)
        print("\nSUMMARY\n", files["summary"].T.to_string())
        for k in names[3:]:
            print(f"\n{k.upper()}\n", files[k].to_string(index=False))
        G = files["by_genre"]
        print("\nD_c BY GENRE\n", G.pivot_table(index="genre", columns=["backbone", "source"], values="D_c", sort=False).to_string())
    T_ = files["level_shares"]
    (a.out / "tables.tex").write_text(E10.tex(T_[~T_.source.str.contains("weights")], {"backbone": "Turns", "source": "Source", "movies": "Movies", "level": "Level", "share": "Share", "lo": "low", "hi": "high",
                                      "catalogue_share": "Catalogue"}, "Popularity-level shares before any reranking (descriptive, development data).", "tab:2313a").replace(">=", r"$\geq$"), encoding="utf-8")
    X.write_manifest(a.out, "23.13a_bias_before_reranking", Path(__file__), {
        "amendment": info, "descriptive": True, "smoke": a.smoke, "split_scored": "validation warm + tune only", "heldout_loaded": False, "test_loaded": False, "reranking_performed": False,
        "label_file_sha256": L.sha256, "bootstrap_seed": SEED_BOOT, "reps": 100 if a.smoke else REPS, "targets": counts,
        "kbrd_inputs_sha256": {k: X.sha256(v) for k, v in KB.KBRD_PATHS.items()}, "deviations": [], "runtime_s": round(time.time() - t0, 1)})
    print(f"runtime {time.time() - t0:.0f} s, output {a.out}")
    tee.flush()


if __name__ == "__main__":
    main()
