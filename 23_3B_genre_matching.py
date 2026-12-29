#!/usr/bin/env python
"""Phase 3B, item 5: MovieLens genre labels under docs/GENRE_MATCHING_RULE.md. No reranking, no F.

Coverage in Top-500 pools and backbone Top-10 uses warm + tune validation turns only. Everything is written
to the git-ignored folder results_revised_23/phase_3B_local/.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from revised_faircrs import ablation_2310 as A, data, groups
from revised_faircrs import experiment as X
from revised_faircrs import genre_match_3b as M
from revised_faircrs.metrics import W

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "phase_3B_local"
EXT = ROOT / "external_validation"
RULE = "docs/GENRE_MATCHING_RULE.md"
SEED = 2313
LEV = ["{0-1}", "{2-5}", "{>=6}"]
DECADE, DNAME = [0, 1969, 1979, 1989, 1999, 2009, 2030], ["before 1970", "1970s", "1980s", "1990s", "2000s", "2010 on"]


def catalogue():
    ref = pd.read_csv(EXT / "redial_reference/movies_with_mentions.csv", usecols=["movieId", "movieName"])
    ids = json.loads((ROOT / "data/dataset/redial/nltk/movie_ids.json").read_text())
    uni = pd.read_csv(ROOT / "results_category_audit/experiment_21_15/unified_movie_entity_mapping.csv")
    num = uni.external_numeric_id.notna()
    assert ids == uni.movie_entity_id.tolist() and len(ref) == len(ids) == 6924 and (uni.external_numeric_id[num] == ref.movieId[num]).all()
    d = pd.DataFrame({"movie": ids, "redial_id": ref.movieId})
    ty = [M.split_year(s) for s in ref.movieName]
    d["redial_title"], d["redial_year"] = [t for t, _ in ty], pd.array([y for _, y in ty], dtype="Int64")
    d["key"] = [M.normalise(t) for t in d.redial_title]
    for i in np.flatnonzero(d.redial_year.isna()):                       # Section 3, step 2
        m = pd.Series([str(uni.uri_local_name[i])]).str.extract(r"^(.*?)\s*\(((?:18|19|20)\d\d)[^)]*\)$").iloc[0]
        if isinstance(m[0], str) and M.normalise(M.unquote(m[0])) == d.key[i]:
            d.loc[i, "redial_year"] = int(m[1])
    return d


def coverage(d, col, S, turns):
    f = np.zeros(len(S.catalog), bool)
    f[[S.row_of[m] for m in d.movie[d[col]]]] = True
    out = []
    for b, T in turns.items():
        P = np.stack([t.rows for t in T])
        for place, R in (("Top-500", P), ("Top-10", P[:, :10])):
            for lv in ("all", 0, 1, 2):
                m = np.ones(R.shape, bool) if lv == "all" else S.level[R] == lv
                ww = np.broadcast_to(W, R.shape) if place == "Top-10" else None
                out.append({"labels": col, "backbone": b, "place": place, "level": lv if lv == "all" else LEV[lv], "slot_share": f[R][m].mean(),
                            "exposure_share": np.nan if ww is None else (ww * f[R])[m].sum() / ww[m].sum(), "distinct_movies": len(np.unique(R[m])), "distinct_share": f[np.unique(R[m])].mean()})
    return out


def bias(d, col):
    y = d[d.redial_year.notna()]
    a, c = y.redial_year[y[col]].astype(int), y.redial_year[~y[col]].astype(int)
    v = lambda t: float(np.sqrt(stats.chi2_contingency(t)[0] / t.values.sum()))
    yl = pd.crosstab(y.level, y[col])
    return {"labels": col, "movies": int(d[col].sum()), "share": d[col].mean(), **{f"share_L{p + 1}": d[col][d.level == p].mean() for p in range(3)}, "cramers_v_level": v(pd.crosstab(d.level, d[col])),
            **{f"share_L{p + 1}_year_known": y[col][y.level == p].mean() for p in range(3)}, "cramers_v_level_year_known": v(yl), "cramers_v_decade": v(pd.crosstab(y.decade, y[col])),
            "median_year_labelled": a.median(), "median_year_unlabelled": c.median(), "mean_train_freq_labelled": d.freq[d[col]].mean(), "mean_train_freq_unlabelled": d.freq[~d[col]].mean()}


def structure(cat, freq, cats, name):
    rows = []
    for n in (5, 3):
        S = groups.build_structure(cat, freq, cats, "S3", n)
        every = sorted({g for v in cats.values() for g in v})
        for g in every:
            M_ = [S.all_cells_M.get((g, p), 0) for p in range(3)]
            ok = g in S.P
            sh = {p: S.m[S.cells.index((g, p))] if ok and p in S.P[g] else np.nan for p in range(3)}
            rows.append({"labels": name, "n_min": n, "genre": g, **{f"M_L{p + 1}": M_[p] for p in range(3)}, "supported_levels": sum(x >= n for x in M_), "comparable": ok,
                         **{f"m_L{p + 1}": sh[p] for p in range(3)}, "categories": len(S.categories), "cells": S.n_cells, "movies_in_comparable_cells": int((S.B.sum(1) > 0).sum())})
    return rows


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if git("status", "--porcelain", "--", RULE):
        raise RuntimeError("the matching rule differs from its committed version")
    t0 = time.time()
    S, _ = A.load_structures()
    cat, freq, old = groups.load_catalog(data.PATHS["catalog"], data.PATHS["profiles"])
    d = catalogue()
    d["level"], d["freq"] = [int(S.level[S.row_of[m]]) for m in d.movie], [freq[m] for m in d.movie]
    d["decade"] = pd.cut(d.redial_year.astype(float), DECADE, labels=DNAME).astype(object).fillna("no year")
    d["old"] = [bool(old[m]) for m in d.movie]
    ml = pd.read_csv(EXT / "movielens_32m/movies.csv")
    ix = M.Index()
    for i, t in zip(ml.movieId, ml.title):
        ix.add(int(i), *M.movielens_titles(t))
    keys = [(m, k, None if pd.isna(y) else int(y)) for m, k, y in zip(d.movie, d.key, d.redial_year)]
    R = M.match_all(keys, [ix])
    G = {int(i): M.clean_genres(g) for i, g in zip(ml.movieId, ml.genres)}
    title = dict(zip(ml.movieId, ml.title))
    d["step"], d["ml_id"] = [r["step"] for r in R], pd.array([r["source_id"] for r in R], dtype="Int64")
    d["n_candidates"], d["candidates"] = [len(r["candidates"]) for r in R], [" ; ".join(title[c] for c in r["candidates"][:6]) for r in R]
    d["genres"] = ["" if pd.isna(i) else "|".join(G[int(i)]) for i in d.ml_id]
    d["new"] = d.genres != ""
    turns = {b: A.load_turns(b, S) for b in A.BACKBONES}
    cov = pd.DataFrame(coverage(d, "new", S, turns) + coverage(d, "old", S, turns))
    g = cov[(cov.labels == "new") & (cov.place == "Top-10") & (cov.level == "all")].set_index("backbone").exposure_share
    gate = {"top10_exposure": g.to_dict(), "catalogue": d.new.mean(), "passed": bool((g >= 0.80).all() and d.new.mean() >= 0.60)}
    print("GATE", json.dumps(gate), flush=True)
    OUT.mkdir(parents=True)
    save = lambda n, x: pd.DataFrame(x).to_csv(OUT / f"{n}.csv", index=False)
    man = lambda **k: X.write_manifest(OUT, "phase_3B_movielens_matching", Path(__file__), {
        "rule": {"commit": git("log", "-1", "--format=%H", "--", RULE), "sha256": X.sha256(ROOT / RULE)}, "gate": gate, "seed": SEED, "split_scored": "validation warm + tune only", "heldout_loaded": False,
        "test_loaded": False, "module_sha256": X.sha256(ROOT / "revised_faircrs/genre_match_3b.py"), "sources": {f: X.sha256(EXT / f) for f in ("movielens_32m/movies.csv", "imdb/title.basics.tsv.gz")}, **k})
    save("matched_labels_movielens", d.drop(columns=["key"])); save("coverage_top500_top10", cov)
    steps = pd.crosstab(d.step, d.level).rename(columns=dict(enumerate(LEV)))
    steps["all"], steps["with_genre"] = steps.sum(axis=1), d.groupby("step").new.sum()
    save("by_step", steps.reset_index())
    print(steps, cov[cov.labels == "new"].to_string(), sep="\n")
    if not gate["passed"]:
        man(stopped_at_gate=True)
        print("GATE FAILED: stopped, rule not changed")
        return
    dec = d.groupby("decade")[["old", "new"]].agg(["size", "sum", "mean"]); dec.columns = ["_".join(c) for c in dec.columns]
    save("by_decade", dec.reset_index()); B = pd.DataFrame([bias(d, "old"), bias(d, "new")]); save("bias_old_new", B)
    new = {m: ([] if g_ == "" else g_.split("|")) for m, g_ in zip(d.movie, d.genres)}
    ST = pd.DataFrame(structure(cat, freq, new, "new") + structure(cat, freq, old, "old")); save("group_sizes", ST)
    print(dec, B.T, ST[(ST.labels == "new")].to_string(), sep="\n")

    # ---- checks
    chk = {}
    mm = pd.read_csv(EXT / "redial_reference/movies_merged.csv"); mm = mm[mm.databaseId >= 0].set_index("databaseId").movielensId
    d["redial_ml_id"] = d.redial_id.map(mm)
    p = d[d.ml_id.notna() & (d.redial_ml_id >= 0)]
    chk["redial_ml_id"] = {"both": len(p), "same": int((p.ml_id == p.redial_ml_id).sum()), "redial_only": int((d.ml_id.isna() & (d.redial_ml_id >= 0)).sum()), "new_only": int((d.ml_id.notna() & ~(d.redial_ml_id >= 0)).sum())}
    save("disagree_with_redial_id", p[p.ml_id != p.redial_ml_id][["redial_title", "redial_year", "step", "ml_id", "redial_ml_id"]].assign(ours=lambda x: x.ml_id.map(title), redials=lambda x: x.redial_ml_id.map(title)))
    iix, rec = M.load_imdb(EXT / "imdb/title.basics.tsv.gz", set(d.key) - {""})
    RI = M.match_all(keys, iix)
    d["imdb_step"], d["imdb_id"] = [r["step"] for r in RI], [r["source_id"] for r in RI]
    links = pd.read_csv(EXT / "movielens_32m/links.csv"); ln = {int(a): f"tt{int(b):07d}" for a, b in zip(links.movieId, links.imdbId)}
    q = d[d.ml_id.notna() & d.imdb_id.notna()]
    same = q.ml_id.map(lambda i: ln[int(i)]) == q.imdb_id
    chk["movielens_imdb_link"] = {"both": len(q), "same_title_id": int(same.sum())}
    chk["imdb_steps"] = d.imdb_step.value_counts().to_dict()
    chk["imdb_labelled_share"] = float(np.mean([i is not None and bool(rec[i]["genres"]) for i in d.imdb_id]))
    nm = {"children": "family"}
    def agree(pairs, name):
        for g_ in [x.lower() for x in M.GENRES]:
            for other, tag in ((g_, ""), *(((nm[g_], " (against family)"),) if g_ in nm else ())):
                a_, b_ = np.array([g_ in x for x, _ in pairs]), np.array([other in y for _, y in pairs])
                n11, n = (a_ & b_).sum(), len(a_); po = (a_ == b_).mean(); pe = a_.mean() * b_.mean() + (1 - a_.mean()) * (1 - b_.mean())
                AG.append({"against": name, "genre": g_ + tag, "movies": n, "movielens": a_.sum(), "other": b_.sum(), "both": n11, "of_movielens_also_other": n11 / a_.sum() if a_.sum() else np.nan,
                           "of_other_also_movielens": n11 / b_.sum() if b_.sum() else np.nan, "kappa": (po - pe) / (1 - pe) if pe < 1 else np.nan})
    AG = []
    low = lambda s: {x.lower() for x in s}
    P_old = [(low(new[m]), set(old[m])) for m in d.movie[d.new & d.old]]
    P_im = [(low(new[m]), low(rec[i]["genres"])) for m, i, s_ in zip(q.movie, q.imdb_id, same) if s_ and new[m] and rec[i]["genres"]]
    agree(P_old, "old labels"); agree(P_im, "IMDb, same title id"); AG = pd.DataFrame(AG); save("agreement_per_genre", AG)
    chk["old_labels"] = {"old": int(d.old.sum()), "also_new": int((d.old & d.new).sum()), "share_at_least_one_genre_in_common": float(np.mean([bool(x & y) for x, y in P_old]))}
    (OUT / "checks.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps(chk, indent=1), AG.to_string(), sep="\n")

    # ---- hand-check sheets
    rng, take = np.random.default_rng(SEED), []
    for p_, n in enumerate((34, 33, 33)):
        L = d[d.new & (d.level == p_)]
        fb, a_ = L[L.step.isin(["B1", "B2"])], L[L.step == "A"]
        k = min(8, len(fb))
        take += [fb.iloc[np.sort(rng.choice(len(fb), k, replace=False))], a_.iloc[np.sort(rng.choice(len(a_), n - k, replace=False))]]
    s = pd.concat(take); s = s.iloc[rng.permutation(len(s))]
    mt = [M.split_year(title[int(i)]) for i in s.ml_id]
    save("hand_check_100", {"no": range(1, len(s) + 1), "redial_title": s.redial_title.values, "redial_year": s.redial_year.values, "matched_title": [t for t, _ in mt], "matched_year": [y for _, y in mt], "genres": s.genres.values,
                            "matching_step": s.step.values, "popularity_level": [LEV[p_] for p_ in s.level], "correct_movie": "", "genres_reasonable": "", "note": "", "movielens_url": [f"https://movielens.org/movies/{i}" for i in s.ml_id],
                            "imdb_url": [f"https://www.imdb.com/title/{ln[int(i)]}/" for i in s.ml_id], "movie_entity_id": s.movie.values})
    F, fs = d[d.redial_year.notna() & ~d.step.isin(["A", "B1", "B2"])], []
    for p_ in range(3):
        L = F[F.level == p_]
        fs.append(L.iloc[np.sort(rng.choice(len(L), min(10, len(L)), replace=False))])
    fs = pd.concat(fs)
    other = lambda k: " ; ".join(title[i] for i in ix.any_year(k)[:6])
    save("failure_sample_30", {"redial_title": fs.redial_title.values, "redial_year": fs.redial_year.values, "popularity_level": [LEV[p_] for p_ in fs.level], "reason": fs.step.values, "candidates": fs.candidates.values,
                               "same_title_other_years": [other(k) for k in fs.key], "imdb_step": fs.imdb_step.values, "note": ""})
    save("strata_sizes", d[d.new].assign(group=lambda x: np.where(x.step == "A", "A", "fallback")).groupby(["level", "group"]).size().rename("movies").reset_index())
    d.drop(columns=["key"]).to_csv(OUT / "matched_labels_movielens.csv", index=False)
    man(stopped_at_gate=False, runtime_s=round(time.time() - t0, 1))
    print(pd.crosstab(s.level, s.step), fs.step.value_counts(), f"runtime {time.time() - t0:.0f} s", sep="\n")


if __name__ == "__main__":
    main()
