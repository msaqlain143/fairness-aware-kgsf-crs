#!/usr/bin/env python
"""Phase 3B, steps 1-2: coverage and bias of the CURRENT genre labels. No matching, no reranking, no F.

Coverage in Top-500 pools and backbone Top-10 uses warm + tune validation turns only.
Run: .venv/Scripts/python.exe 23_3B_genre_label_audit.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from revised_faircrs import ablation_2310 as A, data, groups
from revised_faircrs import experiment as X
from revised_faircrs.metrics import W

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_revised_23" / "audit_3B_genre_labels"
LEV = ["{0-1}", "{2-5}", "{>=6}"]
DECADE = [0, 1969, 1979, 1989, 1999, 2009, 2030]
DNAME = ["before 1970", "1970s", "1980s", "1990s", "2000s", "2010 on"]


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    S, _ = A.load_structures()
    cat, freq, cats = groups.load_catalog(data.PATHS["catalog"], data.PATHS["profiles"])
    ref = pd.read_csv(ROOT / "external_validation/redial_reference/movies_with_mentions.csv", usecols=["movieName", "movieId"])
    ref["movieName"] = ref.movieName.str.replace(r"\s+", " ", regex=True).str.strip()
    ids = json.loads((ROOT / "data/dataset/redial/nltk/movie_ids.json").read_text())
    uni = pd.read_csv(ROOT / "results_category_audit/experiment_21_15/unified_movie_entity_mapping.csv")
    num = uni.external_numeric_id.notna()
    assert ids == uni.movie_entity_id.tolist() and len(ref) == len(ids) and (uni.external_numeric_id[num] == ref.movieId[num]).all()
    d = pd.DataFrame({"movie": ids, "title": ref.movieName, "numeric_id_only": num})
    d["year"] = pd.to_numeric(d.title.str.extract(r"\(((?:18|19|20)\d\d)\)\s*$")[0])
    d["level"] = [int(S.level[S.row_of[m]]) for m in ids]
    d["freq"] = [freq[m] for m in ids]
    d["labelled"] = [bool(cats[m]) for m in ids]
    d["comparable"] = [bool(S.B[S.row_of[m]].any()) for m in ids]
    d["decade"] = pd.cut(d.year, DECADE, labels=DNAME).astype(object).fillna("no year")

    # coverage in pools and lists
    lab = np.zeros(len(cat), bool); lab[[S.row_of[m] for m in d.movie[d.labelled]]] = True
    cmpb = np.zeros(len(cat), bool); cmpb[[S.row_of[m] for m in d.movie[d.comparable]]] = True
    cov = []
    for b in A.BACKBONES:
        T = A.load_turns(b, S)
        P, L = np.stack([t.rows for t in T]), np.stack([t.rows[:10] for t in T])   # pools are in rank order
        for place, R, w in (("Top-500", P, None), ("Top-10", L, W)):
            for lv in ("all", 0, 1, 2):
                m = np.ones(R.shape, bool) if lv == "all" else S.level[R] == lv
                u = np.unique(R[m])
                r = {"backbone": b, "place": place, "level": lv if lv == "all" else LEV[lv], "slots": int(m.sum()), "distinct_movies": len(u),
                     "share_of_all_slots": m.mean(), "labelled_share_slots": lab[R][m].mean(), "labelled_share_distinct": lab[u].mean(), "comparable_share_slots": cmpb[R][m].mean()}
                if w is not None:
                    ww = np.broadcast_to(w, R.shape)
                    r["labelled_share_exposure"] = (ww * lab[R])[m].sum() / ww[m].sum()
                    r["comparable_share_exposure"] = (ww * cmpb[R])[m].sum() / ww[m].sum()
                cov.append(r)
    cov = pd.DataFrame(cov)

    def table(by):
        g = d.groupby(by).labelled
        return pd.DataFrame({"movies": g.size(), "labelled": g.sum(), "labelled_share": g.mean()}).reset_index()
    by_level, by_decade = table("level"), table("decade")
    both = d.pivot_table(index="decade", columns="level", values="labelled", aggfunc=["mean", "size"])
    y = d[d.year.notna()]
    a, c = y.year[y.labelled], y.year[~y.labelled]
    ct, cd = pd.crosstab(d.level, d.labelled), pd.crosstab(y.decade, y.labelled)
    cv = lambda t: float(np.sqrt(stats.chi2_contingency(t)[0] / t.values.sum()))
    pos, neg = d.freq[d.labelled], d.freq[~d.labelled]
    test = {"level_chi2_p": float(stats.chi2_contingency(ct)[1]), "level_cramers_v": cv(ct), "decade_chi2_p": float(stats.chi2_contingency(cd)[1]), "decade_cramers_v": cv(cd),
            "year_mannwhitney_p": float(stats.mannwhitneyu(a, c)[1]), "year_prob_labelled_newer": float(stats.mannwhitneyu(a, c)[0] / len(a) / len(c)),
            "median_year_labelled": float(a.median()), "median_year_unlabelled": float(c.median()), "missing_year_labelled": float(d.year.isna()[d.labelled].mean()),
            "missing_year_unlabelled": float(d.year.isna()[~d.labelled].mean()), "missing_year_total": int(d.year.isna().sum()),
            "mean_train_freq_labelled": float(pos.mean()), "mean_train_freq_unlabelled": float(neg.mean()),
            "numeric_id_only_labelled": int((d.numeric_id_only & d.labelled).sum()), "numeric_id_only": int(d.numeric_id_only.sum())}
    # evidence quality of the identifiers behind the current labels
    im = pd.read_csv(ROOT / "results_category_audit/experiment_21_17E/imdb_official_identifier_matches.csv", encoding="utf-8-sig")
    im = im[im.movie_entity_id.isin(d.movie[d.labelled])].merge(d[["movie", "title", "year"]], left_on="movie_entity_id", right_on="movie")
    im["year_gap_to_redial"] = (pd.to_numeric(im.imdb_start_year, errors="coerce") - im.year).abs()
    n = lambda s: s.str.replace(r"\s*\((?:18|19|20)\d\d\)\s*$", "", regex=True).str.casefold().str.replace(r"[^\w]+", " ", regex=True).str.strip()
    im["title_differs"] = (n(im.title) != n(im.imdb_primary_title)) & (n(im.title) != n(im.imdb_original_title))
    OUT.mkdir(parents=True)
    for k, v in {"coverage_top500_top10": cov, "by_level": by_level, "by_decade": by_decade, "by_decade_and_level": both.reset_index()}.items():
        v.to_csv(OUT / f"{k}.csv", index=False)
    (OUT / "bias_tests.json").write_text(json.dumps(test, indent=1))
    X.write_manifest(OUT, "phase_3B_current_label_audit", Path(__file__), {"split_scored": "validation warm + tune only", "heldout_loaded": False, "test_loaded": False})
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.4f}".format)
    print(by_level, by_decade, both, cov, json.dumps(test, indent=1), sep="\n\n")
    print("\nidentifier rows", len(im), "movies", im.movie.nunique(), "types", im.imdb_title_type.value_counts().to_dict())
    print("year known both", im.year_gap_to_redial.notna().sum(), "gap 0/1/2+", (im.year_gap_to_redial == 0).sum(), (im.year_gap_to_redial == 1).sum(), (im.year_gap_to_redial > 1).sum(), "title differs", im.title_differs.sum())
    print(im[im.year_gap_to_redial > 1][["title", "imdb_primary_title", "imdb_start_year", "imdb_title_type", "imdb_genres"]].head(25).to_string())
    sus = im[im.title_differs | (im.year_gap_to_redial > 1)]
    print("suspect movies", sus.movie.nunique()); print(sus[sus.title_differs][["title", "imdb_primary_title", "imdb_start_year"]].head(25).to_string())


if __name__ == "__main__":
    main()
