#!/usr/bin/env python
"""INSPIRED feasibility: counts, linking coverage and gates. No training, no lists, no model results.

Follows docs/INSPIRED_FEASIBILITY_RULES.md. The DBpedia rule is imported unchanged from reddit_v2_feasibility.py
(which needs pyarrow, not in the project environment). Prints and saves aggregates only: no dialogue text,
worker data or movie-level link.
"""
from __future__ import annotations

import collections
import importlib.util
import json
import re
import subprocess
from datetime import date
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("reddit_v2_feasibility", ROOT / "reddit_v2_feasibility.py")
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
G3, LEV, N_MIN, level = F.G3, F.LEV, F.N_MIN, F.level
RAW, RULES, OUT = ROOT / "external_validation/inspired", "docs/INSPIRED_FEASIBILITY_RULES.md", ROOT / "results_inspired_feasibility"
FILES, N_FOLDS, SEED = ("train.tsv", "dev.tsv", "test.tsv", "movie_database.tsv"), 5, 2310


def parse_movies(field: str) -> list:
    """[(title, year or None)] of one `movies` field."""
    out = []
    for part in filter(None, (p.strip() for p in field.split(";"))):
        m = re.fullmatch(r"(.*?)\s*\(([^()]*)\)?", part)
        y = re.findall(r"\b(?:18|19|20)\d\d\b", m[2]) if m else []
        out.append((m[1] if m else part, int(y[0]) if len(y) == 1 else None))
    return out


def resolve(dialog, database, source) -> list:
    """Turns of one dialogue: dict(speaker, text, movies {(key, year)}, people). dialog: [(speaker, text, movies, people)]."""
    turns = []
    for sp, text, mv, people in dialog:
        if not turns or turns[-1]["speaker"] != sp:
            turns.append({"speaker": sp, "text": "", "movies": [], "people": []})
        t = turns[-1]
        t["text"] += " " + text
        t["people"] += [p.strip() for p in people.split(";") if p.strip()]
        for title, y in parse_movies(mv):
            key, src = G3.normalise(title), "annotation"
            if y is None:
                y, src = F.title_year(text, text.lower(), title) if title else None, "text"
            if y is None:
                ys = database.get(key, [])
                y, src = (ys[0], "database") if len(ys) == 1 else (None, "missing")
            source[src] += 1
            t["movies"].append((key, y))
    years = collections.defaultdict(set)
    for t in turns:
        for k, y in t["movies"]:
            if y is not None:
                years[k].add(y)
    for t in turns:
        t["movies"] = list(dict.fromkeys((k, next(iter(years[k])) if y is None and len(years[k]) == 1 else y) for k, y in t["movies"] if k))
    return turns


def recommendation_turns(turns) -> list:
    """(movies, already mentioned flags, context turns) per Recommender turn after the first turn that names a movie."""
    out, seen = [], set()
    for i, t in enumerate(turns):
        if i and t["speaker"] == "RECOMMENDER" and t["movies"]:
            out.append((t["movies"], [m in seen or (m[1] is None or (m[0], None) in seen) and any(m[0] == s[0] for s in seen) for m in t["movies"]], turns[:i]))
        seen |= set(t["movies"])
    return out


def folds(ids) -> dict:
    ids = np.array(sorted(ids))
    np.random.default_rng(SEED).shuffle(ids)
    return {d: f for f, part in enumerate(np.array_split(ids, N_FOLDS)) for d in part}


def main():
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if git("status", "--porcelain", "--", RULES):
        raise RuntimeError("the rules differ from their committed version")
    if OUT.exists():
        raise FileExistsError(OUT)
    # ---- reference data, as in reddit_v2_feasibility.main
    e2i = json.loads((ROOT / "data/dataset/redial/nltk/entity2id.json").read_text(encoding="utf-8"))
    uri = {v: k[len("<http://dbpedia.org/resource/"):-1] for k, v in e2i.items() if k.startswith("<http://dbpedia.org/resource/")}
    rd = pd.read_csv(ROOT / "results_revised_23/phase_3B_local/matched_labels_movielens.csv", keep_default_na=False)
    rkey = [(G3.normalise(t), int(float(y)) if y != "" else None) for t, y in zip(rd.redial_title, rd.redial_year.astype(str))]
    in_redial = {k for k in rkey if k[1] is not None}
    ml = pd.read_csv(ROOT / "external_validation/movielens_32m/movies.csv")
    ix = G3.Index()
    for i, t in zip(ml.movieId, ml.title):
        ix.add(int(i), *G3.movielens_titles(t))
    genres = {int(i): G3.clean_genres(g) for i, g in zip(ml.movieId, ml.genres)}
    names = set(uri.values())
    db = F.DBpedia(names, [(uri[m], *k) for m, k in zip(rd.movie, rkey) if m in uri], ix)
    gre = re.compile(r"\b(?:" + "|".join(v for k, v in F.GENRE_WORDS.items() if k in names) + r")\b", re.I)

    # ---- dialogues
    read = lambda f: pd.read_csv(RAW / f, sep="\t", dtype=str, keep_default_na=False)
    mdb, database = read("movie_database.tsv"), collections.defaultdict(list)
    for t, y in zip(mdb.title, mdb.year):
        if re.fullmatch(r"(?:18|19|20)\d\d", y):
            database[G3.normalise(t)].append(int(y))
    raw = pd.concat([read(f) for f in FILES[:3]])
    source, D = collections.Counter(), {}
    for d, g in raw.groupby("dialog_id", sort=False):
        D[d] = resolve(list(zip(g.speaker, g.text, g.movies, g.people_names)), database, source)
    fold = folds(D)
    T = [(d, *r) for d, turns in D.items() for r in recommendation_turns(turns)]
    cat = sorted({m for turns in D.values() for t in turns for m in t["movies"]}, key=lambda m: (m[0], m[1] or 0))
    info = {}
    for m, r in zip(cat, G3.match_all([(m, *m) for m in cat], [ix])):
        info[m] = {"genres": genres[r["source_id"]] if r["source_id"] is not None else [], "step": r["step"], "db": db.link(*m)[0], "redial": m in in_redial}

    # ---- popularity from the four training folds only
    freq = [collections.Counter(m for d, mv, _, _ in T if fold[d] != f for m in mv) for f in range(N_FOLDS)]
    R = pd.DataFrame([{"dialogue": d, "fold": fold[d], "mentioned": o, "level": level(freq[fold[d]][m]), "genre": bool(info[m]["genres"]), "db": info[m]["db"] == "linked", "redial": info[m]["redial"], "unseen": freq[fold[d]][m] == 0}
                      for d, mv, old, _ in T for m, o in zip(mv, old)])
    N = R[~R.mentioned]

    def entity(ctx):
        text = " ".join(t["text"] for t in ctx)
        e1 = any(db.link(*m)[0] == "linked" for t in ctx for m in t["movies"])
        tok = [tuple(F.TOK.findall(p)) for t in ctx for p in t["people"]]
        e2 = any(p and p in db.names.get(p[0], ()) for p in tok) or db.has_name(text)
        return e1, e2, bool(gre.search(text)), any(t["movies"] for t in ctx)
    E = pd.DataFrame([(fold[d], *entity(c)) for d, _, _, c in T], columns=["fold", "E1", "E2", "E3", "any_movie_named"])
    E["E1_or_E2"], E["E1_E2_or_E3"] = E.E1 | E.E2, E.E1 | E.E2 | E.E3

    size = [collections.Counter((g, level(freq[f][m])) for m in cat for g in info[m]["genres"]) for f in range(N_FOLDS)]
    grp = pd.DataFrame([{"fold": f + 1, "genre": g, **{LEV[p]: size[f][g, p] for p in range(3)}, "levels_with_5": sum(size[f][g, p] >= N_MIN for p in range(3))} for f in range(N_FOLDS) for g in G3.GENRES])
    ok_genres = [int((grp[grp.fold == f + 1].levels_with_5 >= 2).sum()) for f in range(N_FOLDS)]

    cov = []
    for name, x in [("all folds", N)] + [(f"fold {f + 1}", N[N.fold == f]) for f in range(N_FOLDS)]:
        for lv in ("all", 0, 1, 2):
            y = x if lv == "all" else x[x.level == lv]
            cov.append({"evaluation": name, "level": lv if lv == "all" else LEV[lv], "recommendations": len(y), "share": len(y) / len(x), "genre": y.genre.mean(), "dbpedia": y.db.mean(), "in_redial_catalogue": y.redial.mean()})
    cov = pd.DataFrame(cov)
    P = cov[cov.evaluation == "all folds"].set_index("level")
    ent = pd.concat([E.drop(columns="fold").mean().rename("all folds"), *(E[E.fold == f].drop(columns="fold").mean().rename(f"fold {f + 1}") for f in range(N_FOLDS))], axis=1).T.rename_axis("evaluation").reset_index()

    n_rec, n_new, low = R.dialogue.nunique(), N.dialogue.nunique(), P.share[LEV[0]] + P.share[LEV[1]]
    per = [P.genre[l] for l in LEV]
    ok = lambda b: "PASS" if b else "FAIL"
    gates = pd.DataFrame([
        ("a dialogues with a recommendation >= 700", f"{n_rec} ({n_new} without already mentioned movies)", ok(n_rec >= 700)),
        ("b genre >= 80 %, each level >= 60 %", f"{P.genre['all']:.1%}; levels " + " / ".join(f"{v:.1%}" for v in per), ok(P.genre["all"] >= .8 and all(v >= .6 for v in per))),
        ("c dialogue entity >= 80 % of turns", f"{E.E1_E2_or_E3.mean():.1%}", ok(E.E1_E2_or_E3.mean() >= .8)),
        ("d two lower levels >= 10 %", f"{low:.1%}", ok(low >= .1)),
        ("e genres with >= 5 movies in two levels, every fold", " / ".join(map(str, ok_genres)), ok(min(ok_genres) >= 10))], columns=["gate", "value", "result"])

    # ---- training size per fold (all recommendations train the models, as in ReDial)
    rt = [sum(t["speaker"] == "RECOMMENDER" for i, t in enumerate(turns) if i) for turns in D.values()]
    rt = dict(zip(D, rt))
    tr = []
    for f in range(N_FOLDS):
        a, b = sum(n for d, n in rt.items() if fold[d] != f), int((R.fold != f).sum())
        # ReDial logs, KGSF on the GPU: 19.5 min for 45,774 recommender turns, 11.5 min for 26,646 recommendations, batch 128; KBRD on the CPU: 3.0-3.7 min for 26,646
        pre, rec = ceil(a / 128) * 19.5 / ceil(45774 / 128), ceil(b / 128) * 11.5 / ceil(26646 / 128)
        tr.append({"fold": f + 1, "training_dialogues": sum(v != f for v in fold.values()), "recommender_turns": a, "recommendations": b, "kgsf_pretrain_min_per_epoch": pre, "kgsf_rec_min_per_epoch": rec,
                   "kgsf_min_3_plus_9_epochs": 3 * pre + 9 * rec, "kgsf_rec_steps_per_epoch": ceil(b / 128), "kbrd_min_10_epochs_low": 10 * 3.0 * b / 26646, "kbrd_min_10_epochs_high": 10 * 3.7 * b / 26646, "kbrd_steps_per_epoch_batch_4096": ceil(b / 4096)})
    tr = pd.DataFrame(tr)
    counts = {"dialogues": len(D), "dialogues_with_recommendation": n_rec, "dialogues_with_new_recommendation": n_new, "recommendation_turns": len(T), "recommendation_turns_with_new_recommendation": int(sum(not all(o) for _, _, o, _ in T)),
              "human_recommendations": len(R), "already_mentioned_removed": int(R.mentioned.sum()), "human_recommendations_left": len(N), "left_with_training_count_0": int(N.unseen.sum()), "unique_movies_recommended_new": len({m for _, mv, old, _ in T for m, o in zip(mv, old) if not o}),
              "catalogue_movies": len(cat), "catalogue_without_year": sum(m[1] is None for m in cat), "catalogue_with_genre": sum(bool(info[m]["genres"]) for m in cat), "catalogue_with_dbpedia_name": sum(info[m]["db"] == "linked" for m in cat), "catalogue_outside_redial": sum(not info[m]["redial"] for m in cat),
              "catalogue_per_level_by_fold": [[sum(level(freq[f][m]) == p for m in cat) for p in range(3)] for f in range(N_FOLDS)], "year_source": dict(source), "movielens_step": dict(collections.Counter(info[m]["step"] for m in cat))}
    assert len(N) + counts["already_mentioned_removed"] == len(R) and set(R.fold) == set(range(N_FOLDS))

    OUT.mkdir()
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_colwidth", 100, "display.max_rows", 200)
    for n, d in {"gates": gates, "coverage_by_level": cov, "dialogue_entities": ent, "genre_group_sizes": grp, "training_estimate": tr}.items():
        d.to_csv(OUT / f"{n}.csv", index=False)
        print(f"\n{n.upper()}\n", (d.T if n == "training_estimate" else d.round(4)).to_string())
    print("\nCOUNTS", json.dumps(counts, indent=1))
    (OUT / "manifest.json").write_text(json.dumps({
        "rules": {"commit": git("log", "-1", "--format=%H", "--", RULES), "sha256": F.sha(ROOT / RULES)}, "script_sha256": F.sha(__file__), "imported_script_sha256": F.sha(ROOT / "reddit_v2_feasibility.py"), "run_date": str(date.today()),
        "source": {"repository": "https://github.com/sweetpeach/Inspired", "commit": "782d7c1845d11f75d2542809c7f2a51b63ef0304", "download_date": "2026-12-30", "files": {f: {"bytes": (RAW / f).stat().st_size, "sha256": F.sha(RAW / f)} for f in FILES}},
        "licence": "none found in the repository; local research use only, only aggregates are published", "code_from_repository_run": False, "fold_seed": SEED, "catalogue": "titles named in any dialogue, all five folds", "popularity": "human recommendations in the four training folds only",
        "counts": counts, "training_performed": False, "recommendation_lists": False, "model_results": False}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
