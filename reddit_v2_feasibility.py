#!/usr/bin/env python
"""Reddit-v2 feasibility: counts, linking coverage and gates. No training, no lists, no fairness results.

Follows docs/REDDIT_V2_FEASIBILITY_RULES.md. Needs pyarrow, which is not in the project environment.
Prints and saves aggregates only: no post text, user name, thread id or movie-level link. For the test split
only counts and coverage are written; its counts per popularity level are neither printed nor saved.
"""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import unicodedata
from datetime import date
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
import pyarrow as pa

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("genre_match_3b", ROOT / "revised_faircrs/genre_match_3b.py")    # the approved ReDial rule, unchanged
G3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(G3)
RAW, RULES = ROOT / "external_validation/reddit_v2", "docs/REDDIT_V2_FEASIBILITY_RULES.md"
OUT = ROOT / "results_reddit_v2_feasibility"
FILES = {"train": "grpo/grpo_dataset/train", "validation": "sft_dataset/validation", "test": "sft_dataset/test"}
PREFIX, LEV, N_MIN = "Here is the conversation: USER: ", ("{0-1}", "{2-5}", "{>=6}"), 5
PLAIN = {"Good_Movie", "Big_Fan", "Take_Care"}
NOT_NAMES = re.compile(r"\b(song|album|band|tv|television|series|film|movie|novel|game|play|ep|soundtrack|miniseries)\b")
GENRE_WORDS = {"Horror_film": "horror", "Thriller_(genre)": "thrillers?", "Comedy_film": "comedy|comedies", "Romantic_comedy_film": r"romantic comedy|romantic comedies|rom-?coms?", "Science_fiction": "sci-?fi|science fiction",
               "Action_film": "action", "Drama_film": "dramas?", "Documentary_film": "documentary|documentaries", "Animation": "animated|animation", "Fantasy": "fantasy", "Mystery_film": "mystery|mysteries",
               "Western_(genre)": "westerns?", "Musical_film": "musicals?", "Superhero": "superhero|superheroes"}
TOK = re.compile(r"\w+|[^\w\s]")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
digest = lambda s: hashlib.blake2b(s.encode("utf8", "surrogatepass"), digest_size=12).digest()


def first_post(conv: str) -> str:
    """Proxy thread key: the first post, normalised (Section 3)."""
    return " ".join(unicodedata.normalize("NFKC", re.split(r"\s(?:SYSTEM|USER): ", conv, maxsplit=1)[0]).lower().split())


def level(n) -> int:
    return 0 if n <= 1 else 1 if n <= 5 else 2


class DBpedia:
    """Linking with the names on disk (Section 5)."""

    def __init__(self, names, redial, ml):
        self.ml, self.year = ml, collections.defaultdict(lambda: collections.defaultdict(set))
        self.film, labels = collections.defaultdict(set), collections.defaultdict(list)
        movie_names = {n for n, _, _ in redial}
        for n in names:
            text = unquote(n).replace("_", " ")
            q = re.search(r"\s*\(([^()]*)\)$", text)
            title, qual = (text[:q.start()], q[1].lower()) if q else (text, "")
            m = re.fullmatch(r"(\d{4}) (?:.+ )?film", qual)
            if m:
                self.year[G3.normalise(title)][int(m[1])].add(n)
            elif qual == "film":
                self.film[G3.normalise(title)].add(n)
            labels[title].append((n, qual))
        for n, key, y in redial:
            if key and y is not None:
                self.year[key][y].add(n)
        self.names = collections.defaultdict(set)                                                   # E2: first token -> token tuples
        for title, v in labels.items():
            if len(v) == 1 and len(re.findall(r"\w+", title)) >= 2 and " " in title and v[0][0] not in PLAIN | movie_names and not NOT_NAMES.search(v[0][1]):
                t = tuple(TOK.findall(title))
                self.names[t[0]].add(t)

    def link(self, key, y):
        """'linked', 'ambiguous' or 'none' with the name."""
        if not key or y is None:
            return "none", None
        ys = self.year.get(key, {})
        c = set(ys.get(y, ()))
        if len(self.ml.any_year(key)) == 1 and y in self.ml.main.get(key, {}):
            c |= self.film.get(key, set())
        c = c or set(ys.get(y - 1, ())) | set(ys.get(y + 1, ()))
        return ("linked", next(iter(c))) if len(c) == 1 else ("ambiguous" if c else "none", None)

    def has_name(self, text) -> bool:
        t = TOK.findall(text)
        return any(tuple(t[i:i + len(n)]) == n for i, w in enumerate(t) if w in self.names for n in self.names[w])


def title_year(conv, low, title):
    """Year written directly after a dialogue title, if any."""
    for m in re.finditer(re.escape(title.lower()), low):
        y = re.match(r"[\"*_ ]{0,3}[\(\[]?((?:19|20)\d\d)\b", conv[m.end():m.end() + 8]) if len(low) == len(conv) else None
        if y:
            return int(y[1])
    return None


def read(split):
    f = RAW / "A/processed_datasets" / FILES[split] / "data-00000-of-00001.arrow"
    t = pa.ipc.open_stream(pa.memory_map(str(f))).read_all().select(["prompt", "seen_titles", "groundtruth_with_release_year"])
    for b in t.to_batches(4000):
        yield from zip(*(b.column(i).to_pylist() for i in range(3)))


def main():
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    if git("status", "--porcelain", "--", RULES):
        raise RuntimeError("the rules differ from their committed version")
    if OUT.exists():
        raise FileExistsError(OUT)
    e2i = json.loads((ROOT / "data/dataset/redial/nltk/entity2id.json").read_text(encoding="utf-8"))
    uri = {v: k[len("<http://dbpedia.org/resource/"):-1] for k, v in e2i.items() if k.startswith("<http://dbpedia.org/resource/")}
    rd = pd.read_csv(ROOT / "results_revised_23/phase_3B_local/matched_labels_movielens.csv", keep_default_na=False)
    rkey = [(G3.normalise(t), int(float(y)) if y != "" else None) for t, y in zip(rd.redial_title, rd.redial_year.astype(str))]
    redial = [(uri[m], *k) for m, k in zip(rd.movie, rkey) if m in uri]
    in_redial = {k for k in rkey if k[1] is not None}
    ml = pd.read_csv(ROOT / "external_validation/movielens_32m/movies.csv")
    ix = G3.Index()
    for i, t in zip(ml.movieId, ml.title):
        ix.add(int(i), *G3.movielens_titles(t))
    genres = {int(i): G3.clean_genres(g) for i, g in zip(ml.movieId, ml.genres)}
    db = DBpedia(set(uri.values()), redial, ix)
    missing = [n for n in GENRE_WORDS if n not in set(uri.values())]
    gre = re.compile(r"\b(?:" + "|".join(v for k, v in GENRE_WORDS.items() if k not in missing) + r")\b", re.I)

    # ---- one pass over the samples
    D, cache, relaxed = {}, {}, {}
    for s in FILES:
        rows = []
        for prompt, seen, gt in read(s):
            c = prompt[-1]["content"]
            if PREFIX not in c:
                raise ValueError("unexpected prompt template")
            k = digest(c + "\x00" + "\x00".join(seen))                                             # dialogue titles can differ for the same prompt
            if k not in cache:
                conv = c.split(PREFIX, 1)[1]
                low = conv.lower()
                e1 = any(db.link(G3.normalise(t), title_year(conv, low, t))[0] == "linked" for t in seen)
                e1r = False
                for t in seen:
                    n = G3.normalise(t)
                    if n not in relaxed:
                        ys = [y for y, v in ix.main.get(n, {}).items() for _ in v]
                        relaxed[n] = len(ys) == 1 and db.link(n, ys[0])[0] == "linked"
                    e1r = e1r or relaxed[n]
                cache[k] = (digest(first_post(conv)), e1, e1r, db.has_name(conv), bool(gre.search(conv)), bool(seen))
            mv = [(G3.normalise(t), int(y) if re.fullmatch(r"(?:18|19|20)\d\d", str(y)) else None) for t, y in gt]
            sk = {G3.normalise(t) for t in seen}
            rows.append((cache[k], list(dict.fromkeys(mv)), len(mv), sum(m[0] in sk for m in dict.fromkeys(mv))))
        D[s] = rows
        print(s, len(rows), "samples read", flush=True)

    # ---- catalogue, popularity, links
    freq = collections.Counter(m for r in D["train"] for m in r[1])
    cat = sorted(freq, key=lambda m: (m[0], m[1] or 0))
    outside = sorted({m for s in ("validation", "test") for r in D[s] for m in r[1]} - set(cat), key=lambda m: (m[0], m[1] or 0))
    info = {}
    for part in (cat, outside):
        for m, r in zip(part, G3.match_all([(m, *m) for m in part], [ix])):
            g = genres[r["source_id"]] if r["source_id"] is not None else []
            info[m] = {"level": level(freq[m]), "genres": g, "ml": r["step"], "db": db.link(*m)[0], "redial": m in in_redial}
    T = {s: {digest_ for digest_ in (r[0][0] for r in D[s])} for s in D}

    counts, cov = [], []
    for s in D:
        others = set().union(*(T[o] for o in T if o != s))
        rec = [m for r in D[s] for m in r[1]]
        counts.append({"split": s, "samples": len(D[s]), "threads_proxy": len(T[s]), "independent_threads_proxy": len(T[s] - others), "threads_shared_with_other_splits": len(T[s] & others),
                       "samples_in_independent_threads": sum(r[0][0] not in others for r in D[s]), "unique_movies_recommended": len(set(rec)), "human_recommendations": len(rec), "recommendations_outside_catalogue": sum(m not in freq for m in rec),
                       "already_mentioned_in_dialogue": sum(r[3] for r in D[s]), "listed_twice_in_one_answer": sum(r[2] - len(r[1]) for r in D[s]), "recommendations_without_year": sum(m[1] is None for m in rec),
                       "samples_without_dialogue_movie": sum(not r[0][5] for r in D[s])})
    pair = {f"{a} and {b}": len(T[a] & T[b]) for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))}

    def coverage(name, ms, test=False):
        for lv in ("all",) if test else ("all", 0, 1, 2):                                          # test rates per level beside the overall rates would reveal its popularity shares
            x = [info[m] for m in ms if lv == "all" or info[m]["level"] == lv]
            for grp, y in (("all movies", x), ("outside ReDial", [i for i in x if not i["redial"]])):
                q = {"set": name, "level": lv if lv == "all" else LEV[lv], "movies": grp, "n": len(y), "genre": np.mean([bool(i["genres"]) for i in y]), "dbpedia": np.mean([i["db"] == "linked" for i in y]), "dbpedia_ambiguous": np.mean([i["db"] == "ambiguous" for i in y])}
                if test and (lv != "all" or grp != "all movies"):
                    q["n"] = np.nan                                                                # would reveal popularity shares of the test split
                cov.append(q)
    coverage("catalogue", cat)
    for s in D:
        coverage(f"recommendations, {s}", [m for r in D[s] for m in r[1]], s == "test")
    counts, cov = pd.DataFrame(counts), pd.DataFrame(cov)
    ent = pd.DataFrame([{"split": s, "E1": np.mean([r[0][1] for r in D[s]]), "E1_or_E2": np.mean([r[0][1] or r[0][3] for r in D[s]]), "E1_E2_or_E3": np.mean([r[0][1] or r[0][3] or r[0][4] for r in D[s]]),
                         "info_relaxed_E1": np.mean([r[0][1] or r[0][2] for r in D[s]]), "info_relaxed_E1_E2_or_E3": np.mean([any(r[0][1:5]) for r in D[s]])} for s in D])
    size = collections.Counter((g, info[m]["level"]) for m in cat for g in info[m]["genres"])
    grp = pd.DataFrame([{"genre": g, **{LEV[p]: size[g, p] for p in range(3)}, "levels_with_5": sum(size[g, p] >= N_MIN for p in range(3))} for g in G3.GENRES])
    cat_counts = {"movies": len(cat), "without_year": sum(m[1] is None for m in cat), "outside_redial": sum(not info[m]["redial"] for m in cat), "per_level": {LEV[p]: sum(info[m]["level"] == p for m in cat) for p in range(3)},
                  "movielens_step": dict(collections.Counter(info[m]["ml"] for m in cat)), "threads_shared": pair, "genre_words_without_name": missing}

    C, V = counts.set_index("split"), cov[(cov.movies == "all movies")].set_index(["set", "level"]).genre
    g2 = {s: V[f"recommendations, {s}", "all"] for s in D}
    g2b = {s: {l: V[f"recommendations, {s}", l] for l in LEV} for s in D if s != "test"}
    g2b["test"] = {"lowest": min(np.mean([bool(info[m]["genres"]) for r in D["test"] for m in r[1] if info[m]["level"] == p]) for p in range(3))}      # only the lowest level is written
    e = ent.set_index("split").E1_E2_or_E3
    ok = lambda b: "PASS" if b else "FAIL"
    gates = pd.DataFrame([
        ("1 independent threads (proxy)", f"validation {C.independent_threads_proxy['validation']}, test {C.independent_threads_proxy['test']}", ok(min(C.independent_threads_proxy[["validation", "test"]]) >= 1000)),
        ("2a genre, recommendations >= 80 %", ", ".join(f"{s} {v:.1%}" for s, v in g2.items()), ok(min(g2.values()) >= .8)),
        ("2b genre, each level >= 60 %", "; ".join(f"{s} {'lowest level ' if s == 'test' else ''}" + "/".join(f"{x:.1%}" for x in v.values()) for s, v in g2b.items()), ok(min(x for v in g2b.values() for x in v.values()) >= .6)),
        ("3 dialogue entity >= 80 %", ", ".join(f"{s} {v:.1%}" for s, v in e.items()), ok(e.min() >= .8)),
        ("4 genres with >= 5 movies in two levels", str(int((grp.levels_with_5 >= 2).sum())), ok((grp.levels_with_5 >= 2).sum() >= 10))], columns=["gate", "value", "result"])
    OUT.mkdir()
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_colwidth", 140)
    for n, d in {"gates": gates, "counts": counts, "linking_coverage": cov, "dialogue_entities": ent, "genre_group_sizes": grp}.items():
        d.to_csv(OUT / f"{n}.csv", index=False)
        print(f"\n{n.upper()}\n", (d.T if n == "counts" else d.round(4)).to_string())
    print("\nCATALOGUE", json.dumps(cat_counts, indent=1))
    d = RAW / "downloads"
    (OUT / "manifest.json").write_text(json.dumps({
        "rules": {"commit": git("log", "-1", "--format=%H", "--", RULES), "sha256": sha(ROOT / RULES)}, "script_sha256": sha(__file__), "run_date": str(date.today()), "download_date": "2026-12-30",
        "sources": {"A_processed_datasets.zip": {"link": "https://drive.google.com/file/d/11tOfUMlVOylkkcnwPqGM_0IuiIeHjLle", "from": "https://github.com/yaochenzhu/Rank-GRPO", "sha256": sha(d / "A_processed_datasets.zip")},
                    "C_data.zip": {"link": "https://drive.google.com/file/d/1PLxHu-claqgI_yPm1zQHG97mHob7xmUz", "from": "https://github.com/yaochenzhu/CRAG", "sha256": sha(d / "C_data.zip"), "used_in_counts": False}},
        "licence": "unclear: no licence in either repository; the Hugging Face Apache-2.0 tag is not relied on; original authors state research use only", "catalogue": cat_counts,
        "training_performed": False, "recommendation_lists": False, "fairness_results": False, "redial_test_split_accessed": False, "test_popularity_shares": "not computed for output"}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
