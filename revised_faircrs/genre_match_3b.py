"""Phase 3B: title + year matching, exactly as in docs/GENRE_MATCHING_RULE.md. No fairness code."""
from __future__ import annotations

import gzip
import re
import unicodedata
from collections import defaultdict
from urllib.parse import unquote

GENRES = ("Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir",
          "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western")
ARTICLES = ("The", "A", "An", "Le", "La", "Les", "L'", "Un", "Une", "Il", "Lo", "I", "Gli", "El", "Los", "Las", "Der", "Die", "Das",
            "Den", "Det", "Ein", "Eine", "O", "Os", "As")
_ART = re.compile(r"^(.*), (" + "|".join(ARTICLES) + r")$", re.I)
_YEAR = re.compile(r"^(.*?)\s*\((\d{4})\)\s*$", re.S)
IMDB_STEPS = (("movie",), ("tvMovie", "video"), ("tvMiniSeries", "tvSeries", "tvSpecial", "short"))


def split_year(s: str):
    """(title, year or None); the year is a final (YYYY)."""
    s = re.sub(r"\s+", " ", unquote(s)).strip()
    m = _YEAR.match(s)
    return (m.group(1), int(m.group(2))) if m else (s, None)


def normalise(t: str) -> str:
    """Section 2, step 3."""
    t = "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c)).lower().replace("&", " and ")
    return re.sub(r"[\W_]+", " ", re.sub("['\u2019\u2018`]", "", t)).strip()


def front_article(t: str) -> str:
    m = _ART.match(t.strip())
    return t.strip() if not m else m.group(2) + ("" if m.group(2).endswith("'") else " ") + m.group(1)


def movielens_titles(raw: str):
    """(main, [bracketed alternatives], year) of a MovieLens title, normalised."""
    t, y = split_year(raw)
    alts = []
    while (m := re.match(r"^(.+?)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)\s*$", t)):
        alts.append(re.sub(r"^a\.?k\.?a\.?:?\s*", "", m.group(2).strip(), flags=re.I))
        t = m.group(1)
    main = normalise(front_article(t))
    return main, sorted({normalise(front_article(a)) for a in alts} - {main, ""}), y


class Index:
    """title -> year -> source ids, for main and alternative titles."""

    def __init__(self):
        self.main, self.alt = (defaultdict(lambda: defaultdict(set)) for _ in range(2))

    def add(self, sid, main, alts, year):
        if year is None:
            return
        if main:
            self.main[main][year].add(sid)
        for a in alts:
            self.alt[a][year].add(sid)

    def lookup(self, title: str, year: int, exact_only: bool = False):
        """(tier, [ids]): A, B1, B2, 'ambiguous' or 'none' (Sections 4-5)."""
        ys = self.main.get(title, {})
        steps = [("A", set(ys.get(year, ())))]
        if not exact_only:
            steps.append(("B1", set(ys.get(year - 1, ())) | set(ys.get(year + 1, ()))))
        steps.append(("B2", set(self.alt.get(title, {}).get(year, ()))))
        for tier, c in steps:
            if c:
                return (tier, sorted(c)) if len(c) == 1 else ("ambiguous", sorted(c))
        return "none", []

    def any_year(self, title: str):
        return sorted({i for ids in self.main.get(title, {}).values() for i in ids})


def match_all(catalogue, indexes) -> list:
    """catalogue: [(movie, normalised title, year or None)]; indexes: list of Index, tried in order.

    Returns dicts movie, step, source_id, candidates. The third index allows the exact year only.
    """
    out = []
    for movie, t, y in catalogue:
        r = {"movie": movie, "step": "none", "source_id": None, "candidates": []}
        if not t:
            r["step"] = "empty_title"
        elif y is None:
            c = sorted({i for ix in indexes for i in ix.any_year(t)})
            r.update(step="C_unique_no_year" if len(c) == 1 else "no_year", candidates=c)
        else:
            for k, ix in enumerate(indexes):
                tier, c = ix.lookup(t, y, exact_only=k == 2)
                if tier != "none":
                    r.update(step=tier, candidates=c, source_id=c[0] if tier != "ambiguous" else None)
                    break
        out.append(r)
    key, by = {m: (t, y) for m, t, y in catalogue}, defaultdict(list)
    for r in out:
        if r["source_id"] is not None:
            by[r["source_id"]].append(r)
    for rs in by.values():                                   # two catalogue movies, one source record
        if len({key[r["movie"]] for r in rs}) > 1:
            for r in rs:
                if r["step"] != "A":
                    r.update(step="dropped_duplicate", source_id=None)
    return out


def clean_genres(raw: str) -> list:
    """The 18 final genres present in a MovieLens genre string."""
    return [g for g in str(raw).split("|") if g in GENRES]


def load_imdb(path, wanted: set):
    """Indexes per type step and {tconst: record}, keeping only titles that occur in the catalogue."""
    ix, rec = [Index() for _ in IMDB_STEPS], {}
    step = {t: k for k, ts in enumerate(IMDB_STEPS) for t in ts}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        next(f)
        for line in f:
            c = line.rstrip("\r\n").split("\t")
            k = step.get(c[1])
            if k is None or c[4] == "1" or not c[5].isdigit():
                continue
            a = normalise(c[2]); b = a if c[3] == c[2] else normalise(c[3])
            if a not in wanted and b not in wanted:
                continue
            ix[k].add(c[0], a, [b] if b != a else [], int(c[5]))
            rec[c[0]] = {"title": c[2], "year": int(c[5]), "type": c[1], "genres": [] if c[8] == r"\N" else c[8].split(",")}
    return ix, rec


# ----------------------------------------------------------------------------- hand check (fixed before it was filled in)
LEVEL_PASS = {"{0-1}": 31, "{2-5}": 30, "{>=6}": 30}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple:
    p, d = k / n, 1 + z * z / n
    h = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return (p + z * z / (2 * n) - h) / d, (p + z * z / (2 * n) + h) / d


def score_hand_check(df, sizes: dict, draws: int = 20000, seed: int = 2313) -> dict:
    """Score the 100 checked matches.

    df: columns popularity_level, matching_step, correct_movie, note. "unsure" is not correct.
    sizes: {(level, "A" or "fallback"): labelled matches}. B1 and B2 form one group per level, because
    not every level has both in the sample. pass_mark: >= 95 correct and 31/30/30 per level.
    discuss: fewer than 95 rows are both correct and free of "wrong year" in the note.
    """
    import numpy as np
    ans = df.correct_movie.fillna("").astype(str).str.strip().str.lower()
    if len(df) != 100 or not ans.isin(["yes", "no", "unsure"]).all():
        raise ValueError("need 100 rows answered yes, no or unsure")
    ok = ans == "yes"
    wrong = df.note.fillna("").astype(str).str.contains(r"wrong\s+year", case=False, regex=True)
    grp = df.matching_step.map(lambda s: "A" if s == "A" else "fallback")
    lev = {v: (int(ok[df.popularity_level == v].sum()), int((df.popularity_level == v).sum())) for v in LEVEL_PASS}
    rng, total, est, sim = np.random.default_rng(seed), sum(sizes.values()), 0.0, 0.0
    for (v, g), n in sorted(sizes.items()):
        m = (df.popularity_level == v) & (grp == g)
        k, c = int(ok[m].sum()), int(m.sum())
        if not c:
            raise ValueError(f"no checked match in {v} {g}")
        est, sim = est + n / total * k / c, sim + n / total * rng.beta(k + 0.5, c - k + 0.5, draws)
    clean = int((ok & ~wrong).sum())
    return {"correct": int(ok.sum()), "unsure": int((ans == "unsure").sum()), "wilson": wilson(int(ok.sum()), 100),
            "by_level": {v: {"correct": k, "checked": n, "wilson": wilson(k, n)} for v, (k, n) in lev.items()},
            "weighted": est, "weighted_interval": tuple(np.percentile(sim, [2.5, 97.5])), "wrong_year": int(wrong.sum()), "correct_without_wrong_year": clean,
            "pass_mark": bool(ok.sum() >= 95 and all(lev[v][0] >= LEVEL_PASS[v] for v in LEVEL_PASS)), "discuss": clean < 95}
