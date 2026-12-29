# Genre matching rule (Phase 3B)

**Status: approved on 2026-12-29 and committed before any title was matched to MovieLens or IMDb.** Later changes are logged at the end with their reason. No fairness result may be used to change the rule, and it is not loosened if a gate in Section 7 fails.

## 1. Inputs

- **Catalogue (6,924 movies).** Title and year come from the ReDial title file `external_validation/redial_reference/movies_with_mentions.csv`. Its rows are in the same order as `movie_ids.json`. The script must confirm this: every numeric entity key equals the row's `movieId`. The column `nbMentions` is never read, because it counts all conversations, test included.
- **Primary source: MovieLens 32M** `movies.csv`. It is the only source of the new labels.
- **IMDb** `title.basics.tsv.gz` is matched separately with the same rule, only for agreement and sensitivity checks.
- **The new labels replace the old 568 completely.** The two sets are never merged, because some old labels are wrong. A movie without a new label is unlabelled, even if it had an old one.

## 2. Titles

Applied to both sides, in this order:

1. Decode URL-encoded characters (`%3F` becomes `?`), then remove the final `(YYYY)` and keep it as the year.
2. MovieLens only: split bracketed alternative titles (`(a.k.a. ...)`, `(Original title)`) from the main title; move a trailing article to the front (`Matrix, The` becomes `The Matrix`). Articles: The, A, An, Le, La, Les, L', Un, Une, Il, Lo, I, Gli, El, Los, Las, Der, Die, Das, Den, Det, Ein, Eine, O, Os, As.
3. Unicode NFKD, remove accents, lower case, `&` becomes `and`, delete apostrophes, replace other punctuation by a space, collapse spaces.

Nothing else: no fuzzy matching, no removal of subtitles or leading articles, no conversion of numerals. Titles that become empty stay unlabelled. Source records without a single four-digit year are never candidates.

## 3. Year of a catalogue movie

1. The year in the ReDial title.
2. Otherwise the year in the DBpedia qualifier, such as `(1994 film)`, if the rest of the URI title equals the ReDial title.
3. Otherwise missing.

## 4. Candidates

- **IMDb types.** The steps of Section 5 are run on `movie`; if they give no candidate, on `tvMovie` and `video`; if there is still none, on `tvMiniSeries`, `tvSeries`, `tvSpecial` and `short`, with the exact year only. Adult titles are excluded.
- **Alternative titles.** The main title is tried first. The IMDb original title or the MovieLens bracketed titles are tried only if the main title gives no candidate in any allowed year.

## 5. Decision

| Tier | Condition | Result |
|---|---|---|
| A | Exactly one candidate with the same main title and the **same year** | labelled |
| B1 | No candidate in the same year, exactly one with the same main title within **one year** | labelled |
| B2 | No main-title candidate; exactly one alternative-title candidate in the **same year** | labelled |
| C | Year missing; exactly one candidate with this title over **all** years | **not labelled**; reported separately |
| - | Two or more candidates at the deciding step | ambiguous, not labelled |
| - | No candidate | not labelled |

- **Remakes and same-title films** are separated by year only. Two candidates in the same year are ambiguous, even if their genres agree. Popularity and vote counts are never used to choose, because that would favour popular movies.
- **Missing years.** Tier C stays out of the label set. A name such as `Titanic` or `Home Alone` without a year can mean a film, a remake or a series, and the source may not hold the intended one.
- **Two catalogue movies, one source record.** Both are kept if their normalised title and year are equal (a duplicate in ReDial). Otherwise only the tier A match is kept. If neither is tier A, both are left unlabelled.
- **Matched without a genre** (`\N`, `(no genres listed)`) counts as matched but unlabelled.

## 6. Checks (they never create or change a match)

- **ReDial's own MovieLens id** (`movies_merged.csv`, made by the ReDial authors by matching names to MovieLens): share of MovieLens matches with the same id.
- **IMDb ids in MovieLens `links.csv`:** share of movies matched in both sources that point to the same IMDb title.
- **Existing 568 labels:** agreement per genre. For IMDb this is nearly circular, because those labels came from the same IMDb file. It then tests identity, not genre quality.

## 7. Genres

**Final genres (18), the MovieLens list without `IMAX` and `(no genres listed)`:** Action, Adventure, Animation, Children, Comedy, Crime, Documentary, Drama, Fantasy, Film-Noir, Horror, Musical, Mystery, Romance, Sci-Fi, Thriller, War, Western. A movie is **labelled** if it is matched and has at least one of them. The names are used as they are; no genre is merged or renamed.

**Difference from the current 14 comparable categories** (IMDb names):

| Current | In MovieLens | Reason |
|---|---|---|
| action, adventure, comedy, crime, drama, fantasy, horror, mystery, romance, sci-fi, thriller | same name | 11 categories are shared by name. The sources assign genres separately, and IMDb lists at most three per title |
| family | none; `Children` is the nearest | Different meaning: films made for children, not for family viewing. Not treated as the same category |
| biography, sport | none | MovieLens has no such genre. These films appear under others, mostly Drama |
| - | animation, children, documentary, film-noir, musical, war, western | Exist in MovieLens. Whether each is comparable is decided only by S3 with `n_min = 5` |

## 8. Gates and hand checks

**Coverage gate, checked first.** Continue only if MovieLens labels cover:

- at least **80 % of Top-10 position-discounted exposure on both backbones** (warm + tune turns, frozen backbone lists), and
- at least **60 % of the 6,924 movies**.

If either fails: stop and report. The rule is not loosened.

**Hand check of 100 MovieLens matches, seed 2313.** Drawn from labelled matches: 34 from level `{0-1}`, 33 from `{2-5}`, 33 from `{>=6}`. Up to 8 in each level come from the fallback tiers B1 and B2 (all of them if there are fewer), the rest from tier A.

- **Pass:** at least 95 of 100 are the right movie, **and** at least 90 % in each level (31 of 34, 30 of 33, 30 of 33).
- `genres_reasonable` is reported but is not part of the pass mark.
- Reported: Wilson 95 % interval for the raw share, overall and per level. Also an estimate for all labelled matches, weighted by the size of each level and tier group, with an interval from Jeffreys posteriors per group (20,000 draws, seed 2313).
- IMDb gets the same check only if it is needed as a source.

**Failure sample, not part of the pass mark.** 30 unmatched or ambiguous movies that have a year, 10 per level (all if fewer), seed 2313, with the reason for the failure.

## Change log

**2026-12-29: hand check reduced from 100 to 50 matches, after the first 50 answers were known.**

- **Reason:** workload. The reviewer stopped after row 50. Rows 51-100 were not reviewed and stay blank.
- **Original pass rule (Section 8): not applied.** It needs all 100 rows. Its text and its scorer are unchanged, and no result may be described as passing it.
- **Reduced rule:** at least 48 of 50 are the right movie, and at least 90 % in each popularity level. "Unsure" counts as not correct. **This rule was set after seeing the answers**, so it is not a pre-specified test.
- **Subsample:** the sampling code shuffles all 100 rows with seed 2313 before numbering them. Redrawing the sample gave the same order as the sheet, so rows 1-50 are a random half of the stratified sample. The numbers per level were not fixed: 17, 19 and 14.
- **Result and limits:** `docs/AMENDMENT_2_NEW_LABELS.md`, Section 16.2. The matching rule and the labels did not change.
