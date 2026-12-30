# INSPIRED feasibility: rules and gates

**Status: written on 2026-12-30 and committed before any INSPIRED data file was downloaded or opened.** Known at this point: the authors' README files, the paper's abstract, and file names and sizes. No gate is changed after counting. Whatever turns out not to fit the data is logged in Section 8 before the counts it affects.

**Question.** Can INSPIRED test the ReDial finding that KGSF and KBRD over-expose popular movies within genres compared with human recommendations? **No training, no recommendation lists, no model results.**

## 1. Source and handling

- **Source:** `github.com/sweetpeach/Inspired` (Hayati et al., EMNLP 2020): `data/dialog_data/train.tsv`, `dev.tsv`, `test.tsv` (801, 100 and 100 dialogues) and `data/movie_database.tsv`. Not on disk; download only after approval. The survey files (workers' demographics and personality) are not needed and not downloaded.
- **Licence:** none found in the repository. The paper's own licence does not cover the data. Local research use; only aggregates are published.
- **Location:** `external_validation/inspired/`, ignored by git. Download date and SHA-256 go into the manifest. No dialogue text or worker data is printed, committed or reported. Dictionary columns are parsed as literals only; nothing from the files is run.

## 2. Units

- **All 1,001 dialogues are used.** The authors' split is not used.
- **Folds:** five, by dialogue, made as in the ReDial protocol: sorted dialogue ids, shuffled with `numpy.random.default_rng(2310)`, cut with `numpy.array_split`. Each fold is evaluated once; the other four are its training folds.
- **Turn:** consecutive utterances of one speaker, as in the ReDial loader. **Recommendation turn:** a Recommender turn, not the first turn of the dialogue, whose `movies` field names at least one movie.
- **Human recommendation:** one distinct movie in one recommendation turn.
- **Already mentioned:** the movie was named earlier in the dialogue, by either speaker, before this turn. **These are left out of the human recommendations for gates b and d.** Their number is reported.
- **Movie:** normalised title and year. The year is taken from, in this order: the annotated title; the text directly after the title; the authors' movie database, only if it holds exactly one film with this normalised title over all years. Otherwise the year is missing. Within one dialogue, equal normalised titles without a conflicting year are one movie. Shares per year source are reported.
- **Catalogue:** all movies named in any dialogue by either speaker, as in ReDial. The larger authors' database is not used as catalogue, because most of its movies would never occur and would fill the lowest level. **The catalogue uses titles from all five folds,** the evaluation fold included: it only says which movies exist. So a movie named only in the evaluation fold is in the catalogue with training count 0.
- **Popularity:** number of human recommendations in the **four training folds only**, never the evaluation fold, already mentioned ones included, as in ReDial. Levels `{0-1}`, `{2-5}`, `{>=6}`, not adapted to the smaller data set. A movie can have different levels in different folds.

## 3. Genres

`docs/GENRE_MATCHING_RULE.md`, Sections 2, 4, 5 and 7, unchanged, against MovieLens 32M. Movies without a year or with several candidates stay unlabelled. The authors' own genre annotations are not used as labels.

## 4. Dialogue entities

Context of a recommendation turn: all earlier turns of the dialogue. DBpedia names: the 63,525 on disk, which come from ReDial. No download. A turn is linked if its context holds at least one of:

- **E1:** a movie linked by Section 5 of `docs/REDDIT_V2_FEASIBILITY_RULES.md`;
- **E2:** a person in the `people_names` field, or another name in the text, that equals a DBpedia name under E2 of the same section;
- **E3:** a genre word of E3 of the same section.

E1 alone and E1 with E2 are reported beside the gate value.

## 5. Gates

| # | Passes if |
|---|---|
| a | At least 700 dialogues have a human movie recommendation (already mentioned ones count here; the number without them is reported) |
| b | At least 80 % of human recommendations have a genre label, **and** at least 60 % in each popularity level |
| c | At least 80 % of recommendation turns have a linked dialogue entity |
| d | At least 10 % of human recommendations are in the two lower popularity levels combined |
| e | At least 10 genres have at least 5 labelled catalogue movies in at least two popularity levels, **in every fold** |

- **Why 700 in gate a, below the Reddit-v2 gate of 1,000 threads per split:** ReDial measured the main gap to about +/-3 percentage points with 707 conversations (KGSF +.148 [.114, .186]).
- Gates a to d are computed once over the five evaluation folds together; each recommendation has the level from its own training folds. Values per fold are reported for b, c and d.
- An empty popularity level fails gate b. Unrounded values decide.
- **Feasible** means that all gates pass. Otherwise the failing gates are reported and nothing is adapted.

## 6. Training estimate

Five folds of KGSF and of KBRD, scaled per batch from the ReDial training logs on this machine, with the counted numbers of recommender turns and recommendations.

## 7. Model quality check (for the later training stage)

This phase cannot show whether the models learn enough from about 800 dialogues. So this rule is fixed now:

- A model's bias result is interpreted **only if** its pooled out-of-fold Recall@10, without already mentioned movies, is higher than that of a simple recommender that ranks movies by training-fold popularity, **and** the dialogue-bootstrap 95 % interval of the difference is above zero.
- Otherwise the model is labelled **"model too weak to test"**, whatever its bias gap.
- Both recommenders are scored on the same turns, with already mentioned movies removed from both lists and from the human recommendations.
- Nothing is tuned on the evaluation folds to pass this check.

## 8. Change log

**2026-12-30, before any data file was downloaded or opened.** The user approved the download and the missing-year, catalogue and gate e rules. Added on request: the model quality check (Section 7), and the statements that the catalogue uses titles from all folds and that popularity comes from the training folds only. The gates are unchanged.

**2026-12-30, after looking at the file formats and before any gate count.** Downloaded 13:48 (+08:00) from the repository at commit `782d7c1`. Seen so far: fields, record numbers, number of movie fields and the format of their entries. Nothing was linked or counted by turn, level or genre. The gates are unchanged.

1. **999 dialogues, not 1,001.** The development and test files hold 99 each instead of 100. Reading without quote handling gives the same number, so nothing is lost in reading. All 999 are used.
2. **Titles carry a year** as `Title (YYYY)`; several movies are separated by `;`. A form such as `(YYYY film)` also gives its year. 18 of 5,386 entries have no plain `(YYYY)`; the year sources of Section 2 then apply, and an empty entry is skipped. If a year is still missing but the same normalised title has exactly one year in that dialogue, it is the same movie.
3. **Turns** are runs of one speaker. The field `turn_id` counts pairs of turns and is not used.
