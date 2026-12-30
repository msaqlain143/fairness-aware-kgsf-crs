# Reddit-v2 feasibility: rules and gates

**Status: written on 2026-12-30 and committed before any Reddit-v2 file was downloaded or opened.** Known at this point: the repositories' README files, file names and sizes. A gate or rule is not changed if a gate fails. Whatever turns out not to fit the data is logged at the end, before the counts it affects.

**Question.** Can Reddit-v2 confirm one ReDial finding: KGSF and KBRD over-expose popular movies within genres compared with human recommendations? This phase only checks whether the data allow the test. **No training, no recommendation lists, no fairness results.**

## 1. Sources

| File | Link (from the authors' README) | Size |
|---|---|---|
| A. `processed_datasets.zip` | Rank-GRPO, `drive.google.com/file/d/11tOfUMlVOylkkcnwPqGM_0IuiIeHjLle` | 756 MB |
| C. `data.zip` (movie metadata) | CRAG, `drive.google.com/file/d/1PLxHu-claqgI_yPm1zQHG97mHob7xmUz` | 37 MB |
| B. `reddit_v2.zip`, **not approved, not downloaded** | CRAG, `drive.google.com/file/d/19rEYwEOlVFs04-PYQFzhfbgxLu42-mvl` | 3.4 GB |

Repositories: `github.com/yaochenzhu/Rank-GRPO`, `github.com/yaochenzhu/CRAG`. Download date and SHA-256 go into the manifest of the results folder.

**Licence: unclear.** Neither repository has one. The authors' Hugging Face page has an Apache-2.0 tag but no data; the tag is not relied on. The original Reddit-Movie authors state "only for research use". The files are used locally for research, and only aggregate counts are published.

## 2. Handling

- **Location:** `external_validation/reddit_v2/`, ignored by git. Nothing from it is committed.
- **Archives:** before extraction, every entry is checked: no absolute path, drive letter, `..` or link, and the total unpacked size must fit in 40 GB. Otherwise stop.
- **No code from the files is run.** Pickle files are read with an unpickler that refuses every class and function, so only plain containers, text and numbers can load. If a file needs more, stop. Arrow files are read with `pyarrow` in a separate environment, not with the authors' code.
- **Privacy:** no user name, post text or thread id is printed, committed or reported. To understand a file, only field names, types, lengths and text shared by all samples (the prompt template) are shown.
- **Test split:** only counts and linking coverage. No popularity shares, and no counts per level from which they could be computed.

## 3. Units

- **Splits:** the authors' train (to 2022-10), validation (2022-11) and test (2022-12).
- **Sample:** one record of the authors' supervised data set: a request and the human answer. If only the reinforcement-learning version exists for a split, that is used and said.
- **Human recommendation:** one distinct movie in the human answer of one sample. If a file holds model-written lists besides the human answer, only the human answer counts. If the two cannot be told apart, stop.
- **Thread:** by thread id if there is one. **Otherwise a proxy:** samples with the same normalised original request (first post only, without prompt template; Unicode NFKC, lower case, white space collapsed) are one thread. The proxy is labelled as such. It can merge identical short requests and split edited ones.
- **Independent thread of a split:** a thread that occurs in no other split.
- **Repeated movies:** (a) human recommendations of a movie already mentioned in the sample's dialogue; (b) the same movie listed more than once in one answer.
- **Missing year:** a movie without a single four-digit year.
- If the request text or the dialogue movies are missing: stop and ask for file B.

**Catalogue:** the authors' movie list. Without one: all movies recommended in the training split. Recommended movies outside the catalogue are counted and reported. Two entries are one movie if normalised title and year are equal.

**Popularity:** number of human recommendations of the movie **in the training split only**. Levels as in ReDial: `{0-1}`, `{2-5}`, `{>=6}`. The cut-offs are not adapted to the larger data set.

## 4. Genres

`docs/GENRE_MATCHING_RULE.md`, Sections 2, 4, 5 and 7, unchanged, against MovieLens 32M: title normalisation, tiers A, B1 and B2, 18 genres, ambiguous or yearless movies unlabelled. The year is the one given by Reddit-v2. IMDb is not used.

## 5. DBpedia

**Names on disk:** the 63,525 DBpedia names in the ReDial vocabulary (`entity2id.json`). No download. **They come from ReDial and may favour movies ReDial knows.** Coverage is therefore also reported by popularity level and separately for movies **outside ReDial**: those whose title and year match no ReDial catalogue movie.

**Movies.** Titles are normalised as in Section 4. Candidates for a movie with a year:

1. names with the qualifier `(YYYY film)`, also with a country, and the same title;
2. names of ReDial catalogue movies, with title and year from the ReDial title file;
3. names with the qualifier `(film)` and the same title, only if MovieLens holds exactly one film with this title over all years and its year is the movie's year.

The same year is tried first, then one year apart (not for step 3). Linked only if all candidates at the deciding year are **one** name. Names without a qualifier that are not ReDial movies are never used for a movie. Ambiguous or yearless movies stay unlinked.

**Dialogue entities of a sample,** from the request only, never from the answer:

- **E1:** a movie mentioned in the request, linked as above.
- **E2:** another name of two or more words, written in the text exactly as in DBpedia (case-sensitive, whole words). Names that share their wording with another name are ambiguous and not used. Not used either: names with a qualifier for songs, albums, bands, TV, films, novels, games or plays, ReDial movies, and three names that are plain phrases (`Good_Movie`, `Big_Fan`, `Take_Care`).
- **E3:** a genre word, case-insensitive, whole word: horror, thriller(s), comedy/comedies, romantic comedy/comedies, rom-com(s), sci-fi, science fiction, action, drama(s), documentary/documentaries, animated, animation, fantasy, mystery/mysteries, western(s), musical(s), superhero(es), if its DBpedia name is on disk.

**The gate uses E1, E2 or E3,** because the ReDial figure (83 % in the brief, 84 % of validation events) also counts all entity types. E1 alone and E1 with E2 are reported beside it. ReDial's own links include many wrong ones (`Glossary_of_tennis_terms` is the most frequent), so its figure is generous.

If this gate fails because the names on disk are too few: report the failure, then propose one official DBpedia file with its size and expected benefit. It is not downloaded without approval.

## 6. Gates

| # | Gate | Passes if |
|---|---|---|
| 1 | Threads | At least 1,000 independent validation threads **and** 1,000 independent test threads |
| 2a | Genres, human recommendations | At least 80 % have a genre label, in **every** split |
| 2b | Genres, by level | At least 60 % of human recommendations in **each** popularity level, in **every** split |
| 3 | Dialogue entities | At least 80 % of samples have a linked dialogue entity, in **every** split |
| 4 | Groups | At least 10 genres with at least 5 labelled catalogue movies in at least two popularity levels |

- Shares are computed over all human recommendations. Those outside the catalogue count as unlabelled if they cannot be matched, and belong to the level of their training count.
- A gate passes or fails on the unrounded value.
- With proxy threads, gate 1 is reported as "pass (proxy)" or "fail (proxy)".
- **Feasible** means that all gates pass. Otherwise the failing gates are reported and nothing is adapted.

## 7. Training estimate

From the code, the GPU and the ReDial training logs on this machine: what must change to train KGSF and KBRD, memory, disk and runtime. Runtime is scaled only from logged epochs. If a model has no usable log, that is said.

## 8. Change log

**2026-12-30, after looking at the file formats and before any gate count.** Seen so far: field names, record numbers, the prompt template, how often dialogue titles occur and carry a year, and answers per sample. No threads, genres, links or popularity had been counted. The gates are unchanged.

1. **Training split: all 383,013 records of the reinforcement-learning file.** Section 3 pointed to the supervised file, but its 95,753 training records are only the first quarter of the same data (every record is identical, in the same order). Popularity from a quarter of the training data would be wrong. Validation (9,421) and test (10,972) come from the supervised files.
2. **Threads: proxy.** File A has no thread id. The first post is the text after the first `USER: ` up to the next `SYSTEM: ` or `USER: `.
3. **Human answer:** the field `groundtruth_with_release_year`. The field `completion` is a list written by a model and is ignored.
4. **Dialogue movies have no year** (field `seen_titles`). Yearless movies stay unlinked, so E1 needs a year directly after the title in the dialogue text. This holds for about 6 % of the titles. **The rule is not loosened.** For information only, never for the gate, a relaxed E1 is reported: a yearless title is linked if MovieLens holds exactly one film with it over all years and that film has a DBpedia name under Section 5.
5. **Dialogue text** for E1 to E3 is the whole conversation given to the model, without the template.
6. **Repeated movies (a)** are compared by normalised title only, because the dialogue titles have no year.
7. **Catalogue: movies recommended in the training split.** File A holds no movie list. So the level `{0-1}` holds catalogue movies recommended exactly once. Recommended movies outside the catalogue have training count 0 and also belong to `{0-1}` in gate 2b.
8. **Pickle files in C are not loaded.** They need `pandas` and `numpy` classes, which the safe reader refuses. File C is not needed for the counts.
9. **Not covered by the approval:** `gt_catalog.pkl` (169 KB) was fetched from the Rank-GRPO repository by mistake. Only its checksum and the types of its opcodes were looked at. It was deleted and is not used.
10. **Extraction:** the archives have no unsafe path; A unpacks to 9.8 GB. Its 1,500 or so cache files are copies and were not extracted.
