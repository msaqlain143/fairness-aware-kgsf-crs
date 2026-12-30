# Amendment 5: does the gain depend on movies already mentioned?

**Status: written on 2026-12-30, designed AFTER seeing the results of 23.20** (and of everything before it). Nothing described here had been run when this text was committed. It extends `PROTOCOL_23_10_to_23_12.md` as Section 19. Where it is silent, Amendments 4, 3 and 2 and the protocol apply.

**This is a validity check of 23.20, not a new placebo.** It uses the value-matched placebo of Section 18.3 again, with the same donors. Amendment 4 stays in force: no further placebo will be made for these 707 conversations.

## 19.1 Why

- In 23.20, KG had lower `F` than the value-matched and the static placebo. The retrieval gives movies named in the dialogue a high `kappa` themselves. The gain could therefore come from showing again what was already mentioned.
- **Post hoc and exploratory.** Nothing here is called confirmed.
- **Unchanged:** labels, `F` margin 0.06, Recall@10 margin 0.003, folds, ledger, grids, selection rule, seeds, bootstrap, near-flat rule. No earlier outcome or label is revised.
- The held-out part and the test split are not used.

**What was looked at before writing this (inputs only, no list and no `F`):** the mention data, the number of mentioned movies in the candidate pools and among the targets, and which score files exist.

## 19.2 "Already mentioned"

**Definition.** A catalogue movie is already mentioned at a turn if it was named earlier in the same conversation, before the turn being scored. Consecutive messages of one speaker are one turn, as in the data loader. Messages of the recommender turn being scored, and all later ones, are never used.

A movie counts as named if one of these holds:

1. **Tag.** ReDial marks movies as `@id` in the text. Every one of the 4,513 tags in the warm + tune conversations belongs to exactly one catalogue movie.
2. **Entity link** to a catalogue movie. This adds 11 mentions, counted over turns.
3. **Second id of the same movie.** Four pairs of catalogue entries share an IMDb id. This adds 7 mentions.

**The `movies` field is not enough.** It leaves out the 812 catalogue movies without a graph URI, which is 639 of the 4,513 tags (14 %). This check therefore reads the tags. Conversely, every movie in that field has its tag in the same message. Consequence for earlier results: these mentions were never part of the dialogue entities that KG uses. Such movies have no `kappa` and are never targets.

**What stays unidentified.** Titles typed without a tag. They cannot be separated safely from ordinary phrases ("the other", "the help"). The script reports how many Top-10 slots after removal hold a movie whose title of two or more words was typed earlier. This is a rough count that includes ordinary phrases. One-word titles are not covered.

**Size of the problem in the inputs (1,794 turns):**

| | KGSF | KBRD |
|---|---|---|
| Turns with a mentioned movie in the Top-500 | 1,410 | 1,422 |
| Mentioned movies in the Top-500 | 3,453 | 3,396 |
| of these with `kappa` above 0 | 3,380 | 3,336 |
| Most removed from one pool | 10 | 10 |

Of the 2,360 turn-target pairs, 213 (9 %) are already mentioned, in 193 turns. In 122 of these turns no other target is left. (The counts of mentions in the pools do not yet include the second ids.)

## 19.3 Part 1: description (`23_23_repeated_movies.py`)

At `r = .97`, for both backbones and controllers, and for KBRD with and without near-flat turns. **Systems:** backbone, NoKG (`omega` = 1), KG, value-matched placebo (mean over 20 seeds).

| Quantity | Definition |
|---|---|
| Top-10 slots | Share of displayed slots with an already mentioned movie; also the share of turns with at least one |
| Discounted exposure | The same share weighted by `1 / log2(1 + k)`, over all slots and over movies in comparable cells, which are the ones that enter `F` |
| Positive-`kappa` candidates | Among comparable-cell candidates of the Top-500 with `kappa > 0`, the share already mentioned, and their share of the sum of `kappa` |
| Human targets | Share of turn-target pairs already mentioned, and the share of each system's hits that are such pairs |

- Backbone, NoKG and KG lists are the saved lists of 23.13.
- **23.20 did not save the placebo lists.** They are rebuilt from the saved settings of 23.20 for each seed and fold. `F` and Recall@10 of every seed must equal the saved values of 23.20, otherwise the script stops.

## 19.4 Part 2: removal

- **Removal.** Already mentioned movies are removed from the candidates of **every** system, including the backbone.
- **Refill.** The candidates are then the 500 best movies by the backbone's saved full-catalogue scores that were not mentioned. Without removal this must give the frozen Top-500 again, in the same order and with the same scores, otherwise the script stops. Pools that end up below 500 are counted and reported. The refilled movies get their `kappa` from the same saved ranking of the retrieval.
- **`kappa` is not recomputed.** Removed movies keep their place in the retrieval ranking, so the `kappa` of the others does not change.
- **Placebo.** Same donors, generators and value matching as in 18.3, applied to the pool after removal.
- **Turns.** All turns stay in `F` and in the ledger. A target that was already mentioned is left out of Recall@10, NDCG@10 and MRR@10 for every system, also in the selection. A turn without any other target counts for `F` only.
- **Near-flat turns** are those of the original pools.
- **Everything is repeated on the new pools:** all settings, cross-fitted selection, and retention against the backbone **with the same movies removed**. `r = .97` only, seeds 1 to 20, five folds, `omega` in {0, .25, .5, .75} and 26 values of `lambda` (NoKG: `omega` = 1).

### Contrasts

- **Eight:** `F(KG) - F(NoKG)` and `F(KG)` minus the mean `F` of the value-matched placebo over 20 seeds, for both controllers and both backbones, all turns, `n_min = 5`. **Holm over these eight.** Bootstrap seeds 23100 and 23101, 2,000 replicates.
- **KBRD without near-flat turns:** the same with selection repeated, and its own Holm correction over the eight contrasts with KBRD replaced.

### Reading, fixed now

For each backbone and controller:

| Reading | Condition |
|---|---|
| **The gain does not depend on repeated movies** | In **both** contrasts, KG has lower `F` by at least 0.06, the 95 % interval excludes zero, and the Holm-adjusted `p` is below .05 |
| **Not shown to survive the removal of repeated movies** | Anything else. The dialogue claim of 23.20 must then be limited to say so. |

- **KBRD:** a claim needs the first reading with and without near-flat turns (16.7).
- **Recall@10 is reported separately** and is not part of the reading: the lower limit of KG minus the comparator must be above -0.003.
- The display change between KG and the placebo is reported, and marked if below 10 %.

### Also reported

The difference before removal (from 23.13 and 23.20) beside the difference after it, selected `lambda` and `omega`, fallbacks, settings on a grid edge, and `F`, Recall@10 and retention of every system. The change from before to after is descriptive: pools, targets and selected settings all differ.

### What this cannot show

- KG may still favour movies *related* to the mentioned ones, for example sequels. This is dialogue information, and it is what the method is meant to use. It is not evidence of reasoning over the graph.
- Whether repeating a movie is good or bad for a user is not tested. In 9 % of the pairs the human recommender did it too.
- With mentioned targets left out, Recall@10 is not comparable with earlier tables.

## 19.5 Runs and outputs

- 13,260 passes over the five folds: 3 sets of turns x 2 controllers x (26 NoKG + 104 KG + 20 x 104 placebo).
- Tests on synthetic data and a smoke run that prints only checks and timings come first. Then the script runs **once**. If a bug is found after results are seen, work stops, the output is kept, and it is reported.
- Folder: `results_revised_23/experiment_23_23_repeated_movies/`. No movie-level labels, mentions, rankings, donors or displayed lists are saved in it.
- Phase 4 (23.12) stays paused.
