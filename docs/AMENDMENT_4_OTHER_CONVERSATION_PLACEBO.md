# Amendment 4: other-conversation placebo, equal search, figure markers

**Status: written on 2026-12-30, designed AFTER seeing the results of 23.17 and 23.18** (and of 23.13 and 23.14 before them). Nothing described here had been run when this text was committed. It extends `PROTOCOL_23_10_to_23_12.md` as Section 18. Where it is silent, Amendments 3 and 2 and the protocol apply.

**This is the last placebo on these 707 conversations.** No further placebo or graph control will be run on them, whatever the results show. Further evidence on this question needs new conversations.

## 18.1 Why, and what kind of evidence

- **What 23.17 left open.** KG had lower `F` than a placebo matched on backbone rank. That does not show that the *dialogue* matters: `kappa` may follow a fixed property of the movies, such as how well connected they are in the graph.
- **Idea.** Keep everything about `kappa` except the dialogue it comes from: take the dialogue entities of another conversation.
- **Post hoc and exploratory.** Nothing here is called confirmed.
- **Unchanged:** labels, `F` margin 0.06, Recall@10 margin 0.003, folds, ledger, KG grids, selection rule, `r`, bootstrap, the 10 % rule, the labels of Section 15.3 and the near-flat rule. The outcomes of 23.13 and 23.17 are not revised.
- The held-out part and the test split are not used.

**What was looked at before writing this (inputs only, no list and no `F`):** how the code computes `kappa`, the number of linked entities per turn, and the number of possible donors per bin. The dialogue entities were rebuilt from the validation file alone and match the saved event order, targets and entity counts. Running the original retrieval on them gives the saved ranking in 1,793 of 1,794 turns. No donor `kappa` was computed for any recipient.

## 18.2 How `kappa` is computed

- **Linked dialogue entities** of a turn: the distinct graph entities, including movies, mentioned earlier in the conversation.
- The retrieval of 22.35B turns this set into **one ranking over the whole catalogue**. It uses neither the candidates, the backbone nor the target. For a candidate, `kappa = exp(-rank / 50)`, or 0 if the movie is not in the ranking.
- **Therefore "recompute `kappa` from the donor's entities" means:** look up each of the recipient's own candidates, by movie, in the donor turn's saved ranking. This is exactly what the original code would return for the donor's entities. Nothing is copied by position.

## 18.3 Placebos (`23_20_other_conversation_placebo.py`)

**Donor turn.** For each turn and seed, one turn is drawn uniformly from the warm + tune turns that

1. belong to a **different conversation**,
2. are in the **same fold**, so tuning folds never see entities of the evaluation fold and the reverse,
3. are in the same bin of the **number of linked entities: 0, 1, 2, 3, 4, 5, 6 or more**.

- Turns per bin: 264, 326, 329, 278, 232, 155, 210. Every turn has at least 23 possible donors. The script stops if a turn has fewer than 10.
- The generator is `default_rng([seed, b, source_record_index, 3])`, with `b = 0` for KGSF and `1` for KBRD. The donor is the same for the value-matched and the raw arm, for both controllers, and with or without near-flat turns. Near-flat turns may be donors, because only their entities are used.
- A turn with no linked entities has `kappa = 0` everywhere, and so has its donor. KG and all placebos are identical there.

| Arm | Status | Definition |
|---|---|---|
| **Value-matched** | **Primary** | Within each turn and popularity level, among comparable-cell candidates, the turn's real `kappa` values are sorted and given out in the order of the donor `kappa`: the highest value to the movie with the highest donor `kappa`. Ties are broken at random, `default_rng([seed, b, source_record_index, 4])`. Only *which* movies receive the values changes. |
| **Raw** | Secondary | The donor `kappa` is used directly for all candidates. The amount and the size of the values can also change. |
| **Static** | Secondary | Movies are ordered by their mean `kappa` over other conversations in the tuning part, with the same value matching. Ties: `default_rng([seed, b, source_record_index, 5])`. This tests a fixed movie property. |

**Static order, in detail.** The mean is taken over the turns of a conversation first and then over conversations, so long conversations do not count more. For held-out fold `j`, only the four tuning folds are used, always without the recipient's own conversation. The order therefore depends on `j`, and the tuning runs are repeated for each of the five held-out folds. Without this, dialogues of the evaluation fold would influence the tuning. Seeds change only the ties.

**Runs.** Both controllers, both backbones (all turns), and KBRD without near-flat turns with selection repeated. Seeds 1 to 20, the 26 x 4 grid, five folds, cross-fitted selection, `r` = .99, .98, .97, .95. KG and the backbone are read from the saved 23.13 files.

**Faster code, same lists.** All settings of a sequence are computed together. Before anything else, this code must reproduce every saved KG list of 23.13 exactly (all settings, both controllers, both backbones). Otherwise the script stops.

### Contrasts

- **Primary (4):** `F(KG)` minus the mean `F` over the 20 seeds of the value-matched placebo, for both controllers and both backbones, `r = .97`, `n_min = 5`, all turns. **Holm over these four.** Bootstrap seeds 23100 and 23101, 2,000 replicates.
- **Secondary:** the raw and the static arm, each with its own Holm correction over the same four contrasts; all arms at the other `r` and on KBRD without near-flat turns.

### Reading, fixed now

For each controller and backbone at `r = .97`, for the primary placebo:

| Reading | Condition |
|---|---|
| **The gain depends on the current dialogue** | KG has lower `F` by at least 0.06, the 95 % interval excludes zero, and the Holm-adjusted `p` is below .05 |
| **The gain is not specific to the dialogue** | The placebo is informative (display change at least 10 %, Section 7) **and** the whole 95 % interval lies inside -0.06 to +0.06 |
| **Unresolved** | Anything else |

- **The static arm is read in the same way,** as secondary: KG beats it, ties with it, or neither.
- **Gate: if KG does not beat the static arm, no dialogue evidence is claimed for that controller and backbone, whatever the primary shows.** "Beat" means the first row of the table.
- **KBRD:** a claim needs the same reading without near-flat turns, for the primary and for the static arm (16.7).
- As in 17.2, the intervals of 23.17 were wider than a tie allows, so the second reading may be out of reach. Whether the interval includes zero is always reported.
- A display change below 10 % is reported beside its result even if the reading does not depend on it.
- **Recall@10 is reported separately** and is not part of the reading: the lower limit of KG minus placebo must be above -0.003.

### Reported for every placebo

1. Share of zero `kappa` and mean `kappa`, for KG and the placebo.
2. Share of `kappa` values changed, by level and in total, and the display change at KG's own settings.
3. How often donor and recipient share at least one entity, and their mean Jaccard overlap (for turns with entities).
4. **Ties:** the share of comparable-cell candidates whose ordering value is shared with another candidate of the same turn and level; and the share of positive real `kappa` values that a random tie-break placed. The second says how much of the placebo is a random shuffle.
5. Selected `lambda` and `omega` for KG and every placebo.
6. The `kappa`-rank correlation of 17.2, because these placebos do not hold the link to the backbone rank fixed.

### What this cannot show

- **Mentioned movies.** The retrieval ranks movies mentioned in the dialogue highly themselves, because they share all their neighbours with themselves. A dependence on the dialogue may partly mean that movies already mentioned are favoured. This is dialogue information, but not evidence of reasoning over the graph.
- **Rank.** The placebos also loosen the link between `kappa` and the backbone rank. 23.17 tested that link separately.
- A dependence on the dialogue in `F` says nothing about whether the recommendations suit the user better. Recall@10 speaks to that.
- Donors come from the same data set, so some share entities with the recipient. This makes the placebo closer to KG.

## 18.4 Equal search (`23_21_equal_search_baselines.py`)

23.18 gave the KG arms 104 settings, Global-FairCo 26 and xQuAD 13. Here each baseline also gets **104 settings: all its old values plus new ones**, over a wider range.

| System | Old values kept | Added | Range |
|---|---|---|---|
| Global-FairCo, `lambda` | 26 (.005 to 512) | 78, evenly spaced in `log` | .0025 to 1,024 |
| xQuAD-Cat and xQuAD-Pop, `gamma` | 13 (.005 to .9) | 91, evenly spaced in `log(gamma / (1 - gamma))` | .002 to .995 |

- Selection, folds and comparisons are those of 23.18: both KG arms against each baseline, at every `r`, on KGSF, and on KBRD with and without near-flat turns. The KG lists come from 23.14 and are not run again. Bootstrap seed 23110.
- **Check:** at the old values, the new runs must equal the saved 23.14 results.
- **Secondary and unadjusted.** Every label is shown next to its 23.18 label, and changes are listed. Selected values at the edge of a range are flagged.
- **What stays unequal:** the KG arms search two parameters and the baselines one.

## 18.5 Figure (`23_22_fig_tradeoff_markers.py`)

In `fig_tradeoff.pdf`, small markers at `r` other than .97 were hollow for every system, so arms with and without KG looked the same. Now **filled markers mean no KG and hollow markers mean KG at every `r`**; size still separates `r = .97` from the others. The data and axes do not change. The new file goes to its own folder.

## 18.6 Runs and outputs

| Script | Passes over the five folds | Folder in `results_revised_23/` |
|---|---|---|
| 23.20 | 87,360: value-matched 12,480, raw 12,480, static 62,400 (five held-out folds) | `experiment_23_20_other_conversation_placebo/` |
| 23.21 | 936 (3 systems x 104 settings x 3 sets of turns) | `experiment_23_21_equal_search/` |
| 23.22 | none | `experiment_23_22_fig_tradeoff/` |

- **Runtime:** measured in the smoke run and reported there.
- Tests on synthetic data and a smoke run that prints only checks and timings come first. Then each script runs **once**. If a bug is found after results are seen, work stops, the output is kept, and it is reported.
- No movie-level labels, rankings, donors or displayed lists are saved in these folders.
- Phase 4 (23.12) stays paused.
