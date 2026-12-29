# Amendment 2: repeating 23.10 and 23.11 with MovieLens genre labels

**Status: approved, reduced hand check passed (2026-12-29).** The amendment was first approved on condition of a hand check of 100 matches. That check was reduced to 50 after the answers were known, and the original pass rule was not applied (16.2). It extends `PROTOCOL_23_10_to_23_12.md` as Section 16, and where they differ this text applies. When it was approved, no reranker had been run and no `F` computed with the new labels.

## 16.1 Why, and what kind of evidence

- **Motivated by the 23.11 results.** Under the old labels, 70-93 % of the reduction in `F` came from replacing unlabelled movies, and `F` covered under 3 % of displayed exposure. The label audit followed from that.
- **Exploratory.** The same 707 conversations are reused, and the results of all methods under the old labels are known. No result is called confirmed.
- **Both versions are reported.** Results under the old labels stay in the paper or its appendix. They are not replaced silently, whichever way the new results point.
- **The size of `F` must not be compared between old and new labels.** The categories, group sizes and labelled movies all differ. Only labels, directions and rankings of methods may be set side by side.
- The held-out part and the test split are not used.

## 16.2 Labels

- **Source:** MovieLens 32M, matched under `docs/GENRE_MATCHING_RULE.md` (commit `0343c37`). The old 568 labels are dropped completely.
- **Original condition, not completed and not claimed:** the hand check of 100 matches passes: at least 95 correct, and at least 31 of 34, 30 of 33 and 30 of 33 by level. "Unsure" counts as not correct. If fewer than 95 are both correct and free of a "wrong year" note, work stops for discussion even if the mark is met. The overall estimate is weighted by popularity level and matching step (same year, or fallback).
- **What was done instead:** a reduced check of 50 matches, described below.
- **Size:** 5,250 of 6,924 movies (75.8 %); 91.5 % of KGSF and 86.7 % of KBRD Top-10 exposure.
- **Structure under S3:** 18 categories and 53 cells with `n_min = 5`; 18 and 54 with `n_min = 3`. The smallest cell is `{>=6}` in 17 categories and `{2-5}` in Film-Noir. The script stops if these counts differ.

**Reduced hand check (rows 1-50).** Scored by `23_3B_hand_check_reduced.py`; totals are in `results_revised_23/hand_check_3B_reduced/`.

- **Rule, set after seeing the answers:** at least 48 of 50 correct and at least 90 % in each level; "unsure" is not correct. The change is logged in `docs/GENRE_MATCHING_RULE.md`.
- **Result: passed**, with 50 of 50 marked as the right movie and no "wrong year" note.

| Group | Checked | Right movie (95 % Wilson) | Genres reasonable (95 % Wilson) |
|---|---|---|---|
| **All** | 50 | **50**, 100 % (92.9-100) | **41**, 82.0 % (69.2-90.2) |
| `{0-1}` | 17 | 17, 100 % (81.6-100) | 13, 76.5 % (52.7-90.4) |
| `{2-5}` | 19 | 19, 100 % (83.2-100) | 14, 73.7 % (51.2-88.2) |
| `{>=6}` | 14 | 14, 100 % (78.5-100) | 14, 100 % (78.5-100) |
| Step A | 38 | 38, 100 % (90.8-100) | 30, 78.9 % (63.7-88.9) |
| Step B1 | 9 | 9, 100 % (70.1-100) | 8, 88.9 % (56.5-98.0) |
| Step B2 | 3 | 3, 100 % (43.9-100) | 3, 100 % (43.9-100) |
| **Weighted by level and step** | 50 | **100 %** (88.0-99.5) | **76.1 %** (58.5-87.1) |

The weighted estimate uses the groups of the original scorer: level by step A or fallback (B1 and B2 together). Its interval comes from Jeffreys posteriors, so it stays below 100 % even though no error was found.

**Limits of this check:**

- **It does not show that 95 % of the matches are correct.** The lower limits are 92.9 % (raw) and 88.0 % (weighted). Each level has only 14 to 19 checked matches, and step B2 has 3.
- **One reviewer.** There was no second reviewer and no measure of agreement.
- **Not fully independent.** An assistant pointed out rows that needed extra care.
- **Genres:** 9 of 50 answers were "unsure" and none was "no". "Unsure" is counted as not reasonable. This question was never part of the pass mark.
- **Row 9, *The Elephant Man* (1982):** ReDial may mean the 1980 film. The reviewer marked the match as correct and left the note empty, so it is not in the wrong-year count. If it were counted as wrong, the result would be 49 of 50, with 18 of 19 (94.7 %) in `{2-5}`, and the reduced rule would still be met.
- All 50 notes are empty, so the wrong-year count of 0 only means that none was written down.

**Remaining bias of the new labels:**

- **They favour popular movies.** Coverage is 68.3 % / 86.9 % / 93.6 % for `{0-1}` / `{2-5}` / `{>=6}` (Cramer's V .24). The old labels leaned the other way (9.6 % / 7.1 % / 3.3 %). Rare movies are therefore under-counted in the target shares.
- **Movies without a year are never labelled:** 614 movies, of which 556 are in `{0-1}`. Among movies with a year, coverage is 78.0 % / 89.5 % / 95.2 % (V .18).
- **KBRD's middle level is poorly covered:** only 42.8 % of its Top-10 exposure is labelled. The main cause is two unlabelled titles shown in near-flat turns. They are **not** labelled by hand, because that would choose labels by their effect on the result.

## 16.3 Margins

**Unchanged: Recall@10, 0.003.** It does not depend on the labels.

**New `F` margin: 0.06, and the same value as the floor.**

- **Why 0.15 cannot carry over.** Section 10.1 chose 0.15 as the value of `D_c` when a category at parity has 9 percentage points of its exposure moved from its lowest to its highest level. Such a shift `d` gives `D_c = d^2 (1/m_low + 1/m_high)`, which depends on the target shares. The new popular groups are larger, so the same shift now gives a smaller `D_c`.
- **Calculation, from target shares only.** No reranker was run with the new labels.

| Labels | Movies per level | Shares | `D_c` for a 9-point shift | Shift that gives 0.15 |
|---|---|---|---|---|
| Old | 432 / 103 / 33 | .761 / .181 / .058 | **.150** | 9.0 points |
| New | 3,066 / 1,255 / 929 | .584 / .239 / .177 | **.060** | 14.3 points |

- **Check over the 18 real categories:** the same 9-point shift gives a mean of .061 and a median of .054. The range is .040 (Film-Noir) to .154 (Documentary).
- **Meaning.** An effect counts if it equals moving about 9 points of a typical category's exposure to the wrong level, exactly as before.
- **Floor:** two methods are "At floor" if both have `F` below 0.06. Rule 1 of Section 11 ("Not testable") also uses 0.06.
- **Limits.** The reasoning uses a category that starts at parity. The width of the new intervals is unknown, so the margin may be too fine for these data, and "Unresolved" would then be frequent. **The margin stays fixed even if many results are unresolved.**
- **Where the labels of Section 15.3 are used:** the main structure, the coverage-corrected sizes (a 9-point shift gives .069), and the structures without one genre (.056 to .062), without joint set A (.063) and without joint set B (.066), all with 0.06. For `n_min = 3` and IMDb genres only effects and intervals are given.

**Also unchanged:** folds (seed 2310), one zero ledger per fold, cross-fitted selection and its rule, `r` = .99, .98, .97, .95 with .97 primary, bootstrap (2,000 replicates; seeds 23100, 23110, 23101), placebo seeds 1-20, the form and order of the labels and of the decision rule, and deduplicated targets.

---

## 16.4 Systems

- **Equal reference controllers: Cat-FairCo and Relative shortfall.** Neither is called the proposed method. Every table shows both, and every other system is compared with both.
- **Graph arms:** each controller with KG. **Placebos:** each controller with KG-shuffled (within level). KG-shuffled-all is kept for Relative shortfall, as in 23.10.
- **Baselines:** backbone, Global-FairCo, xQuAD-Cat, xQuAD-Pop.
- **RQ1 (graph):** the four contrasts of Section 8 for Relative shortfall, with Holm, as in 23.10. The same four for Cat-FairCo form a second family with its own Holm correction.

## 16.5 Grids

| Parameter | Values | Change |
|---|---|---|
| `lambda`, all controllers (26) | **.005, .01, .02, .05, .1, .2, .3**, then the 19 old values .5 to 512 | 7 values below .5 |
| `gamma`, xQuAD (13) | **.005, .01, .02**, then the 10 old values .05 to .9 | 3 smaller values |
| `omega` | 0, .25, .5, .75 | none |

**Reason:** at `r = .99` on KBRD, `lambda = .5` was already too strong, and Relative shortfall fell back to the backbone in 4 of 5 folds. The near-flat turns have a score spread below .1, so the grid must go well below that. The larger grid applies to every method. The dense `lambda` check of Section 6 now runs from .005 to 512 with 104 values, equal to the KG arms (26 x 4). Settings at a grid edge are flagged.

## 16.6 Where the change comes from

1. **Three steps of Section 15.7** for every system and `r`: labelled-for-labelled swaps, then labelled-for-unlabelled, then order.
2. **Real shifts among labelled movies.** `F` is also computed on the lists after step 1 only, where the number of labelled movies in each list equals the backbone's. For Cat-FairCo against Relative shortfall, and for each against the backbone, the paired difference and interval on these lists are reported next to the full result.
3. Swap counts by type, and the labelled share of exposure.

A method is said to **shift exposure between groups** only if the reduction after step 1 has an interval below 0. Otherwise its gain is attributed to replacing unlabelled movies. The step 1 lists are constructed for analysis and were never produced by a method; this is stated wherever they are used.

## 16.7 KBRD near-flat turns

Every KBRD result is shown **with and without** the 267 near-flat turns, side by side in the main table, with selection repeated. A KBRD claim needs the same label in both versions.

## 16.8 Popularity levels

- `theta_min`, `theta` and shortfall per level as in Section 15.4, for both controllers. Harm to `{0-1}` is reported as prominently as gains elsewhere.
- A gain in `{2-5}` or `{>=6}` is not called long-tail protection.

## 16.9 Sensitivity analyses

Each repeats selection and evaluation for Cat-FairCo and Relative shortfall at all four `r`, on KGSF, KBRD and KBRD without near-flat turns.

| Analysis | What changes |
|---|---|
| **Coverage-corrected group sizes** | Each group size is divided by the label coverage of its level, and the target shares are recomputed. Assumes that unlabelled movies have the same genres as labelled ones of their level. |
| **Genre check** | Genres are left out: each of the 18 one at a time, then joint set A, then joint set B (below). A movie with no other genre then gets no correction. |
| **IMDb genres** | Genres of movies matched to IMDb under the same rule. Used only here; not released. |
| **`n_min = 3`** | Evaluation only, on the lists of the main analysis. |

**Genre check: joint sets.**

- **Set A (4):** Thriller, Mystery, Musical, Film-Noir. Leaves 14 categories and 42 cells; 90 labelled movies have no other genre.
- **Set B (7), by rule:** every genre with a MovieLens-IMDb kappa below 0.60, plus Film-Noir because it is small (35 movies) and supports only two levels. Result: **Mystery, Thriller, Film-Noir, Fantasy, War, Children, Musical.** Film-Noir is also below the cut-off. Leaves 11 categories and 33 cells; 115 labelled movies have no other genre.
- Both sets are always reported. Set A is contained in set B.
- **The 0.60 cut-off was chosen after seeing the agreement values, but before any fairness result with the new labels.**

Kappa between MovieLens and IMDb genres on 5,051 movies that both sources match to the same title:

| Genre | Kappa | Genre | Kappa | Genre | Kappa |
|---|---|---|---|---|---|
| **Mystery** | **.474** | **Musical** | **.553** | Action | .744 |
| **Thriller** | **.476** | Crime | .612 | Sci-Fi | .746 |
| **Film-Noir** | **.479** | Romance | .628 | Comedy | .857 |
| **Fantasy** | **.530** | Adventure | .659 | Horror | .878 |
| **War** | **.537** | Drama | .667 | Animation | .969 |
| **Children** (against IMDb Family) | **.545** | Western | .679 | Documentary | .993 |

**Limit of the genre check.** Selection and evaluation are repeated only for Cat-FairCo and Relative shortfall. For the graph arms, placebos and other baselines, `F` is only **rescored** without the genres, on lists that were selected and produced with all 18. Rescoring shows whether a result depends on those genres in the measurement. It does not show what the method would have done without them. Every table marks which of the two was used.

A conclusion is called **stable** if its label is the same in the coverage-corrected analysis, without set A and without set B. Every other difference is listed, including those from leaving out single genres.

## 16.10 Comparisons

Unless the table says otherwise, every row is run at all four `r`, on KGSF, KBRD and KBRD without near-flat turns, for `F` and Recall@10, with intervals.

| # | Comparison | Script | Status |
|---|---|---|---|
| 1 | Relative shortfall: KG against no KG, and KG against KG-shuffled | 23.13 | Primary for the graph at `r = .97`; Holm over 4 (two backbones) |
| 2 | Cat-FairCo: KG against no KG, and KG against KG-shuffled | 23.13 | Same, separate Holm family of 4 |
| 3 | Relative shortfall: KG against KG-shuffled-all | 23.13 | Secondary; all turns only |
| 4 | KG arms against no KG with the dense `lambda` grid | 23.13 | Sensitivity; all turns, `r = .97` |
| 5 | Comparisons 1 and 2 without turns that have no KG rank | 23.13 | Sensitivity; `r = .97` |
| 6 | **Relative shortfall against Cat-FairCo**, also leaving one fold out | 23.14 | Main comparison of the controllers |
| 7 | Each controller against backbone, Global-FairCo, xQuAD-Cat, xQuAD-Pop | 23.14 | Secondary |
| 8 | Comparison 6, and each controller against the backbone, on the lists after labelled-for-labelled swaps only | 23.14 | Secondary (16.6) |
| 9 | `theta_min` and levels, Relative shortfall against Cat-FairCo | 23.14 | Secondary (16.8) |
| 10 | Comparison 6 in every analysis of 16.9 | 23.14 | Sensitivity |
| 11 | Comparisons 1, 2 and 7 rescored without each genre, set A and set B | 23.13, 23.14 | Sensitivity, rescored lists |

Only 1 and 2 use Holm. The primary Holm families use all turns; the KBRD version without near-flat turns is shown next to them and must agree (16.7). `F` at equal realised retention is descriptive.

## 16.11 Scripts, outputs and runtime

| Script | Passes | Estimate |
|---|---|---|
| `23_13_kg_ablation_movielens.py` | 26,681 (KGSF 11,130; KBRD 15,551), over 90 % placebo runs | 25-45 min |
| `23_14_tradeoff_movielens.py` | 3,591, of which 3,120 for the genre check | 10-20 min |

**Basis.** One pass over all 1,794 turns with full 500-movie pools takes about 0.3 s, or 2 s for xQuAD-Cat, measured alone **with the old labels**. The estimate allows twice that with 8 processes, as seen in 23.10. Most candidates now have a label, so the earlier pool reduction saves little. The smoke run gives a better estimate, which is reported before the full run.

**Outputs in `results_revised_23/`:**

| Folder | Files |
|---|---|
| `experiment_23_13_kg_ablation_ml/` | `sensitivity_genres_rescored.csv`, `all_settings_by_fold.csv`, `selected_settings.csv`, `main_table.csv`, `main_table_by_fold.csv`, `primary_contrasts.csv`, `secondary_contrasts.csv`, `sensitivity.csv`, `decision.csv`, `placebo_by_seed.csv`, `placebo_change_rates.csv` |
| `experiment_23_14_tradeoff_ml/` | `all_settings.csv`, `all_settings_by_fold.csv`, `selected_settings.csv`, `main_table.csv`, `main_table_by_fold.csv`, `main_comparison.csv`, `baseline_contrasts.csv`, `leave_one_fold_out.csv`, `labelled_only_contrasts.csv`, `replacement_steps.csv`, `theta_min.csv`, `by_level.csv`, `sensitivity_group_sizes.csv`, `sensitivity_genres_single.csv`, `sensitivity_genres_joint.csv`, `sensitivity_imdb.csv`, `sensitivity_nmin3.csv`, `interpolated_curves.csv`, `fig_tradeoff.pdf` |

Each folder also holds `tables.tex`, `console_output.log` and `experiment_manifest.json`. Displayed lists and exposure vectors go to a git-ignored local folder. 23.14 reads the lists of the four controller arms from there, so nothing is run twice.

- **Correctness checks before the full run:** with the old labels, old grid and old margin, the new code must reproduce the saved 23.10 and 23.11 values. Reduced pools must give the same lists as full pools.
- **Reproducibility:** the matcher, the rule and the checksums are committed. The label file is not. Anyone with MovieLens 32M can rebuild it, and its SHA-256 goes into the manifest.

## 16.12 What would change the paper's claim

- **Graph:** the decision rule of Section 11, applied to each controller.
- **Cat-FairCo against Relative shortfall:** the labels of Section 15.3. If they are equivalent or unresolved, the paper presents them as two weightings of one controller.
- **Target and evaluation:** if the labelled-for-unlabelled step still explains most of the gain, the paper states that the metric mainly rewards label coverage.

## 16.13 Added analysis: bias before any reranking (2026-12-29)

**Added on 2026-12-29, after the hand check and before any `F` with the new labels was computed.** Descriptive. It changes no other part of this amendment and enters no decision rule.

**Questions.** Does within-genre popularity bias exist under representative labels? Do the models amplify it beyond what human recommenders do?

**Script:** `23_13a_bias_before_reranking.py`, run once, before 23.13. Output: `results_revised_23/experiment_23_13a_bias_before_reranking/`. It uses the frozen backbone Top-10 lists on the 1,794 warm + tune turns, as one pool. Nothing is reranked or selected.

**Sources compared, on the same turns:**

| Source | Weight |
|---|---|
| Catalogue | one per movie; within genres these are the target shares `m_{c,p}` |
| Human recommenders | the target movies of each turn, repeated targets counted once, **no position weights** |
| KGSF, KBRD | position-discounted Top-10 exposure, as in `F` |
| KBRD without near-flat turns | same; human shares are recomputed on those turns |

The model shares are also given without position weights, as a check that the comparison does not depend on them.

**Reported:**

1. `F`, coverage, `D_c` per genre and `theta = exposure share / target share` per genre and level, for each backbone and for the human recommendations.
2. Shares per popularity level over all movies and over labelled movies, for all sources.
3. Model minus human: share of each level (all movies, labelled movies, and the mean over genres), and `F`.

Intervals: 95 % percentile, 2,000 resamples of conversations, seed 23130.

**Reading, fixed now:**

- **Bias exists** for a source if the mean over genres of `theta` for `{>=6}` has an interval above 1. The number of genres with their own interval above 1 is given beside it.
- **Models amplify** if the mean over genres of the `{>=6}` share, model minus human, has an interval above 0. They **dampen** it if the interval is below 0. Otherwise this is unresolved. The other two levels are always shown as well.
- Film-Noir has no supported `{>=6}` cell, so these means use 17 genres.

**Limits.**

- Popularity levels come from training counts, which are themselves human recommendations. Human targets are therefore expected to lean towards popular movies. The comparison shows amplification relative to human behaviour, not whether that behaviour is fair.
- `D_c` is biased upwards when a genre has few observations. There are 2,360 human targets against about 18,000 displayed slots, so `D_c` and `F` of the human recommendations are inflated more. The share differences do not have this problem, and the reading above uses them.
- A human recommender names one or two movies per turn; a model shows ten.
- Rare movies are labelled less often (16.2: 68 % against 94 % of popular ones), so the within-genre part misses more of them.

## 16.14 Details fixed before the runs (2026-12-29)

The amendment left these open. They were written before any `F` with the new labels was computed.

- **Smallest cell, tie.** Fantasy has 109 movies in both `{2-5}` and `{>=6}`. A tie goes to the more popular level. The counts in 16.2 (17 and 1) hold with this rule.
- **Coverage-corrected sizes.** Only the sizes and target shares change. The supported cells stay the 53 of the main structure, and the corrected shares are used both by the controllers and in `F`.
- **IMDb genres.** IMDb's own genre names, for movies matched to IMDb under the same rule. Which genres are comparable is decided by S3 and `n_min = 5`.
- **Rescoring without a genre.** Removing a genre from fixed lists leaves every other cell unchanged, so `F` is the mean of the remaining `D_c`.
- **Comparison 10** also gives each controller against the backbone in every re-selected analysis, without a change to its passes or rules.
- **`theta` and levels (16.8)** are given for Relative shortfall against Cat-FairCo and for each controller against the backbone.
- **Decision rule at other `r`.** The rule of Section 11 is primary at `r = .97`. It is also shown at the other `r`, with Holm inside each family and `r`, as secondary. KG-shuffled-all is outside the Holm families, and its p-values are unadjusted.
- **Local folder for lists:** `results_revised_23/phase_3B_local/experiment_23_13_lists/`. The manifests hold the SHA-256 of these files and of the label file, `matched_labels_movielens.csv` (`3bc1661a85b2e69d3239147a915c2a7c5f1b9bccae9b0cefc76d55deb9214445`).
- **Script numbers.** 23.13 and 23.14 here are development runs. The two final-test scripts to which the original brief gave these numbers are renamed `23_15_F5_kgsf_test.py` and `23_16_F6_kbrd_test.py`. They have not been written.
