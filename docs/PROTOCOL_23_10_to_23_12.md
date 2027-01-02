# Protocol for experiments 23.10 to 23.12

**Status:** approved on 2026-12-29 with amendments A-E, before any 23.10-23.12 result exists. Later changes are logged in Section 14 as deviations, never edited in silently.

**Amendment 1 (2026-12-29, after 23.10, before 23.11): Section 15.** Where it differs from Sections 1-14, Section 15 applies.

**Evidence level.** 23.10-23.12 are **development evidence**. They use the warm and tune parts of validation, and those data already influenced the design of the method (Section 2). Cross-fitting protects against tuning settings on the turns that are scored. It does not undo earlier design choices.

---

## 1. Research questions

| | Question | Script |
|---|---|---|
| RQ1 | Does KG evidence improve the fairness-accuracy trade-off, compared with the same reranker without it? | `23_10_kg_ablation_matched_utility.py` |
| RQ2 | Where does the method stand against Cat-FairCo and the other baselines along the trade-off curve? | `23_11_tradeoff_curves.py` |
| RQ3 | Do the conclusions survive changes of popularity cut-offs, minimum group size, list length and candidate depth? | `23_12_sensitivity.py` |

---

## 2. Data and their history

### 2.1 Data used here

Warm + tune validation: **1,794 turns, 707 conversations** (warm 1,357 / 530, tune 437 / 177), identical for KGSF and KBRD. No held-out or test data are loaded.

### 2.2 Earlier use of the warm and tune parts

- **Tune (437 turns).** Used to choose the method and its settings in 23.02, 23.04-23.07, 23.09 and 23.09b, and in the archived 22.x line. The controller form, the soft KG weight, the grids and the locked settings all come from here.
- **Warm (1,357 turns).** Used to fill ledgers in some 23.02 and 23.04 settings, for the KG precision check in 23.06 and 23.09, and as exposure history in the archived line.
- **Backbones.** KBRD training used validation loss for early stopping (`run_kbrd_baseline.py`), so validation accuracy may be slightly optimistic.

### 2.3 Earlier use of the held-out part (492 turns, 176 conversations)

Neither backbone has a clean confirmation on this part.

| Backbone | `23.x` runs that scored it | Archived runs that scored the same 176 conversations |
|---|---|---|
| KGSF | **Five:** 23.02, 23.04 (first run), 23.03, 23.04, 23.08. The first four came before the final method was chosen. | 22.35E, **22.35F** (analysed again in 22.35G and 22.35H) and 22.35N. The KGSF-based M2 runs 22.00-22.02 used the same split rule and seed; 22.03 analysed 22.02. |
| KBRD | **Two:** 23.09 and 23.09b | 22.09, 22.10, 22.16, 22.18, 22.19 and 22.21 (22.20 analysed 22.19). Their manifests record 624 held-out events. |

Archived runs used other methods and another fairness measure, but they shaped the project on the same conversations.

### 2.4 Earlier use of the test split (4,003 events, 3,035 turns, 1,283 conversations)

Sources: script headers and paths, `KG_FairCRS_Final_Experimental_Evidence_2026.md`, README and manifests outside the locked folder. No test file was opened. A script shows what it was written to read; it does not prove by itself that it was run.

| Backbone | Experiments that read or scored the test split |
|---|---|
| KGSF | M2 evaluation on KGSF scores (`evaluate_adaptive_m2_final_test.py`, `evaluate_m2_with_kgsf_baseline.py` and analyses, from 2026-10-28); 22.08, 22.08B, 22.15; 22.23 (M2 results); 22.27A and 22.27A2 (exports); 22.28-22.34; 22.35J, packaged in 22.35L; 23.01 |
| KBRD | 22.22 (export); 22.24A-22.24D; 22.25 and 22.26; 22.28 (reads the 22.24 outputs) |

Consequences:

1. The test split is **previously examined for both backbones**. It must not be called untouched or unseen. The earlier statement "22.22-22.34" is correct but incomplete: KGSF use began before 22.22, and 23.01 came after 22.35J.
2. **Test information reached the `23.x` design.** 23.01 measured which popularity levels appear in the KGSF test candidate pools, and the README gives that as the reason for choosing S3 over S5. The KG weight `exp(-rank/50)` uses the constant 50 fixed in 22.31, a script that works on KGSF test candidates. (The exponential form came earlier, from 22.18 on KBRD validation, which had 50 in its grid but was not limited to it.)
3. **Disclosure to use in the paper.** The S3 grouping and the KG decay constant 50 were partly informed by test data. The test splits of both backbones were examined in earlier experiments. F5 and F6 are therefore re-evaluations, not clean confirmations.
4. **Unintended search (2026-12-29, Phase 3B).** A text search for genre code covered the whole repository and removed `results_final_test_m2` only from its output. It may have opened `.py`, `.md` or `.ipynb` files in `results_final_test_m2/` and in the copy under `KG_FairCRS_FINAL_EVIDENCE_INPUTS/results_final_test_m2/`. No content from these folders was displayed, and no result used it. All later searches exclude the folder in the search command itself.
5. What can be said: no `23.x` reranker has been run on the test split. F5 and F6 will be **frozen-setting re-evaluations on a previously examined split**.

---

## 3. Fixed definitions

Groups, merit, exposure, disparity `D_c` and `F`, the reranker and constraints C1-C3 are those of the brief, Section 2. Phase 0 checked them against the code. Primary values: S3, `n_min = 5`, `K = 10`, `N = 500`, `tau_q = 0`, `alpha = 0`.

**Zero exposure.** For the ledger before turn `tau`:

- `V_c = 0`: the correction for every level of `c` is 0.
- `V_c > 0` but level `p` has none: `theta_{c,p} = 0`, so its deficit is the maximum, 1.

**Items with no correction.** Movies without a genre label (6,356 of 6,924), and the **17 of 568 labelled movies** that are in no comparable cell.

**Utility.** `Y_tau` is a set: `revised_faircrs/targets_2310.py` counts a repeated target once. On warm + tune, 17 turns contain 26 repeated pairs (2,386 listed, 2,360 distinct). Deduplicated utility is primary and is used for selection. Utility with the old count is reported beside it.

**Shared categories.** Paired contrasts and main tables compute `F` on the categories exposed by **all** systems being compared. Each system's own `F` and coverage are reported next to it. In the bootstrap, the shared set is recomputed in every replicate and its size is reported.

**Near-flat turn.** The population standard deviation of the 500 raw backbone scores is below **0.1**.

| Backbone | Near-flat turns | Turns where no candidate has a KG rank |
|---|---|---|
| KGSF | 0 | 301 |
| KBRD | 267 (15 %) | 300, of which 264 are near-flat |

The KBRD count is stable: 264 to 275 turns for any threshold from 0.05 to 0.3.

**Tie-break.** Candidates are sorted by adjusted score, compared as 64-bit floats without tolerance. Exact ties go to the better rank in the frozen backbone list. This is the existing rule, and it keeps `lambda = 0` identical to the backbone.

---

## 4. Cross-fitting

1. Sort the 707 conversation ids, shuffle them with `numpy.random.default_rng(2310)`, and cut them into five folds with `numpy.array_split`. Both backbones use the same folds.
2. Each fold is **its own sequence**: turns in ascending `source_record_index`, zero ledger at the start.
3. Every setting is run once on every fold. For evaluation fold `j`, selection pools the exposures and hits of the other four sequences. The selected setting is then scored on fold `j`.
4. The primary result pools exposures and hits over the five evaluation folds, then computes `F` and utility. Per-fold values are also reported.

| Fold | Conversations | Turns | Distinct pairs | Tune turns | Near-flat (KBRD) | Backbone coverage KGSF / KBRD |
|---|---|---|---|---|---|---|
| 0 | 142 | 368 | 481 | 88 | 51 | 11 / 11 |
| 1 | 142 | 346 | 482 | 67 | 52 | 14 / 9 |
| 2 | 141 | 362 | 467 | 90 | 57 | 12 / 12 |
| 3 | 141 | 342 | 460 | 93 | 55 | 11 / 10 |
| 4 | 141 | 376 | 470 | 99 | 52 | 11 / 12 |

**Effect of shorter sequences.** Selection and evaluation sequences have similar lengths (342-376 turns), so a selected `lambda` faces the ledger length it was chosen for. This has three costs:

- **More cold starts.** A category gets no correction until one of its movies is shown. Under the backbone alone, some categories are first shown only after 200-350 turns of a fold, or never. The pooled data contain five such starts instead of one, which weakens every ledger-based method and probably makes all their `F` values worse.
- **No long-run evidence.** The final test has one sequence of 3,035 turns. A `lambda` chosen on about 360 turns may not be the best there.
- **Noisy per-fold `F`.** Rare categories are missing in some folds, so per-fold values are descriptive.

Two descriptive checks follow: the turn at which each category is first exposed, per fold and system; and one single run over all 1,794 turns with the most frequently selected setting of each method.

---

## 5. Systems

| System | Code form | Free parameters |
|---|---|---|
| Backbone | frozen Top-10 | none |
| NoKG | ratio-deficit controller, `omega = 1` | `lambda` |
| **KG** (KG-FairCRS) | same, `omega < 1` | `lambda`, `omega` |
| KG, `omega = .5` | same, fixed `omega` | `lambda` |
| KG-shuffled | KG with `kappa` permuted within turn and level (Section 7) | `lambda`, `omega` |
| KG-shuffled-all | KG with `kappa` permuted within turn, across levels (Section 7) | `lambda`, `omega` |
| Cat-FairCo | category-level FairCo, `Vc` normalisation | `lambda` |
| Cat-FairCo + KG | same with the KG weight | `lambda`, `omega` |
| Global-FairCo | one ledger over levels | `lambda` |
| xQuAD-Cat, xQuAD-Pop | per-list, category cells or three levels | `gamma` |

---

## 6. Selection

**Grids, identical for both backbones and all arms:**

| Parameter | Values |
|---|---|
| `lambda` (19) | .5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512 |
| `omega` (4) | 0, .25, .5, .75 |
| `gamma` (10) | .05, .1, .2, .3, .4, .5, .6, .7, .8, .9 |

The `lambda` grid is that of 23.09 and contains the 23.07 grid. It is wide because `kappa <= 1` and the FairCo error is at most `m_{c,p}`, so these arms need a larger raw `lambda`. The value .15 for `omega` in 23.07 and 23.09 is dropped, as in the brief.

**Rule, the same for every method.** On the selection folds, a setting is feasible if:

- coverage is at least the backbone's coverage on the same folds, and
- Recall@10 retention and NDCG@10 retention are both `>= r`.

Choose the feasible setting with the lowest own `F`. Break ties by higher Recall@10, then smaller `lambda` (or `gamma`), then larger `omega`. If nothing is feasible, use the backbone (`lambda = 0`) for that fold and report it.

- Primary `r = .97`. Secondary `r = .99, .98, .95`.
- A selected value at either end of a grid is flagged.
- **Sensitivity 1:** the 23.07 neighbourhood rule at the same `r`.
- **Sensitivity 2:** KG has 76 settings and NoKG 19, so KG can sit closer to the accuracy limit. NoKG is also run on 76 log-spaced `lambda` values from .5 to 512. If the sign or the decision for KG - NoKG changes, this is reported next to the primary result.

---

## 7. Placebo (KG-shuffled)

- For each turn and popularity level, `kappa` is permuted uniformly among the candidates in at least one comparable cell. The 17 labelled movies outside comparable cells are left out: they never receive a correction, and including them would change the weights the other movies get.
- The generator is `default_rng([seed, b, source_record_index])`, with `b = 0` for KGSF and `1` for KBRD. A permutation therefore does not depend on the fold or the setting.
- **Seeds 1 to 20.** Each seed is tuned with the same grid, folds and rule as KG.
- **Contrast:** `F(KG)` minus the mean of `F` over the 20 seeds, computed inside each bootstrap replicate on the categories exposed by KG and all 20 seeds. The Recall@10 contrast is defined the same way.
- **Second placebo, KG-shuffled-all (secondary, outside the Holm family).** `kappa` is permuted among all comparable-cell candidates of the same turn, ignoring the popularity level. Same seeds, grid, folds, rule and contrast definition; the generator is `default_rng([seed, b, source_record_index, 1])`. It changes more values, but it also breaks the link between `kappa` and popularity level, so it is not a pure test of dialogue information. It is run on all turns, not in the sensitivity analyses of Section 12.
- The spread over seeds is reported. Seeds are fixed in the primary interval; a secondary interval also resamples them.

**How much there is to shuffle** (counted on the inputs with five trial permutations; no list was reranked):

| Level | Mean group size KGSF / KBRD | Groups that can change | Candidates whose `kappa` changes |
|---|---|---|---|
| `{0-1}` | 4.8 / 8.2 | 40 % / 40 % | 24 % / 15 % |
| `{2-5}` | 8.7 / 8.9 | 65 % / 58 % | 32 % / 26 % |
| `{>=6}` | 11.1 / 9.3 | 68 % / 66 % | 33 % / 38 % |

About 75 % of turns can change at all (KGSF 75.5 %, KBRD 74.5 %). The placebo is therefore close to KG by construction, and this contrast may be small even if the graph is useful. 23.10 will report the same rates for the protocol seeds and for both placebos.

**Was the primary placebo informative?** Each placebo is also run at KG's own selected settings. The *display change* is the share of comparable-cell movies shown by either system that are not shown by both in the same turn, averaged over seeds. If the interval of KG - KG-shuffled includes 0 and the display change is below **10 %**, the primary placebo is called too weak to be informative.

---

## 8. Outcomes

**Primary contrasts (4):** KG - NoKG and KG - KG-shuffled, on KGSF and on KBRD; `F` at `r = .97`, `n_min = 5`. Negative values favour KG.

**Secondary:** the other `r` values; KG with `omega = .5`; Cat-FairCo + KG against Cat-FairCo; `n_min = 3`; NDCG@10 and MRR@10; mean and worst `theta_min`; coverage; realised retention; the old utility count.

**Reverse direction (secondary).** For each arm, choose the setting with the highest Recall@10 among those with sufficient coverage and `F` at most 25 %, 15 % or 10 % of the backbone's on the selection folds. Then compare Recall@10 on the evaluation folds. Ties go to lower `F`, then smaller `lambda`, then larger `omega`. If nothing qualifies, the backbone is used and this is reported.

**Descriptive:** `F` at equal realised retention, interpolated linearly along each method's curve from .95 to 1.00 in steps of .01; recall on long-tail targets with counts.

---

## 9. Statistics

- **Bootstrap.** Resample the 707 conversations with replacement, using the same draw for all systems. 2,000 replicates; seeds 23100 (23.10), 23110 (23.11), 23120 (23.12). 95 % percentile intervals. `F` and the shared categories are recomputed in every replicate.
- **p-value.** From the same replicates `d_1..d_B` of a contrast, `p = min(1, 2 * min(1 + #{d_b >= 0}, 1 + #{d_b <= 0}) / (B + 1))`. This is a two-sided bootstrap tail probability that matches the percentile interval. It is not an exact randomisation test. The smallest possible value is .001.
- **Holm.** Applied to the four primary contrasts. Everything else is unadjusted and labelled secondary or exploratory.
- **Invalid replicates** (no shared category) are dropped and counted.
- **Bias check.** `F` is convex in the exposure shares, so its bootstrap distribution can shift upwards. The bootstrap mean of each contrast is reported next to the point estimate. If the point estimate lies outside its interval, this is stated.
- **What the interval covers.** Sampling of conversations, with displayed lists held fixed. It does not cover re-running the ledger, re-selecting settings or another fold assignment.

---

## 10. Margins (proposed, need approval)

The KG effects from earlier runs are known to everyone involved, so the margins cannot be fully blind. The reasons below do not use them.

### 10.1 `F`: 0.15

- **Meaning.** `D_c` equals the merit-weighted mean of `(theta - 1)^2`, so `F` is an average squared deviation from parity. Starting at parity in a category with the overall labelled level sizes (432 / 103 / 33), moving 9 percentage points of exposure from the lowest to the highest level gives `D_c = 0.15`. For 0.10 the shift is 7 points, for 0.20 it is 10 points.
- **Practical value.** In the saved tune sweeps of NoKG near `r = .97`, giving up one more point of Recall retention lowers `F` by about .18-.25 on KGSF and .07 on KBRD. A graph component worth less than this could be replaced by a slightly looser accuracy limit. 0.15 lies between the two backbones.
- **Limit.** If a comparator already reaches `F < 0.15`, a reduction of 0.15 is impossible. Section 11 checks this first.

### 10.2 Recall@10: 0.003

This is half of the accuracy the primary limit allows any method to lose (3 % of about .20 is .006). It equals about 7 of 2,360 pairs.

### 10.3 Can the data detect such effects?

Planning uses only the **widths** of the saved intervals between rerankers with 176 conversations: half-widths of .17-.34 for `F` and up to .007 for Recall@10. Scaling by `sqrt(176/707) = .5` gives expected half-widths of about **.08-.17 for `F`** and **.001-.004 for Recall@10**. Each arm is re-selected per fold here, so real widths may be larger.

Normal approximation for one contrast, with the strictest Holm step:

| Margin | Half-width | Chance of passing the `F` part of "Supported" if the true reduction is .2 / .3 | Chance of "No meaningful benefit" if the true effect is 0 |
|---|---|---|---|
| 0.10 | .08 | .99 / 1.00 | .41 |
| 0.10 | .12 | .80 / .99 | 0 |
| 0.10 | .15 | .54 / .92 | 0 |
| **0.15** | .08 | .89 / 1.00 | .93 |
| **0.15** | .12 | .80 / .99 | .41 |
| **0.15** | .15 | .54 / .92 | 0 |
| 0.20 | .08 | .50 / .99 | 1.00 |
| 0.20 | .12 | .50 / .95 | .83 |
| 0.20 | .15 | .50 / .90 | .48 |

- A true reduction **equal** to the margin passes at most half the time, because the estimate itself must reach the margin.
- With 0.15, reductions of about **.18-.26** are detectable with 80 % power for one contrast. "Supported" needs two contrasts plus the Recall@10 condition, so its real power is lower.
- For Recall@10, a true difference of 0 rules out a .003 loss with probability about .99 at a half-width of .0014, .78 at .0022 and .38 at .0035.
- **Conclusion:** the data can detect large KG effects. They may be unable to separate a small effect from none, and "Unresolved" is a realistic outcome.

---

## 11. Decision rule for RQ1

Applied separately to each backbone, in this order. The first rule that fits decides.

1. **Not testable at this margin.** The pooled evaluation `F` of NoKG, or the mean `F` of KG-shuffled over seeds, is below 0.15. The values used are those entering the contrasts, on shared categories. All effects and intervals are still reported, and the margin does not change.
2. **Supported.** For **both** KG - NoKG and KG - KG-shuffled:
   - the Holm-adjusted `p < .05`;
   - the 95 % interval for `F` lies entirely below 0;
   - the point estimate of the `F` reduction is at least the `F` margin;
   - the lower end of the 95 % interval for the Recall@10 difference is above minus the Recall@10 margin.
3. **No meaningful benefit.** Both 95 % intervals for `F` lie entirely inside (-margin, +margin).
4. **Unresolved.** Anything else. The word "promising" is not used.

If a point estimate favours the comparator, or an interval lies entirely above 0, this is stated in the first sentence of the result, whatever the label.

**Meaning for the claims and the title.**

- Supported on both backbones: a general claim that the graph improves the method is allowed.
- Supported on one backbone: only a claim specific to that backbone.
- Otherwise: no claim that the graph improves the method.

"Knowledge-Grounded" may still describe the CRS setting in every case. The author and supervisor decide the final title.

---

## 12. Sensitivity analyses in 23.10

All turns stay in the primary analysis. Each analysis below removes turns before the sequences are built and repeats selection and evaluation. The backbone reference uses the same turns.

| Analysis | Backbone | Reason |
|---|---|---|
| Without near-flat turns | KBRD (KGSF has none) | Tiny corrections reorder these lists freely |
| Without turns that have no KG rank | both | With `omega = 0`, KG makes no correction there while NoKG does, so KG - NoKG partly measures *when* the reranker acts. KG-shuffled is not affected. |

---

## 13. Scripts 23.11 and 23.12

### 13.1 `23_11_tradeoff_curves.py`

- Systems: backbone, KG, NoKG, Cat-FairCo, Cat-FairCo + KG, Global-FairCo, xQuAD-Cat, xQuAD-Pop.
- Every setting is saved with `F` (own and shared), coverage, mean and worst `theta_min`, Recall, NDCG, MRR and the exposure share of labelled items.
- Figure: `F` against Recall@10 retention, one panel per backbone, selected points marked, reduced coverage marked.
- KG against Cat-FairCo at each `r`, with intervals. A tie is called a tie. `theta_min` is secondary. The smallest supported groups are mostly the *popular* levels, so a gain there is not long-tail protection.
- **Unlabelled replacement.** Per turn, movies entering the list are paired in rank order with movies leaving it: labelled with labelled first, then labelled with unlabelled. `F` is computed for the backbone, for the lists with only labelled-for-labelled swaps, and for the full lists. The two steps split the improvement. This is descriptive and depends on the pairing order.

### 13.2 `23_12_sensitivity.py`

Systems: backbone, KG, NoKG, Cat-FairCo. One factor changes at a time, and settings are selected again for each value.

| Factor | Values |
|---|---|
| Popularity cut-offs | S3 `{0-1},{2-5},{>=6}`; S3-low `{0-1},{2-3},{>=4}`; S3-high `{0-2},{3-9},{>=10}` |
| `n_min` | 3, 5, 10 |
| `K` | 5, 10, 20 |
| `N` | 100, 200, 500 |
| Order | primary, and 20 random conversation orders (seeds 1-20) |
| Decay constant in `kappa = exp(-rank/t)` | 25, 50, 100 (KG only; the other systems do not use it) |

- **Cut-offs** were chosen from training counts only. One scheme lowers the upper cut, the other raises both. With `n_min = 5` they give 14 categories / 36 cells (S3), 12 / 33 (low) and 12 / 28 (high). `n_min = 10` with S3 gives 11 / 25.
- **Decay constant.** 50 was fixed in a script that works on KGSF test candidates (Section 2.4), so nearby values are checked. `kappa` is recomputed from the stored KG ranks.
- **Order.** Whole conversations are permuted within a fold and turns keep their order within a conversation. The settings selected under the primary order are kept.
- **Position weights for any `K`:** `w(k) = 1/log2(1 + k)` for `k = 1..K`, used in the ledger, the evaluation and the bootstrap. Utility is then measured at the same `K`. The code fixes the length at 10, so Phase 4 adds a new module, with a test that `K = 10` gives identical lists, `F` and utility.
- **Report:** whether the ranking of methods and the sign of the main contrasts hold. Table note: `F` is not comparable in size across different groupings.

---

## 14. Seeds, outputs, runtime, deviations

**Seeds:** folds 2310; bootstrap 23100, 23110, 23120; placebo-seed resampling 23101; placebo 1-20; conversation orders 1-20.

**Outputs** (each script refuses to overwrite):

| Script | Folder in `results_revised_23/` | Files |
|---|---|---|
| 23.10 | `experiment_23_10_kg_ablation/` | `folds.csv`, `all_settings_by_fold.csv`, `selected_settings.csv`, `main_table.csv`, `primary_contrasts.csv`, `secondary_contrasts.csv`, `placebo_by_seed.csv`, `placebo_change_rates.csv`, `decision.csv`, `reverse_direction.csv`, `interpolated_curves.csv`, `longtail_recall.csv`, `first_exposure.csv`, `single_run_check.csv`, `sensitivity.csv`, `displayed_lists_selected.csv` |
| 23.11 | `experiment_23_11_tradeoff/` | `all_settings.csv`, `selected_settings.csv`, `main_table.csv`, `kg_vs_catfairco.csv`, `unlabelled_replacement.csv`, `fig_tradeoff.pdf` |
| 23.12 | `experiment_23_12_sensitivity/` | `all_settings.csv`, `selected_settings.csv`, `main_table.csv`, `contrasts.csv`, `ranking_stability.csv`, `order_runs.csv`, `fig_sensitivity.pdf` |

Every folder also holds `tables.tex`, `console_output.log` and `experiment_manifest.json` (git state, seeds, input SHA-256, `test_split_accessed: false`).

**Expected runtime.** One pass over 1,794 turns takes 0.4-0.6 s before scoring (measured). With 8 worker processes on this 20-thread machine:

| Script | Passes, both backbones | Estimate |
|---|---|---|
| 23.10 | about 11,500 (over 90 % are placebo runs) | 15-30 min |
| 23.11 | about 460 | 2-4 min |
| 23.12 | about 2,400, plus the order runs | 5-12 min |

Each script first runs on a small subset.

**Deviation log:**

- 2026-12-29: main method and scope of 23.11 changed after seeing 23.10. See Section 15.
- 2026-12-29: an unintended text search may have opened files in the test-split folder. See Section 2.4, item 4.
- 2026-12-29: 23.12 is paused for an audit of the genre labels (Phase 3B, `docs/GENRE_MATCHING_RULE.md`).
- 2026-12-29: Amendment 2 (`docs/AMENDMENT_2_NEW_LABELS.md`) repeats 23.10 and 23.11 with MovieLens labels. Approved, conditional on the hand check of the labels.
- 2026-12-29: the hand check of the MovieLens labels was reduced from 100 to 50 matches after the first 50 answers were known. The reduced rule was set after seeing the answers and is not the original pass rule. It was met (50 of 50). See `docs/GENRE_MATCHING_RULE.md`, change log, and Amendment 2, Section 16.2.
- 2026-12-29: **final-test scripts renamed.** The original brief called them `23_13_F5_kgsf_test.py` and `23_14_F6_kbrd_test.py`. They are now `23_15_F5_kgsf_test.py` (F5, KGSF) and `23_16_F6_kbrd_test.py` (F6, KBRD), because 23.13 and 23.14 are development runs under Amendment 2. Neither final-test script has been written or run.
- 2026-12-29: descriptive analysis of bias before reranking added (Amendment 2, Section 16.13), before any `F` with the new labels was computed.
- 2026-12-29: **unplanned check, run after the 23.13 results were known.** `kappa` was correlated with the backbone rank on the inputs (mean Spearman per turn: KGSF .107, KBRD .118; positive means better-ranked candidates have higher `kappa`). It is descriptive and enters no decision rule. It was first run ad hoc and saved on 2026-12-30 as `23_13b_kappa_rank_check.py`, which reproduces the same values.
- 2026-12-30: Amendment 3 (`docs/AMENDMENT_3_RANK_MATCHED_PLACEBO.md`), **designed after seeing 23.13, 23.14 and the unplanned check**: rank-matched placebo (23.17), KG arms against the baselines (23.18) and a redrawn trade-off figure (23.19). Committed before any of these was run.
- 2026-12-30: 23.17 to 23.19 run once, no deviations. **Note on 23.17:** for Cat-FairCo on KGSF at `r = .97` the result is `F(KG)` minus placebo = -.186 [-.244, -.093], Holm `p` = .004, reading "Not explained by backbone rank", **with a display change of 9.4 %**. That is below the 10 % rule, so this placebo is not informative by that rule. The reading needs an informative placebo only for a tie, so it stands, but the 9.4 % is always reported beside it. The display change of the other three primary contrasts is 10.6 % to 20.0 %.
- 2026-12-30: Amendment 4 (`docs/AMENDMENT_4_OTHER_CONVERSATION_PLACEBO.md`), **designed after seeing 23.17**: other-conversation placebo (23.20), equal search for the baselines (23.21) and figure markers (23.22). Committed before any of these was run. **It is the last placebo on these 707 conversations.**
- 2026-12-30: 23.21 and 23.22 run once, no deviations. **23.20: one deviation.** Two full runs (11:38 and 12:12) were cut off by crashes of the computer. No contrast had been printed or saved. The run was restarted from the beginning with the same analysis code and fewer workers. Logs: `results_revised_23/experiment_23_20_interrupted_attempts/`.
- 2026-12-30: **result of 23.20 (exploratory).** Reading "The gain depends on the current dialogue" in all four primary contrasts, and KG beats the static order in all four. The Recall@10 condition is met on KGSF and **not met on KBRD**. Part of the gain may come from movies already mentioned in the dialogue; 23.20 cannot tell.
- 2026-12-30: Amendment 5 (`docs/AMENDMENT_5_REPEATED_MOVIES.md`), **designed after seeing 23.20**: check whether the gain depends on movies already mentioned in the dialogue (23.23). A validity check, not a new placebo. Committed before anything in it was run.
- 2026-12-30: 23.23 run once: "Not shown to survive the removal of repeated movies" in all four readings. Closing check 23.24 (23.13a without repeated movies, post hoc) run once: amplification holds on KGSF and KBRD. **ReDial development is closed**; see `docs/REDIAL_EVIDENCE_SUMMARY.md`.
- 2027-01-02: Amendment 6 (`docs/AMENDMENT_6_BUDGETED_CORRECTION.md`), 23.25 run once, no deviations; exploratory. **Decision "Positive on both backbones"; reading "Lower F, accuracy not settled"** on KGSF, on KBRD and on KBRD without near-flat turns. Recall@10 kept on the evaluation folds was below 97 % of the backbone (96.8 %, 96.0 %, 95.6 %). No shown benefit of the budget over a tuned fixed price; on KBRD with all turns it was worse. Before the run, one test was fixed for Windows worker processes (`d524c55`, test only). **ReDial development is closed again.**

---

## 15. Amendment 1 (2026-12-29): main method and 23.11

Written after the 23.10 results (commit `908a3be`) and before any 23.11 run. Folds, seeds, grids, margins and the selection rule do not change.

### 15.1 Main method

The main method is now the reranker **without** the graph (`omega = 1`, called NoKG in 23.10). This change **follows from the 23.10 results**: KG did not beat its own placebo on either backbone. KG is reported as a negative ablation. Outputs use the neutral name **Relative shortfall**. The version with the graph is called Relative shortfall + KG.

### 15.2 Main comparison: Relative shortfall against Cat-FairCo

Both controllers keep the same ledger, add `lambda` times a correction to the backbone score, average it over an item's comparable cells, and apply no correction while `V_c = 0`. They differ only in the shortfall of a cell (`revised_faircrs/rerank.py` at commit `908a3be`):

| Method | Shortfall of cell `(c,p)` | Code |
|---|---|---|
| Relative shortfall | `max(0, 1 - e/m)`, the missing share **relative to** the target share | lines 60, 63, 65; applied in line 99 |
| Cat-FairCo | `max(0, m - e)`, the missing share in **absolute** terms | lines 121, 125; applied in line 126 |

Since `m - e = m (1 - e/m)`, the Cat-FairCo shortfall is exactly `m_{c,p}` times the relative one. The methods differ by one weight per cell. For the same relative gap, Cat-FairCo corrects a small group less, in proportion to its size.

**Already seen.** The 23.10 tables contain pooled `F`, utility and `theta_min` for both methods at **all four** `r` values, and these were known before this amendment. At `r = .97`: `F` 1.196 and 1.195 on KGSF, .055 and .056 on KBRD. Paired intervals between the two methods had not been computed. **23.11 is exploratory.** No multiplicity correction is applied, and no result is called confirmed.

### 15.3 Labels

Given separately for `F` and Recall@10, for each backbone and each `r`. Margins: 0.15 for `F`, 0.003 for Recall@10. Checked in this order:

1. **At floor** (`F` only): both methods have pooled `F` below 0.15 on the shared categories. Not called equivalent.
2. **Better / Worse:** the 95 % interval excludes zero and the point estimate is at least the margin, in favour of / against Relative shortfall.
3. **Equivalent:** the interval lies strictly inside the margin on both sides.
4. **Unresolved:** anything else.

The same labels are used against the other baselines. The number of folds in which a method falls back to the backbone is reported next to every label.

### 15.4 Mechanism: `theta_min` and small groups

**Expectation:** the relative rule raises `theta_min`, because it does not shrink the correction of small groups.

- Paired differences, with intervals, in the mean and in the worst `theta_min` over shared categories.
- **Smallest groups:** `theta` of the cell with the smallest merit in each comparable category. Of these 14 cells, **8 are the popular level `{>=6}`, 6 are the middle level `{2-5}`, and none is `{0-1}`.**
- **By level:** for each popularity level, the mean over cells of `theta` and of the shortfall `max(0, 1 - theta)`, with paired intervals.
- A gain in the middle or popular level is not called long-tail protection. Only `{0-1}` could support that term.

### 15.5 Post hoc control inside Cat-FairCo

**Cat-FairCo + KG-shuffled** is added: `kappa` permuted within turn and popularity level, seeds 1-20, with the generator, grid, folds and rule of Section 7. The contrast is `F(Cat-FairCo + KG)` minus the mean over seeds, at every `r`. It is added **because** Cat-FairCo + KG had the lowest `F` on KGSF in 23.10 without having a placebo, so it is post hoc. The labels of 15.3 apply.

### 15.6 Robustness of the main comparison

- **Without KBRD near-flat turns:** selection and evaluation are repeated for all systems. KGSF has none.
- **Leave one fold out:** each fold is dropped from the pooled evaluation in turn. Selected settings stay as they are.

### 15.7 Other details

- **Reuse of 23.10.** 23.10 did not store exposure vectors for every setting, so the four shared arms are recomputed with the same code. The script stops unless every per-fold value equals the saved 23.10 value.
- **Equal realised retention.** `F` is interpolated along each method's pooled curve (Section 8). The settings are not cross-fitted there, so this is descriptive.
- **Replacing unlabelled movies.** This refines Section 13.1. For each turn, movies entering and leaving the backbone list are paired in rank order, labelled with labelled first. `F` is then computed after three steps: (1) labelled-for-labelled swaps, in place; (2) all remaining swaps, in place, which are mainly labelled for unlabelled; (3) the final order. The share of the total reduction due to step 2 is the part that comes from replacing unlabelled movies. The split depends on the order of the steps and is descriptive.
- **Figure.** One panel per backbone and one for KBRD without near-flat turns.
- **Extra output files:** `main_comparison.csv`, `theta_min.csv`, `by_level.csv`, `placebo_catfairco.csv`, `baseline_contrasts.csv`, `leave_one_fold_out.csv`, `interpolated_curves.csv`, `main_table_by_fold.csv`. `main_comparison.csv` replaces `kg_vs_catfairco.csv`.
- **Runtime:** about 5,300 passes, 3-6 min.
