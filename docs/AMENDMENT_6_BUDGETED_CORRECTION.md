# Amendment 6: one test of the budgeted gradient correction (23.25)

**Status: written on 2027-01-02, before any run on ReDial data.** The method was designed after the results up to 23.24 were known. This text extends `PROTOCOL_23_10_to_23_12.md` as Section 20. Where it is silent, Amendment 5, then Amendment 2, then the protocol apply.

**ReDial development was closed on 2026-12-30** (`REDIAL_EVIDENCE_SUMMARY.md`). The author reopened it on 2027-01-02 for **this one test only**. After it, ReDial development is closed again, whatever the result.

## 20.1 Question

Does the new correction lower `F` more than Cat-FairCo, when both are chosen under the same accuracy limit and movies already mentioned are not eligible?

- **Exploratory.** The same 707 conversations were used many times. Nothing here is called confirmed.
- **Unchanged:** labels, groups, `F`, the margins (0.06 for `F`, 0.003 for Recall@10), the five folds, the zero ledger per fold, the selection rule at `r = .97`, bootstrap seed 23100 with 2,000 replicates, and the near-flat rule.
- Warm + tune validation only. No held-out part, no test split, no training of a recommender, no new retrieval.

**Known before writing.** `F` after removal at `r = .97` (23.23): Cat-FairCo 2.768 on KGSF, 2.040 on KBRD, 2.495 on KBRD without near-flat turns. An earlier correction based on a clipped and normalised gradient ("Form 2") was tried in 23.02 to 23.06 with the old labels and was replaced. The new method has been run on generated data only.

## 20.2 Pools

Exactly those of Section 19.4: mentioned movies removed for **every** system, including the backbone; refilled to 500 from the saved full-catalogue scores; mentioned targets left out of the accuracy measures. All turns stay in `F`.

## 20.3 The new method

**Calibrated relevance.** `rho(i)` is a softmax over the 500 eligible movies of `z = a_s * score - a_r * log(rank) + a_g * kappa`, with all coefficients >= 0, fitted by maximum likelihood with the remaining targets. `kappa = 1 / log2(1 + retrieval rank)`, and 0 without a link. This replaces `exp(-rank / 50)` in the new method only.

**Correction.** For a group `(c, p)` with ledger exposure `V` (plus the prior `v0 * m`), category total `V_c`, `theta = (V / V_c) / m`, `D_c = sum_p m (theta - 1)^2`, and turn number `t` within the fold:

`g = 2 t / (18 V_c) * (1 + D_c - theta)`

A movie gets the **sum** over its groups. The list is the top 10 by `rho + lambda * g`.

**Budget.** `eps` is the share of estimated utility that may be given up, cumulated over the turns. If a list exceeds what is left, `lambda` is halved, up to 11 times, then set to 0. After each turn `lambda` rises if allowance is unused and falls if the turn was expensive.

**Fixed now and not tuned:** `v0 = 1`, step `eta = 0.1`, first price `0.001`, 12 prices before 0. Only `eps` is selected.

## 20.4 Systems

| | System | Relevance | Correction | Selected, 26 values each |
|---|---|---|---|---|
| | Backbone | raw score | none | none |
| | Relative shortfall | raw score | 23.13 | `lambda`, grid of 23.13 |
| **Comparator** | **Cat-FairCo** | raw score | 23.13 | `lambda`, grid of 23.13 |
| **Main** | **Gradient + budget** (no graph) | `rho`, `a_g = 0` | `g` | `eps`, geometric from .002 to .6 |
| a | Gradient, fixed price | `rho`, `a_g = 0` | `g`, no budget | `lambda`, geometric from .0001 to 10 |
| b | Cat-FairCo on `rho` | `rho`, `a_g = 0` | Cat-FairCo | `lambda`, geometric from .0001 to 10 |
| c | Gradient + budget + KG | `rho` with `a_g` | `g` | `eps`, as in the main system |
| d | `rho` with KG, no correction | `rho` with `a_g` | none | none |

`a_s` and `a_r` are fitted again when `a_g` is included.

**Selection.** As before: four folds choose the setting for the fifth. Lowest `F` with coverage at least that of the backbone, and Recall@10 and NDCG@10 at least 97 % of the backbone **with the same movies removed**. If nothing qualifies, the backbone is used and counted as a fallback.

**No target of the evaluated fold is used.** For evaluation fold `j`, the coefficients come from the other four folds. During selection, the lists of a fold `k` use coefficients fitted without `k` **and** without `j`. This needs 5 + 20 sequences per setting.

**KBRD without near-flat turns:** fitting, selection and evaluation are all repeated.

## 20.5 Main comparison and reading, fixed now

`F(Gradient + budget) - F(Cat-FairCo)`, `n_min = 5`, all turns, on KGSF and on KBRD. **Holm over these two.** For KBRD without near-flat turns, the same family with KBRD replaced.

| Reading | Condition |
|---|---|
| **Better** | `F` lower by at least 0.06, 95 % interval below zero, Holm `p` < .05, **and** the lower limit of the Recall@10 difference is above -0.003 |
| **Lower F, accuracy not settled** | The three `F` conditions hold, but not the Recall@10 condition |
| **Worse** | `F` higher by at least 0.06 and the interval above zero |
| **Not shown to be better** | Anything else |

- **The Recall@10 condition is strict.** In 23.23 the lower limits for systems with similar accuracy were between -.001 and -.007. "Accuracy not settled" can therefore occur without a real loss. It is not evidence of equal accuracy.
- **KBRD** counts as positive only if the reading is one of the first two with **and** without near-flat turns.

**Decision**

- **First two readings on both backbones:** the method goes on to the remaining experiments, on other data.
- **On one backbone only:** the gain is reported as limited to that backbone. The method is not called better in general.
- **On neither:** the method is not presented as an improvement over Cat-FairCo. It is not changed and tried again on ReDial.

## 20.6 Secondary comparisons

Differences with 95 % intervals, without a correction for multiple comparisons and without a claim:

1. Main against (a): does the budget add anything to a tuned fixed price?
2. Main against (b): does the gradient add anything once Cat-FairCo uses the same calibrated relevance? **If the main system beats Cat-FairCo but not (b), the gain comes from the calibration and is described so.**
3. (c) against main, and (d) against the backbone: does the graph change `F` or accuracy? A difference is not evidence of dialogue information, because there is no placebo in this test.
4. Main against relative shortfall and against the backbone.

**Also reported:** `theta` and exposure by popularity level, hits by level, labelled exposure share, retention, selected settings, fallbacks, settings on a grid edge, fitted coefficients, and the estimated share of utility given up next to the measured accuracy loss.

## 20.7 Checks and run

- The script stops unless: the pools without removal equal the frozen pools; the backbone, relative shortfall and Cat-FairCo give the values saved by 23.23; the fast code equals the step-by-step reference of the method; every fit satisfies its optimality conditions; and no mentioned movie is displayed.
- Tests on generated data and a smoke run that prints only checks come first. Then the script runs **once**. If a bug is found after results are seen, work stops, the output is kept, and it is reported.
- Folder: `results_revised_23/experiment_23_25_budgeted_correction/`. No movie-level labels, mentions, rankings or displayed lists are saved.
