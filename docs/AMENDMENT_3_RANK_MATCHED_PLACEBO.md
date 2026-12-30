# Amendment 3: rank-matched placebo, KG arms against baselines, figure

**Status: written on 2026-12-30, designed AFTER seeing the results of 23.13, 23.14 and the unplanned check 23.13b.** Nothing described here had been run when this text was committed. It extends `PROTOCOL_23_10_to_23_12.md` as Section 17. Where it is silent, Amendment 2 (Section 16) and the protocol apply.

## 17.1 Why, and what kind of evidence

- **What 23.13 showed.** At `r = .97`, each controller with KG had lower `F` than with KG-shuffled, on both backbones: -.367 and -.514 for Relative shortfall, -.222 and -.359 for Cat-FairCo (KGSF, KBRD). The pre-set outcome was still "Unresolved" in all four cases, because the Recall@10 condition was not met.
- **What could explain it.** KG-shuffled permutes `kappa` within a turn and popularity level. This also breaks any link between `kappa` and the **backbone rank**. The unplanned check 23.13b found such a link: mean Spearman .107 (KGSF) and .118 (KBRD), where better-ranked candidates have higher `kappa`. A correction placed on better-ranked candidates changes the list at a lower cost, so part of the gain might come from rank and not from the dialogue.
- **Post hoc and exploratory.** The question, the bins and the reading were set after seeing those results, on the same 707 conversations. Nothing here is called confirmed.
- **Unchanged:** labels, `F` margin 0.06, Recall@10 margin 0.003, folds, ledger, grids, selection rule, `r`, bootstrap, near-flat rule. The outcome of 23.13 is not revised by this amendment.
- The held-out part and the test split are not used.

## 17.2 Rank-matched placebo (`23_17_rank_matched_placebo.py`)

**Definition.** `kappa` is permuted uniformly among the comparable-cell candidates that share the same **turn, popularity level and backbone-rank bin**.

- **Bins:** 1-50, 51-100, 101-200, 201-500. The rank is the position in the full Top-500 list of the turn, taken before any pool reduction.
- **Generator:** `default_rng([seed, b, source_record_index, 2])`, with `b = 0` for KGSF and `1` for KBRD. The last entry separates it from the two existing placebos.
- **Seeds 1 to 20.** Each seed is tuned like KG: the same 26 x 4 grid, five folds, cross-fitted selection and `r` = .99, .98, .97, .95, with .97 primary.
- **Systems:** Relative shortfall and Cat-FairCo, on KGSF and KBRD (all turns), and on KBRD without near-flat turns with selection repeated (16.7).
- **KG and the backbone are not run again.** Their lists come from the saved 23.13 files, checked by SHA-256. The script stops if the saved 23.13 values of KG are not reproduced.

**Primary contrasts (4):** `F(KG)` minus the mean `F` over the 20 seeds, for both controllers and both backbones, at `r = .97`, `n_min = 5`, all turns. Shared categories, 2,000 replicates, seed 23100 and the placebo-seed resampling (23101) are as in 23.13. **Holm over these four contrasts together.** 23.13 used one family per controller; here there is one family.

**Secondary:** the other `r`, and KBRD without near-flat turns, each with Holm over the same four contrasts (KGSF has no near-flat turns, so its all-turn values are used).

### Is the placebo informative?

The rule of Section 7 is used without change: the placebo is run at KG's own selected settings, and the display change is averaged over seeds. **If it is below 10 %, the placebo is not informative** and a tie says nothing.

Always reported:

1. **Share of `kappa` values changed** among comparable-cell candidates, by level and in total, and the share of turns with any change. The 23.13 placebo is shown next to it.
2. **Remaining `kappa`-rank correlation**, for KG, the 23.13 placebo and the rank-matched placebo:
   - *Total:* the calculation of 23.13b. If the placebo works, it stays close to that of KG.
   - *Within groups:* `kappa` and rank are both converted to ranks within the turn and centred within each group of level and bin, then correlated per turn. For KG this is the link to rank that the bins do **not** control. For the placebo it should be about 0.

### Reading, fixed now

For each controller and backbone, at `r = .97`:

| Reading | Condition |
|---|---|
| **Not explained by backbone rank** | KG has lower `F` by at least 0.06, the 95 % interval excludes zero, and the Holm-adjusted `p` is below .05 |
| **Explained by rank, not by dialogue evidence** | The placebo is informative **and** ties with KG |
| **Unresolved** | Anything else |

- **"Ties" means equivalent:** the whole 95 % interval lies inside -0.06 to +0.06 (the "Equivalent" label of Section 15.3). An interval that only includes zero is not a tie, because "not significant" does not mean "equal".
- **Consequence, stated in advance.** The standard errors in 23.13 were about .04, which gives intervals about .16 wide, wider than the .12 that a tie allows. The second reading may therefore be out of reach, and a true tie would probably come out as "Unresolved". Whether the interval includes zero is reported next to every reading, so that this case is visible.
- **KBRD:** a reading counts as a claim only if it is the same without near-flat turns (16.7).

**Recall@10 is reported separately and is not part of the reading.** The condition of Section 11 is used: the lower limit of KG minus placebo must be above -0.003. A reading of "not explained by rank" does not turn the "Unresolved" of 23.13 into "Supported".

### What this cannot show

- The bins are wide, especially 201-500, so a link to rank inside a bin can remain. The within-group correlation shows how large it is.
- "Not explained by rank" is not proof of dialogue evidence. `kappa` may also follow properties of the movies themselves, such as how well connected they are in the graph, or popularity differences inside a level. No placebo here controls for these.
- Smaller groups leave less to permute. The placebo is closer to KG by construction than the one in 23.13, so a smaller contrast is expected even if the graph is useful.

## 17.3 KG arms against the baselines (`23_18_kg_arms_vs_baselines.py`)

- **Question.** 23.14 compared only the controllers *without* KG with the baselines. Here **Relative shortfall + KG** and **Cat-FairCo + KG** are each compared with **xQuAD-Cat, xQuAD-Pop and Global-FairCo**, at every `r`, on KGSF, KBRD, and KBRD without near-flat turns.
- **No list is produced again.** The cross-fitted lists selected in 23.14 are read from its saved local files, checked by SHA-256. Only the bootstrap contrasts are new.
- **Correctness check:** the same code must reproduce the saved 23.14 contrasts of the controllers without KG. Otherwise it stops.
- **Outcomes:** `F` and Recall@10, with 95 % intervals (seed 23110, as in 23.14) and the labels of Section 15.3. All of these are **secondary and unadjusted**. The number of folds that fall back to the backbone is shown.
- **KBRD** is shown with and without near-flat turns side by side. A claim needs the same label in both.
- **Unequal search:** the KG arms choose from 104 settings, Global-FairCo from 26 and xQuAD from 13. Cross-fitting limits this advantage but does not remove it.
- These contrasts compare whole systems. They do not isolate the graph; 17.2 and 23.13 do that.

## 17.4 Figure (`23_19_redraw_fig_tradeoff.py`)

`fig_tradeoff.pdf` of 23.14 has a logarithmic `F` axis that reaches down to the margin of 0.06, while all curves lie well above it. The curves are squeezed together and the axis has almost no labelled ticks.

- **Redrawn from the saved 23.14 CSV files.** No value, curve, selected point or coverage mark changes.
- **Changed:** a linear `F` axis over the range of the curves, with labelled ticks. The margin is a *difference*, so it is drawn as a scale bar and no longer as a line at `F` = 0.06.
- Any point outside the axis range is counted and stated in the figure or its caption.
- The original file stays as it is. The new one goes to its own folder.

## 17.5 Runs and outputs

| Script | Passes | Estimate | Folder in `results_revised_23/` |
|---|---|---|---|
| 23.17 | 12,480 placebo runs (2 controllers x 20 seeds x 104 settings x 3 sets of turns) | 8-15 min | `experiment_23_17_rank_matched_placebo/` |
| 23.18 | none, bootstrap only | under 5 min | `experiment_23_18_kg_arms_vs_baselines/` |
| 23.19 | none | seconds | `experiment_23_19_fig_tradeoff/` |

- The estimate uses 23.13: 26,681 passes and all analysis in 1,069 s with 8 processes.
- Tests on synthetic data and a small smoke run that prints only checks and timings come first. Then each script runs **once**. If a bug is found after results are seen, work stops, the output is kept, and it is reported.
- Each folder holds CSV files, `console_output.log` and `experiment_manifest.json`; 23.17 and 23.18 also hold `tables.tex`. No movie-level labels or displayed lists are saved there.
- Script numbers 23.15 and 23.16 stay reserved for the final-test scripts.
- Phase 4 (23.12) stays paused.
