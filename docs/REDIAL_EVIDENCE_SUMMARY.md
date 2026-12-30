# ReDial evidence summary

**Status: ReDial development is CLOSED (2026-12-30).** No further analysis, placebo, tuning or change of labels, margins or rules on the ReDial development data. The only open ReDial step is the final test (23.15 for KGSF, 23.16 for KBRD), which has not been written or run and needs separate approval.

**Data.** Warm + tune validation: 1,794 turns, 707 conversations, frozen Top-500 lists of KGSF and KBRD, MovieLens genre labels. `F` measures within-genre disparity between exposure and catalogue shares (lower is better). Reranking results are for the main accuracy limit `r = .97`, cross-fitted over five folds. Margins: 0.06 for `F`, 0.003 for Recall@10. Brackets are 95 % bootstrap intervals over conversations.

**Everything here is development evidence.** The same conversations were used many times, and most checks were designed after earlier results were known. Nothing is called confirmed.

## 1. What the data support

**Both models show more popular movies within genres than human recommenders do.** Share of the most popular level (`{>=6}` training mentions) within a genre, mean over 18 genres:

| | Model | Human | Difference, main check (23.24) | Before removal (23.13a) |
|---|---|---|---|---|
| KGSF | .868 | .720 | **+.148 [.114, .186]** | +.154 [.125, .184] |
| KBRD | .914 | .720 | **+.194 [.157, .230]** | +.197 [.162, .229] |
| KBRD without near-flat turns | .912 | .710 | **+.202 [.161, .244]** | +.205 [.164, .243] |

- **Closing check (23.24, post hoc).** Movies already mentioned in the dialogue were removed from the model lists (12.8 % of KGSF and 11.2 % of KBRD Top-10 slots, refilled) and from the human recommendations (213 of 2,360). The main check uses the 1,672 turns that still have a human recommendation (1,405 without near-flat turns). **Repeated movies do not explain the gap.** The result is the same on all turns and without position weights.
- Human recommendations also favour popular movies compared with the catalogue. The claim is that the models **amplify** this.

**Reranking reduces the disparity at a small accuracy cost** (23.13, 23.14):

| | Backbone `F` | Relative shortfall, no graph | Cat-FairCo, no graph | Recall@10 kept |
|---|---|---|---|---|
| KGSF | 3.12 | 2.81 | 2.78 | 98.1 %, 98.1 % |
| KBRD | 3.42 | 2.24 | 2.05 | 97.2 %, 96.3 % |
| KBRD without near-flat turns | 3.41 | 2.62 | 2.60 | 96.2 %, 97.7 % |

The limit of 97 % applies to the selection folds, so the value kept on the evaluation folds can be lower.

## 2. What is limited or not supported

**The relative-shortfall rule is not better than Cat-FairCo.** Difference in `F`: KGSF +.04 [-.02, .09], unresolved; KBRD +.19 [.08, .31], **worse**; KBRD without near-flat turns +.02 [-.05, .09], unresolved.

**The benefit of the knowledge graph is not shown to survive the removal of repeated movies.**

- *Before removal* (23.13, 23.17, 23.20), KG lowered `F` against no graph, shuffled, rank-matched and other-dialogue versions, on both models and with both controllers (all Holm `p` <= .006; against no graph -.35 to -.69). In 23.17 the display change for Cat-FairCo on KGSF was only 9.4 %, below the 10 % rule for an informative placebo.
- *After removal* (23.23), KG against the value-matched placebo from other dialogues:

| | Relative shortfall + KG | Cat-FairCo + KG |
|---|---|---|
| KGSF | -.157 [-.262, -.045], Holm `p` = .075 | -.084 [-.153, -.013], Holm `p` = .096 |
| KBRD | -.030 [-.078, .028], Holm `p` = .275 | **+.060 [.022, .094]**, Holm `p` = .048 (KG worse) |

- The committed reading is "Not shown to survive the removal of repeated movies" in all four cases. On KGSF only the Holm condition fails, so this is weak evidence, not evidence of no effect. For KBRD without near-flat turns the reading differs by controller; a KBRD claim needs both sets of turns.
- **Accuracy:** the Recall@10 condition for KG was not met on KBRD in 23.17 and 23.20, and in 23.23 only Cat-FairCo on KBRD met it in both contrasts.
- KG versions had lower `F` than xQuAD-Cat, xQuAD-Pop and Global-FairCo at equal search effort (23.21), but this was measured **before** repeated movies were removed.

**Consequence for the paper.** The supported claim is the amplification of popularity within genres, and that reranking reduces it. "Knowledge-Grounded" should not be presented as the source of the gain.

## 3. Limits

- One data set and two related models from one toolkit. No external confirmation: Reddit-v2 was rejected because too few dialogues had a linked entity (`results_reddit_v2_feasibility/REPORT.md`).
- Genre labels were checked by hand on 50 matches, under a rule reduced after the first 50 answers were known (`docs/GENRE_MATCHING_RULE.md`).
- Titles typed without a ReDial tag are not recognised as mentioned.
- The held-out validation part was used in earlier work with old labels (KGSF once, KBRD twice in the 23.x line). The test split was examined in the older 22.x work. It was not used here.
- Results with the old 568 genre labels (23.06 to 23.11) are superseded by the MovieLens results.

## 4. Sources

| Finding | Folder in `results_revised_23/` |
|---|---|
| Bias before reranking; without repeated movies | `experiment_23_13a_bias_before_reranking`; `experiment_23_24_bias_without_repeated_movies` |
| KG ablation; trade-off and Cat-FairCo | `experiment_23_13_kg_ablation_ml`; `experiment_23_14_tradeoff_ml` |
| Placebos; equal search | `experiment_23_17_rank_matched_placebo`, `experiment_23_20_other_conversation_placebo`; `experiment_23_21_equal_search` |
| KG gain without repeated movies | `experiment_23_23_repeated_movies` |

Protocol and amendments: `docs/PROTOCOL_23_10_to_23_12.md`, `docs/AMENDMENT_2` to `AMENDMENT_5`.
