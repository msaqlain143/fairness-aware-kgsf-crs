# INSPIRED feasibility: all five gates pass (2026-12-30)

Rules: `docs/INSPIRED_FEASIBILITY_RULES.md`. No model was trained, and there are no recommendation lists or model results. All 999 dialogues in the files are used (the README says 1,001). **The catalogue holds the 1,860 movies named in any dialogue, from all five folds. Popularity counts come from the four training folds only.**

| Gate | Value | Result |
|---|---|---|
| a. At least 700 dialogues with a human recommendation | 948 (941 without already mentioned movies) | Pass |
| b. Genre for at least 80 % of recommendations, at least 60 % per level | 80.9 %; 81.9 / 86.3 / 74.3 % | Pass, narrowly |
| c. Linked dialogue entity in at least 80 % of recommendation turns | 90.1 % | Pass |
| d. At least 10 % of recommendations in the two lower levels | 74.0 % | Pass |
| e. At least 10 genres with 5 movies in two levels, every fold | 17 / 15 / 16 / 15 / 16 | Pass |

Already mentioned movies: 514 of 3,173 human recommendations removed (16.2 %), 2,659 left.

## Weak points that no gate covers

- **Movies never recommended in the training folds:** 1,010 of the 2,659 recommendations (38 %). A trained model can hardly recommend them. This alone pushes it towards popular movies compared with humans, so a gap could come from sparse data and not from the model.
- **Gate c rests on genre words.** Movies and names alone reach 63.8 %.
- **DBpedia names on disk** cover 773 of 1,860 catalogue movies and 41.8 % of recommendations. The other movies would have no graph links.
- **Few training steps.** With the ReDial batch sizes, KGSF gets 20 to 21 recommendation steps per epoch (ReDial: 209) and KBRD one.

## Training estimate (five folds, scaled from the ReDial logs, evaluation not included)

- **KGSF, GPU:** about 20 min per fold, 1 h 40 min in total (3 + 9 epochs, batch 128).
- **KBRD, CPU:** about 3 to 4 min per fold, under 20 min in total (10 epochs, batch 4,096). That is only 10 training steps, so a smaller batch is needed. With batch 128, up to about 9 h in total if a step costs as much as in the ReDial log.
- **Memory and disk:** not above ReDial (it ran on this 6 GB GPU); under 5 GB for ten checkpoints.
- **Needed first:** a loader for these files and folds, a graph for the catalogue, new vocabulary and word files.

Sources, checksums and the missing licence are in `manifest.json`. No raw data or dialogue text is in the repository.
