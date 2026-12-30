# Reddit-v2 feasibility: rejected, gate 3 failed (2026-12-30)

Rules: `docs/REDDIT_V2_FEASIBILITY_RULES.md`. Values: `gates.csv` and the other files in this folder. No model was trained, and there are no recommendation lists or fairness results.

| Gate | Result |
|---|---|
| 1. At least 1,000 independent threads (proxy: identical first post) | Pass: validation 1,176, test 1,442 |
| 2a. Genre for at least 80 % of human recommendations | Pass: 91.9 / 94.6 / 92.1 % (train / validation / test) |
| 2b. Genre for at least 60 % in each popularity level | Pass: lowest level 80.2 / 83.0 / 69.3 % |
| 3. Linked dialogue entity in at least 80 % of samples | **Fail: 47.2 / 52.3 / 45.0 %** |
| 4. At least 10 genres with 5 movies in two levels | Pass: 17 |

**Why gate 3 fails** (`reddit_v2_gate3_diagnosis.py`; upper limits, train from 1 sample in 12). About a third of the samples mention no movie, and most dialogue titles have no year, so the rule leaves them unlinked. With every dated title linked, coverage would be 57 / 61 / 55 %; with every dialogue title linked, 79 / 81 / 76 %. Other entity matches are kept as they are. More DBpedia names alone would not be enough.

**Outside the gates:** 278 of 21,214 validation recommendations (1.3 %) are in the two lower popularity levels.

## Deviations

- **`gt_catalog.pkl` (168,779 bytes) was downloaded without approval** from the Rank-GRPO repository. Only its checksum and the types of its opcodes were looked at. It was never loaded, was deleted, and is not used.
- **Second run.** The first output listed genre and DBpedia coverage of the test split per popularity level. Together with the overall rates, these would reveal the popularity shares of the test split. The rows were removed and the script was run again. All other values are identical, and no gate changed.
- The pickle files in archive C were not loaded, because the safe reader refused them.

Sources, checksums and the unclear licence are in `manifest.json`. Raw data are not in the repository.
