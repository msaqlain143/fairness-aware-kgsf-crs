# KG-FairCRS: Category-Conditioned Exposure Fairness for Knowledge-Grounded Conversational Recommendation

> **Repository:** `fairness-aware-kgsf-crs` · **Active branch:** `dev/kg-rag-calibration` · **Backbones:** KGSF and KBRD on ReDial (via CRSLab)
> **README updated:** 2026-12-29 (branch, commit status, data-use history and third-party data only) · **HEAD at update:** `77f68e8` (the `23.x` work was committed in `594aa81`; see Section 9)
> Every path, parameter, count and metric below was read from a file on disk or from `git`. Its source is given next to it.

## Table of Contents

1. [Project Overview & Current Status](#1-project-overview--current-status)
2. [Environment Setup & Local Data Prerequisites](#2-environment-setup--local-data-prerequisites)
3. [Repository Architecture & Script Map](#3-repository-architecture--script-map)
4. [Problem Formulation & Key Methodological Findings](#4-problem-formulation--key-methodological-findings)
5. [Step-by-Step Reproducibility & Execution Guide](#5-step-by-step-reproducibility--execution-guide)
6. [Verified Experimental Outcomes (`23.x`)](#6-verified-experimental-outcomes-23x-revised-estimand)
7. [Archived `22.35` Line Summary](#7-archived-2235-line-summary-provenance--appendix-reference)
8. [Pre-Test Freeze Status & Remaining Roadmap](#8-pre-test-freeze-status--remaining-roadmap)
9. [Safety, Backup & Git Recovery Guide](#9-safety-backup--git-recovery-guide)

---

## 1. Project Overview & Current Status

**What KG-FairCRS is.** A conversational recommender ranks movies at each recommender turn. Popular movies take most of the Top-10 exposure, and this happens *within* each genre. KG-FairCRS is a **post-ranking** controller that runs on a **frozen** backbone (KGSF or KBRD) and its frozen Top-500 candidate pool, with no retraining.

- It keeps an **amortised exposure ledger** across turns.
- For each genre, it pushes the displayed exposure toward each popularity level's **share of that genre's catalog**.
- Optionally, it uses **knowledge-graph evidence** to decide which under-exposed candidates get the boost.

> [!IMPORTANT]
> **Status (2026-12-25)**
>
> | Line | State | Estimand |
> |---|---|---|
> | **Active: `23.x` revised Section 3** (branch `dev/kg-rag-calibration`, committed in `594aa81`, tag `freeze/pre-test-f5-f6`) | Validation complete on **KGSF** (`23_08`, held-out) and **KBRD** (`23_09b`, common-budget held-out). No `23.x` reranker has been run on any test split. The held-out and test parts were both examined earlier (Section 8). | Intrinsic merit $M_{c,p}=\lvert G_{c,p}\rvert$. Tie-free popularity levels **S3** = `{0-1}, {2-5}, {>=6}`. Scale-invariant Pearson $\chi^2$ disparity $D_c$ / $F$. One list and one exposure update per unique turn. Soft KG-modulated ratio-deficit controller (**Form 1 + K2**). |
> | **Locked next step: pre-test freeze** | Waiting for supervisor approval of Section 3. Then **F5** (KGSF test) and **F6** (KBRD test) each run **once** with frozen configurations (Section 8). | Same as above, evaluated on test only. |
> | **Archived: `22.35`** (tag `backup/pre-revised-estimand-20261225`, at `a63d76a`) | Frozen. Read-only, kept for provenance and an appendix comparison. | Model-derived opportunity $R_{cg}$ and the opportunity-weighted variance of $E/R$ over tie-split quintiles (Section 7). |
>
> Do not report `22.35` numbers as results for the `23.x` estimand, or the reverse.

This repository is a fork of [CRSLab](https://github.com/RUCAIBox/CRSLab) (MIT). The original upstream README is preserved verbatim as [README_CRSLAB_ORIGINAL.md](README_CRSLAB_ORIGINAL.md).

---

## 2. Environment Setup & Local Data Prerequisites

### 2.1 Python environment

Every experiment was run with the project virtual environment: **Python 3.10.11** (recorded in every `23.x` `experiment_manifest.json`). The exact package set is pinned in the UTF-8 file [requirements-env.txt](requirements-env.txt) (`pip freeze` of `.venv`, 2026-12-25).

| Package | Pin in `requirements-env.txt` |
|---|---|
| numpy | `1.26.4` |
| pandas | `2.3.3` |
| scipy | `1.15.3` |
| matplotlib | `3.10.9` |
| torch | `2.3.1+cu121` |
| torch_geometric | `2.5.3` (plus `torch_scatter==2.1.2+pt23cu121`, `torch_sparse==0.6.18+pt23cu121`) |
| pytest | `9.2.0` |

**Setup on Windows, from the repository root:**

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-env.txt
.venv\Scripts\python.exe --version        # expect: Python 3.10.11
```

The `+cu121` / `+pt23cu121` local-version pins are not on PyPI. Install those wheels from the PyTorch (`https://download.pytorch.org/whl/cu121`) and PyG (`https://data.pyg.org/whl/`) wheel indexes. This install path was not re-run during this README update. `crslab` is imported from the source tree and is not pip-installed.

> [!WARNING]
>
> - **Always run `.venv\Scripts\python.exe`.** The `python` on `PATH` is **Python 3.14.6** and has no `pandas`.
> - **Do not install from `requirements.txt`.** It is the unmodified upstream CRSLab pin set (for example `numpy~=1.19.4`).
> - **Do not install from `requirements-working.txt`.** It is UTF-16-LE encoded and omits `pandas` and `matplotlib`.

### 2.2 Required local (git-ignored) artifacts

| Artifact | Role | Integrity status |
|---|---|---|
| `data/` | ReDial data (`data/dataset/redial/nltk/…`), KGSF model data, embeddings | Present (README audit, 2026-12-25) |
| `save/KGSF.pth`, `save/KBRD.pth` | Frozen backbone checkpoints (never retrained) | Present (457,517,761 B and 422,015,666 B) |
| `catalog_audit_corrected.pkl` | Train-only catalog frequencies, input to every step | SHA-256 `87473dda…3827`. Matches the 22.35J manifest and every `23.x` manifest |
| `results_category_audit/experiment_21_22A/catalog_item_category_profiles.csv` | Accepted genre labels (568 / 6,924 items) | SHA-256 `6703da12…a54b`. Matches the 22.35J manifest and every `23.x` manifest |
| `results_corrected/experiment_22_35/…` | Frozen KGSF **validation** Top-500, `R0_filtered` KG ranks / $q$, event manifest | All `23.x` manifests record identical hashes. Two of them (`event_candidate_q_ei_R0_filtered.csv`, `event_level_system_comparisons.csv`) match the 22.35J manifest pins. |
| `results_corrected/experiment_22_04B/…` | Frozen KBRD **validation** Top-500 and event manifest (22.04B) | SHA-256 first recorded in the `23_09` / `23_09b` manifests (`kbrd_validation_top500.csv` `73a96c09…8147`, `kbrd_validation_event_manifest.csv` `e0a1f45c…c7df5`). No earlier manifest pins them, so the two `23.x` runs agree with each other but there is no older reference to check against. |
| `results_final_test_m2/` | Frozen independent-**test** exports (KGSF 22.27A / 22.27A2, KBRD 22.22) and archived 22.35J outputs | **Test-locked** (Section 8). The 2026-12-25 README audit found **13/13 frozen 22.35J data inputs** matching `results_final_test_m2/experiment_22_35J/experiment_manifest.json`, and 6/6 source scripts matching after CRLF normalisation. They were not re-hashed in this update (test lock). |

### 2.3 Third-party title and genre data

| File in `external_validation/` | In git? | Source | SHA-256 |
|---|---|---|---|
| `movielens_32m/ml-32m.zip` | No | MovieLens 32M, <https://grouplens.org/datasets/movielens/> (MD5 `d472be332d4daa821edc399621853b57`) | `e4a68655d7386b8f95f2f2424b2ff975dfdd15ffd59e0d864a14dca43e99d6ee` |
| `movielens_32m/movies.csv` | No (untracked 2026-12-29) | from the zip; MD5 in the zip's `checksums.txt`: `0df90835c19151f9d819d0822e190797` | `b8e4a824533f4e2ed5db3d7030f5cc98dcf53e16c0bde893a80ce6ad25e143c1` |
| `movielens_32m/links.csv` | No (untracked 2026-12-29) | from the zip; MD5 in `checksums.txt`: `8f033867bcb4e6be8792b21468b4fa6e` | `2b1f5522a966d532885702ddceadec6ac8585a58fff62a9d55ec13b194786403` |
| `imdb/title.basics.tsv.gz` | No | IMDb non-commercial datasets, <https://data.imdb.com/non-commercial-datasets/>, file dated 2026-11-05 | `b21a800d45e56eb07f8f8eb87053c63e828b71532cb1b31948c426acd3562c13` |
| `redial_reference/movies_merged.csv` | No (untracked 2026-12-29) | output format of `match_movies.py` in <https://github.com/RaymondLi0/conversational-recommendations>; where this copy came from was not recorded; 53,022 of its 59,946 rows are MovieLens titles | `8d0167fad28d49601985434609a7d71e77d6a0d84f8eafb606ca286f8714fd04` |
| `redial_reference/movies_with_mentions.csv` | **Yes** | ReDial, <https://redialdata.github.io/website/> | `6fa9a8be9cdafa5d687cddef74f8cba9b4db384105a615a462143d9550517978` |

The two unzipped MovieLens files use LF line endings and the zip uses CRLF, so their MD5 differs from `checksums.txt`. They are identical after line-ending conversion.

- **ReDial attribution.** `movies_with_mentions.csv` is part of the ReDial dataset (Li, Kahou, Schulz, Michalski, Charlin and Pal, *Towards Deep Conversational Recommendations*, NeurIPS 2018), published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It is included unchanged.
- **MovieLens.** Harper and Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS 5(4), 2015, <https://doi.org/10.1145/2827872>. Use follows the licence in the zip's `README.txt`.
- **IMDb.** Information courtesy of IMDb (<https://www.imdb.com>). Used with permission.
- Raw third-party files other than the ReDial title file must not be committed. Earlier commits still contain the three files untracked on 2026-12-29; the history was not rewritten.

---

## 3. Repository Architecture & Script Map

```text
fairness-aware-kgsf-crs/
├── crslab/  config/  run_crslab.py  setup.py      # upstream CRSLab (+ small patches: DataParallel detection in
│                                                  #   crslab/system/kgsf.py, optional fasttext, checksum bypass in download.py)
├── run_kgsf_baseline.py  run_kbrd_baseline.py     # backbone training/saving entry points (do not retrain)
├── revised_faircrs/                               # 23.x library (all additive; see table below)
├── tests/
│   ├── test_23_revised_properties.py              # 30 pytest tests (20 functions, some parametrised)
│   └── test_22_35M_theory_properties.py           # 8 legacy 22.35M theory tests
├── 23_01_catalog_scheme_inspection.py … 23_09b_kbrd_common_budget_heldout.py   # active 23.x scripts (12)
├── results_revised_23/experiment_23_*/            # 23.x outputs (manifests and, since `77f68e8`, CSVs tracked)
├── 22_35A … 22_35N *.py, 22_27A*.py, 22_16*, 22_18*   # archived 22.35 line (Section 7)
├── 21_*.py (46 scripts)                           # catalog identity & category provenance audits
├── 22_04B, 22_06A/B, 22_09–22_11*, 22_22–22_26*   # historical KBRD line (different estimand)
├── calibrate_and_evaluate.py, *m2*.py, 04_–19_    # superseded Phase-1 popularity calibration
├── KG_FairCRS_Final_Experimental_Evidence_2026.md # 22.35 evidence record
├── docs/KG_FairCRS_22_35M_Theory_and_Verification_FINAL.md
├── requirements-env.txt                           # exact .venv pins (UTF-8)
├── README_CRSLAB_ORIGINAL.md                      # upstream README, verbatim
└── _backups/ ⊘                                    # local safety backups (git-ignored)
```

### 3.1 `revised_faircrs/` (the `23.x` library)

| File | Purpose |
|---|---|
| `__init__.py` | Package docstring (revised Section 3 estimand). |
| `groups.py` | `SCHEMES` (S3, S5), `level_of`, `load_catalog` (the 22.16 category-loader rule), `Structure` / `build_structure` (cells $(c,p)$, $M$, $m$, $\mathcal P_c$, $\mathcal C^+$, membership matrices), `GlobalStructure` (no-category ablation). |
| `metrics.py` | Position weights $w(k)=1/\log_2(1+k)$, $K=10$. `chi2_divergence`, `gini`, `item_exposure`, `category_terms` ($D_c$, $\theta^{\min}_c$), `evaluate_fairness` ($F$, coverage, zero cells, Gini), `common_set`, `pair_utility`. |
| `rerank.py` | `select_list` (C1/C2 selection), `deficit` (Form 1 / Form 2), `Baseline`, `DeficitController`, `FairCoController` (Morik et al. 2020, `turns` / `Vc` normalisation), `calibrated_list` (per-category Steck), `run_sequence` (C3, non-anticipative). |
| `data.py` | Frozen KGSF validation loading, seed-2200 60/20/20 conversation split, turn deduplication (`group_turns`), `guard()` (**refuses any path under `results_final_test_m2`**). |
| `bootstrap.py` | Conversation aggregates and the paired conversation-cluster bootstrap vs A0. |
| `experiment.py` | `Context` (all validation splits), evaluation, selection helpers, `write_manifest` (git state, script and input SHA-256, `test_split_accessed: false`). |
| `diagnostics.py` | 23.05: `TuneContext` (tune only, zero-init), `SpreadWrapper`, `KGModulated` (**K2**), joint Steck calibration, `matched` frontier. |
| `diagnostics_2306.py` | 23.06: warm+tune loader (held-out refused), Wilson and Katz CIs, per-list **xQuAD** (S3 3-level, binary tail, category cells). |
| `heldout_2308.py` | 23.08: `HeldoutContext` (held-out only, KG evidence), split-generic xQuAD, `PairedBootstrap` (pairwise contrasts on per-replicate shared categories, including $\Delta\theta^{\min}$). |
| `kbrd_2309.py` | 23.09: KBRD validation loader (22.04B), with a check that its events align with KGSF's. Looks up each KBRD candidate in the `R0_filtered` KG retrieval lists (22.35B) to get its KG rank. Also holds `KbrdContext`, `robust_pick` (the 23.07 neighbourhood rule) and `frontier_pick`. |

### 3.2 Active `23.x` scripts and outputs

| Script | Output folder (`results_revised_23/…`) | Scope |
|---|---|---|
| `23_01_catalog_scheme_inspection.py` | `experiment_23_01_f1/step1_catalog_inspection/` | Catalog, S3/S5 support, Top-500 reachability (**reads frozen test pools**) |
| `23_01_f1_rescore_frozen_slates.py` | `experiment_23_01_f1/f1_rescore/` | D1 decomposition; revised $F$ on **frozen 22.35J test slates** (read-only re-scoring, no new reranking) |
| `23_02_f2_validation_tuning.py` | `experiment_23_02_f2/` | First revised A3 tuning (Form 2, binding gate). Superseded by 23.05–23.07 |
| `23_03_f3_validation_ablations.py` | `experiment_23_03_f3/` | Ablations N0–N5 of the F2 configuration. Superseded |
| `23_04_f4_external_baselines_val.py` | `experiment_23_04_f4/` (and the preserved first run `experiment_23_04_f4_run1_no_coverage_guard/`) | FairCo / per-category Steck / A1 baselines. Superseded |
| `23_05_tune_pareto_and_kg_diagnostic.py` | `experiment_23_05_diag/` | Tune: matched frontier, K1/K2/K3, joint Steck |
| `23_06_tune_k2_and_xquad.py` | `experiment_23_06_diag/` | Tune: K2 on Form 1/2/FairCo; K3 on warm+tune; xQuAD |
| `23_07_tune_extended_joint_guard.py` | `experiment_23_07_tune_final/` | Tune: λ ≤ 128, joint Recall+NDCG guard, stability, locked picks |
| `23_08_heldout_confirmation.py` | `experiment_23_08_heldout/` | **KGSF held-out evaluation** (12 locked systems; fifth `23.x` run on this part, see Section 8) |
| `23_09_kbrd_validation_check.py` | `experiment_23_09_kbrd_val/` | KBRD audit, K3, tune selection, held-out (unequal budget, disclosed) |
| `23_09b_kbrd_common_budget_heldout.py` | `experiment_23_09b_kbrd_common_budget/` | **KBRD common-budget held-out evaluation** (second `23.x` look, see Section 8) |

> [!WARNING]
> **Do not mix numbers across lines.** The following use different estimands, backbones or splits:
>
> - `23.x` (S3, $\chi^2$, test-only $F$, turn-level)
> - archived `22.35` ($L_\text{fair}$ over $R_{cg}$, cumulative validation + test, event-level)
> - historical KBRD `22.22–22.26` (category-group log-rate MAD)
> - superseded Phase-1 `calibrate_and_evaluate.py` (item Gini / global groups)
>
> Within `23.x`, the 23.02–23.04 results use a superseded configuration (Form 2 with a binding gate).

---

## 4. Problem Formulation & Key Methodological Findings

### 4.1 Revised Section 3 estimand (`23.x`)

**Unit of evaluation.** One displayed Top-10 list and one exposure update per **unique turn** (`source_record_index`). Utility (`Recall@10`, `NDCG@10`, `MRR@10`) is scored over `(turn, target)` pairs.

| Split | Events | Unique turns | Multi-target turns | Events in multi-target turns |
|---|---|---|---|---|
| Validation | 3,010 | 2,286 | 548 | 1,272 (**42.3 %**) |
| Test | 4,003 | 3,035 | 762 | 1,730 (**43.2 %**) |

Validation counts were recomputed from `results_corrected/experiment_22_35/kgsf_validation/kgsf_validation_event_manifest.csv`. Test counts come from `experiment_23_01_f1/f1_rescore/B_turn_dedup_audit.csv` (1,283 test conversations).

**Groups and merit.**

- Fixed, tie-free training-frequency levels **S3**: `{0-1}, {2-5}, {>=6}`.
- Cell $G_{c,p}$ = labelled items of category $c$ at level $p$.
- Intrinsic merit $M_{c,p}=\lvert G_{c,p}\rvert$, with $m_{c,p}=M_{c,p}/M_c$.
- Supported levels $\mathcal P_c=\{p: M_{c,p}\ge n_{\min}\}$, and comparable categories $\mathcal C^+=\{c:\lvert\mathcal P_c\rvert\ge2\}$.
- **Primary** $n_{\min}=5$: 14 categories, 36 cells. **Sensitivity** $n_{\min}=3$: 20 categories, 48 cells (`scheme_support_counts.csv`).

**Why not S5** (`{0},{1},{2-3},{4-9},{>=10}`)? Its zero-frequency level is almost unreachable under the frozen Top-500:

| Level | Top-500 reachability (share of the level's items seen in ≥ 1 pool) | Source |
|---|---|---|
| S5 `{0}` (n_min 5) | **2.6 %** (11 / 429), KGSF test pools | `step1_catalog_inspection/pool_coverage_by_level.csv` |
| S3 `{0-1}` (n_min 5) | **49.4 %** (466 / 944), KGSF test pools | same |
| S3 `{0-1}` (n_min 5) | 47.5 %, KGSF validation warm+tune pools | `experiment_23_09_kbrd_val/step2a_reachability_by_level.csv` |
| S3 `{0-1}` (n_min 5) | **69.0 %** (651 / 944), KBRD validation warm+tune pools | same |

**Objective.** With $\mathbf e_c$ the within-category exposure shares of list history $L$:

$$D_c(L)=\chi^2(\mathbf e_c\,\Vert\,\mathbf m_c)=\sum_{p\in\mathcal P_c}\frac{(e_{c,p}-m_{c,p})^2}{m_{c,p}},\qquad F(L)=\frac{1}{\lvert\mathcal C_L^+\rvert}\sum_{c\in\mathcal C_L^+}D_c(L).$$

- $\mathcal C_L^+$ = comparable categories that receive any exposure.
- **Coverage** = $\lvert\mathcal C_L^+\rvert/\lvert\mathcal C^+\rvert$.
- Reductions vs A0 are measured on the **common set** $\mathcal C_{L^0}^+\cap\mathcal C_L^+$.
- **Diagnostics:** $\theta^{\min}_c=\min_p e_{c,p}/m_{c,p}$ (mean and worst over categories), zero-exposure cells, and within-cell $\mathrm{Gini}_{c,p}$.
- **Constraints:**
  - C1: distinct Top-10 from the frozen Top-500.
  - C2: eligibility-first with fallback. Inactive at $\tau_q=0$.
  - C3: non-anticipative, with a zero-initialised ledger per evaluated split.

**Final controller (Form 1 + K2).** For candidate $i$ at turn $\tau$:

$$s'_i=\hat y_\tau(i)+\lambda\,\big(w_0+(1-w_0)\,\kappa_{\tau i}\big)\,b_{\tau i},\qquad b_{\tau i}=\operatorname{mean}_{(c,p)\ni i} d_{c,p},\qquad d_{c,p}=\max\big(0,1-\hat\theta_{c,p}\big)$$

- $\hat\theta$ is computed from the pre-display ledger, with $\alpha=0$.
- $\kappa=\exp(-\text{KGrank}/50)$ (0 if the item has no KG rank), from the `R0_filtered` evidence.
- $w_0=1$ means no KG.

### 4.2 Three findings that shaped the method

1. **D1 shows the old drop came from shape, not volume** (`23_01`, `f1_rescore/A_d1_system_summary_test.csv`).
   - The archived $L_\text{fair}$ factorises exactly as $V_c=(E_c/R_c)^2\chi^2$ (max relative residual 1.8e-11).
   - For A3-R0, the **−70.36 %** drop decomposes into:
     - macro $\chi^2$: **−72.72 %**;
     - macro volume: **+49.42 %**.
   - So the old controller did reshape exposure. The revised estimand keeps the scale-invariant $\chi^2$ part and points it at intrinsic $\lvert G_{c,p}\rvert$.
2. **A hard KG gate gives no consistent benefit; soft KG modulation does.**
   - **K1 (hard gate):** a binding gate $q\ge\tau_q$ gave no consistent benefit on tune. This is Form 2, matched on Recall only (`23_05`, `check2_matched_frontier.csv` vs `check1_matched_frontier.csv`).
     - Against the ungated dense-grid frontier, $F_{n5}$ was **worse** at 0.99 (best gated 3.04 vs 2.08), 0.97 (1.31 vs 0.91) and 0.95 (1.31 vs 0.48).
     - It was better only at 0.98, and only with the KG-free $q$ (1.43 vs 2.08).
     - Putting KG into the gate's $q$ was itself mixed: worse at 0.99 and 0.98, slightly better at 0.97 and 0.95.
   - **K2 (soft modulation):** scaling the bonus by $w_0+(1-w_0)\kappa$ beat every gated variant at every target. Form 2 + K2 reached 1.22 / 0.74 / 0.63 / 0.30 at 0.99 / 0.98 / 0.97 / 0.95 (`23_06`, `check1_matched_best.csv`). It also beat no-KG under the joint Recall+NDCG guard (`23_07`).
   - **K3 (tail precision):** the KG signal is concentrated where the method needs it. It holds on both backbones and persists in the 101–500 rank band, where the head-item lift is not significant (Table 6.2):
     - KGSF: L1 **2.84×**, L2 **2.35×**;
     - KBRD: L1 **3.64×**, L2 **2.46×**.
3. **Why non-amortised and global baselines fall short.**
   - **Joint Steck calibration:** 97.4 % of A0 exposure falls on unlabelled items ("other" share 0.9737, `23_05` console log). At γ = 0.95 coverage collapses to **4/14** (demand weighting) or **0/14** (uniform), and at γ ≤ 0.1 $F$ barely moves.
   - **xQuAD:** keeps coverage but has no memory across turns. It reduces $F$ by only 2.5–34.5 % at held-out (Tables 6.3–6.4).
   - **Global-FairCo:** reduces $F$ by 8.8 % (KGSF) and 24.4 % (KBRD).
   - **Abl-NoCat** (global ledger + K2) reaches a similar $F$ but keeps only **79.4 %** of Recall on KGSF held-out.
   - **Cat-FairCo:** its error $\max(0,m_{c,p}-e_{c,p})$ (V_c-normalised, `rerank.FairCoController`) is bounded by $m_{c,p}$. A small, unexposed cell therefore gets a small correction, while the ratio deficit $1-\hat\theta$ gives it the full value 1. The held-out worst-category $\theta^{\min}$ is consistent with this (Tables 6.3–6.4):
     - Cat-FairCo: 0 (KGSF) and 0.225 (KBRD);
     - KG-FairCRS: 0.498 (KGSF-Bal) and 0.443 (KBRD).

---

## 5. Step-by-Step Reproducibility & Execution Guide

### 5.1 Test suite (38 tests)

```powershell
.venv\Scripts\python.exe -m pytest -q tests\test_23_revised_properties.py tests\test_22_35M_theory_properties.py -p no:cacheprovider
# verified 2026-12-25: 38 passed (30 + 8)
```

### 5.2 `23.x` pipeline, in order

Every `23.x` script refuses to overwrite an existing output folder (`FileExistsError`). To reproduce, pass a **new** `--out`. Runtimes are `runtime_s` from each manifest, measured on CPU.

```powershell
# 23.01: reads frozen TEST artifacts (pool reachability, frozen 22.35J slates). Do NOT re-run during the pre-test freeze.
.venv\Scripts\python.exe 23_01_catalog_scheme_inspection.py  --out results_revised_23\repro\23_01_step1
.venv\Scripts\python.exe 23_01_f1_rescore_frozen_slates.py   --out results_revised_23\repro\23_01_f1
# validation only
.venv\Scripts\python.exe 23_02_f2_validation_tuning.py       --out results_revised_23\repro\23_02   # 106.5 s (superseded config)
.venv\Scripts\python.exe 23_03_f3_validation_ablations.py    --out results_revised_23\repro\23_03   # runtime not recorded
.venv\Scripts\python.exe 23_04_f4_external_baselines_val.py  --out results_revised_23\repro\23_04   # runtime not recorded
.venv\Scripts\python.exe 23_05_tune_pareto_and_kg_diagnostic.py --out results_revised_23\repro\23_05  # 13.9 s
.venv\Scripts\python.exe 23_06_tune_k2_and_xquad.py          --out results_revised_23\repro\23_06   # 35.7 s
.venv\Scripts\python.exe 23_07_tune_extended_joint_guard.py  --out results_revised_23\repro\23_07   # 23.9 s
.venv\Scripts\python.exe 23_08_heldout_confirmation.py       --out results_revised_23\repro\23_08   # 2.6 s
.venv\Scripts\python.exe 23_09_kbrd_validation_check.py      --out results_revised_23\repro\23_09   # 19.1 s
.venv\Scripts\python.exe 23_09b_kbrd_common_budget_heldout.py --out results_revised_23\repro\23_09b # 23.4 s
```

Notes:

- `23_09b` always reads its tune picks from the original `results_revised_23/experiment_23_09_kbrd_val/step2b_tune_points.csv`. Its manifest records that file's SHA-256.
- `23_08` asserts that its A0 held-out values equal those recorded by `23_02`.

> [!CAUTION]
> **DO NOT RUN** `22_35C_validation_relevance_construction.py` or `22_35F_validated_fairness_evaluation.py`.
>
> - `22_35C` has no overwrite guard and writes into the hash-pinned `results_corrected/experiment_22_35/relevance_validation/`.
> - `22_35F`'s default output is not guarded either.
> - Every `23.x` input hash depends on those folders.

**Git-ignore behaviour.** `.gitignore` ignores `*.csv`, `*.log`, `*.npz`, `__pycache__/` and `_backups/`. So by default only the `experiment_manifest.json` files (and small JSONs such as `selected_config.json`) under `results_revised_23/` are tracked. CSV tables and `console_output.log` files must be force-added (`git add -f`) if they are to be versioned. The CSV tables were force-added in `77f68e8`; the log files are not tracked.

---

## 6. Verified Experimental Outcomes (`23.x` Revised Estimand)

### Table 6.1: Catalog, schemes and turn-vs-event counts (`23_01`)

| Quantity | Value | Source |
|---|---|---|
| Catalog items / labelled items / labelled categories | 6,924 / 568 / 31 | `step1_catalog_inspection/experiment_manifest.json` |
| S3 level sizes (all items; labelled) | `{0-1}` 4,487; 432 · `{2-5}` 1,445; 103 · `{>=6}` 992; 33 | `scheme_level_counts.csv` |
| S3 support, $n_{\min}$ = 5 / 3 | 14 categories, 36 cells / 20 categories, 48 cells | `scheme_support_counts.csv` |
| S5 support, $n_{\min}$ = 5 | 17 categories, 58 cells | same |
| Top-500 reachability, lowest level | S5 `{0}` 2.6 % vs S3 `{0-1}` 49.4 % (KGSF test pools) | `pool_coverage_by_level.csv` |
| Test events → unique turns → conversations | 4,003 → 3,035 → 1,283 (762 multi-target turns) | `f1_rescore/B_turn_dedup_audit.csv` |
| Held-out events → turns → conversations | 624 → 492 → 176 (113 multi-target turns) | same |
| Archived 22.35J slates with differing lists inside one turn (test) | A0 0, A1 25, A2 8, A3-R0 26, A3-R1 24 turns | same |
| Revised $F$ (S3, $n_{\min}$ = 5) on frozen 22.35J **test** slates, reduction vs A0 | A1 31.5 %, A2 19.6 %, A3-R0 17.3 %, A3-R1 17.2 % (read-only re-scoring) | `f1_rescore/B_F_summary.csv` (`test,first,S3,5`) |

### Table 6.2: K3 tail-target KG precision on warm + tune

KG = the candidate has a KG rank > 0 in `R0_filtered`. Lift = P(KG | target) / P(KG | non-target). Bootstrap = conversation-cluster, 2,000 reps. Sources: `experiment_23_06_diag/check2_K3_warm_tune.csv` (KGSF) and `experiment_23_09_kbrd_val/step2a_K3_warm_tune.csv` (KBRD). Both cover 1,794 turns / 707 conversations.

| Level | Backbone | Targets in Top-500 | P(KG \| target) | P(KG \| non-target) | Lift [95 % bootstrap] | Fisher p | Lift, rank 11–100 | Lift, rank 101–500 |
|---|---|---|---|---|---|---|---|---|
| L1 `{0-1}` | KGSF | 24 | 0.500 | 0.176 | **2.84** [1.63, 4.01] | 3e-4 | 0.94 (n = 5) | **3.22** (n = 18, p = 3e-4) |
| L1 `{0-1}` | KBRD | 33 | 0.394 | 0.108 | **3.64** [1.99, 5.33] | < 1e-4 | 3.93 (n = 5) | **3.14** (n = 27, p = 0.0014) |
| L2 `{2-5}` | KGSF | 158 | 0.544 | 0.232 | **2.35** [2.03, 2.69] | < 1e-10 | 2.00 | **2.13** |
| L2 `{2-5}` | KBRD | 163 | 0.466 | 0.190 | **2.46** [2.06, 2.86] | < 1e-10 | 2.28 | **2.25** |
| L3 `{>=6}` | KGSF | 1,539 | 0.341 | 0.201 | 1.70 [1.57, 1.82] | < 1e-10 | 1.22 | 1.07 (p = 0.48) |
| L3 `{>=6}` | KBRD | 1,394 | 0.377 | 0.219 | 1.72 [1.60, 1.85] | < 1e-10 | 1.28 | 1.05 (p = 0.63) |

The L1 sample sizes are small. These counts include the tune turns used for selection, so only the warm part is fresh evidence.

### Table 6.3: KGSF held-out evaluation (`23_08`; 492 turns, 176 conversations, 624 events)

Configurations were locked on tune in `23_07`, with zero-initialised ledgers, $\tau_q=0$ and $\alpha=0$. "Cons" = the `23_07` rule-selected point (labelled `KG-FairCRS` in `23_08`). "Bal" = the pre-declared secondary point. Source: `experiment_23_08_heldout/heldout_main_table.csv`.

| System | Recall ret. | NDCG ret. | MRR ret. | $F_{n5}$ | % red. n5 | $F_{n3}$ | % red. n3 | Coverage | Zero cells | mean θ_min | worst θ_min | Gini |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 (Recall .2019, NDCG .1074, MRR .0790) | 1 | 1 | 1 | 8.313 | 0 | 6.615 | 0 | 11/14 | 15 | .035 | 0 | .887 |
| **KG-FairCRS-Bal** (w0 .50, λ12) | .952 | .961 | .967 | **0.939** | **86.2** | **0.902** | **83.7** | **14/14** | **0** | **.694** | **.498** | .853 |
| KG-FairCRS-Cons (w0 .75, λ6) | .952 | .970 | .981 | 1.527 | 78.6 | 1.414 | 75.2 | 13/14 | 2 | .590 | .339 | .875 |
| NoKG-Bal (λ6) | .968 | .976 | .981 | 0.993 | 85.3 | 1.032 | 81.2 | 14/14 | 0 | .671 | .457 | .864 |
| NoKG-Cons (λ4) | .960 | .974 | .983 | 1.758 | 75.3 | 1.576 | 72.3 | 13/14 | 2 | .563 | .316 | .873 |
| Abl-NoCat (global, w0 .75, λ6) | **.794** | .799 | .804 | 1.121 | 83.3 | 0.940 | 83.0 | 14/14 | 1 | .488 | 0 | .887 |
| Abl-NoHist (fresh ledger; = A0, since α = 0 makes the deficit always 0) | 1 | 1 | 1 | 8.313 | 0 | 6.615 | 0 | 11/14 | 15 | .035 | 0 | .887 |
| Cat-FairCo (λ8) | .968 | .978 | .985 | 1.209 | 81.8 | 1.267 | 76.7 | 14/14 | 1 | .591 | 0 | .881 |
| Cat-FairCo + K2 (w0 .50, λ16) | .960 | .973 | .982 | 1.143 | 82.9 | 1.233 | 77.4 | 14/14 | 1 | .603 | 0 | .874 |
| Global-FairCo (λ1) | .976 | .980 | .982 | 6.971 | 8.8 | 5.589 | 10.5 | 12/14 | 12 | .071 | 0 | .898 |
| xQuAD-Cat (γ .4) | .992 | .996 | .999 | 6.841 | 10.5 | 5.660 | 9.3 | 12/14 | 11 | .052 | 0 | .892 |
| xQuAD-S3 (γ .1) | .984 | .991 | .995 | 8.102 | 2.5 | 6.442 | 2.6 | 11/14 | 15 | .040 | 0 | .888 |

**Paired bootstrap** (2,000 reps, seed 2308; ΔF is computed on each replicate's shared comparable categories; `heldout_paired_contrasts.csv`):

| Contrast | ΔF_n5 [95 % CI] | ΔF_n3 [95 % CI] | Δθ_min n5 | ΔRecall@10 | ΔNDCG@10 |
|---|---|---|---|---|---|
| Bal − A0 | **−7.16** [−8.46, −6.43] | −5.54 [−6.81, −4.99] | +.624 [.461, .672] | −.0096 [−.0192, −.0016] | −.0042 [−.0077, −.0012] |
| Bal − NoKG-Bal | −0.054 [−0.465, 0.138] | −0.130 [−0.459, 0.087] | +.023 [−.080, .140] | −.0032 [−.0084, .0000] | −.0016 [−.0037, −.0000] |
| Bal − Cat-FairCo | −0.270 [−0.636, +0.001] | **−0.365** [−0.697, −0.038] | +.103 [−.028, .262] | −.0032 [−.0109, .0031] | −.0018 [−.0046, .0008] |
| Cons − A0 | **−6.54** [−7.79, −5.59] | −4.98 [−6.30, −4.27] | +.519 [.347, .583] | −.0096 [−.0180, −.0031] | −.0033 [−.0060, −.0012] |
| Cons − NoKG-Cons | **−0.231** [−0.432, −0.102] | −0.162 [−0.300, −0.074] | +.027 [−.013, .073] | −.0016 [−.0050, .0000] | −.0004 [−.0015, .0001] |
| Cons − Cat-FairCo | +0.246 [−0.039, 0.637] | +0.095 [−0.131, 0.439] | −.047 [−.141, .150] | −.0032 [−.0083, .0000] | −.0008 [−.0024, .0002] |
| Cons − Global-FairCo | **−5.33** [−6.99, −4.53] | −4.04 [−5.44, −3.47] | +.505 [.333, .568] | −.0048 [−.0124, .0016] | −.0011 [−.0039, .0018] |
| Cons − xQuAD-Cat | **−5.20** [−6.60, −4.37] | −4.11 [−5.35, −3.48] | +.524 [.328, .571] | −.0080 [−.0157, −.0016] | −.0029 [−.0053, −.0010] |

**Categories vs A0** (`heldout_per_category_vs_A0.csv`):
- **Bal:** 11/11 wins at $n_{\min}$ = 5 and 16/16 at $n_{\min}$ = 3.
- **Cons:** 11/11 at $n_{\min}$ = 5. At $n_{\min}$ = 3 it wins 15/16, with one regression (music, $D_c$ .054 → .151, already near-fair under A0).

The Cons point's Recall retention fell from 0.991 on tune to 0.952 on held-out. One held-out hit ≈ 0.008 of retention. No multiplicity correction was applied.

### Table 6.4: KBRD common-budget held-out evaluation (`23_09b`; 492 turns, 176 conversations, 624 events)

> [!NOTE]
> **Disclosures.**
> - **Unequal-budget bug in `23_09`.** `23_09` selected Form 1 + K2 at joint retention r = 0.98 but its comparators at r = 0.97, so its held-out contrasts compare different operating points and are not used.
> - **Second, declared held-out look.** `23_09b` is a second, declared look at KBRD held-out (manifest: `second_declared_heldout_look: true`, `reason: "fix unequal-budget selection in 23_09"`). Every method uses the same tune budget: the `23_07` robust rule at joint r = 0.97.
> - **Flat-score turns.** 64 of 437 KBRD tune turns (**≈ 15 %**) have near-flat scores (Top-500 score std < 0.1; empty context, no KG support). They are reported as a property of entity-only KBRD, not handled.
> - **Global-FairCo fallback.** Global-FairCo is infeasible at r = 0.97 and uses its r = 0.95 fallback point.
> - **Cat-FairCo + K2 tune sweep.** Cat-FairCo + K2 was swept on tune only, inside `23_09b`, using the `23_09` grids.

Source: `experiment_23_09b_kbrd_common_budget/heldout_main_table.csv`. KBRD's KG evidence is the `R0_filtered` 22.35B retrieval lists, looked up per KBRD candidate; the lookup reproduces 22.35B's stored KGSF ranks with 0 mismatches.

| System (tune pick) | Recall ret. | NDCG ret. | MRR ret. | $F_{n5}$ | % red. n5 | $F_{n3}$ | % red. n3 | Coverage | Zero cells | mean θ_min | worst θ_min | Gini |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 (Recall .2035, NDCG .1037, MRR .0733) | 1 | 1 | 1 | 8.754 | 0 | 6.896 | 0 | 11/14 | 17 | .004 | 0 | .884 |
| **KBRD-KG-FairCRS** (w0 .25, λ16) | .984 | .980 | .976 | 0.229 | **96.9** | 0.448 | 92.3 | 13/14 | 2 | **.785** | **.443** | .867 |
| KBRD-NoKG (λ3) | .984 | .984 | .984 | 0.439 | 94.1 | 0.650 | 89.1 | 13/14 | 3 | .689 | 0 | .883 |
| KBRD-Cat-FairCo (λ12) | .976 | .967 | .958 | 0.190 | 97.5 | 0.473 | 92.2 | 13/14 | 2 | .674 | .225 | .866 |
| KBRD-Cat-FairCo + K2 (w0 .75, λ16) | .976 | .967 | .958 | 0.189 | 97.5 | 0.471 | 92.2 | 13/14 | 2 | .678 | .229 | .866 |
| KBRD-xQuAD-Cat (γ .6) | 1.000 | .996 | .993 | 5.281 | 34.5 | 4.094 | 33.4 | 12/14 | 8 | .262 | 0 | .901 |
| KBRD-Global-FairCo (λ3, r = 0.95 fallback) | .992 | .986 | .980 | 6.095 | 24.4 | 4.839 | 25.5 | 12/14 | 12 | .075 | 0 | .893 |

**Paired bootstrap** (2,000 reps, seed 23092; `heldout_paired_contrasts.csv`):

| Contrast | ΔF_n5 [95 % CI] | ΔF_n3 [95 % CI] | Δθ_min n5 | Δθ_min n3 | ΔRecall@10 | ΔNDCG@10 |
|---|---|---|---|---|---|---|
| KG-FairCRS − A0 | **−8.49** [−11.46, −7.64] | −6.36 [−9.15, −5.74] | +.763 [.602, .794] | +.636 [.490, .690] | −.0032 [−.0083, .0000] | −.0021 [−.0043, −.0006] |
| KG-FairCRS − NoKG | −0.210 [−0.302, +0.039] | −0.202 [−0.333, +0.042] | +.096 [−.036, .190] | +.156 [−.002, .208] | 0 [0, 0] | −.0004 [−.0011, .0000] |
| KG-FairCRS − Cat-FairCo | +0.038 [−0.214, 0.195] | −0.025 [−0.307, 0.239] | +.111 [−.001, .238] | **+.117** [.004, .216] | +.0016 [.0000, .0050] | +.0013 [−.0003, .0037] |
| NoKG − Cat-FairCo | +0.249 [−0.015, 0.338] | +0.178 [−0.055, 0.276] | +.015 [−.077, .149] | −.039 [−.095, .106] | +.0016 [.0000, .0050] | **+.0018** [.0001, .0042] |
| KG-FairCRS − xQuAD-Cat | **−5.03** [−6.79, −4.10] | −3.62 [−5.30, −2.95] | +.509 [.397, .725] | +.454 [.322, .618] | −.0032 [−.0083, .0000] | −.0017 [−.0036, −.0004] |

**Categories vs A0:**
- **KBRD-KG-FairCRS:** 11/11 at $n_{\min}$ = 5. At $n_{\min}$ = 3 it wins 13/15, with 1 tie and 1 regression (history).
- **Other systems:** no regressions.

### 6.5 Honest interpretation summary

- **Decisively established on both backbones** (CIs exclude 0):
  - **vs A0:** KG-FairCRS reduces $F$ by 79–97 % and raises θ_min. The utility cost is ≤ 0.0096 Recall@10 (≈ 6 of 126 held-out hits on KGSF).
  - **vs Global-FairCo and xQuAD-Cat:** large, significant $F$ advantages.
  - **Category conditioning (Abl-NoCat):** needed for utility. On KGSF the global ledger keeps only 79.4 % of Recall.
- **Structural advantage vs Cat-FairCo, not a significant F win:**
  - **Worst-category θ_min:** 0.498 vs 0 (KGSF-Bal) and 0.443 vs 0.225 (KBRD). Δθ_min is significant at $n_{\min}$ = 3 on KBRD.
  - **Zero-exposure cells:** 0 vs 1 on KGSF-Bal; equal (2 vs 2) on KBRD.
  - **On $F$:** a tie or borderline.
    - KGSF-Bal: −0.270 [−0.636, +0.001] at $n_{\min}$ = 5; significant at $n_{\min}$ = 3.
    - KGSF-Cons: +0.246 [−0.039, 0.637].
    - KBRD: +0.038 [−0.214, 0.195].
- **Open; needs test-scale power** (1,283 test conversations vs 176 held-out):
  - **K2 vs no KG:** significant only at the KGSF Cons pairing, −0.231 [−0.432, −0.102], where λ also differs (6 vs 4).
  - Not significant at KGSF-Bal or on KBRD. The direction favours K2 in all three.
  - The mechanistic support for K2 is the tail precision in Table 6.2.

---

## 7. Archived `22.35` Line Summary (Provenance & Appendix Reference)

**Pipeline.**

| Step | Scripts |
|---|---|
| Frozen exports | `22_35A` (KGSF validation Top-500), `22_27A` (test Top-500) |
| KG evidence | `22_35B` (validation), `22_27A2` (test) |
| Relevance | `22_35C` ($q_{ei}$) |
| Feasibility | `22_35D`, `22_35F_category_support_feasibility_audit` |
| Tuning | `22_35E`, then `22_35F_validated_fairness_evaluation` (`results_corrected/experiment_22_35/validated_fairness_evaluation_run_20261121/`) |
| Inference | `22_35G`, `22_35H` |
| Independent-test replay | `22_35J` (`results_final_test_m2/experiment_22_35J/`) |
| Packaging | `22_35L` |
| Theory | `22_35M` (`docs/KG_FairCRS_22_35M_Theory_and_Verification_FINAL.md`) |
| Mechanism ablation | `22_35N` (`results_corrected/experiment_22_35N_RELEASE/`) |

Frozen A3 parameters: `q_threshold=0.0005`, `R_min=0.5`, λ = 1.0, KG τ = 50.

**Headline (archived estimand).** On the 4,003-event test replay:
- Cumulative category-conditioned $L_\text{fair}$ fell from **1.7691 to 0.5243 (−70.36 %)**.
- HR@10 stayed at **0.169623** for both A0 and A3.
- The test-split fairness result is descriptive only (`fairness_inference_claimed: false`).

Source: `results_final_test_m2/experiment_22_35J/independent_test_system_comparison.csv` (audited 2026-12-25).

**Relation to `23.x`.**
- **D1 decomposition (`23_01`):** the drop is −72.72 % in $\chi^2$ against +49.42 % in volume.
- **Revised $F$:** the same frozen A3 slates achieve only a **17.3 %** reduction under the revised S3 estimand, vs A1's 31.5 % (Table 6.1).

**Known documentation erratum.** §8.1 of `KG_FairCRS_Final_Experimental_Evidence_2026.md` prints the 22_16 source hash as `…e95ed94bad…`. The manifest on disk reads `…e95ef94bad…`.

---

## 8. Pre-Test Freeze Status & Remaining Roadmap

**No `23.x` reranker has been run on any test split.**
- Every `23.x` manifest from `23_02` to `23_09b` records `test_split_accessed: false`.
- `revised_faircrs.data.guard` refuses paths under `results_final_test_m2`.
- Disclosure: `23_01` (Phase 1) read frozen test artifacts. It re-scored the archived 22.35J test slates read-only and measured test Top-500 reachability, which was used to prefer S3 over S5 (Section 4.1).

**Data-use history.** Neither the held-out part nor the test split is untouched. Details: `docs/PROTOCOL_23_10_to_23_12.md`, Section 2. That section also records an unintended text search of the test folder on 2026-12-29.

| Part | KGSF | KBRD |
|---|---|---|
| Held-out validation (176 conversations), `23.x` line | Scored in five saved runs: `23_02`, `23_04` (first run), `23_03`, `23_04`, `23_08`. The first four came before the final method was chosen. | Scored in two runs: `23_09`, `23_09b`. |
| Same held-out conversations, archived line | `22_35E`, `22_35F`, `22_35N`; also the KGSF-based M2 runs `22_00` to `22_02` | `22_09`, `22_10`, `22_16`, `22_18`, `22_19`, `22_21` |
| Test split (1,283 conversations) | Phase-1 M2 evaluation, `22_08`, `22_08B`, `22_15`, `22_23`, `22_27A`, `22_27A2`, `22_28` to `22_34`, `22_35J`, `23_01` | `22_22`, `22_24A` to `22_24D`, `22_25`, `22_26`, `22_28` |

The `23_08` and `23_09b` results are therefore not clean confirmations, and F5/F6 will be frozen-setting re-evaluations on a previously examined split.

### 8.1 Locked rosters

The F5/F6 scripts do not exist yet. They need a separately reviewed test loader, because `guard()` blocks test paths by design.

**Planned protocol:**
- zero-initialised, test-only ledgers;
- $\tau_q=0$, $\alpha=0$;
- S3 with $n_{\min}$ = 5 (primary) and 3 (sensitivity);
- 10,000-rep paired conversation-cluster bootstrap with Holm correction;
- a test K3 check.

**F5: KGSF test** (3,035 turns, 1,283 conversations; `results_final_test_m2/experiment_22_27A/`, `22_27A2/`)

| System | Configuration (from `23_07` / `23_08`) |
|---|---|
| A0 | Frozen KGSF |
| KG-FairCRS-Bal | Form 1 + K2, w0 = 0.50, λ = 12 |
| KG-FairCRS-Cons | Form 1 + K2, w0 = 0.75, λ = 6 |
| NoKG-Bal | Form 1, λ = 6 |
| NoKG-Cons | Form 1, λ = 4 |
| Abl-NoCat | Global Form 1 + K2, w0 = 0.75, λ = 6 |
| Cat-FairCo | V_c-normalised, λ = 8 |
| Global-FairCo | λ = 1 |
| xQuAD-Cat | γ = 0.4 |

**F6: KBRD test** (`results_final_test_m2/experiment_22_22/`)

| System | Configuration (from `23_09b`) |
|---|---|
| A0 | Frozen KBRD |
| KBRD-KG-FairCRS | Form 1 + K2, w0 = 0.25, λ = 16 |
| KBRD-NoKG | Form 1, λ = 3 |
| KBRD-Cat-FairCo | λ = 12 |
| KBRD-Global-FairCo | λ = 3 (r = 0.95 fallback) |
| KBRD-xQuAD-Cat | γ = 0.6 |

**Prerequisites to check inside F5/F6 itself.** These were not inspected now, because of the test lock:
1. The KBRD test events align with the KGSF test manifest.
2. The test KG export (`22_27A2`) stores the full `R0_filtered` retrieval lists needed for the 23.09-style per-candidate lookup on KBRD candidates.
3. The share of flat-score turns on KBRD test.

### 8.2 Checklist

- [x] 1. Commit the `23.x` work and tag `freeze/pre-test-f5-f6` (done: `594aa81`).
- [ ] 2. Incorporate the supervisor's Section 3 feedback: multi-target turns, and moving KG from the hard C2 gate to soft modulation in Section 4.
- [ ] 3. Write and review the F5/F6 scripts, then run F5 and F6 **once** each.
- [ ] 4. Update this README with the final test tables and rewrite manuscript Sections 1, 2 and 4–9.

---

## 9. Safety, Backup & Git Recovery Guide

| Item | Location | SHA-256 |
|---|---|---|
| Upstream CRSLab README (original) | `_backups/readme_backup_20261225-2102/README.md` and `README_CRSLAB_ORIGINAL.md` | `7f4ef4293f5e4da41cbb95adea67775d2b5fe46d90d76c5eb1e429b1b7820f05` |
| Previous project README (before this update) | `_backups/readme_update_20261225-2334/README.md` (+ `backup_manifest.json`) | `ecd68e1e03435a4a29faaeb0535c5c8c53011fd35d6ddbc87ea4c577ad209aeb` |
| `.gitignore` before `_backups/` was added | `_backups/gitignore_backup_20261225/.gitignore` | n/a |
| `requirements-env.txt` before the pytest re-export | `_backups/20261225-2155/` (+ `backup_manifest.json`) | n/a |
| Pre-revision code state | tag `backup/pre-revised-estimand-20261225` → `a63d76a` | n/a |

`_backups/` is git-ignored and local only.

**Restore a README:**

```bash
cp _backups/readme_update_20261225-2334/README.md README.md     # previous project README
cp _backups/readme_backup_20261225-2102/README.md README.md     # upstream CRSLab README
sha256sum README.md
```

**Inspect the pre-revision code state** (commit or stash any open changes first):

```bash
git switch --detach backup/pre-revised-estimand-20261225   # archived 22.35 line at a63d76a
git switch dev/kg-rag-calibration                          # come back
```

Git-ignored files that are not tracked (log files and `_backups/`) are not affected by `git stash` and stay on disk.

**Pre-test freeze commit (done).** The `23.x` code, manifests and README were committed in `594aa81` and tagged `freeze/pre-test-f5-f6`. The CSV tables were added in `77f68e8`.

---

*Toolkit: [CRSLab](https://github.com/RUCAIBox/CRSLab) (Zhou et al., 2021; MIT License, see [LICENSE](LICENSE)). KGSF: Zhou et al., KDD 2020. KBRD: Chen et al., EMNLP 2019. FairCo: Morik et al., SIGIR 2020. Calibration: Steck, RecSys 2018. xQuAD popularity reranking: Abdollahpouri et al., FLAIRS 2019. Dataset: ReDial (Li et al., NeurIPS 2018).*
