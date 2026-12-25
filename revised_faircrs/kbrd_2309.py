"""23.09 KBRD cross-backbone validation helpers (additive; no existing module is modified).

Inputs (read-only, validation only):
  22.04B frozen KBRD validation Top-500 + event manifest;
  22.35B R0_filtered KG retrieval lists (context-only retrieval, independent of the backbone's
  candidates), from which each KBRD candidate's KG rank is looked up exactly as 22.35B/22.35C did for
  KGSF: kg_rank = 1-based position in the event's retrieved list (0 if absent),
  kappa = exp(-kg_rank / 50) if kg_rank > 0 else 0.

TEST-SPLIT LOCK: every path goes through data.guard (refuses results_final_test_m2); the KBRD
independent-test export under results_final_test_m2/experiment_22_22 is never opened.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import data, groups, rerank
from . import experiment as X

KBRD_DIR = data.ROOT / "results_corrected" / "experiment_22_04B"
KBRD_PATHS = {
    "kbrd_top500": KBRD_DIR / "kbrd_validation_top500.csv",
    "kbrd_manifest": KBRD_DIR / "kbrd_validation_event_manifest.csv",
    "kbrd_export_summary": KBRD_DIR / "kbrd_validation_export_summary.json",
    "kg_ranks_R0": data.ROOT / "results_corrected" / "experiment_22_35" / "kg_validation" / "kgsf_validation_kg_ranks.csv",
}
KG_TAU = 50.0


def _lists(series):
    return [json.loads(s) for s in series]


def load_kg_retrieval():
    kg = pd.read_csv(data.guard(KBRD_PATHS["kg_ranks_R0"]),
                     usecols=["event_id", "candidate_movie_ids", "R0_filtered_candidate_kg_ranks",
                              "R0_filtered_retrieved_movie_ids"])
    ret = {int(e): {int(m): r for r, m in enumerate(json.loads(s), start=1)}
           for e, s in zip(kg.event_id, kg.R0_filtered_retrieved_movie_ids)}
    # verification: the lookup reproduces 22.35B's stored ranks for the KGSF candidates
    mism = 0
    for e, c, r in zip(kg.event_id, kg.candidate_movie_ids, kg.R0_filtered_candidate_kg_ranks):
        rm = ret[int(e)]
        mism += int(np.sum(np.array([rm.get(int(m), 0) for m in json.loads(c)]) != np.array(json.loads(r))))
    return ret, mism


def load_kbrd_turns(row_of: dict, splits=("warm", "tune", "heldout")):
    man = pd.read_csv(data.guard(KBRD_PATHS["kbrd_manifest"]))
    kman = pd.read_csv(data.guard(data.PATHS["val_manifest"]))
    chk = man.merge(kman, on="event_id", suffixes=("", "_kgsf"))
    aligned = bool(len(chk) == len(man) == len(kman) and all(
        (chk[c] == chk[f"{c}_kgsf"]).all() for c in ("conv_id", "target_movie_id", "source_record_index")))
    if not aligned:
        raise ValueError("KBRD and KGSF validation event manifests are not aligned")
    warm, tune, held = data.split_conversations(man.conv_id)
    if (warm, tune, held) != data.split_conversations(kman.conv_id):
        raise ValueError("seed-2200 split differs between backbones")
    split_of = {**{c: "warm" for c in warm}, **{c: "tune" for c in tune}, **{c: "heldout" for c in held}}
    man = man[man.conv_id.map(split_of).isin(splits)]
    tg = data.group_turns(man)
    top = pd.read_csv(data.guard(KBRD_PATHS["kbrd_top500"]), usecols=["event_id", "top_movie_ids", "top_scores"])
    top = top[top.event_id.isin(set(man.event_id))]
    ids_of = dict(zip(top.event_id, _lists(top.top_movie_ids)))
    sc_of = dict(zip(top.event_id, _lists(top.top_scores)))
    ret, kg_mism = load_kg_retrieval()
    within_turn_pool_mismatch = 0
    turns = []
    for r in tg.itertuples(index=False):
        e0 = int(r.first_event_id)
        ids = np.asarray(ids_of[e0], dtype=np.int64)
        if len(ids) != 500 or len(set(ids)) != 500:
            raise ValueError(f"turn {r.source_record_index}: pool is not 500 distinct items")
        within_turn_pool_mismatch += sum(int(ids_of[int(e)] != ids_of[e0]) for e in r.event_ids)
        score = np.asarray(sc_of[e0], dtype=float)
        ex = np.exp(score - score.max())
        rm = ret[e0]
        kr = np.array([rm.get(int(m), 0) for m in ids], dtype=int)
        conv = int(r.conv_id)
        t = data.Turn(int(r.source_record_index), conv, split_of[conv], ids,
                      np.array([row_of[int(i)] for i in ids]), score,
                      {"R0": np.ones(len(ids)), "soft": ex / ex.sum()},  # tau_q = 0: every candidate eligible
                      [int(v) for v in r.targets], [int(e) for e in r.event_ids])
        t.kg_rank = kr
        t.kappa = np.where(kr > 0, np.exp(-kr / KG_TAU), 0.0)
        turns.append(t)
    info = {"events": int(len(man)), "manifests_aligned_with_kgsf": aligned,
            "split_identical_to_kgsf": True, "kg_lookup_mismatches_vs_22_35B": kg_mism,
            "within_turn_pool_mismatch_events": within_turn_pool_mismatch}
    return turns, info


class KbrdContext(X.Context):
    """KBRD validation turns (warm, tune, held-out) on the locked S3 structures; zero-init ledgers."""

    def __init__(self):
        catalog, freq, cats = groups.load_catalog(data.PATHS["catalog"], data.PATHS["profiles"])
        self.catalog, self.freq, self.cats = catalog, freq, cats
        self.S = groups.build_structure(catalog, freq, cats, "S3", X.PRIMARY)
        self.S3 = groups.build_structure(catalog, freq, cats, "S3", X.SECONDARY)
        self.G = groups.build_global_structure(catalog, freq, "S3")
        if (len(self.S.categories), self.S.n_cells, len(self.S3.categories), self.S3.n_cells) != (14, 36, 20, 48):
            raise ValueError("locked S3 structure counts changed")
        self.turns, self.info = load_kbrd_turns(self.S.row_of)
        self.split = {s: [t for t in self.turns if t.split == s] for s in ("warm", "tune", "heldout")}
        self.base = {}
        for s in ("tune", "heldout"):
            res = rerank.run_sequence(self.split[s], rerank.Baseline(), 0.0)
            self.base[s] = self.evaluate(s, res)
            self.base[s]["_lists"] = res.lists

    def prefix(self, split, init):
        if init != "zero":
            raise PermissionError("KbrdContext: zero-initialised ledgers only")
        return []


# ----------------------------------------------------------------------------- selection rules
EPS = 1e-12


def feasible(df, r, cov0):
    return ((df.coverage_n5 >= cov0 - EPS) & (df.recall_retention >= r - EPS) & (df.ndcg_retention >= r - EPS))


def frontier_pick(g, r, cov0):
    f = g[feasible(g, r, cov0)]
    if f.empty:
        return None
    return f.sort_values(["F_n5", "NDCG@10"], ascending=[True, False]).iloc[0]


def robust_pick(g, grid, w_grid, cov0, rs=(0.98, 0.97), slack=0.01):
    """23.07 rule: feasible at joint r (0.98, else 0.97), lambda strictly interior; minimise the worst
    F_n5 over the point and its grid neighbours (adjacent lambda at same w0, adjacent w0 at same
    lambda), all feasible at joint r - slack; ties -> higher NDCG@10."""
    g = g.set_index(["w0", "lam"])
    for r in rs:
        ok_r, ok_s = feasible(g, r, cov0), feasible(g, r - slack, cov0)
        best = None
        for (w0, lam), row in g[ok_r].iterrows():
            li = grid.index(lam)
            if li == 0 or li == len(grid) - 1:
                continue
            nb = [(w0, grid[li - 1]), (w0, grid[li + 1])]
            if len(w_grid) > 1:
                wi = w_grid.index(w0)
                nb += [(w_grid[j], lam) for j in (wi - 1, wi + 1) if 0 <= j < len(w_grid)]
            nb = [k for k in nb if k in g.index]
            if not all(ok_s.loc[k] for k in nb):
                continue
            cand = (max([row.F_n5] + [g.loc[k].F_n5 for k in nb]), -row["NDCG@10"], w0, lam, r)
            if best is None or cand[:2] < best[:2]:
                best = cand
        if best is not None:
            worst, _, w0, lam, r = best
            return {"selected_at_joint_r": r, "w0": w0, "lam": lam, "robust_worst_F_n5": worst,
                    **g.loc[(w0, lam)].to_dict()}
    return None
