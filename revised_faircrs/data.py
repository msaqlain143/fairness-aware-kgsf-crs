"""Validation-only data access: frozen 22.35A/C Top-500 pools, the 60/20/20 split and turns.

Turn deduplication: a turn is one unique source_record_index (it never spans conversations).
Its pool, scores and q are taken from the turn's smallest event_id. Within-turn copies
differ only by float32 noise (<= 2e-6). Each turn keeps every target of its events, so
utility is scored over (turn, target) pairs.

TEST-SPLIT LOCK: every path is checked, and anything under results_final_test_m2 is refused.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VAL = ROOT / "results_corrected" / "experiment_22_35"
PATHS = {
    "catalog": ROOT / "catalog_audit_corrected.pkl",
    "profiles": ROOT / "results_category_audit/experiment_21_22A/catalog_item_category_profiles.csv",
    "q_r0": VAL / "relevance_validation/event_candidate_q_ei_R0_filtered.csv",
    "val_manifest": VAL / "kgsf_validation/kgsf_validation_event_manifest.csv",
    "f_slates": VAL / "validated_fairness_evaluation_run_20261121/event_level_system_comparisons.csv",
}
SPLIT_SEED = 2200  # 22.16 SEED, reused by 22.35F/22.35N
FORBIDDEN = "results_final_test_m2"


def guard(path: Path) -> Path:
    if FORBIDDEN in str(Path(path).resolve()).replace("\\", "/"):
        raise PermissionError(f"Test-split lock: refusing to read {path}")
    return Path(path)


def split_conversations(conv_ids, seed: int = SPLIT_SEED):
    """Exact re-implementation of 22.16 split_conversations (60/20/20 warm/tune/held-out)."""
    unique = np.asarray(sorted(set(map(int, conv_ids))), dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n_warm, n_tune = round(0.60 * len(unique)), round(0.20 * len(unique))
    return (set(map(int, unique[:n_warm])), set(map(int, unique[n_warm:n_warm + n_tune])),
            set(map(int, unique[n_warm + n_tune:])))


@dataclass
class Turn:
    sid: int                    # source_record_index (turn order sigma)
    conv: int
    split: str
    ids: np.ndarray             # pool movie ids in original KGSF rank order
    rows: np.ndarray            # catalog rows of ids
    score: np.ndarray           # raw KGSF scores yhat
    q: dict                     # {"R0": KG-informed q, "soft": softmax(KGSF) q}
    targets: list = field(default_factory=list)
    event_ids: list = field(default_factory=list)


def group_turns(events: pd.DataFrame) -> pd.DataFrame:
    """One row per unique turn (source_record_index), ascending; keeps every target.

    Columns: source_record_index, conv_id, first_event_id, event_ids, targets.
    """
    if events.groupby("source_record_index").conv_id.nunique().max() != 1:
        raise ValueError("a source_record_index spans conversations")
    e = events.sort_values(["source_record_index", "event_id"])
    g = e.groupby("source_record_index", sort=True)
    return pd.DataFrame({
        "conv_id": g.conv_id.first(), "first_event_id": g.event_id.min(),
        "event_ids": g.event_id.apply(list), "targets": g.target_movie_id.apply(list),
    }).reset_index()


def load_validation_turns(row_of: dict):
    """Return turns sorted by source_record_index, each tagged warm / tune / heldout."""
    man = pd.read_csv(guard(PATHS["val_manifest"]))
    q = pd.read_csv(guard(PATHS["q_r0"]),
                    usecols=["event_id", "candidate_rank", "movie_id", "k_gsf_score",
                             "k_gsf_candidate_probability", "q_ei"])
    warm, tune, held = split_conversations(man.conv_id)
    split_of = {**{c: "warm" for c in warm}, **{c: "tune" for c in tune}, **{c: "heldout" for c in held}}
    tg = group_turns(man)
    q = q[q.event_id.isin(set(tg.first_event_id))].sort_values(["event_id", "candidate_rank"])
    pools = {eid: g for eid, g in q.groupby("event_id", sort=False)}
    turns = []
    for r in tg.itertuples(index=False):
        p = pools[int(r.first_event_id)]
        ids = p.movie_id.to_numpy(dtype=np.int64)
        if len(ids) != 500 or len(set(ids)) != 500:
            raise ValueError(f"turn {r.source_record_index}: pool is not 500 distinct items")
        conv = int(r.conv_id)
        turns.append(Turn(int(r.source_record_index), conv, split_of[conv], ids,
                          np.array([row_of[int(i)] for i in ids]), p.k_gsf_score.to_numpy(float),
                          {"R0": p.q_ei.to_numpy(float), "soft": p.k_gsf_candidate_probability.to_numpy(float)},
                          [int(t) for t in r.targets], [int(e) for e in r.event_ids]))
    return turns


def frozen_22_35F_slates(system: str, variant: str = "R0_filtered"):
    """First displayed list per turn of a frozen 22.35F system (all validation splits it covers)."""
    ev = pd.read_csv(guard(PATHS["f_slates"]))
    ev = ev[(ev.system == system) & (ev.variant == variant)]
    man = pd.read_csv(guard(PATHS["val_manifest"]))[["event_id", "source_record_index"]]
    ev = ev.merge(man, on="event_id").sort_values("event_id")
    import json
    return {int(s): json.loads(l) for s, l in ev.groupby("source_record_index").top10_movie_ids.first().items()}
