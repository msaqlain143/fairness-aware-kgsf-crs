"""23.05 tune-only diagnostics: controller wrappers, tune-only loading and joint Steck calibration.

Additive module: no existing revised_faircrs file is modified.

TUNE LOCK: load_tune_turns keeps only events of tune conversations (seed-2200 split) right
after reading the shared validation files. Held-out and test turns are never built or scored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data, groups, metrics, rerank
from . import experiment as X
from .metrics import K, W


# ----------------------------------------------------------------------------- tune-only loading
def load_tune_turns(row_of: dict):
    man = pd.read_csv(data.guard(data.PATHS["val_manifest"]))
    _, tune, _ = data.split_conversations(man.conv_id)
    man = man[man.conv_id.isin(tune)]
    tg = data.group_turns(man)
    q = pd.read_csv(data.guard(data.PATHS["q_r0"]),
                    usecols=["event_id", "candidate_rank", "movie_id", "k_gsf_score",
                             "k_gsf_candidate_probability", "kg_rank", "kg_confidence", "q_ei"])
    q = q[q.event_id.isin(set(tg.first_event_id))].sort_values(["event_id", "candidate_rank"])
    pools = {eid: g for eid, g in q.groupby("event_id", sort=False)}
    turns = []
    for r in tg.itertuples(index=False):
        p = pools[int(r.first_event_id)]
        ids = p.movie_id.to_numpy(dtype=np.int64)
        t = data.Turn(int(r.source_record_index), int(r.conv_id), "tune", ids,
                      np.array([row_of[int(i)] for i in ids]), p.k_gsf_score.to_numpy(float),
                      {"R0": p.q_ei.to_numpy(float), "soft": p.k_gsf_candidate_probability.to_numpy(float)},
                      [int(v) for v in r.targets], [int(e) for e in r.event_ids])
        t.kg_rank = p.kg_rank.to_numpy(int)
        t.kappa = p.kg_confidence.to_numpy(float)   # exp(-rank/50) for rank > 0, else 0 (22.35C)
        turns.append(t)
    return turns


class TuneContext(X.Context):
    """Context restricted to the tune split; zero-initialised ledgers only."""

    def __init__(self):
        catalog, freq, cats = groups.load_catalog(data.PATHS["catalog"], data.PATHS["profiles"])
        self.catalog, self.freq, self.cats = catalog, freq, cats
        self.S = groups.build_structure(catalog, freq, cats, "S3", X.PRIMARY)
        self.S3 = groups.build_structure(catalog, freq, cats, "S3", X.SECONDARY)
        self.G = groups.build_global_structure(catalog, freq, "S3")
        self.turns = load_tune_turns(self.S.row_of)
        self.split = {"tune": self.turns}
        res = rerank.run_sequence(self.turns, rerank.Baseline(), 0.0)
        self.base = {"tune": self.evaluate("tune", res)}
        self.base["tune"]["_lists"] = res.lists

    def prefix(self, split, init):
        if split != "tune" or init != "zero":
            raise PermissionError("TuneContext: tune split with a zero-initialised ledger only")
        return []


# ----------------------------------------------------------------------------- controller wrappers
class SpreadWrapper:
    """Within-group inverse-exposure weighting: bonus_i *= 1 / (1 + x_i^pre)."""

    def __init__(self, inner, n_items):
        self.inner, self.x = inner, np.zeros(n_items)

    def bonus(self, turn):
        b = self.inner.bonus(turn)
        return None if b is None else b / (1.0 + self.x[turn.rows])

    def update(self, rows):
        self.inner.update(rows)
        self.x[rows] += W[: len(rows)]


class KGModulated:
    """K2: bonus_i *= w0 + (1 - w0) * kappa_i (w0 = 1 means no KG)."""

    def __init__(self, inner, w0):
        self.inner, self.w0 = inner, w0

    def bonus(self, turn):
        b = self.inner.bonus(turn)
        return None if b is None else b * (self.w0 + (1.0 - self.w0) * turn.kappa)

    def update(self, rows):
        self.inner.update(rows)


# ----------------------------------------------------------------------------- joint Steck calibration
def bucket_vectors(S, rows):
    """Per-item distribution over the S cells plus an 'other' bucket (last index).

    An item with comparable cells splits its weight equally over them. Anything else is 'other'.
    """
    B = S.B[rows]
    cnt = B.sum(axis=1, keepdims=True)
    V = np.zeros((len(rows), S.n_cells + 1))
    V[:, :-1] = np.divide(B, cnt, out=np.zeros_like(B), where=cnt > 0)
    V[:, -1] = (cnt[:, 0] == 0).astype(float)
    return V


def joint_target(S, base_lists, weighting="demand"):
    """q_Steck over (cells ∪ other): other = A0's empirical 'other' share; labelled mass split over
    categories by A0 demand (empirical category share of labelled exposure) or uniformly over C+;
    within category c the shares are m_{c,p}."""
    tot = np.zeros(S.n_cells + 1)
    for lst in base_lists:
        rows = np.array([S.row_of[int(m)] for m in lst])
        tot += W[: len(rows)] @ bucket_vectors(S, rows)
    other = tot[-1] / tot.sum()
    nc = len(S.categories)
    if weighting == "demand":
        dem = np.bincount(S.cell_cat, weights=tot[:-1], minlength=nc)
        pi = dem / dem.sum()
    else:
        pi = np.full(nc, 1.0 / nc)
    q = np.zeros(S.n_cells + 1)
    q[:-1] = (1.0 - other) * pi[S.cell_cat] * S.m
    q[-1] = other
    return q, {"other_share": float(other), "category_weights": dict(zip(S.categories, map(float, pi)))}


def _kl(q, p, eps):
    pt = (1.0 - eps) * p + eps * q
    nz = q > 0
    return np.sum(q[nz] * np.log(q[nz] / pt[..., nz]), axis=-1)


def steck_joint_list(turn, S, q, gamma, eligible, eps=0.01, k=K):
    """Greedy Steck (RecSys 2018) list: max (1-gamma) norm(yhat_i) - gamma KL(q || p~(L ∪ i)).

    Leaving labelled items out moves the list's mass onto 'other' and away from q, so it is
    penalised. Ties go to the original rank. C2 fallback as in rerank.select_list.
    """
    sc = turn.score
    ns = (sc - sc.min()) / (sc.max() - sc.min()) if sc.max() > sc.min() else np.zeros_like(sc)
    elig = np.flatnonzero(eligible)
    V = bucket_vectors(S, turn.rows[elig])
    is_other = V[:, -1] == 1.0
    cur = np.zeros(S.n_cells + 1)
    avail = np.ones(len(elig), dtype=bool)
    chosen = []
    for j in range(min(k, len(elig))):
        cand = np.flatnonzero(avail & ~is_other)
        oth = np.flatnonzero(avail & is_other)
        if len(oth):
            cand = np.append(cand, oth[0])  # 'other' items share one bucket: the best-scored suffices
        new = cur + W[j] * V[cand]
        p = new / new.sum(axis=1, keepdims=True)
        val = (1 - gamma) * ns[elig[cand]] - gamma * _kl(q, p, eps)
        best = cand[np.lexsort((elig[cand], -val))[0]]
        chosen.append(elig[best])
        avail[best] = False
        cur += W[j] * V[best]
    fallback = 0
    if len(chosen) < k:
        for pidx in range(len(sc)):
            if not eligible[pidx]:
                chosen.append(pidx)
                fallback += 1
                if len(chosen) == k:
                    break
    return np.asarray(chosen, dtype=int), fallback


def run_steck_joint(ctx, q, gamma, tau_q=0.0):
    lists, rows, nel, fb = [], [], [], []
    for t in ctx.split["tune"]:
        eligible = t.q["R0"] >= tau_q
        pos, f = steck_joint_list(t, ctx.S, q, gamma, eligible)
        lists.append(t.ids[pos])
        rows.append(t.rows[pos])
        nel.append(int(eligible.sum()))
        fb.append(f)
    res = rerank.RunResult(lists, rows, np.asarray(nel), np.asarray(fb))
    ev = ctx.evaluate("tune", res, ctx.base["tune"])
    ev["_lists"] = lists
    return ev


# ----------------------------------------------------------------------------- matched-utility frontier
def matched(points: pd.DataFrame, group_cols, targets, cov_min):
    """Per method: the min-F (S3, n_min=5) point among those with Recall@10 retention >= target and
    coverage >= cov_min (a step-frontier match, not interpolation)."""
    rows = []
    for key, g in points.groupby(group_cols, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        for r in targets:
            f = g[(g.recall_retention >= r - 1e-12) & (g.coverage_n5 >= cov_min - 1e-12)]
            base = dict(zip(group_cols, key), target_recall_retention=r)
            if f.empty:
                rows.append({**base, "feasible": False})
                continue
            b = f.sort_values(["F_n5", "NDCG@10"], ascending=[True, False]).iloc[0]
            rows.append({**base, "feasible": True, **b.drop(labels=list(group_cols)).to_dict()})
    return pd.DataFrame(rows)
